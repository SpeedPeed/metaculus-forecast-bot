import argparse
import asyncio
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Literal

import dotenv

# Runtime helpers (env validation, banners, dependency-warning suppression).
from bot_helpers import (
    check_environment,
    print_run_summary_banner,
    print_startup_banner,
    silence_noisy_dependencies,
)

silence_noisy_dependencies()

from forecasting_tools import (
    ConditionalPrediction,
    ConditionalQuestion,
    ForecastBot,
    GeneralLlm,
    MetaculusClient,
    MetaculusQuestion,
    MonetaryCostManager,
    PredictionAffirmed,
    PredictionTypes,
    ReasonedPrediction,
    clean_indents,
)
import litellm

import deckel
import prognose
import recherche
from agent import AgentLlm
from offen import SAISON

dotenv.load_dotenv()
logger = logging.getLogger(__name__)


class SpringTemplateBot2027(ForecastBot):
    """Baut auf der offiziellen Vorlage von Metaculus auf (github.com/Metaculus/metac-bot-template).

    Ablauf je Frage: erste Suche, zwei kleine Modelle forschen, starke Modelle prüfen nach und urteilen, Ergebnisse vereinen.
    """

    _max_concurrent_questions = 3
    _concurrency_limiter = asyncio.Semaphore(_max_concurrent_questions)
    sparsam = True  # weniger Anfragen je Frage, solange das Mini-Turnier läuft

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.ohne_recherche: list[str | None] = []
        self.akten: dict[int, str] = {}

    ##################################### UNSER ABLAUF #####################################

    async def run_research(self, question: MetaculusQuestion) -> str:
        """Legt die Akte an, die alle Modelle lesen. In den Kommentar kommen nur die Notizen der Forscher."""
        async with self._concurrency_limiter:
            anfang = await recherche.recherchiere(question, self.get_llm("summarizer", "llm"), heute=f"{datetime.now(timezone.utc):%Y-%m-%d}")
            agent: AgentLlm = self.get_llm("default", "llm")
            forscher = await agent.sammle(KLEINE, f"{prognose.frage_text(question)}\n\n# First findings\n{anfang}")
            if not anfang and not any(protokoll for _, protokoll in forscher):
                self.ohne_recherche.append(question.page_url)
            notizen = "\n\n".join(f"## Researcher {i + 1}\n{notiz}" for i, (notiz, _) in enumerate(forscher))
            self.akten[id(question)] = "\n\n".join(
                [f"# First findings\n{anfang or 'Nothing found.'}"]
                + [f"# Tool results of researcher {i + 1}\n{p}\n\n# Notes of researcher {i + 1}, they may contain mistakes\n{n}" for i, (n, p) in enumerate(forscher)])
            return notizen or "The researchers found nothing."

    async def _prognostiziere(self, question: MetaculusQuestion, research: str) -> ReasonedPrediction:
        """Mehrere starke Modelle nacheinander. Jedes sieht die Fakten der vorigen, aber nicht deren Prognose."""
        agent: AgentLlm = self.get_llm("default", "llm")
        akte = self.akten.get(id(question)) or research
        antworten, texte, benutzt, fehler = [], [], [], None
        for modelle, runden in [*mannschaft(question.id_of_question or 0, self.sparsam), (KLEINE, 3)]:
            if modelle is KLEINE and antworten:
                break  # die kleinen Modelle urteilen nur, wenn alle starken ausfallen
            if agent.leer and modelle is not KLEINE:
                runden = 1  # der Tagesvorrat geht zu Ende: lieber zwei starke Urteile als Werkzeuge
            modelle = sorted(modelle, key=benutzt.count)  # zwei verschiedene Modelle sind mehr wert als zweimal dasselbe
            try:
                text, protokoll, modell = await agent.arbeite(
                    modelle, f"{prognose.frage_text(question)}\n\n{akte}", prognose.antwort_format(question), runden)
                benutzt.append(modell)
                if protokoll:
                    akte += f"\n\n# More tool results\n{protokoll}"
                    self.akten[id(question)] = akte
                antworten.append(await self._lies(question, text))
                texte.append(f"## Forecaster {len(texte) + 1} ({modell.split('/')[-1]})\n{text}")
            except Exception as problem:
                logger.warning(f"Eine Prognose fehlt: {str(problem)[:500]}")
                fehler = problem
        if not antworten:
            raise fehler
        return ReasonedPrediction(prediction_value=prognose.vereine(question, antworten), reasoning="\n\n".join(texte))

    async def _lies(self, question: MetaculusQuestion, text: str):
        try:
            return prognose.lies_antwort(question, text)
        except (ValueError, KeyError, TypeError, AttributeError) as fehler:
            logger.warning(f"Antwort nicht lesbar, ein kleines Modell schreibt sie um: {fehler}")
            neu = await self.get_llm("parser", "llm").invoke(
                f"A forecaster answered in a wrong format. Error: {fehler}\nRewrite the final forecast in the right format. Do not change "
                f"the forecast itself, only units, names and form. If it holds no final forecast, write only NONE and never invent numbers.\n\n{prognose.frage_text(question)}\n\n"
                f"{prognose.antwort_format(question).split('# Answer format')[1]}\nWrite only the JSON object.\n\n# The answer\n{text}")
            return prognose.lies_antwort(question, neu)

    _run_forecast_on_binary = _prognostiziere
    _run_forecast_on_multiple_choice = _prognostiziere
    _run_forecast_on_numeric = _prognostiziere
    _run_forecast_on_date = _prognostiziere

    async def _aggregate_predictions(self, predictions: list, question: MetaculusQuestion):
        return predictions[0]  # schon in _prognostiziere vereint, die Bibliothek würde die Kurve neu rechnen

    ##################################### CONDITIONAL QUESTIONS #####################################

    async def _run_forecast_on_conditional(
        self, question: ConditionalQuestion, research: str
    ) -> ReasonedPrediction[ConditionalPrediction]:
        parent_info, full_research = await self._get_question_prediction_info(
            question.parent, research, "parent"
        )
        child_info, full_research = await self._get_question_prediction_info(
            question.child, research, "child"
        )
        yes_info, full_research = await self._get_question_prediction_info(
            question.question_yes, full_research, "yes"
        )
        no_info, full_research = await self._get_question_prediction_info(
            question.question_no, full_research, "no"
        )
        full_reasoning = clean_indents(
            f"""
            ## Parent Question Reasoning
            {parent_info.reasoning}
            ## Child Question Reasoning
            {child_info.reasoning}
            ## Yes Question Reasoning
            {yes_info.reasoning}
            ## No Question Reasoning
            {no_info.reasoning}
        """
        )
        full_prediction = ConditionalPrediction(
            parent=parent_info.prediction_value,  # type: ignore
            child=child_info.prediction_value,  # type: ignore
            prediction_yes=yes_info.prediction_value,  # type: ignore
            prediction_no=no_info.prediction_value,  # type: ignore
        )
        return ReasonedPrediction(
            reasoning=full_reasoning, prediction_value=full_prediction
        )

    async def _get_question_prediction_info(
        self, question: MetaculusQuestion, research: str, question_type: str
    ) -> tuple[ReasonedPrediction[PredictionTypes | PredictionAffirmed], str]:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        previous_forecasts = question.previous_forecasts
        if (
            question_type in ["parent", "child"]
            and previous_forecasts
            and question_type not in self.force_reforecast_in_conditional
        ):
            # TODO: add option to not affirm current parent/child forecasts, create new forecast
            previous_forecast = previous_forecasts[-1]
            current_utc_time = datetime.now(timezone.utc)
            if (
                previous_forecast.timestamp_end is None
                or previous_forecast.timestamp_end > current_utc_time
            ):
                pretty_value = DataOrganizer.get_readable_prediction(previous_forecast)  # type: ignore
                prediction = ReasonedPrediction(
                    prediction_value=PredictionAffirmed(),
                    reasoning=f"Already existing forecast reaffirmed at {pretty_value}.",
                )
                return (prediction, research)  # type: ignore
        info = await self._make_prediction(question, research)
        full_research = self._add_reasoning_to_research(research, info, question_type)
        return info, full_research  # type: ignore

    def _add_reasoning_to_research(
        self,
        research: str,
        reasoning: ReasonedPrediction[PredictionTypes],
        question_type: str,
    ) -> str:
        from forecasting_tools.data_models.data_organizer import DataOrganizer

        question_type = question_type.title()
        return clean_indents(
            f"""
            {research}
            ---
            ## {question_type} Question Information
            You have previously forecasted the {question_type} Question to the value: {DataOrganizer.get_readable_prediction(reasoning.prediction_value)}
            This is relevant information for your current forecast, but it is NOT your current forecast, but previous forecasting information that is relevant to your current forecast.
            The reasoning for the {question_type} Question was as such:
            ```
            {reasoning.reasoning}
            ```
            This is absolutely essential: do NOT use this reasoning to re-forecast the {question_type} question.
            """
        )


# Gratis-Zugang von Google. Ohne Zahlungsdaten im Google-Projekt können keine Kosten entstehen.
SPITZE = ["gemini/gemini-4-hydrogen", "gemini/gemini-helium"]
MITTE = ["gemini/gemini-3.8-flash", "gemini/gemini-3.6-flash"]
ERSATZ = ["gemini/gemini-3-flash-preview"]  # schwächer, erst wenn die anderen voll sind
KLEINE = ["gemini/gemini-3.5-flash-lite", "gemini/gemini-3.1-flash-lite"]
# Bezahltes Modell davor, zum Beispiel anthropic/claude-opus-5-6: Repo-Variable MODELL. Dann gilt der Kostendeckel.
BEZAHLT = os.getenv("MODELL") or ""


def mannschaft(nummer: int, sparsam: bool) -> list[tuple[list[str], int]]:
    """Wer eine Frage beantwortet: Modelle in der Reihenfolge ihres Einsatzes und die Zahl der Anfragen.

    Jedes starke Modell hat rund 20 Gratis-Anfragen am Tag. Die Nummer der Frage wechselt ab, wer beginnt."""
    drehe = lambda liste: liste[nummer % len(liste):] + liste[: nummer % len(liste)]
    spitze, mitte = drehe(SPITZE), drehe(MITTE) + ERSATZ
    if BEZAHLT:
        spitze = [BEZAHLT, *spitze]
    if sparsam:  # Mini-Turnier: rund 30 Fragen am Tag
        return [(mitte + spitze, 2), (spitze + mitte, 1)]
    return [(mitte + spitze, 4), (spitze + mitte, 4), (spitze[::-1] + mitte, 3)]


def baue_bot(veroeffentlichen: bool) -> SpringTemplateBot2027:
    if BEZAHLT and not litellm.model_cost.get(BEZAHLT.split("/")[1], {}).get("output_cost_per_token"):
        sys.exit(f"Kein Preis für {BEZAHLT} bekannt, der Kostendeckel wäre blind.")
    klein = GeneralLlm(model=KLEINE[0], timeout=90, allowed_tries=5, max_tokens=8000)
    denken = {} if BEZAHLT else {"reasoning_effort": "high"}
    return SpringTemplateBot2027(
        research_reports_per_question=1,
        predictions_per_research_report=1,  # mehrere Modelle fragt _prognostiziere selbst
        use_research_summary_to_forecast=False,
        enable_summarize_research=False,
        publish_reports_to_metaculus=veroeffentlichen,
        folder_to_save_reports_to=None,
        skip_previously_forecasted_questions=True,
        extra_metadata_in_explanation=True,
        llms={
            "default": AgentLlm(SPITZE, timeout=600, max_tokens=16000 if BEZAHLT else 60000, **denken),
            "summarizer": klein,
            "researcher": "keenable",
            "parser": klein,
        },
    )


async def beantworte(bot: ForecastBot, fragen: list[MetaculusQuestion]) -> list:
    """Mit bezahltem Modell eine Frage nach der anderen, damit der Kostendeckel nie überholt wird. Gratis gehen drei zugleich."""
    if not BEZAHLT:
        platz = asyncio.Semaphore(3)

        async def eine(frage):
            async with platz:
                return await bot.forecast_question(frage, return_exceptions=True)

        return list(await asyncio.gather(*[eine(f) for f in fragen]))
    berichte = []
    with MonetaryCostManager(hard_limit=deckel.freigegeben()) as kassa:
        for frage in fragen:
            vorher = kassa.current_usage
            try:
                berichte.append(await bot.forecast_question(frage, return_exceptions=True))
            finally:
                deckel.verbuche(frage.page_url or frage.question_text, kassa.current_usage - vorher)
    return berichte


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.WARNING,  # die Logs sind öffentlich und sollen keine Prognosen zeigen
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["tournament", "test_questions"], default="tournament")
    run_mode: Literal["tournament", "test_questions"] = parser.parse_args().mode

    check_environment(strict=True)
    if BEZAHLT and deckel.freigegeben() <= 0:  # 0 hieße für MonetaryCostManager "kein Limit"
        sys.exit(f"Kein Budget frei: BUDGET_USD={os.getenv('BUDGET_USD') or 0}, verbraucht {deckel.verbraucht():.2f} Dollar.")
    print_startup_banner(run_mode, will_publish=True)

    bot = baue_bot(veroeffentlichen=True)
    bot.skip_previously_forecasted_questions = run_mode == "tournament"
    turniere = [SAISON, "minibench"] if run_mode == "tournament" else ["bot-testing-area"]
    client = MetaculusClient()
    offen = {t: client.get_all_open_questions_from_tournament(t) for t in turniere}
    alle = [f for fragen in offen.values() for f in fragen]
    # Im Mini-Turnier kommen rund 30 Fragen am Tag, sonst etwa 5. Das Gratis-Limit der starken Modelle gilt pro Tag.
    bot.sparsam = bool(offen.get("minibench"))
    neue = [f for f in alle if not (bot.skip_previously_forecasted_questions and f.already_forecasted)]
    berichte = asyncio.run(beantworte(bot, neue))
    print_run_summary_banner(berichte, will_publish=True)
    print(f"Fragen offen: {len(alle)}, neu: {len(neue)}. Ausgaben gesamt: {deckel.verbraucht():.2f} Dollar.")

    # Alles, was still schiefgehen könnte, lässt den Lauf scheitern. Dann schickt GitHub eine Mail.
    probleme = [f"Frage gescheitert: {b!r}"[:500] for b in berichte if isinstance(b, BaseException)]
    probleme += [f"Ohne Recherche beantwortet: {url}" for url in bot.ohne_recherche]
    if not alle and int(os.getenv("OFFENE_FRAGEN") or 0) > 0:
        probleme.append("Metaculus zeigt offene Fragen, der Bot sieht keine.")
    if probleme:
        sys.exit("\n".join(probleme))

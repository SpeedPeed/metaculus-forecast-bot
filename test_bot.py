"""Offline-Tests: kein Netz, keine Kosten. Start: uv run python -m unittest"""
import asyncio
import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import Mock, patch

import agent
import deckel
import kurve
from forecasting_tools import MetaculusClient
from forecasting_tools.helpers import metaculus_client
import main
import prognose
import recherche
from forecasting_tools import BinaryQuestion, DateQuestion, GeneralLlm, MultipleChoiceQuestion, NumericQuestion
from forecasting_tools.data_models.questions import DiscreteQuestion

GRUND = dict(page_url="https://example.com/q", resolution_criteria="Quelle: https://example.org/daten.", fine_print="")
BINAER = BinaryQuestion(question_text="Passiert X?", **GRUND)
WAHL = MultipleChoiceQuestion(question_text="Wer gewinnt?", options=["A", "B b"], **GRUND)
BEREICH = dict(open_lower_bound=False, open_upper_bound=True)
ZAHL = NumericQuestion(question_text="Wie viel?", lower_bound=0, upper_bound=100, **BEREICH, **GRUND)
STUECK = DiscreteQuestion(question_text="Wie viele?", lower_bound=-0.5, upper_bound=4.5, cdf_size=6, **BEREICH, **GRUND)
TAG = DateQuestion(question_text="Wann?", lower_bound=datetime(2027, 1, 1, tzinfo=timezone.utc), upper_bound=datetime(2027, 2, 1, tzinfo=timezone.utc), **BEREICH, **GRUND)
JA = '{"probability": 0.37}'


def bot_mit(antwort: str, umgeschrieben: str = "NONE") -> main.SpringTemplateBot2027:
    bot = main.baue_bot(veroeffentlichen=False)
    falsch = lambda text: GeneralLlm(model="anthropic/claude-haiku-5-5", mock_response=text)
    bot.set_llm(agent.AgentLlm(["anthropic/claude-haiku-5-5"], mock_response="Begründung. " * 200 + antwort), "default")
    bot.set_llm(falsch(umgeschrieben), "parser")
    bot.set_llm(falsch("suche eins\nsuche zwei\nMARKET: wette"), "summarizer")
    return bot


class BotTest(unittest.TestCase):
    def setUp(self):
        ordner = tempfile.TemporaryDirectory()
        self.addCleanup(ordner.cleanup)
        self.buch = Path(ordner.name) / "kosten.jsonl"
        for p in (
            patch.object(deckel.verbuche, "__defaults__", (self.buch,)),
            patch.object(deckel.verbraucht, "__defaults__", (self.buch,)),
            patch.object(deckel.freigegeben, "__defaults__", (self.buch,)),
            patch.object(recherche, "suche", lambda b: [{"url": f"https://n/{b}", "title": b, "snippet": b * 9, "published_at": "2026-12-01"}]),
            patch.object(recherche, "lies_seite", lambda url: "Stand 42"),
            patch.object(recherche, "maerkte", lambda b: [f"Polymarket {b}: 12 %"]),
            patch.dict(os.environ, {"BUDGET_USD": "15"}),
            patch.object(main, "BEZAHLT", "anthropic/claude-haiku-5-5"),
        ):
            p.start()
            self.addCleanup(p.stop)

    def lauf(self, bot, fragen):
        return asyncio.run(main.beantworte(bot, fragen))

    def test_binaer_mit_begruendung_und_kosten(self):
        bot = bot_mit(JA)
        (bericht,) = self.lauf(bot, [BINAER])
        self.assertAlmostEqual(bericht.prediction, 0.37)
        self.assertIn("Forecaster 2", bericht.explanation)
        self.assertIn("Researcher 2", bericht.explanation)
        self.assertNotIn("Stand 42", bericht.explanation)  # fremde Seiten gehören nicht in den Kommentar
        akte = bot.akten[id(BINAER)]
        self.assertIn("Stand 42", akte)
        self.assertIn("Polymarket wette: 12 %", akte)
        self.assertGreater(deckel.verbraucht(), 0)

    def test_alle_arten_von_fragen(self):
        (bericht,) = self.lauf(bot_mit('{"probabilities": {"a": 0.7, "B b": 0.3}}'), [WAHL])
        self.assertAlmostEqual(bericht.prediction.predicted_options[0].probability, 0.7)
        stufen = {f"{s:g}": 20 + s / 2 for s in kurve.STUFEN}
        (bericht,) = self.lauf(bot_mit(json.dumps({"p_below": 0, "p_above": 0.02, "percentiles": stufen})), [ZAHL])
        cdf = [p.percentile for p in bericht.prediction.get_cdf()]
        self.assertEqual((len(cdf), cdf[0]), (201, 0))
        self.assertAlmostEqual(cdf[-1], 0.98)
        self.assertAlmostEqual(cdf[90], 0.5, delta=0.01)
        self.assertIn("45", bericht.explanation)
        (bericht,) = self.lauf(bot_mit('{"values": {"0": 0.5, "1": 0.3, "2": 0.1}, "p_above": 0.1}'), [STUECK])
        self.assertAlmostEqual(bericht.prediction.get_cdf()[1].percentile, 0.5, delta=0.02)
        tage = {f"{s:g}": f"2027-01-{5 + i:02d}" for i, s in enumerate(kurve.STUFEN)}
        (bericht,) = self.lauf(bot_mit(json.dumps({"percentiles": tage})), [TAG])
        self.assertIn("2027-01-11", bericht.explanation)

    def test_spart_wenn_ein_modell_leer_ist(self):
        for leer, erwartet in ((set(), [2, 1]), ({"x"}, [1, 1])):
            runden = []

            async def arbeite(_, modelle, auftrag, schluss, max_runden, pflicht=False):
                runden.append(max_runden)
                return JA, "", modelle[0]

            with patch.object(agent.AgentLlm, "leer", leer), patch.object(agent.AgentLlm, "arbeite", arbeite), \
                    patch.object(agent.AgentLlm, "sammle", new=lambda *_: asyncio.sleep(0, [])):
                self.lauf(bot_mit(JA), [BINAER])
            self.assertEqual(runden, erwartet)

    def test_senden_prognose_und_privater_kommentar(self):
        """Regeln von Metaculus: genau eine Prognose und ein privater Kommentar je Frage. Hier geht nichts ins Netz."""
        stufen = json.dumps({"p_below": 0, "p_above": 0.02, "percentiles": {f"{s:g}": 20 + s / 2 for s in kurve.STUFEN}})
        for frage, antwort in ((BINAER, JA), (WAHL, '{"probabilities": {"a": 0.7, "B b": 0.3}}'), (ZAHL, stufen),
                               (STUECK, '{"values": {"0": 0.5, "1": 0.3, "2": 0.1}, "p_above": 0.1}')):
            (bericht,) = self.lauf(bot_mit(antwort), [frage.model_copy(update={"id_of_post": 1, "id_of_question": 2})])
            gesendet = []

            def post(url, json=None, **_):
                gesendet.append((url, json))
                return Mock(ok=True, status_code=200, json=lambda: {})

            client = MetaculusClient(token="test", sleep_seconds_between_requests=0, sleep_jitter_seconds=0)
            with patch.object(metaculus_client.requests, "post", post):
                asyncio.run(bericht.publish_report_to_metaculus(client))
            self.assertEqual([url.split("/api/")[1] for url, _ in gesendet], ["questions/forecast/", "comments/create/"])
            (prognose_,), kommentar = gesendet[0][1], gesendet[1][1]
            self.assertTrue(kommentar["is_private"])
            self.assertIn("Forecaster 1", kommentar["text"])
            if frage is ZAHL or frage is STUECK:
                self.assertEqual(prognose_["continuous_cdf"], [p.percentile for p in bericht.prediction.get_cdf()])

    def test_falsches_format_wird_umgeschrieben(self):
        (bericht,) = self.lauf(bot_mit("Ich sage 37 Prozent.", JA), [BINAER])
        self.assertAlmostEqual(bericht.prediction, 0.37)
        (bericht,) = self.lauf(bot_mit("Ich sage 37 Prozent.", "weiß nicht"), [BINAER])
        self.assertIsInstance(bericht, BaseException)

    def test_gratis_mehrere_zugleich_und_in_reihenfolge(self):
        with patch.object(main, "BEZAHLT", ""), patch.dict(os.environ, {"BUDGET_USD": ""}):
            berichte = self.lauf(bot_mit(JA), [BINAER, WAHL, BINAER])
        self.assertAlmostEqual(berichte[0].prediction, 0.37)
        self.assertIsInstance(berichte[1], BaseException)
        self.assertAlmostEqual(berichte[2].prediction, 0.37)

    def test_deckel_stoppt_mitten_in_der_reihe(self):
        self.lauf(bot_mit(JA), [BINAER])
        eine = deckel.verbraucht()
        self.assertGreater(eine, 0)
        with patch.dict(os.environ, {"BUDGET_USD": str(deckel.RESERVE + 2.5 * eine)}):  # Platz für 1,5 weitere Fragen
            erste, zweite, dritte = self.lauf(bot_mit(JA), [BINAER] * 3)
        self.assertAlmostEqual(erste.prediction, 0.37)
        self.assertIsInstance(dritte, BaseException)  # die zweite kommt mit dem Rest noch zu einer halben Antwort
        self.assertLess(deckel.verbraucht(), 3 * eine)
        self.assertLess(deckel.verbraucht(), 3 * eine)

    def test_deckel_gilt_ueber_laeufe(self):
        self.assertAlmostEqual(deckel.freigegeben(), 15 - deckel.RESERVE)
        deckel.verbuche("q", 14.5)
        self.assertEqual(deckel.freigegeben(), 0)

    def test_ohne_budget_ist_nichts_frei(self):
        for wert in ("", "0"):
            with patch.dict(os.environ, {"BUDGET_USD": wert}):
                self.assertEqual(deckel.freigegeben(), 0)

    def test_gescheiterte_frage_haelt_die_anderen_nicht_auf(self):
        bot = bot_mit(JA)
        echt = bot._run_forecast_on_binary

        async def wackelig(frage, text):
            if frage.question_text == "kaputt":
                raise RuntimeError("kaputt")
            return await echt(frage, text)

        bot._run_forecast_on_binary = wackelig
        kaputt = BINAER.model_copy(update={"question_text": "kaputt"})
        erster, zweiter = self.lauf(bot, [kaputt, BINAER])
        self.assertIsInstance(erster, BaseException)
        self.assertAlmostEqual(zweiter.prediction, 0.37)

    def test_fehlende_recherche_wird_gemeldet(self):
        bot = bot_mit(JA)
        with patch.multiple(recherche, suche=Mock(side_effect=OSError), lies_seite=Mock(side_effect=OSError), maerkte=Mock(return_value=[])):
            (bericht,) = self.lauf(bot, [BINAER])
        self.assertAlmostEqual(bericht.prediction, 0.37)
        self.assertEqual(bot.ohne_recherche, [GRUND["page_url"]])


class AntwortTest(unittest.TestCase):
    def test_nur_das_letzte_json_zaehlt(self):
        self.assertEqual(prognose.lies_antwort(BINAER, 'Entwurf {"probability": 0.9} { kaputt\n```json\n{"probability": "12%"}\n```'), 0.12)
        for falsch in ("nichts", '{"probability": -1}', '{"probability": NaN}', '{"probability": 250}'):
            with self.assertRaises(ValueError):
                prognose.lies_antwort(BINAER, falsch)

    def test_fehlende_option_und_unmoeglicher_wert(self):
        for frage, text in ((WAHL, '{"probabilities": {"A": 1}}'), (WAHL, '{"probabilities": {"A": 0.2, "B b": 0.2}}'), (STUECK, '{"values": {"0.5": 1}}')):
            with self.assertRaises(ValueError):
                prognose.lies_antwort(frage, text)

    def test_vereinen(self):
        self.assertAlmostEqual(prognose.vereine(BINAER, [0.2, 0.8]), 0.5)
        self.assertEqual(prognose.vereine(BINAER, [0.0, 0.001]), 0.02)
        self.assertEqual(prognose.vereine(BINAER, [1.0]), 0.96)

    def test_format_nennt_alle_werte_und_optionen(self):
        self.assertIn('"4": 0.0', prognose.antwort_format(STUECK))
        self.assertIn('"B b"', prognose.antwort_format(WAHL))
        self.assertIn("cannot be below", prognose.frage_text(ZAHL))

    def test_mannschaft_wechselt_und_spart(self):
        beginner = {main.mannschaft(n, True)[1][0][0] for n in range(4)}
        self.assertEqual(beginner, set(main.SPITZE))
        self.assertEqual(sum(runden for _, runden in main.mannschaft(5, True)), 3)


class RechercheTest(unittest.TestCase):
    def test_texte(self):
        self.assertEqual(recherche.quellen_aus_kriterien("Siehe [x](https://a.org/b), https://www.metaculus.com/q."), ["https://a.org/b"])
        self.assertEqual(recherche.suchbegriffe('1. "eins"\n- 2026 zwei\nMARKET: fed cut\n', "Titel"), (["Titel", "eins", "2026 zwei"], ["fed cut"]))
        viele = [{"url": str(i), "snippet": f"{i} " * 900, "published_at": "2026-12-01"} for i in range(60)]
        self.assertLessEqual(len(recherche.baue_text(viele)), recherche.ZEICHEN_GESAMT)

    def test_lange_seite(self):
        with patch.object(recherche, "_seite", return_value="anfang " + "x" * 30_000 + " Zeile181 " + "y" * 9_000 + " ende"):
            ganz = recherche.lies_seite("u")
            self.assertTrue("anfang" in ganz and ganz.endswith("ende") and "Zeile181" not in ganz)
            self.assertIn("Zeile181", recherche.lies_seite("u", finde="zeile181"))
            self.assertIn("Zeile181", recherche.lies_seite("u", ab=29_000))


if __name__ == "__main__":
    unittest.main()

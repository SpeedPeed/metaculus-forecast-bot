"""Fragetext, Regeln und Antwortformat für die Modelle, dazu das Lesen und Zusammenführen der Antworten."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone

import numpy as np
from forecasting_tools import BinaryQuestion, DateQuestion, MultipleChoiceQuestion, PredictedOptionList
from forecasting_tools.data_models.multiple_choice_report import PredictedOption
from forecasting_tools.data_models.questions import DiscreteQuestion

import kurve

EINZELN_BIS = 60  # so viele mögliche Werte lassen sich noch einzeln schätzen


def moegliche_werte(frage) -> list[float] | None:
    n = frage.cdf_size - 1
    if not isinstance(frage, DiscreteQuestion) or n > EINZELN_BIS:
        return None
    schritt = (frage.upper_bound - frage.lower_bound) / n
    return [round(frage.lower_bound + (i + 0.5) * schritt, 9) for i in range(n)]


def _name(wert: float) -> str:
    return f"{wert:.10g}"


def _tag(zeit: datetime | None) -> str:
    return zeit.strftime("%Y-%m-%d %H:%M UTC") if zeit else "not stated"


def frage_text(frage, jetzt: datetime | None = None) -> str:
    teile = [
        f"# Question\n{frage.question_text}",
        f"Now: {_tag(jetzt or datetime.now(timezone.utc))}. Question opened: {_tag(frage.open_time)}. "
        f"Expected resolution: {_tag(frage.scheduled_resolution_time)}.\n"
        f"Forecasts close {_tag(frage.close_time)}. That is not a deadline for the event itself.",
    ]
    if isinstance(frage, MultipleChoiceQuestion):
        teile.append("Options: " + json.dumps(frage.options, ensure_ascii=False))
    elif not isinstance(frage, BinaryQuestion):
        datum = isinstance(frage, DateQuestion)
        lo, hi = ((g.isoformat() if datum else _name(g)) for g in (frage.lower_bound, frage.upper_bound))
        werte = None if datum else moegliche_werte(frage)
        einheit = "" if datum else f" Unit: {frage.unit_of_measure or 'not stated, infer it from the range'}."
        rand = [f"The answer can be {wort} this range." if offen else f"The answer cannot be {wort} this range."
                for offen, wort in ((frage.open_lower_bound, "below"), (frage.open_upper_bound, "above"))]
        teile.append(f"Range of the question: {lo} to {hi}.{einheit} {' '.join(rand)}"
                     + (f" Possible values inside the range: {', '.join(map(_name, werte))}." if werte else ""))
        if isinstance(frage, DiscreteQuestion) and not werte:
            teile.append(f"The answer moves in steps of {_name((frage.upper_bound - frage.lower_bound) / (frage.cdf_size - 1))}.")
    for titel, text in (("Background", frage.background_info), ("Resolution criteria", frage.resolution_criteria), ("Fine print", frage.fine_print)):
        if (text or "").strip():
            teile.append(f"## {titel}\n{text.strip()}")
    if getattr(frage, "conditional_type", None) in ("yes", "no"):
        teile.append("This is one half of a conditional question. Take the stated outcome of the parent as given and forecast only the child.")
    return "\n\n".join(teile)


REGELN = """# How to work
Write a rationale of 150 to 400 words that covers these points in order:
1. The exact quantity or event: which series, variant, unit, rounding, period and source decide the question.
2. The newest value or state from the resolution source, with its date. Then what is still open: only the time that remains counts.
3. The base rate or the past changes over the same horizon, with the number of cases. Fewer than 15 cases are weak evidence.
4. The consensus, nowcast, futures or betting price, and how far such forecasts missed in the past. Ignore betting markets with
   less than $10,000 volume and play money unless nothing else exists. Check that a market asks for the same thing.
5. What would have to happen for a surprise in each direction before the resolution date.
Rules that cost forecasters the most points when they forgot them:
- Things mostly stay as they are. Name the concrete event that would change the status quo, or stay with it.
- Announced dates without a binding schedule slip most of the time. A fixed release calendar holds almost always.
- "I found nothing" does not show that nothing happened. Say what you could not verify and stay less certain.
- Your estimate must follow from your own calculation. If you move away from it, say why and by how much.
"""

ZAHLEN = """- The score is the log of the probability at the true outcome, compared with other bots. The middle of most forecasts is right,
  the tails are too thin: values just past the 90th percentile and outside the range cost the most. But a needlessly wide forecast
  loses points on every question. Match the spread to real past errors over the same horizon.
- First decide the chance that the answer falls below or above the range. The question writer mostly set the range around the
  expected value, so 1 % to 5 % per side is normal. It is large if the newest value is close to an edge or already past it.
- With tools left, build the forecast by simulation: a mix of weighted scenarios (status quo, consensus plus past surprises, a jump),
  200,000 draws, then `from forecast import summary; summary(samples, low, high)`. Copy its output into your answer.
- Values that are already published for part of the period are fixed. Only the rest is uncertain.
"""


def antwort_format(frage) -> str:
    if isinstance(frage, BinaryQuestion):
        extra, form = "", '{"probability": 0.07}\nwhere the number is the chance of Yes between 0 and 1.'
    elif isinstance(frage, MultipleChoiceQuestion):
        extra = ("- If the options are ranges of a number, first forecast the number, then give each option its share.\n"
                 "- Commit to a clear favourite if the evidence supports it, and keep real mass on every option that is still plausible.\n")
        beispiel = {o: round(1 / len(frage.options), 3) for o in frage.options}
        form = f'{json.dumps({"probabilities": beispiel}, ensure_ascii=False)}\nwith your own numbers. Use exactly these option names. The sum is 1.'
    elif werte := (None if isinstance(frage, DateQuestion) else moegliche_werte(frage)):
        extra = ZAHLEN.replace("summary(samples, low, high)", f"summary(samples, values=[{_name(werte[0])}, {_name(werte[1])}, ...])")
        beispiel = {_name(w): 0.0 for w in werte}
        form = (f'{json.dumps({"p_below": 0.01, "p_above": 0.01, "values": beispiel})}\n'
                "with your own probability for every value. All numbers together, with p_below and p_above, sum to 1.")
    else:
        extra = ZAHLEN
        muster = '"2027-01-31T12:00:00Z"' if isinstance(frage, DateQuestion) else "0.0"
        form = ('{"p_below": 0.01, "p_above": 0.03, "percentiles": {' + ", ".join(f'"{s:g}": {muster}' for s in kurve.STUFEN) + "}}\n"
                "with your own values in the unit of the range. The percentiles describe the whole forecast, so they may lie outside the "
                "range. They never decrease. p_below and p_above are the chances to end outside the range.")
    return f"{REGELN}{extra}\n# Answer format\nAfter the rationale, end with one JSON object and nothing after it:\n{form}"


def _json_mit(text: str, schluessel: str) -> dict:
    """Das letzte JSON-Objekt im Text, das den Schlüssel enthält."""
    leser, stelle, gefunden = json.JSONDecoder(), 0, None
    while (stelle := text.find("{", stelle)) >= 0:
        try:
            objekt, ende = leser.raw_decode(text, stelle)
        except ValueError:
            stelle += 1
            continue
        if isinstance(objekt, dict) and schluessel in objekt:
            gefunden = objekt
        stelle = ende
    if gefunden is None:
        raise ValueError(f'No JSON object with "{schluessel}" found.')
    return gefunden


def _zahl(wert) -> float:
    zahl = float(str(wert).replace(",", "").strip(" $€£%"))
    if not math.isfinite(zahl):
        raise ValueError(f"Not a finite number: {wert}")
    return zahl


def _anteil(wert) -> float:
    zahl = _zahl(wert)
    zahl = zahl / 100 if zahl > 1 or str(wert).strip().endswith("%") else zahl
    if not 0 <= zahl <= 1:
        raise ValueError(f"Not a probability: {wert}")
    return zahl


def lies_antwort(frage, text: str):
    if isinstance(frage, BinaryQuestion):
        return _anteil(_json_mit(text, "probability")["probability"])
    if isinstance(frage, MultipleChoiceQuestion):
        roh = {str(k).strip().lower(): _zahl(v) for k, v in _json_mit(text, "probabilities")["probabilities"].items()}
        fehlen = [o for o in frage.options if o.strip().lower() not in roh]
        teile = np.array([roh.get(o.strip().lower(), 0.0) for o in frage.options])
        if fehlen or len(roh) != len(frage.options) or (teile < 0).any():
            raise ValueError(f"Options do not match. Missing: {fehlen}. Expected exactly {frage.options}.")
        if not (0.9 < teile.sum() < 1.1 or 90 < teile.sum() < 110):
            raise ValueError(f"The probabilities sum to {teile.sum():.3f}, not 1.")
        return _auswahl(frage, teile)
    werte = None if isinstance(frage, DateQuestion) else moegliche_werte(frage)
    objekt = _json_mit(text, "values" if werte else "percentiles")
    unten, oben = (_anteil(objekt.get(k) or 0) for k in ("p_below", "p_above"))
    if werte:
        roh = {round(_zahl(k), 9): _zahl(v) for k, v in objekt["values"].items()}
        if fremd := set(roh) - set(werte):
            raise ValueError(f"Values that are not possible: {sorted(fremd)}")
        return kurve.aus_werten(frage, [roh.get(w, 0.0) for w in werte], unten, oben)
    lies = (lambda v: _zeit(v)) if isinstance(frage, DateQuestion) else _zahl
    return kurve.aus_perzentilen(frage, {_zahl(k) / 100: lies(v) for k, v in objekt["percentiles"].items()}, unten, oben)


def _zeit(wert) -> float:
    zeit = datetime.fromisoformat(str(wert).strip().replace("Z", "+00:00"))
    return (zeit if zeit.tzinfo else zeit.replace(tzinfo=timezone.utc)).timestamp()


def _auswahl(frage, teile: np.ndarray) -> PredictedOptionList:
    teile = np.maximum(teile / teile.sum(), 0.01)
    teile = teile / teile.sum()
    return PredictedOptionList(predicted_options=[
        PredictedOption(option_name=o, probability=float(p)) for o, p in zip(frage.options, teile)])


def vereine(frage, antworten: list):
    """Ja/Nein und Auswahl: geometrisches Mittel. Zahlen und Daten: Mittel der Kurven, das hält die Ränder offen."""
    if isinstance(frage, BinaryQuestion):
        # Einem einzelnen Modell ist bei 99 % weniger zu trauen als zwei einigen
        rand = 0.02 if len(antworten) > 1 else 0.04
        chancen = [math.log(p / (1 - p)) for p in (min(max(a, 0.005), 0.995) for a in antworten)]
        p = 1 / (1 + math.exp(-sum(chancen) / len(chancen)))
        return min(max(p, rand), 1 - rand)
    if isinstance(frage, MultipleChoiceQuestion):
        tafel = np.array([[o.probability for o in a.predicted_options] for a in antworten])
        return _auswahl(frage, np.exp(np.log(tafel).mean(axis=0)))
    return antworten[0] if len(antworten) == 1 else kurve.mittel(frage, antworten)

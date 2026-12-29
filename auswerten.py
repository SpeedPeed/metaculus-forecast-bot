"""Bewertet Trockenläufe, sobald die Ergebnisse feststehen.

Die Ergebnisse trägt man von Hand ein: benchmarks/trocken/ergebnisse.json, zum Beispiel {"47354": 0.48, "47386": "no"}.
Punkte wie die "Baseline score" von Metaculus: 0 heißt nicht besser als geraten, höher ist besser.
"""
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from forecasting_tools.data_models.data_organizer import DataOrganizer

import kurve
import prognose

ORDNER = Path("benchmarks/trocken")


def punkte(art: str, frage, vorhersage, ergebnis) -> float:
    if art == "binary":
        p = vorhersage if str(ergebnis).lower() in ("yes", "ja", "true", "1") else 1 - vorhersage
        return 100 * (1 + math.log2(p))
    if art == "multiple_choice":
        p = dict(vorhersage)[ergebnis]
        return 100 * (1 + math.log(p) / math.log(len(vorhersage)))
    # Zahl: Masse im Kästchen des Ergebnisses gegen eine gleichmäßige Verteilung mit 5 % an jedem offenen Rand
    n = len(vorhersage) - 1
    masse = np.r_[vorhersage[0], np.diff(vorhersage), 1 - vorhersage[-1]]
    ort = kurve.ort(frage, float(ergebnis))
    kasten = 0 if ort < 0 else n + 1 if ort > 1 else max(math.ceil(ort * n - 1e-9), 1)
    rand = 0.05 * (frage.open_lower_bound + frage.open_upper_bound)
    return 50 * math.log(masse[kasten] / (0.05 if kasten in (0, n + 1) else (1 - rand) / n))


def einzelne(frage, text: str) -> list:
    """Die Prognosen der einzelnen Modelle, aus dem Kommentar gelesen."""
    gefunden = []
    for modell, teil in re.findall(r"### Forecaster \d \((.+?)\)\n(.+?)(?=\n### Forecaster |\Z)", text, re.S):
        try:
            gefunden.append((modell, prognose.lies_antwort(frage, teil)))
        except (ValueError, KeyError, TypeError):
            continue
    return gefunden


def roh(art: str, wert):
    return [[o.option_name, o.probability] for o in wert.predicted_options] if art == "multiple_choice" else getattr(wert, "fertig", wert)


if __name__ == "__main__":
    posts = {p["id"]: p for p in json.loads((ORDNER / "fragen.json").read_text(encoding="utf-8"))}
    je = defaultdict(list)
    for nummer, ergebnis in json.loads((ORDNER / "ergebnisse.json").read_text(encoding="utf-8")).items():
        lauf = json.loads((ORDNER / f"{nummer}.json").read_text(encoding="utf-8"))
        frage, art = DataOrganizer.get_question_from_post_json(posts[int(nummer)]), lauf["art"]
        if lauf["fehler"]:
            print(nummer, "gescheitert")
            continue
        gesamt = punkte(art, frage, lauf["kurve"] or lauf["prognose"], ergebnis)
        je["alle"].append(gesamt)
        je[art].append(gesamt)
        for modell, wert in einzelne(frage, lauf["text"]):
            wert = min(max(wert, 0.02), 0.98) if art == "binary" else wert
            je[modell].append(punkte(art, frage, roh(art, wert), ergebnis))
        print(f"{gesamt:7.1f} {art:16s}{nummer} {lauf['titel'][:90]} -> {ergebnis}")
    for name, werte in je.items():
        print(f"{name:26s} Mittel {np.mean(werte):7.1f}  Fragen {len(werte)}")

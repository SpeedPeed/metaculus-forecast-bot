"""Harter Kostendeckel über alle Läufe. Jede Ausgabe steht in kosten.jsonl, der Workflow speichert die Datei im Repo."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

KASSABUCH = Path(__file__).with_name("kosten.jsonl")
# Schlimmster Fall einer Anfrage, die schon läuft: 60.000 Token Eingabe und 16.000 Ausgabe bei Opus sind 0,56 Dollar, plus Luft.
RESERVE = 1.20


def verbraucht(datei: Path = KASSABUCH) -> float:
    if not datei.exists():
        return 0.0
    zeilen = datei.read_text(encoding="utf-8").splitlines()
    return sum(json.loads(z)["dollar"] for z in zeilen if z.strip())


def verbuche(frage: str, dollar: float, datei: Path = KASSABUCH) -> None:
    zeile = {"zeit": datetime.now(timezone.utc).isoformat(timespec="seconds"), "frage": frage, "dollar": round(dollar, 5)}
    with datei.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(zeile) + "\n")


def freigegeben(datei: Path = KASSABUCH) -> float:
    """Dollar, die dieser Lauf noch ausgeben darf. Ohne BUDGET_USD ist nichts freigegeben."""
    budget = float(os.getenv("BUDGET_USD") or 0)
    return max(0.0, budget - RESERVE - verbraucht(datei))

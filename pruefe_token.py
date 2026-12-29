"""Prüft den Metaculus-Token und zeigt, was er freischaltet. Gibt nie den Token aus."""
import json
import os
import re
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def hol(pfad: str):
    kopf = {"User-Agent": "forecasting-bot", "Authorization": f"Token {os.environ['METACULUS_TOKEN'].strip()}"}
    with urlopen(Request("https://www.metaculus.com/api/" + pfad, headers=kopf), timeout=30) as antwort:
        return json.loads(antwort.read())


try:
    ich = hol("users/me/")
except HTTPError as fehler:
    token = os.environ["METACULUS_TOKEN"].strip()
    # Nur die Form, nie den Token selbst: Diese Ausgabe ist öffentlich.
    print("Metaculus sagt:", fehler.code, fehler.read()[:200])
    print("40 Zeichen:", len(token) == 40, "| zu kurz:", len(token) < 40, "| nur 0-9 und a-f:", bool(re.fullmatch("[0-9a-f]+", token)),
          "| Leerzeichen darin:", bool(re.search(r"\s", token)), "| sieht nach Gemini aus:", token.startswith(("AIza", "AQ.")))
    sys.exit("Der Metaculus-Token ist ungültig.")
print("Konto:", ich.get("username"), "| Bot:", ich.get("is_bot"))
for turnier in ("bot-testing-area", "minibench", "minibench-2026-11-30", "33232"):
    fragen = [p["question"] for p in hol(f"posts/?tournaments={turnier}&limit=100")["results"] if p.get("question")]
    print(turnier, "| Fragen:", len(fragen), "| offen:", sum(f["status"] == "open" for f in fragen),
          "| Ergebnis sichtbar:", sum(f.get("resolution") is not None for f in fragen))
if not ich.get("is_bot"):
    sys.exit("Das ist kein Bot-Token.")

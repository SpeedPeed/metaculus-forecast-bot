"""Prüft den Metaculus-Token und zeigt, was er freischaltet. Gibt nie den Token aus."""
import json
import os
import sys
from urllib.request import Request, urlopen


def hol(pfad: str):
    kopf = {"User-Agent": "forecasting-bot", "Authorization": f"Token {os.environ['METACULUS_TOKEN'].strip()}"}
    with urlopen(Request("https://www.metaculus.com/api/" + pfad, headers=kopf), timeout=30) as antwort:
        return json.loads(antwort.read())


ich = hol("users/me/")
print("Konto:", ich.get("username"), "| Bot:", ich.get("is_bot"))
for turnier in ("bot-testing-area", "minibench", "minibench-2026-11-30", "33232"):
    fragen = [p["question"] for p in hol(f"posts/?tournaments={turnier}&limit=100")["results"] if p.get("question")]
    print(turnier, "| Fragen:", len(fragen), "| offen:", sum(f["status"] == "open" for f in fragen),
          "| Ergebnis sichtbar:", sum(f.get("resolution") is not None for f in fragen))
if not ich.get("is_bot"):
    sys.exit("Das ist kein Bot-Token.")

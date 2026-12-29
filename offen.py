"""Zählt offene Turnierfragen, nur mit der Standardbibliothek. So kostet ein leerer Lauf nur Sekunden."""
import json
import os
import sys
from urllib.request import Request, urlopen

SAISON = 33232  # Frühling 2027. Im Mai 2027 auf die Sommer-Saison ändern.
TURNIERE = (SAISON, "minibench")


def offene_fragen(turnier) -> int:
    url = f"https://www.metaculus.com/api/posts/?tournaments={turnier}&statuses=open&limit=100"
    kopf = {"User-Agent": "forecasting-bot"}
    if token := os.getenv("METACULUS_TOKEN"):
        kopf["Authorization"] = f"Token {token}"
    with urlopen(Request(url, headers=kopf), timeout=30) as antwort:
        return len(json.loads(antwort.read())["results"])


if __name__ == "__main__":
    zahl = sum(offene_fragen(t) for t in TURNIERE)
    print(f"Offene Fragen: {zahl}")
    if ziel := os.getenv("GITHUB_OUTPUT"):
        with open(ziel, "a", encoding="utf-8") as f:
            f.write(f"offen={zahl}\n")
    sys.exit(0)

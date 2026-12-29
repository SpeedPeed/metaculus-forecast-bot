"""Trockenlauf an Fragen, die für Prognosen schon geschlossen sind. Sendet nichts an Metaculus.

Zwei Schritte, damit der Bot selbst keinen Metaculus-Token hat:
  python trocken.py --hole minibench      (braucht METACULUS_TOKEN, liest nur)
  python trocken.py --anzahl 8 --ab 0     (braucht GEMINI_API_KEY)
"""
import argparse
import asyncio
import json
import os
import random
import re
import time
from pathlib import Path
from urllib.request import Request, urlopen

ORDNER = Path("benchmarks/trocken")


def lies(pfad: str) -> dict:
    kopf = {"User-Agent": "forecasting-bot", "Authorization": f"Token {os.environ['METACULUS_TOKEN'].strip()}"}
    with urlopen(Request(f"https://www.metaculus.com/api/posts/{pfad}", headers=kopf), timeout=60) as antwort:
        return json.loads(antwort.read())


def hole(turnier: str) -> None:
    posts = lies(f"?tournaments={turnier}&statuses=closed&limit=100&with_cp=true&include_descriptions=true")["results"]
    posts = [p for p in posts if (p.get("question") or {}).get("status") == "closed"]
    print("Liste:", sum(bool(p["question"].get("resolution_criteria")) for p in posts), "von", len(posts), "mit Kriterien")
    time.sleep(3)
    einzeln = lies(f"{posts[0]['id']}/")["question"]
    print("Einzeln, geschlossen:", len(einzeln.get("resolution_criteria") or ""), str(einzeln.get("aggregations"))[:300])
    time.sleep(3)
    for p in lies("?tournaments=bot-testing-area&limit=20")["results"]:
        q = p.get("question") or {}
        print("Testbereich:", p["id"], q.get("type"), q.get("status"), len(q.get("resolution_criteria") or ""), p.get("title", "")[:60])
    ORDNER.mkdir(parents=True, exist_ok=True)
    (ORDNER / "fragen.json").write_text(json.dumps(posts), encoding="utf-8")


async def eine(bot, post: dict) -> dict:
    from forecasting_tools.data_models.data_organizer import DataOrganizer

    frage, start = DataOrganizer.get_question_from_post_json(post), time.time()
    bericht = await bot.forecast_question(frage, return_exceptions=True)
    fertig = not isinstance(bericht, BaseException)
    prognose = bericht.prediction if fertig else None
    kurve = getattr(prognose, "fertig", None)
    if hasattr(prognose, "declared_percentiles"):
        prognose = [[round(p.percentile, 4), p.value] for p in prognose.declared_percentiles]
    elif hasattr(prognose, "predicted_options"):
        prognose = [[o.option_name, round(o.probability, 4)] for o in prognose.predicted_options]
    ergebnis = {
        "id": post["id"], "art": post["question"]["type"], "titel": post["title"], "prognose": prognose, "kurve": kurve,
        "fehler": None if fertig else repr(bericht)[:2000], "sekunden": round(time.time() - start),
        "modelle": re.findall(r"### Forecaster \d \((.+?)\)", bericht.explanation) if fertig else [], "text": bericht.explanation if fertig else "", "akte": bot.akten.get(id(frage), ""),
    }
    (ORDNER / f"{post['id']}.json").write_text(json.dumps(ergebnis, ensure_ascii=False, indent=1), encoding="utf-8")
    print(post["id"], ergebnis["art"], ergebnis["sekunden"], "s", ergebnis["modelle"], prognose, ergebnis["fehler"] or "", flush=True)
    return ergebnis


async def lauf(anzahl: int, ab: int, gruendlich: bool, ids: list[int] | None) -> None:
    import main

    if os.getenv("METACULUS_TOKEN"):
        raise SystemExit("Hier darf kein Metaculus-Token sein.")
    posts = json.loads((ORDNER / "fragen.json").read_text(encoding="utf-8"))
    # Nur Fragen, deren Ergebnis noch keiner kennt. Bei den anderen findet der Bot die Lösung im Netz.
    jetzt = time.strftime("%Y-%m-%dT%H:%M", time.gmtime())
    posts = sorted((p for p in posts if p["question"]["scheduled_resolve_time"] > jetzt), key=lambda p: p["id"])
    print(len(posts), "Fragen sind noch nicht entschieden")
    random.Random(7).shuffle(posts)
    bot = main.baue_bot(veroeffentlichen=False)
    bot.sparsam = not gruendlich
    platz = asyncio.Semaphore(3)

    async def mit_platz(post):
        async with platz:
            await eine(bot, post)

    await asyncio.gather(*[mit_platz(p) for p in ([p for p in posts if p["id"] in ids] if ids else posts[ab : ab + anzahl])])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--hole")
    p.add_argument("--anzahl", type=int, default=4)
    p.add_argument("--ab", type=int, default=0)
    p.add_argument("--ids", type=int, nargs="*", help="nur diese Fragen")
    p.add_argument("--gruendlich", action="store_true", help="wie in der Saison, mehr Anfragen je Frage")
    a = p.parse_args()
    if a.hole:
        hole(a.hole)
    else:
        asyncio.run(lauf(a.anzahl, a.ab, a.gruendlich, a.ids))

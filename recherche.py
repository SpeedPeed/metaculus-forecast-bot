"""Websuche für den Bot: Keenable (gratis, ohne Schlüssel), dazu offene Wettmärkte von Polymarket und Manifold."""
from __future__ import annotations

import asyncio
import functools
import json
import logging
import re
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

API = "https://api.keenable.ai/v1/"
TREFFER_JE_SUCHE = 5
ZEICHEN_JE_TREFFER = 1500
ZEICHEN_GESAMT = 28_000
ZEICHEN_JE_SEITE = 9000


def _json(anfrage: Request | str, sekunden: int, versuche: int = 3):
    for versuch in range(versuche):
        try:
            with urlopen(anfrage, timeout=sekunden) as antwort:
                return json.loads(antwort.read())
        except Exception as fehler:
            logger.warning(f"{getattr(anfrage, 'full_url', anfrage)[:80]}, Versuch {versuch + 1}: {fehler}")
            if versuch == versuche - 1:
                raise
            time.sleep(2 * 2**versuch)


def _post(pfad: str, body: dict) -> dict:
    kopf = {"Content-Type": "application/json", "X-Keenable-Title": "forecasting-bot"}
    return _json(Request(API + pfad, data=json.dumps(body).encode(), headers=kopf), 40)


def suche(begriff: str) -> list[dict]:
    return [t for t in _post("search/public", {"query": begriff[:400], "max_results": TREFFER_JE_SUCHE})["results"] if t.get("url")]


def quellen_aus_kriterien(text: str) -> list[str]:
    urls = re.findall(r"https?://[^\s)\]>\"']+", text)
    urls = [u.rstrip(".,;") for u in urls if "metaculus.com" not in u]
    return list(dict.fromkeys(urls))[:3]


@functools.lru_cache(maxsize=64)  # zweimal dieselbe Seite: anderer Ausschnitt, kein neuer Abruf
def _seite(url: str) -> str:
    seiten = _post("fetch/public", {"urls": [url], "content": {"max_chars": 400_000}})["results"]
    text = (seiten[0].get("content") or "") if seiten else ""
    if not text.strip():
        raise ValueError(f"Empty page: {url}")
    return text


def lies_seite(url: str, finde: str = "", ab: int = 0) -> str:
    """Ein Ausschnitt der Seite. Ohne Wunsch: Anfang und Ende, denn neue Werte stehen oft ganz unten."""
    text = _seite(url)
    if len(text) <= ZEICHEN_JE_SEITE:
        return text
    kopf = f"[{len(text)} characters in total. Use find or offset to see other parts.]\n"
    if finde:
        stellen, ende = [], -1
        for treffer in re.finditer(re.escape(finde), text, re.IGNORECASE):
            if treffer.start() > ende and len(stellen) < 5:
                ende = treffer.start() + 1200
                stellen.append(f"[at {treffer.start()}]\n{text[max(0, treffer.start() - 400):ende]}")
        return kopf + ("\n...\n".join(stellen) or f'"{finde}" is not on this page.')
    if ab:
        return kopf + text[ab : ab + ZEICHEN_JE_SEITE]
    return kopf + text[: ZEICHEN_JE_SEITE - 3000] + "\n...\n" + text[-3000:]


def _prozent(preise) -> str:
    try:
        return f"{100 * float(json.loads(preise or '[]')[0]):.1f} %"
    except (ValueError, IndexError, TypeError):
        return "no price"


def maerkte(begriff: str) -> list[str]:
    """Offene Wetten zum Thema mit Preis und Umsatz. Ohne Umsatz sagt ein Preis nichts."""
    zeilen, kopf = [], {"User-Agent": "forecasting-bot"}
    q = quote(begriff[:120])
    try:
        daten = _json(Request(f"https://gamma-api.polymarket.com/public-search?q={q}&limit_per_type=4&events_status=active", headers=kopf), 15, 1)
        for e in daten.get("events") or []:
            offen = [m for m in e.get("markets") or [] if not m.get("closed")]
            offen.sort(key=lambda m: float(m.get("volume") or 0), reverse=True)
            preise = "; ".join(f"{m.get('groupItemTitle') or m.get('question')}: {_prozent(m.get('outcomePrices'))} (volume ${float(m.get('volume') or 0):,.0f})" for m in offen[:8])
            if preise:
                zeilen.append(f"Polymarket, ends {str(e.get('endDate'))[:10]}: {e.get('title')} | {preise}")
    except Exception as fehler:
        logger.warning(f"Polymarket: {fehler}")
    try:
        for m in _json(Request(f"https://api.manifold.markets/v0/search-markets?term={q}&limit=4&filter=open", headers=kopf), 15, 1):
            if m.get("probability") is not None:
                zeilen.append(f"Manifold (play money, {m.get('uniqueBettorCount')} traders): {m.get('question')}: {100 * m['probability']:.0f} %")
    except Exception as fehler:
        logger.warning(f"Manifold: {fehler}")
    return zeilen


def suchbegriffe(antwort: str, titel: str) -> tuple[list[str], list[str]]:
    zeilen = [re.sub(r"^\s*(?:[-*•]|\d{1,2}[.)])\s+", "", z).strip(' "') for z in antwort.splitlines()]
    markt = [z.split(":", 1)[1].strip(' "') for z in zeilen if z.upper().startswith("MARKET:")]
    netz = [z for z in zeilen if z and not z.upper().startswith("MARKET:")]
    return list(dict.fromkeys([titel, *netz[:4]])), [m for m in dict.fromkeys(markt) if m][:2]


def baue_text(treffer: list[dict]) -> str:
    text, gesehen = "", set()
    for t in sorted(treffer, key=lambda t: t.get("published_at") or "", reverse=True):
        kern = (t.get("snippet") or "")[:ZEICHEN_JE_TREFFER]
        if t["url"] in gesehen or not kern or kern[:200] in gesehen:
            continue
        gesehen |= {t["url"], kern[:200]}
        teil = f"[{(t.get('published_at') or 'undated')[:10]}] {t.get('title') or ''}\n{t['url']}\n{kern}\n\n"
        if len(text) + len(teil) > ZEICHEN_GESAMT:
            break
        text += teil
    return text.strip()


async def recherchiere(question, llm, heute: str) -> str:
    """Der Anfang der Akte: Quelle aus den Kriterien, Wettmärkte, erste Suchtreffer."""
    kriterien = f"{question.resolution_criteria or ''}\n{question.fine_print or ''}"
    prompt = (
        "You prepare web searches for a forecaster. Write 4 different short search queries, one per line, "
        "no numbering and no comments. Cover: the latest official figures, the consensus forecast or expert expectations, "
        "the history of similar events, and scheduled events before the resolution date. Then write 2 more lines that start with "
        "MARKET: and hold 2 to 4 words to find a betting market on the same topic, without numbers or dates.\n"
        f"Today is {heute}.\nQuestion: {question.question_text}\nCriteria: {kriterien[:3000]}"
    )
    try:
        begriffe, wetten = suchbegriffe(await llm.invoke(prompt), question.question_text)
    except Exception as fehler:
        logger.warning(f"Suchbegriffe fehlen, nehme nur den Titel: {fehler}")
        begriffe, wetten = [question.question_text], []
    urls = quellen_aus_kriterien(kriterien)
    netz, seiten, preise = await asyncio.gather(*[
        asyncio.gather(*[asyncio.to_thread(f, w) for w in was], return_exceptions=True)
        for f, was in ((suche, begriffe), (lies_seite, urls), (maerkte, wetten))
    ])
    teile = [f"### Resolution source {u}\n{s}" for u, s in zip(urls, seiten) if isinstance(s, str)]
    wetten = list(dict.fromkeys(z for p in preise if isinstance(p, list) for z in p))
    if wetten:
        teile.append("### Betting markets found by keyword, many do not match the question\n" + "\n".join(wetten))
    treffer = baue_text([t for e in netz if isinstance(e, list) for t in e])
    if treffer:
        teile.append("### First search results\n" + treffer)
    return "\n\n".join(teile)

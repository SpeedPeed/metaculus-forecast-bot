"""Fragt jedes Modell einmal und zeigt Dauer, Token und Fehler. Sendet nichts an Metaculus."""
import asyncio
import re
import time

import litellm

import agent
import main

FRAGE = "US initial jobless claims were 195k, 202k, 202k, 191k, 181k in the last 5 weeks. Use run_python once to get the mean."


async def probe(modell: str) -> str:
    start = time.time()
    try:
        a = await litellm.acompletion(
            model=modell, messages=[{"role": "user", "content": FRAGE}], tools=agent.WERKZEUGE,
            reasoning_effort="high", max_tokens=8000, timeout=120,
        )
        n = a.choices[0].message
        rufe = [r.function.name for r in n.tool_calls or []]
        return f"{modell}: ok {time.time() - start:.0f}s Werkzeuge {rufe} Token {a.usage.prompt_tokens}+{a.usage.completion_tokens}"
    except Exception as fehler:
        text = str(fehler)
        grenzen = re.findall(r'"quotaId": "([^"]+)".*?"quotaValue": "(\d+)"', text, re.S)
        return f"{modell}: {type(fehler).__name__} {grenzen or text[:400]}"


async def alle():
    for zeile in await asyncio.gather(*[probe(m) for m in (*main.SPITZE, *main.MITTE, *main.ERSATZ, *main.KLEINE)]):
        print(zeile)


asyncio.run(alle())

"""Offline-Tests für den Agenten. Der Test mit Container läuft nur, wo Docker bereitsteht (GitHub Actions)."""
import asyncio
import json
import os
import unittest
from types import SimpleNamespace as O
from unittest.mock import patch

import litellm

import agent
import recherche


def antwort(text=None, *rufe):
    werkzeuge = [O(id=str(i), function=O(name=n, arguments=a)) for i, (n, a) in enumerate(rufe)]
    return O(choices=[O(finish_reason="stop", message=O(content=text, tool_calls=werkzeuge or None))])


class AgentTest(unittest.TestCase):
    def setUp(self):
        agent.AgentLlm.leer = set()

    def frag(self, *antworten, runden=4, tun=None):
        self.anfragen = []

        async def modell(model, messages, **extra):
            self.anfragen.append((model, messages[-1]["content"], extra))
            naechste = antworten[min(len(self.anfragen), len(antworten)) - 1]
            if isinstance(naechste, Exception):
                raise naechste
            return naechste

        async def nicht_warten(_):
            pass

        llm = agent.AgentLlm(["g/a"], max_tokens=100)
        tun = tun or (lambda: llm.arbeite(["g/a", "g/b"], "Frage?", "Format!", runden))
        self.llm = llm
        with patch.object(litellm, "acompletion", modell), patch.object(agent.asyncio, "sleep", nicht_warten):
            return asyncio.run(tun())

    def test_werkzeug_dann_antwort(self):
        with patch.object(agent.recherche, "suche", return_value=[{"url": "u", "snippet": "Wert 181"}]):
            text, protokoll, modell = self.frag(antwort(None, ("search", '{"query":"x"}'), ("weg", "{}")), antwort("40%"))
        self.assertEqual((text, modell), ("40%", "g/a"))
        self.assertIn("Wert 181", protokoll)
        self.assertIn("Wert 181", self.anfragen[1][1])
        self.assertIn("Unknown tool", self.anfragen[1][1])

    def test_hoert_nach_der_grenze_auf(self):
        with patch.object(agent, "benutze", return_value="ok"):
            text, _, _ = self.frag(*[antwort(None, ("search", "{}"))] * 3, antwort("fertig"))
        self.assertEqual(text, "fertig")
        self.assertEqual([e["tool_choice"] for _, _, e in self.anfragen], ["auto"] * 3 + ["none"])

    def test_tageslimit_wechselt_das_modell_und_merkt_es_sich(self):
        voll = litellm.RateLimitError("GenerateRequestsPerDayPerProjectPerModel-FreeTier", "gemini", "m")
        with patch.object(agent, "benutze", return_value="ok"):
            text, _, modell = self.frag(voll, antwort(None, ("search", "{}")), antwort("ok"))
        self.assertEqual((text, modell), ("ok", "g/b"))
        self.assertEqual([m for m, _, _ in self.anfragen], ["g/a", "g/b", "g/b"])
        with self.assertRaisesRegex(RuntimeError, "Tageslimit"):
            self.frag(voll)

    def test_wartet_bei_vollem_minutenlimit_und_meldet_dauerfehler(self):
        voll = litellm.RateLimitError("PerMinute", "gemini", "m")
        self.assertEqual(self.frag(voll, voll, voll, antwort("ok"))[0], "ok")
        with self.assertRaises(litellm.RateLimitError):
            self.frag(voll)

    def test_wartet_erst_auf_die_besten(self):
        voll = litellm.ServiceUnavailableError("high demand", "gemini", "m")
        drei = lambda: self.llm.arbeite(["g/a", "g/b", "g/c"], "Frage?", "Format!", 1)
        self.assertEqual(self.frag(*[voll] * 8, antwort("ok"), tun=drei)[2], "g/c")
        self.assertEqual([m[-1] for m, _, _ in self.anfragen], list("abababab") + ["c"])

    def test_leere_antwort_geht_an_das_naechste_modell(self):
        self.assertEqual(self.frag(antwort(""), antwort("ok"))[2], "g/b")
        with self.assertRaises(agent.LeereAntwort):
            self.frag(antwort(""))
        halb = antwort("Die Prognose ist")
        halb.choices[0].finish_reason = "length"
        self.assertEqual(self.frag(halb, antwort("ok"))[0], "ok")

    def test_forscher_arbeiten_getrennt_und_duerfen_ausfallen(self):
        with patch.object(agent, "benutze", return_value="Fakt 7"):
            beide = self.frag(antwort("Notiz"), tun=lambda: self.sammeln())
            self.assertEqual([n for n, _ in beide], ["Notiz", "Notiz"])
            self.assertEqual({m for m, _, _ in self.anfragen}, {"g/k1", "g/k2"})
            self.assertEqual({e["tool_choice"] for _, _, e in self.anfragen}, {"required"})
            self.assertEqual(self.frag(ValueError("kaputt"), tun=lambda: self.sammeln()), [])

    def sammeln(self):
        return self.llm.sammle(["g/k1", "g/k2"], "Frage?")

    def test_kaputtes_werkzeug_bricht_nicht_ab(self):
        self.assertIn("Tool failed", agent.benutze("search", "kein json"))


@unittest.skipUnless(os.getenv("GITHUB_ACTIONS"), "braucht Docker")
class ContainerTest(unittest.TestCase):
    def test_rechnet_ohne_zugriff_auf_schluessel(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "geheim"}):
            text = agent.rechne("import numpy, scipy, pandas, requests, yfinance, os\nprint(6 * 7, sorted(os.environ))")
        self.assertIn("42", text)
        self.assertNotIn("GEMINI", text)
        self.assertIn("ZeroDivisionError", agent.rechne("1/0"))
        self.assertIn("(1, 1)", agent.rechne("import pandas as pd\npd.DataFrame([1]).to_excel('x.xlsx', index=False)\nprint(pd.read_excel('x.xlsx').shape)"))

    def test_helfer(self):
        aus = agent.rechne("from forecast import band, summary\nsummary(band([5, 6, 5, 7, 6, 8, 7, 9], h=2), 0, 10)\nsummary([1, 1, 2, 9], values=[0, 1, 2, 3])")
        zahl, einzeln = (json.loads(z) for z in aus.splitlines() if z.startswith("{"))
        self.assertEqual(len(zahl["percentiles"]), 13)
        self.assertGreater(zahl["p_above"], 0)
        self.assertEqual((einzeln["values"]["1"], einzeln["p_above"]), (0.5, 0.25))


if __name__ == "__main__":
    unittest.main()

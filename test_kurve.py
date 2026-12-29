"""Prüft die Kurve gegen die Regeln von Metaculus und gegen bekannte Verteilungen."""
import unittest
from datetime import datetime, timezone

import numpy as np
from forecasting_tools import DateQuestion, NumericQuestion

import auswerten
import kurve

N = 200
Z = {1: -2.326, 2.5: -1.96, 5: -1.645, 10: -1.2816, 20: -0.8416, 40: -0.2533, 50: 0, 60: 0.2533, 80: 0.8416, 90: 1.2816, 95: 1.645, 97.5: 1.96, 99: 2.326}


def frage(lo=0.0, hi=100.0, offen=(True, True), groesse=201, null=None):
    return NumericQuestion(question_text="?", lower_bound=lo, upper_bound=hi, open_lower_bound=offen[0], open_upper_bound=offen[1],
                           cdf_size=groesse, zero_point=null)


def normal(mitte, breite):
    return {s / 100: mitte + z * breite for s, z in Z.items()}


class KurveTest(unittest.TestCase):
    def pruefe(self, f, k):
        cdf = [p.percentile for p in k.get_cdf()]
        n = f.cdf_size - 1
        self.assertEqual(len(cdf), n + 1)
        schritte = np.diff(cdf)
        self.assertGreaterEqual(schritte.min(), 0.01 / n - 1e-9)
        self.assertLess(schritte.max(), 0.2 * 200 / n)
        self.assertTrue(cdf[0] >= 0.001 if f.open_lower_bound else cdf[0] == 0)
        self.assertTrue(cdf[-1] <= 0.999 if f.open_upper_bound else cdf[-1] == 1)
        return np.array(cdf)

    def verlust(self, cdf, wahr):
        """Erwarteter Punktverlust, wenn `wahr` die richtige Kurve ist."""
        p, q = np.r_[wahr[0], np.diff(wahr), 1 - wahr[-1]], np.r_[cdf[0], np.diff(cdf), 1 - cdf[-1]]
        m = p > 0
        return 50 * float((p[m] * np.log(p[m] / np.maximum(q[m], 1e-12))).sum())

    def test_normale_verteilung_kostet_kaum_punkte(self):
        from math import erf
        for breite in (4, 10, 20):
            f = frage()
            cdf = self.pruefe(f, kurve.aus_perzentilen(f, normal(50, breite), 0.0, 0.0))
            wahr = np.array([0.5 * (1 + erf((x - 50) / breite / 2**0.5)) for x in np.linspace(0, 100, 201)])
            self.assertLess(self.verlust(cdf, wahr), 4)

    def test_masse_ausserhalb(self):
        f = frage()
        cdf = self.pruefe(f, kurve.aus_perzentilen(f, normal(95, 10), 0.0, 0.05))  # Perzentile sagen mehr als 5 %
        self.assertGreater(1 - cdf[-1], 0.15)
        cdf = self.pruefe(f, kurve.aus_perzentilen(f, normal(120, 5), 0.0, 0.99))  # fast sicher über dem Bereich
        self.assertGreater(1 - cdf[-1], 0.9)
        self.pruefe(f, kurve.aus_perzentilen(f, normal(900, 1), 0.0, 1.0))  # kein einziges Perzentil im Bereich
        with self.assertRaisesRegex(ValueError, "Check the unit"):
            kurve.aus_perzentilen(f, normal(62000, 900), 0.0, 0.02)

    def test_feste_grenzen_und_gleiche_werte(self):
        f = frage(offen=(False, False))
        werte = {s / 100: 0.0 if s <= 60 else 1.0 for s in kurve.STUFEN}  # 60 % genau auf der Untergrenze
        cdf = self.pruefe(f, kurve.aus_perzentilen(f, werte, 0, 0))
        self.assertGreater(cdf[1], 0.19)  # mehr als 20 % je Kästchen erlaubt Metaculus nicht
        gleich = {s / 100: 100.0 for s in kurve.STUFEN}
        self.assertGreater(np.diff(self.pruefe(f, kurve.aus_perzentilen(f, gleich, 0, 0)))[-1], 0.19)
        mitte = {s / 100: 42.0 for s in kurve.STUFEN}
        schritte = np.diff(self.pruefe(f, kurve.aus_perzentilen(f, mitte, 0, 0)))
        self.assertEqual(int(schritte.argmax()), 83)  # 42 liegt am rechten Rand von Kästchen 84

    def test_logarithmisch_und_datum(self):
        f = frage(1, 1000, null=0.0)
        k = kurve.aus_perzentilen(f, {s: 10 ** (v / 50) for s, v in normal(75, 15).items()}, 0.0, 0.0)
        cdf = self.pruefe(f, k)
        self.assertAlmostEqual(float(np.interp(10**1.5, [p.value for p in k.get_cdf()], cdf)), 0.5, delta=0.02)
        tag = lambda t: datetime(2027, 1, t, tzinfo=timezone.utc)
        d = DateQuestion(question_text="?", lower_bound=tag(1), upper_bound=tag(31), open_lower_bound=False, open_upper_bound=True)
        k = kurve.aus_perzentilen(d, {s: tag(15).timestamp() + v * 86400 for s, v in normal(0, 3).items()}, 0, 0.02)
        self.pruefe(d, k)
        self.assertTrue(k.is_date)

    def test_einzelne_werte(self):
        f = frage(-0.5, 9.5, (False, True), 11)
        cdf = self.pruefe(f, kurve.aus_werten(f, [0.45, 0.25, 0.15, 0.05, 0.03, 0.02, 0.01, 0.01, 0.01, 0.0], 0, 0.02))
        self.assertAlmostEqual(cdf[1], 0.44, delta=0.01)
        with self.assertRaises(ValueError):
            kurve.aus_werten(f, [0.5] * 10, 0, 0)
        with self.assertRaises(ValueError):
            kurve.aus_werten(f, [1.0], 0, 0)

    def test_bewertung(self):
        f = frage()
        gut = kurve.aus_perzentilen(f, normal(50, 4), 0, 0).fertig
        self.assertGreater(auswerten.punkte("numeric", f, gut, 51), 60)
        self.assertLess(auswerten.punkte("numeric", f, gut, 90), 0)
        self.assertLess(auswerten.punkte("numeric", f, gut, 120), -50)
        self.assertAlmostEqual(auswerten.punkte("binary", None, 0.5, "yes"), 0)
        self.assertAlmostEqual(auswerten.punkte("multiple_choice", None, [["A", 0.5], ["B", 0.5]], "B"), 0)

    def test_mittel_und_zufall(self):
        z = np.random.default_rng(3)
        for _ in range(300):
            f = frage(offen=(bool(z.integers(2)), bool(z.integers(2))), groesse=int(z.choice([12, 60, 201])))
            kurven = []
            for _ in range(2):
                werte = np.sort(z.normal(z.uniform(5, 95), z.choice([0.01, 1, 10, 60]), 13).round(int(z.integers(0, 3))))
                if not f.open_lower_bound:
                    werte = np.maximum(werte, 0)
                if not f.open_upper_bound:
                    werte = np.minimum(werte, 100)
                try:
                    kurven.append(kurve.aus_perzentilen(f, dict(zip([s / 100 for s in kurve.STUFEN], werte)), z.uniform(0, 0.1), z.uniform(0, 0.1)))
                except ValueError as fehler:
                    self.assertIn("Check the unit", str(fehler))
            for k in kurven:
                self.pruefe(f, k)
            if kurven:
                self.pruefe(f, kurve.mittel(f, kurven))


if __name__ == "__main__":
    unittest.main()

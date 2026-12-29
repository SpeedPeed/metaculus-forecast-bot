"""Macht aus Perzentilen oder Einzelwahrscheinlichkeiten die Kurve, die Metaculus haben will.

Warum nicht die Kurve der Bibliothek: Sie legt an jedem offenen Rand ungefragt 5 % nach draußen, lässt den Bereich
hinter dem letzten Perzentil fast leer und verschiebt Werte nahe an festen Grenzen.
"""
from __future__ import annotations

import numpy as np
from forecasting_tools.data_models.numeric_report import NumericDistribution, Percentile

STUFEN = (1, 2.5, 5, 10, 20, 40, 50, 60, 80, 90, 95, 97.5, 99)
RAND = 0.01  # Mindestens so viel bleibt an jedem offenen Rand draußen
GLEICH = 0.02  # So viel wird gleichmäßig über den ganzen Bereich verteilt, falls die Prognose zu eng ist


class Kurve(NumericDistribution):
    """Trägt die fertige Kurve mit. Die Bibliothek rechnet sonst eine eigene aus `declared_percentiles`."""

    fertig: list[float]
    strict_validation: bool = False

    def get_cdf(self) -> list[Percentile]:
        n = len(self.fertig) - 1
        return [Percentile(value=self._cdf_location_to_nominal_location(i / n), percentile=p) for i, p in enumerate(self.fertig)]


def _steigungen(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Steigungen nach Fritsch und Carlson: Die Kurve geht durch alle Punkte und fällt nie."""
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros_like(y)
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            a, b = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (a + b) / (a / d[i - 1] + b / d[i])

    def ende(h0, h1, d0, d1):
        v = ((2 * h0 + h1) * d0 - h0 * d1) / (h0 + h1)
        if v * d0 <= 0:
            return 0.0
        return 3 * d0 if d0 * d1 <= 0 and abs(v) > 3 * abs(d0) else v

    if len(x) == 2:
        m[:] = d[0]
    else:
        m[0], m[-1] = ende(h[0], h[1], d[0], d[1]), ende(h[-1], h[-2], d[-1], d[-2])
    return m


def glatt(x: np.ndarray, y: np.ndarray, q: np.ndarray) -> np.ndarray:
    m, h = _steigungen(x, y), np.diff(x)
    k = np.clip(np.searchsorted(x, q, "right") - 1, 0, len(x) - 2)
    t = (q - x[k]) / h[k]
    return (y[k] * (1 + 2 * t) * (1 - t) ** 2 + m[k] * h[k] * t * (1 - t) ** 2
            + y[k + 1] * t * t * (3 - 2 * t) + m[k + 1] * h[k] * t * t * (t - 1))


def erlaubt(innen: np.ndarray, unten: float, oben: float, offen_unten: bool, offen_oben: bool) -> list[float]:
    """Hält die Regeln von Metaculus ein: kleinster und größter Schritt, Ränder. `innen` ist die Masse je Kästchen."""
    n = len(innen)
    unten = max(unten, RAND) if offen_unten else 0.0
    oben = max(oben, RAND) if offen_oben else 0.0
    if unten + oben > 0.98:
        unten, oben = (0.98 * r / (unten + oben) for r in (unten, oben))
    platz = 1 - unten - oben
    innen = np.clip(innen, 0, None)
    innen = innen / innen.sum() if innen.sum() > 0 else np.full(n, 1 / n)
    innen = (1 - GLEICH) * innen + GLEICH / n
    kleinster, groesster = 0.0101 / n, 0.99 * 0.2 * 200 / n
    masse = innen * (platz - n * kleinster) + kleinster
    for _ in range(100):
        zu_viel = masse > groesster
        if not zu_viel.any() or zu_viel.all():
            break
        rest = (masse[zu_viel] - groesster).sum()
        masse[zu_viel] = groesster
        masse[~zu_viel] *= 1 + rest / masse[~zu_viel].sum()
    kurve = np.round(unten + np.r_[0.0, np.cumsum(masse)], 10)
    kurve[-1] = round(1 - oben, 10)
    return kurve.tolist()


def _grenzen(frage) -> tuple[float, float]:
    return tuple(g.timestamp() if hasattr(g, "timestamp") else float(g) for g in (frage.lower_bound, frage.upper_bound))


def _fertig(frage, fertig: list[float], stufen: list[Percentile]) -> Kurve:
    lo, hi = _grenzen(frage)
    return Kurve(
        declared_percentiles=stufen, open_upper_bound=frage.open_upper_bound, open_lower_bound=frage.open_lower_bound,
        upper_bound=hi, lower_bound=lo, zero_point=frage.zero_point, cdf_size=frage.cdf_size,
        is_date=hasattr(frage.lower_bound, "timestamp"), fertig=fertig,
    )


def _leer(frage) -> Kurve:
    lo, hi = _grenzen(frage)
    return _fertig(frage, [0.0, 1.0], [Percentile(percentile=0, value=lo), Percentile(percentile=1, value=hi)])


def ort(frage, wert: float) -> float:
    """Stelle des Wertes im Bereich der Frage: 0 ist die untere Grenze, 1 die obere. Kennt auch logarithmische Fragen."""
    return _leer(frage)._nominal_location_to_cdf_location(wert)


def _lesbar(frage, fertig: list[float]) -> list[Percentile]:
    """Perzentile zum Anzeigen, aus der fertigen Kurve abgelesen."""
    leer, (lo, hi) = _leer(frage), _grenzen(frage)
    orte = np.linspace(0, 1, len(fertig))
    innen = [
        Percentile(percentile=s / 100, value=leer._cdf_location_to_nominal_location(float(np.interp(s / 100, fertig, orte))))
        for s in STUFEN if fertig[0] < s / 100 < fertig[-1]
    ]
    return [Percentile(percentile=fertig[0], value=lo), *innen, Percentile(percentile=fertig[-1], value=hi)]


def aus_perzentilen(frage, perzentile: dict[float, float], unten: float, oben: float) -> Kurve:
    """`perzentile`: Stufe zwischen 0 und 1 auf Wert. `unten` und `oben`: Chance auf ein Ergebnis außerhalb des Bereichs."""
    stufen = np.array(sorted(perzentile))
    werte = np.array([perzentile[s] for s in stufen], dtype=float)
    if len(stufen) < 5 or stufen[0] < 0 or stufen[-1] > 1 or not np.isfinite(werte).all():
        raise ValueError(f"Need at least 5 percentiles with finite numbers, got {perzentile}")
    if (np.diff(werte) < 0).any():
        raise ValueError("The percentile values must not decrease.")
    lo, hi = _grenzen(frage)
    mitte = np.interp(0.5, stufen, werte)
    if (mitte < lo and not (frage.open_lower_bound and unten >= 0.4)) or (mitte > hi and not (frage.open_upper_bound and oben >= 0.4)):
        raise ValueError(f"The median {mitte} is outside the range {lo} to {hi}, but the stated chance for that is low. Check the unit.")
    # Was die Perzentile selbst über die Ränder sagen, zählt mit
    unten = max(unten, stufen[werte < lo].max(initial=0)) if frage.open_lower_bound else 0.0
    oben = max(oben, 1 - stufen[werte > hi].min(initial=1)) if frage.open_upper_bound else 0.0
    n = frage.cdf_size - 1
    innen = 0.25 / n
    orte: dict[float, list[float]] = {}
    for stufe, wert in zip(stufen, werte):
        if (wert < lo and frage.open_lower_bound) or (wert > hi and frage.open_upper_bound) or not unten < stufe < 1 - oben:
            continue
        stelle = round(min(max(ort(frage, min(max(wert, lo), hi)), innen), 1.0), 9)
        orte.setdefault(stelle, []).append(float(stufe))
    punkte = {0.0: unten}
    for stelle in sorted(orte):
        # Mehrere Stufen auf demselben Wert: Die ganze Masse liegt genau dort, nicht auf dem Weg dorthin
        if len(orte[stelle]) > 1 and stelle - innen > max(punkte):
            punkte[stelle - innen] = min(orte[stelle])
        if stelle < 1:
            punkte[stelle] = max(orte[stelle])
    if len(orte.get(1.0, [])) and 1 - innen > max(punkte):
        punkte[1 - innen] = min(orte[1.0])
    punkte[1.0] = 1 - oben
    x, y = np.array(list(punkte)), np.maximum.accumulate(np.array(list(punkte.values())))
    kurve = glatt(x, y, np.linspace(0, 1, n + 1))
    fertig = erlaubt(np.diff(kurve), unten, oben, frage.open_lower_bound, frage.open_upper_bound)
    return _fertig(frage, fertig, _lesbar(frage, fertig))


def aus_werten(frage, masse: list[float], unten: float, oben: float) -> Kurve:
    """Für Fragen mit wenigen möglichen Werten: eine Wahrscheinlichkeit je Wert."""
    teile = np.array([*masse, unten, oben], dtype=float)
    if len(masse) != frage.cdf_size - 1 or not np.isfinite(teile).all() or (teile < 0).any() or not 0.9 < teile.sum() < 1.1:
        raise ValueError(f"Need {frage.cdf_size - 1} probabilities that sum to 1 with the outside parts, sum is {teile.sum():.3f}")
    teile /= teile.sum()
    fertig = erlaubt(teile[:-2], teile[-2], teile[-1], frage.open_lower_bound, frage.open_upper_bound)
    return _fertig(frage, fertig, _lesbar(frage, fertig))


def mittel(frage, kurven: list[Kurve]) -> Kurve:
    fertig = np.round(np.mean([k.fertig for k in kurven], axis=0), 10).tolist()
    return _fertig(frage, fertig, _lesbar(frage, fertig))

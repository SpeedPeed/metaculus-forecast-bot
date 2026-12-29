"""Kleine Helfer im Rechen-Container. Die Modelle benutzen sie mit `from forecast import band, summary`."""
import json

import numpy as np

LEVELS = (1, 2.5, 5, 10, 20, 40, 50, 60, 80, 90, 95, 97.5, 99)


def band(values, h=1, relative=False, draws=200_000):
    """Samples for the value h steps after the last one, from all past changes over h steps (oldest value first)."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) < h + 3:
        raise ValueError(f"Need at least {h + 3} values, got {len(v)}.")
    change = np.log(v[h:] / v[:-h]) if relative else v[h:] - v[:-h]
    rng = np.random.default_rng(0)
    width = 1.06 * change.std() * len(change) ** -0.2  # few past values: a little wider than the raw history
    sample = rng.choice(change, draws) + rng.normal(0, width, draws)
    print(f"{len(change)} past changes over {h} steps, {len(v) // h} of them independent, last value {v[-1]}")
    return v[-1] * np.exp(sample) if relative else v[-1] + sample


def summary(samples, low=None, high=None, values=None, weights=None):
    """Prints the answer JSON for samples. Give the question range as low and high, or the list of possible values."""
    s = np.asarray(samples, dtype=float)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        s = np.random.default_rng(0).choice(s, 200_000, p=w / w.sum())
    if values is not None:
        v = np.asarray(sorted(values), dtype=float)
        step = np.diff(v).min() / 2
        nearest = v[np.abs(s[:, None] - v[None, :]).argmin(1)] if len(s) * len(v) < 5e7 else v[np.clip(np.searchsorted(v - step, s) - 1, 0, len(v) - 1)]
        inside = (s >= v[0] - step) & (s <= v[-1] + step)
        out = {"values": {f"{x:.10g}": round(float((nearest[inside] == x).sum() / len(s)), 4) for x in v},
               "p_below": round(float((s < v[0] - step).mean()), 4), "p_above": round(float((s > v[-1] + step).mean()), 4)}
    else:
        out = {"p_below": round(float((s < low).mean()), 4) if low is not None else 0,
               "p_above": round(float((s > high).mean()), 4) if high is not None else 0,
               "percentiles": {f"{p:g}": float(f"{np.percentile(s, p):.7g}") for p in LEVELS}}
    print(json.dumps(out))

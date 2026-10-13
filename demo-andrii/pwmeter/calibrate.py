"""Calibration: temperature scaling and isotonic proxy-to-bits mapping."""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar


def fit_temperature(score_rows: list[np.ndarray], gold: list[int]) -> float:
    """Temperature T minimising the NLL of the gold answers."""
    def nll(T):
        total = 0.0
        for s, g in zip(score_rows, gold):
            z = np.asarray(s, float) / T
            z = z - z.max()
            total -= z[g] - np.log(np.exp(z).sum())
        return total / len(gold)

    return float(minimize_scalar(nll, bounds=(0.05, 20.0), method="bounded").x)


def fit_isotonic(proxy: np.ndarray, bits: np.ndarray):
    """Monotone map g(proxy) -> bits."""
    from sklearn.isotonic import IsotonicRegression

    g = IsotonicRegression(increasing=True, out_of_bounds="clip")
    g.fit(np.asarray(proxy, float), np.asarray(bits, float))
    return g.predict

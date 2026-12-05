"""Signed and absolute mean token log-ratios, in nats and bits."""
import math
import numpy as np


def summarize_advantages(base, hindsight) -> dict:
    """Average over every retained response token, including appended EOS."""
    base, hindsight = np.asarray(base, dtype=np.float64), np.asarray(hindsight, dtype=np.float64)
    if base.ndim != 1 or base.size == 0 or base.shape != hindsight.shape:
        raise ValueError('Expected equal nonempty one-dimensional log-prob arrays')
    if not np.isfinite(base).all() or not np.isfinite(hindsight).all():
        raise ValueError('Log probabilities must be finite')
    a = hindsight - base
    result = {'mean_A': float(a.mean()), 'mean_abs_A': float(np.abs(a).mean())}
    result.update({key + '_bits': value / math.log(2) for key, value in result.items()})
    return result

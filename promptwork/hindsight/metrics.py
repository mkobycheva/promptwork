"""Logged-response log-ratio aggregates in nats, never a KL estimate."""
import math
import numpy as np


def summarize_advantages(base, hindsight, tau: float = .1, null=None) -> dict:
    """Aggregate every response token; null is another-followup log-prob vector."""
    base, hindsight = np.asarray(base, dtype=np.float64), np.asarray(hindsight, dtype=np.float64)
    if base.ndim != 1 or base.size == 0 or base.shape != hindsight.shape:
        raise ValueError('Expected equal nonempty one-dimensional log-prob arrays')
    if not np.isfinite(base).all() or not np.isfinite(hindsight).all() or tau < 0 or not math.isfinite(tau):
        raise ValueError('Log probabilities and nonnegative tau must be finite')
    a = hindsight - base
    result = {'n_tokens': len(a), 'log_ratio_sum': float(a.sum()),
              'mean_A': float(a.mean()), 'mean_abs_A': float(np.abs(a).mean()),
              'sum_pos': float(a[a > 0].sum()), 'sum_neg': float(a[a < 0].sum()),
              'frac_abs_gt_tau': float((np.abs(a) > tau).mean()),
              'max_abs_A': float(np.abs(a).max()), 'base_nll_mean': float(-base.mean())}
    for key in ('log_ratio_sum', 'mean_A', 'mean_abs_A'):
        result[key + '_bits'] = result[key] / math.log(2)
    if null is not None:
        null = np.asarray(null, dtype=np.float64)
        if null.shape != base.shape or not np.isfinite(null).all():
            raise ValueError('Null log probabilities must match the response')
        a_null = null - base
        result['mean_A_null'] = float(a_null.mean())
        result['mean_abs_A_null'] = float(np.abs(a_null).mean())
        result['frac_abs_gt_tau_null'] = float((np.abs(a_null) > tau).mean())
        result['specificity'] = result['mean_abs_A'] - result['mean_abs_A_null']
    return result

"""Split-conformal intervals per horizon, calibrated on the calibration origins only, and interval scores."""
import numpy as np


def cq(scores, alpha):
    n = len(scores); k = min(int(np.ceil((n + 1) * (1 - alpha))), n)
    return np.sort(scores)[k - 1]


def intervals(Y, P, scale, ca, te, alpha, variant='scale-adaptive'):
    """Returns lower, upper (test origins x 24). scale = sigma * s_t in Bq m-3."""
    lo = np.empty((te.sum(), Y.shape[1])); hi = np.empty_like(lo)
    for h in range(Y.shape[1]):
        e = np.abs(Y[:, h] - P[:, h])
        if variant == 'scale-adaptive':
            half = cq(e[ca] / scale[ca], alpha) * scale[te]
        else:
            half = np.full(te.sum(), cq(e[ca], alpha))
        lo[:, h] = P[te, h] - half; hi[:, h] = P[te, h] + half
    return lo, hi


def interval_metrics(y, lo, hi, alpha, y_range=None):
    """PICP, MPIW, NMPIW (MPIW / range of the test targets) and the Winkler (interval) score per horizon."""
    inside = (y >= lo) & (y <= hi); w = hi - lo
    pen = (2 / alpha) * ((lo - y) * (y < lo) + (y - hi) * (y > hi))
    R = (np.nanmax(y) - np.nanmin(y)) if y_range is None else y_range
    return dict(PICP=inside.mean(0), MPIW=w.mean(0), NMPIW=w.mean(0) / R, Winkler=(w + pen).mean(0),
                miss_rate=1 - inside.mean(0))

"""Complete 72 + 24 h windows, calendar terms and the purged chronological, blocked and rolling-origin designs."""
import numpy as np
import pandas as pd
from .config import L, HZ, PURGE_H, SPLIT_CAL, SPLIT_LEGACY


def make_windows(v):
    ok = ~np.isnan(v)
    c = np.convolve(ok.astype(int), np.ones(L + HZ, dtype=int), 'valid')
    starts = np.where(c == L + HZ)[0]
    X = np.stack([v[s:s + L] for s in starts]); Y = np.stack([v[s + L:s + L + HZ] for s in starts])
    return X, Y, starts + L - 1


def calendar(times):
    hr = times.hour.values; doy = times.dayofyear.values
    return np.stack([np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24),
                     np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)], 1).astype(np.float32)


def windows(series):
    v = series.values.astype(float); X, Y, t = make_windows(v); tt = series.index[t]
    return dict(X=X, Y=Y, t=t, times=tt, cal=calendar(tt), v=v, index=series.index)


def chrono_split(d, shares=SPLIT_CAL):
    """Purged chronological split by origin count. Each set starts PURGE_H hours after the last origin
    of the previous set, so that no target hour of one set enters an input or target of the next."""
    tt = d['times']; n = len(tt); purge = pd.Timedelta(hours=PURGE_H)
    cum = np.cumsum(shares)[:-1]; cuts = [tt[int(c * n)] for c in cum]
    tr, va, ca, te = shares
    t1, t2, t3 = cuts
    m = dict(tr=tt < t1 - purge)
    if ca > 0:
        m['va'] = (tt >= t1) & (tt < t2 - purge); m['ca'] = (tt >= t2) & (tt < t3 - purge)
    else:                                   # legacy: no calibration set; t2 == t3
        m['va'] = (tt >= t1) & (tt < t3 - purge); m['ca'] = m['va'].copy()
    m['te'] = tt >= t3
    out = dict(d); out.update(m); return out


def blocked_folds(d, K=5, val_share=0.15):
    """Leave-one-block-out: training uses blocks before and after the test block (purged on both sides)."""
    tt = d['times']; n = len(tt); purge = pd.Timedelta(hours=PURGE_H); edges = np.linspace(0, n, K + 1).astype(int)
    for k in range(K):
        te = np.zeros(n, bool); te[edges[k]:edges[k + 1]] = True
        t0, t1 = tt[edges[k]], tt[edges[k + 1] - 1]
        trall = (~te) & ((tt < t0 - purge) | (tt > t1 + purge))
        idx = np.where(trall)[0]; cut = idx[int((1 - val_share) * len(idx))]
        va = trall & (tt >= tt[cut]); tr = trall & (tt < tt[cut] - purge)
        out = dict(d); out.update(tr=tr, va=va, ca=va.copy(), te=te, fold=k); yield out


def rolling_origin_folds(d, K=5, first_share=0.40, val_share=0.10, cal_share=0.10):
    """Forward-in-time (expanding-window) design: the record after the first `first_share` of origins is cut
    into K consecutive test blocks; block k is forecast by a model trained only on origins before it
    (training, validation and calibration in chronological order, each purged)."""
    tt = d['times']; n = len(tt); purge = pd.Timedelta(hours=PURGE_H)
    edges = np.linspace(int(first_share * n), n, K + 1).astype(int)
    for k in range(K):
        te = np.zeros(n, bool); te[edges[k]:edges[k + 1]] = True
        past = np.where(tt < tt[edges[k]] - purge)[0]; m = len(past)
        i_va = past[int((1 - val_share - cal_share) * m)]; i_ca = past[int((1 - cal_share) * m)]
        tr = tt < tt[i_va] - purge
        va = (tt >= tt[i_va]) & (tt < tt[i_ca] - purge)
        ca = (tt >= tt[i_ca]) & (tt < tt[edges[k]] - purge)
        out = dict(d); out.update(tr=tr, va=va, ca=ca, te=te, fold=k); yield out

"""Past-only detection of abrupt radon rises, their description and dependence-preserving null tests.

A rise is flagged at hour t when z_t = (x_t - x_{t-6}) / max(1.4826 MAD_{t-6}, floor) > k, where the median
and the MAD are taken over the 72 hourly values x_{t-77}, ..., x_{t-6}. An hour is eligible only when all
78 hours t-77, ..., t are present, so the rule needs no history beyond these 78 hours. A flag that falls
less than 24 h after the previous flag belongs to the same rise. The baseline is the median of the same
72 hours; the peak is the maximum between t-6 and t+72; the decay time is the time from the peak until
the series first falls below baseline + 0.5 (peak - baseline)."""
import numpy as np
import pandas as pd
from .config import STATIONS, RISE
from .preprocess import window_stats

WEEK, DAY = 7 * 24 * 3600 * 10 ** 9, 24 * 3600 * 10 ** 9


def detect(x, k=RISE['k'], w=RISE['w'], base=RISE['base'], merge_h=RISE['merge_h'], floor=RISE['floor'], legacy=False):
    """Returns (rise start times, baseline series, eligibility mask). legacy=True reproduces the
    version-1 rule (chained rolling medians, which needed 149 consecutive hours of history, and merging of flags
    up to and including 24 h apart)."""
    if legacy:
        xs = x.shift(w); med = xs.rolling(base, min_periods=base).median()
        mad = (xs - med).abs().rolling(base, min_periods=base).median() * 1.4826
        ok = x.notna().rolling(base + w + 1, min_periods=base + w + 1).sum() == base + w + 1
        ok = ok & mad.notna()
    else:
        m0, d0 = window_stats(x, base)          # stats of x[k-base .. k-1], all present
        med = m0.shift(w - 1); mad = d0.shift(w - 1) * 1.4826   # window x[t-w-base+1 .. t-w]
        span = base + w
        ok = (x.notna().astype(int).rolling(span, min_periods=span).sum() == span) & med.notna()
    z = (x - x.shift(w)) / np.maximum(mad, floor)
    flags = z[(z > k) & ok].index
    ev, last = [], None
    for t in flags:
        gap = None if last is None else (t - last)
        if gap is None or (gap > pd.Timedelta(hours=merge_h) if legacy else gap >= pd.Timedelta(hours=merge_h)):
            ev.append(t)
        last = t
    return pd.DatetimeIndex(ev), med, ok.fillna(False)


def describe(H, k=RISE['k'], floor=RISE['floor'], legacy=False):
    rows = []
    for s in STATIONS:
        x = H[s]; ev, med, _ = detect(x, k=k, floor=floor, legacy=legacy)
        for t in ev:
            b = med.loc[t]; win = x.loc[t - pd.Timedelta(hours=RISE['pre_h']):t + pd.Timedelta(hours=RISE['post_h'])]
            pk, tpk = win.max(), win.idxmax()
            after = x.loc[tpk:tpk + pd.Timedelta(days=30)]; back = after[after < b + 0.5 * (pk - b)]
            dec = (back.index[0] - tpk).total_seconds() / 3600 if len(back) else np.nan
            rows.append(dict(station=s, t=t, tpk=tpk, onset_hour=(t - pd.Timedelta(hours=3)).hour,
                             base=b, peak=pk, ratio=pk / b, rise=pk - b, decay_h=dec))
    return pd.DataFrame(rows)


def rayleigh(hours):
    a = 2 * np.pi * np.asarray(hours) / 24; n = len(a); r = np.abs(np.mean(np.exp(1j * a)))
    return r, float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * r) ** 2)) - (1 + 2 * n)))


def shift_test(E, H, big, n=10000, seed=0, k=RISE['k'], floor=RISE['floor'], legacy=False, eligible_only=True):
    """Circular shifts of the rise times of each station. eligible_only=True shifts within the hours at which
    the detector could flag a rise (its eligibility mask); False reproduces the version 1 (all valid hours)."""
    rng = np.random.default_rng(seed); bigns = big.values.astype('datetime64[ns]').astype('int64')
    valid = {}
    for s in STATIONS:
        if eligible_only:
            _, _, ok = detect(H[s], k=k, floor=floor, legacy=legacy); valid[s] = ok[ok].index
        else:
            valid[s] = H[s].dropna().index
    vns = {s: valid[s].values.astype('datetime64[ns]').astype('int64') for s in STATIONS}
    pos = {s: valid[s].get_indexer(E[E.station == s].t) for s in STATIONS}
    assert all((p >= 0).all() for p in pos.values()), 'rise outside the shift support'

    def n_pre(tns): return int(sum(np.any((bigns - WEEK <= t) & (t < bigns)) for t in tns))

    def n_pairs(d):
        c = 0
        for i in range(len(STATIONS)):
            for j in range(i + 1, len(STATIONS)):
                a, b = d[STATIONS[i]], d[STATIONS[j]]
                if len(a) and len(b): c += int((np.abs(a[:, None] - b[None, :]) <= DAY).sum())
        return c
    obs = {s: vns[s][pos[s]] for s in STATIONS}
    o_pre, o_pair = n_pre(np.concatenate(list(obs.values()))), n_pairs(obs)
    pre, pair = np.empty(n, int), np.empty(n, int)
    for i in range(n):
        d = {s: vns[s][(pos[s] + rng.integers(len(vns[s]))) % len(vns[s])] for s in STATIONS}
        pre[i], pair[i] = n_pre(np.concatenate(list(d.values()))), n_pairs(d)
    return dict(pre_obs=o_pre, pre_exp=pre.mean(), pre_p=(1 + (pre >= o_pre).sum()) / (n + 1),
                pair_obs=o_pair, pair_exp=pair.mean(), pair_p=(1 + (pair >= o_pair).sum()) / (n + 1))


def horizon_counts(E, origin_times, hs=(1, 6, 24)):
    """Number of rises with a forecast issued h hours before the peak, and the reason for each exclusion
    (the 96-h window of that origin was incomplete or the origin lies outside the evaluated set)."""
    rows = []
    for h in hs:
        o = E.tpk - pd.Timedelta(hours=h); have = o.isin(origin_times)
        rows.append(dict(h=h, n_rises=len(E), n_scored=int(have.sum()), n_excluded=int((~have).sum())))
    return pd.DataFrame(rows)

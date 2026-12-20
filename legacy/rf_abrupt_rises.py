"""Abrupt-rise pattern analysis (version 1 implementation).

Inputs: the hourly cleaned radon table written by rf_preprocess.py (columns Gezin,
Kosebayir, Sivrice, Sogukpinar; index = hourly time stamp) and the parsed earthquake
catalogue (columns dt, M). Optionally, a folder with the pooled out-of-fold forecasts
of rf_exp_cv.py (pred_cv{fold}_{station}.npz with arrays t and HC) for the share of
each rise that the hyper-connection forecaster predicts 1, 6 and 24 h before the peak
(rf_framework_analysis.py repeats this for every forecaster and the family ensemble).

A rise is flagged at hour t when the 6-h change exceeds k past-only robust scales,
z_t = (x_t - x_{t-6}) / max(1.4826 MAD_{t-6}, floor) > k, where the MAD is taken over
the 72 hourly values ending at t-6. Flags less than 24 h apart are merged.
Expected counts and p-values come from circular shifts of the rise times within the
valid hours of each station (10,000 shifts, seed 0).

Usage: python rf_abrupt_rises.py hourly.csv catalogue.csv outdir [cv_prediction_dir]
"""
import sys
import numpy as np
import pandas as pd

ST = ['Gezin', 'Kosebayir', 'Sivrice', 'Sogukpinar']
SETTINGS = [(4, 1), (5, 1), (6, 1), (8, 1), (5, 5)]   # (k, floor in Bq m-3); (5, 1) is the main setting
WEEK, DAY = 7 * 24 * 3600 * 10 ** 9, 24 * 3600 * 10 ** 9


def detect(x, k=5.0, w=6, base=72, merge_h=24, floor=1.0):
    xs = x.shift(w)
    med = xs.rolling(base, min_periods=base).median()
    mad = (xs - med).abs().rolling(base, min_periods=base).median() * 1.4826
    z = (x - xs) / np.maximum(mad, floor)
    ok = x.notna().rolling(base + w + 1, min_periods=base + w + 1).sum() == base + w + 1
    ev, last = [], None
    for t in z[(z > k) & ok].index:
        if last is None or (t - last) > pd.Timedelta(hours=merge_h):
            ev.append(t)
        last = t
    return pd.DatetimeIndex(ev), med


def describe(H, k=5.0, floor=1.0):
    rows = []
    for s in ST:
        x = H[s]
        ev, med = detect(x, k=k, floor=floor)
        for t in ev:
            b = med.loc[t]
            win = x.loc[t - pd.Timedelta(hours=6):t + pd.Timedelta(hours=72)]
            pk, tpk = win.max(), win.idxmax()
            after = x.loc[tpk:tpk + pd.Timedelta(days=30)]
            back = after[after < b + 0.5 * (pk - b)]
            dec = (back.index[0] - tpk).total_seconds() / 3600 if len(back) else np.nan
            rows.append(dict(station=s, t=t, tpk=tpk, onset_hour=(t - pd.Timedelta(hours=3)).hour,
                             base=b, peak=pk, ratio=pk / b, rise=pk - b, decay_h=dec))
    return pd.DataFrame(rows)


def rayleigh(hours):
    a = 2 * np.pi * np.asarray(hours) / 24
    n = len(a)
    r = np.abs(np.mean(np.exp(1j * a)))
    return r, float(np.exp(np.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * r) ** 2)) - (1 + 2 * n)))


def shift_test(E, H, big, n=10000, seed=0):
    """Circular shifts of the rise times of each station within its valid hours."""
    rng = np.random.default_rng(seed)
    bigns = big.values.astype('datetime64[ns]').astype('int64')
    valid = {s: H[s].dropna().index for s in ST}
    vns = {s: valid[s].values.astype('datetime64[ns]').astype('int64') for s in ST}
    pos = {s: valid[s].get_indexer(E[E.station == s].t) for s in ST}

    def n_pre(tns):
        return int(sum(np.any((bigns - WEEK <= t) & (t < bigns)) for t in tns))

    def n_pairs(d):
        c = 0
        for i in range(len(ST)):
            for j in range(i + 1, len(ST)):
                a, b = d[ST[i]], d[ST[j]]
                if len(a) and len(b):
                    c += int((np.abs(a[:, None] - b[None, :]) <= DAY).sum())
        return c

    obs = {s: vns[s][pos[s]] for s in ST}
    o_pre, o_pair = n_pre(np.concatenate(list(obs.values()))), n_pairs(obs)
    pre, pair = np.empty(n, int), np.empty(n, int)
    for i in range(n):
        d = {s: vns[s][(pos[s] + rng.integers(len(vns[s]))) % len(vns[s])] for s in ST}
        pre[i], pair[i] = n_pre(np.concatenate(list(d.values()))), n_pairs(d)
    return dict(pre_obs=o_pre, pre_exp=pre.mean(), pre_p=(1 + (pre >= o_pre).sum()) / (n + 1),
                pair_obs=o_pair, pair_exp=pair.mean(), pair_p=(1 + (pair >= o_pair).sum()) / (n + 1))


def capture(E, pred_dir):
    out = {1: [], 6: [], 24: []}
    for s in ST:
        parts = [dict(np.load(f'{pred_dir}/pred_cv{k}_{s}.npz')) for k in range(5)]
        t = np.concatenate([p['t'] for p in parts]); f = np.concatenate([p['HC'] for p in parts])
        idx = {ts: i for i, ts in enumerate(pd.to_datetime(t))}
        for r in E[E.station == s].itertuples():
            for h in out:
                o = r.tpk - pd.Timedelta(hours=h)
                if o in idx:
                    out[h].append((f[idx[o], h - 1] - r.base) / (r.peak - r.base))
    return {f'cap{h}': float(np.median(v)) for h, v in out.items()}


def main(hourly_csv, cat_csv, outdir, pred_dir=None):
    H = pd.read_csv(hourly_csv, index_col=0, parse_dates=True)
    eq = pd.read_csv(cat_csv, parse_dates=['dt'])
    big = pd.DatetimeIndex(eq[eq.M >= 4.5].dt.sort_values())
    res = []
    for k, floor in SETTINGS:
        E = describe(H, k, floor)
        if (k, floor) == (5, 1):
            E.to_csv(f'{outdir}/abrupt_rises.csv', index=False)
        cnt = E.station.value_counts().reindex(ST).fillna(0).astype(int)
        row = dict(k=k, floor=floor, **cnt.to_dict(), total=len(E), ratio_med=E.ratio.median(), decay_med=E.decay_h.median(),
                   rayleigh_p=rayleigh(E.onset_hour)[1], **shift_test(E, H, big))
        if pred_dir:
            row.update(capture(E, pred_dir))
        res.append(row)
    S = pd.DataFrame(res)
    S.to_csv(f'{outdir}/Table_abrupt_rise_sensitivity.csv', index=False)
    print(S.round(3).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:5])

"""Probes of the hyper-connection forecaster (Sections 3.8, 4.3 and 4.7; Figs. 9 and 12).

Part A (hold-out, seed 0): grouped permutation importance, effective hyper-connection
weights and connection knock-outs on the test windows of each station.
Part B (purged blocked five-fold cross-validation, seed 0): exact decomposition of the
forecasts issued 1, 6 and 24 h before the peak of each abrupt rise into the last
observation, the persistence-input output and signed integrated gradients of the lags,
and the percentile of the learned change among all out-of-fold forecasts.

Run after rf_preprocess.py and rf_abrupt_rises.py, from the folder that holds the other
rf_*.py files. Usage: python rf_explain.py hourly.csv abrupt_rises.csv outdir
"""
import os, sys, copy, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
for f in ['rf_data.py', 'rf_models.py', 'rf_train.py', 'rf_train_local.py']:
    exec(open(os.path.join(HERE, f)).read())
torch.set_num_threads(1)
STATIONS = ['Gezin', 'Kosebayir', 'Sivrice', 'Sogukpinar']
GROUPS = {'Lags 1-6 h': list(range(65, 71)), 'Lags 7-24 h': list(range(47, 65)), 'Lags 25-48 h': list(range(23, 47)),
          'Lags 49-71 h': list(range(0, 23)), 'Level': [72], 'Local scale': [73], 'Hour of day': [74, 75], 'Day of year': [76, 77]}


def fwd(m, Xf):
    with torch.no_grad():
        return np.concatenate([m(torch.from_numpy(Xf[i:i + 4096])).numpy() for i in range(0, len(Xf), 4096)])


def ig_signed(m, X, h, steps=32):
    """Integrated gradients of output h with the persistence input as baseline."""
    X = torch.from_numpy(X); base = X.clone(); base[:, :72] = 0.0; tot = torch.zeros_like(X)
    for a in (np.arange(steps) + 0.5) / steps:
        xi = (base + a * (X - base)).requires_grad_(True)
        g, = torch.autograd.grad(m(xi)[:, h - 1].sum(), xi); tot += g
    with torch.no_grad():
        gb = m(base)[:, h - 1].numpy(); gx = m(X)[:, h - 1].numpy()
    return ((X - base) * tot / steps).numpy(), gb, gx


def part_a(H, out):
    perm, conn, rows = {}, {}, []
    for s in STATIONS:
        d = split_station(H[s]); p, inf, m = train_torch('HC', d, seed=0, return_model=True)
        te = d['te']; Xf, T, last, ls, mu, sd = prep(d); Y = d['Y'][te]; Xt = Xf[te]
        mse_h = lambda P: np.mean(((last[te] + ls[te] * P) * sd + mu - Y) ** 2, 0)
        m0 = mse_h(fwd(m, Xt)); mp = np.mean((d['X'][te][:, -1:] - Y) ** 2, 0); rng = np.random.default_rng(0)
        imp = np.zeros((len(GROUPS), 20, 24))
        for gi, cols in enumerate(GROUPS.values()):
            for r in range(20):
                Xp = Xt.copy(); Xp[:, cols] = Xt[rng.permutation(len(Xt))][:, cols]; imp[gi, r] = (mse_h(fwd(m, Xp)) - m0) / mp
        perm[s] = imp
        A, B = [], []; Hs = m.inp(torch.from_numpy(Xt)).unsqueeze(1).repeat(1, m.n, 1)
        with torch.no_grad():
            for b in m.blocks:
                Hn = b.norm(Hs)
                A.append((b.static_alpha + b.s_a * torch.tanh(Hn @ b.dyn_alpha)).numpy())
                B.append((b.static_beta + b.s_b * torch.tanh(Hn @ b.dyn_beta)).numpy()); Hs = b(Hs)
        A, B = np.stack(A), np.stack(B)
        init = np.stack([np.concatenate([np.eye(4)[:, [i % 4]], np.eye(4)], 1) for i in range(4)])
        conn[s] = dict(A_mean=A.mean(1), B_mean=B.mean(1), init=init)
        r2_of = lambda mm: scores(d['Y'], (last + ls * fwd(mm, Xf)) * sd + mu, te)['R2_mean']
        m_dyn, m_res = copy.deepcopy(m), copy.deepcopy(m)
        with torch.no_grad():
            for b in m_dyn.blocks: b.s_a.zero_(); b.s_b.zero_()
            for i, b in enumerate(m_res.blocks):
                b.s_a.zero_(); b.s_b.zero_(); b.static_alpha.copy_(torch.from_numpy(init[i]).float()); b.static_beta.fill_(1.0)
        rows.append(dict(station=s, R2_full=scores(d['Y'], p, te)['R2_mean'], R2_dynamic_off=r2_of(m_dyn), R2_residual_init=r2_of(m_res),
                         max_abs_dA=float(np.abs(A.mean(1) - init).max()), max_abs_dB=float(np.abs(B.mean(1) - 1).max())))
    pd.DataFrame(rows).to_csv(out + '/xai_connection_knockout.csv', index=False)
    np.savez(out + '/xai_permutation.npz', groups=np.array(list(GROUPS)), **perm)
    np.savez(out + '/xai_connections.npz', **{f'{s}|{k}': v for s in STATIONS for k, v in conn[s].items()})


def part_b(H, E, out, K=5):
    rows, IGs, pct = [], [], []
    for s in STATIONS:
        base = split_station(H[s]); n = len(base['t']); tt = base['times']; purge = pd.Timedelta(hours=L + HZ)
        edges = np.linspace(0, n, K + 1).astype(int); pos = {t: i for i, t in enumerate(tt)}
        G = np.full((n, 24), np.nan, np.float32); Es = E[E.station == s]
        for k in range(K):
            te = np.zeros(n, bool); te[edges[k]:edges[k + 1]] = True
            t0, t1 = tt[edges[k]], tt[edges[k + 1] - 1]
            trall = (~te) & ((tt < t0 - purge) | (tt > t1 + purge))
            idx = np.where(trall)[0]; cut = idx[int(0.85 * len(idx))]
            va = trall & (tt >= tt[cut]); tr = trall & (tt < tt[cut] - purge)
            d = dict(base); d.update(tr=tr, va=va, te=te)
            p, inf, m = train_torch('HC', d, seed=0, max_epochs=60, patience=8, return_model=True)
            Xf, T, last, ls, mu, sd = prep(d); G[te] = fwd(m, Xf[te])
            for h in (1, 6, 24):
                sel = [(r, pos[r.tpk - pd.Timedelta(hours=h)]) for r in Es.itertuples()
                       if (r.tpk - pd.Timedelta(hours=h)) in pos and te[pos[r.tpk - pd.Timedelta(hours=h)]]]
                if not sel: continue
                ii = np.array([i for _, i in sel]); att, gb, gx = ig_signed(m, Xf[ii], h)
                for j, (r, i) in enumerate(sel):
                    sc = float(sd * ls[i, 0]); rise = r.peak - r.base; xt = float(base['X'][i, -1])
                    rows.append(dict(station=s, rid=r.rid, h=h, origin=tt[i], x_t=xt, forecast=float(p[i, h - 1]), g=float(gx[j]),
                                     share_total=(float(p[i, h - 1]) - r.base) / rise, share_persistence=(xt - r.base) / rise,
                                     share_learned=sc * float(gx[j]) / rise, share_calendar_level=sc * float(gb[j]) / rise,
                                     share_l1_6=sc * att[j, 65:71].sum() / rise, share_l7_24=sc * att[j, 47:65].sum() / rise,
                                     share_l25_71=sc * att[j, 0:47].sum() / rise))
                    IGs.append(att[j, :72] * sc / rise)
        ok = ~np.isnan(G[:, 0])
        for r in [x for x in rows if x['station'] == s]:
            ref = G[ok, r['h'] - 1]; pct.append(dict(station=s, rid=r['rid'], h=r['h'], pct_signed=float((ref < r['g']).mean())))
    pd.DataFrame(rows).to_csv(out + '/xai_rise_decomposition.csv', index=False); np.save(out + '/xai_rise_ig.npy', np.array(IGs, np.float32))
    pd.DataFrame(pct).to_csv(out + '/xai_rise_percentiles.csv', index=False)


if __name__ == '__main__':
    hourly, rises, out = sys.argv[1:4]
    H = pd.read_csv(hourly, index_col=0, parse_dates=True)
    E = pd.read_csv(rises, parse_dates=['t', 'tpk']); E['rid'] = np.arange(len(E))
    part_a(H, out); part_b(H, E, out)

"""Framework-level analyses for the four forecaster families and their equal-weight ensemble
(Sections 4.2, 4.3, 4.5, 4.6 and 4.7): conformal intervals, grouped permutation importance,
integrated gradients, family probes, residual tests and the diagnosis of abrupt rises.

Run after rf_exp_holdout.py, rf_exp_cv.py, rf_abrupt_rises.py and rf_framework_models.py.
Usage: python rf_framework_analysis.py hourly.csv catalogue.csv pred_dir fw_dir out_dir
"""
import os, sys, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__))
for f in ['rf_data.py', 'rf_models.py', 'rf_train.py', 'rf_train_local.py']:
    exec(open(os.path.join(HERE, f)).read())
_ns = {'__name__': 'rf_abrupt_rises'}; exec(open(os.path.join(HERE, 'rf_abrupt_rises.py')).read(), _ns)
describe, SETTINGS = _ns['describe'], _ns['SETTINGS']
torch.set_num_threads(2)
hourly, cat, PRED, FW, OUT = sys.argv[1:6]
ST = ['Gezin', 'Kosebayir', 'Sivrice', 'Sogukpinar']; FAM = ['SNN', 'KAN', 'HC', 'HC-KAN']; K5 = 5
GROUPS = {'Lags 1–6 h': list(range(65, 71)), 'Lags 7–24 h': list(range(47, 65)), 'Lags 25–48 h': list(range(23, 47)), 'Lags 49–71 h': list(range(0, 23)),
          'Level': [72], 'Local scale': [73], 'Hour of day': [74, 75], 'Day of year': [76, 77]}
H = pd.read_csv(hourly, index_col=0, parse_dates=True); eq = pd.read_csv(cat, parse_dates=['dt']); big = eq[eq.M >= 4.5].sort_values('dt')
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
def fwd(m, Xf):
    with torch.no_grad(): return np.concatenate([m(torch.from_numpy(Xf[i:i + 4096])).numpy() for i in range(0, len(Xf), 4096)])
def load_model(nm, tag, s):
    m = build(nm, 78); m.load_state_dict(torch.load(f'{FW}/models/{nm}_{tag}_{s}.pt')); m.eval(); return m
def ig_signed(m, X, h=None, steps=32):
    X = torch.from_numpy(X); base = X.clone(); base[:, :72] = 0.0
    hs = range(24) if h is None else [h - 1]; out = []
    for j in hs:
        tot = torch.zeros_like(X)
        for a in (np.arange(steps) + 0.5) / steps:
            xi = (base + a * (X - base)).requires_grad_(True); g, = torch.autograd.grad(m(xi)[:, j].sum(), xi); tot += g
        out.append(((X - base) * tot / steps).numpy())
    with torch.no_grad(): gb = m(base).numpy(); gx = m(X).numpy()
    return np.stack(out, -1), gb, gx
def cq(sc, alpha):
    n = len(sc); return np.sort(sc)[min(int(np.ceil((n + 1) * (1 - alpha))), n) - 1]
def r2m(Y, P): return float(np.mean(1 - np.sum((Y - P) ** 2, 0) / np.sum((Y - Y.mean(0)) ** 2, 0)))

# ================= A. hold-out: check, ensemble, conformal, explanations =================
acc, conf, covh, perm, igs, probe = [], [], {}, {}, {}, []
ST_A = [] if (len(sys.argv) > 6 and sys.argv[6] == 'B') else ST   # 'B' as a sixth argument repeats only the cross-validation part
for s in ST_A:
    d = split_station(H[s]); Xf, T, last, ls, mu, sd = prep(d); Y, va, te = d['Y'], d['va'], d['te']; scale = ls[:, 0] * sd
    P = {nm: np.load(f'{FW}/holdout_pred_{nm}_{s}.npy').astype(np.float64) for nm in FAM}; P['Ensemble'] = np.mean([P[nm] for nm in FAM], 0)
    stored = np.load(f'{PRED}/pred_holdout_{s}.npz')
    for nm in FAM + ['Ensemble']:
        chk = float(np.abs(P[nm][te] - stored[nm.replace('-', '_')]).max()) if nm in FAM else np.nan
        acc.append(dict(station=s, model=nm, val_R2=r2m(Y[va], P[nm][va]), test_R2=r2m(Y[te], P[nm][te]), max_diff_stored=chk))
        for variant in ['scale-adaptive', 'global']:
            for alpha in [0.10, 0.01]:
                cov, wid = [], []
                for h in range(24):
                    e = np.abs(Y[:, h] - P[nm][:, h])
                    half = cq(e[va] / scale[va], alpha) * scale[te] if variant == 'scale-adaptive' else np.full(te.sum(), cq(e[va], alpha))
                    cov.append((e[te] <= half).mean()); wid.append((2 * half).mean())
                conf.append(dict(station=s, model=nm, variant=variant, nominal=1 - alpha, cov_mean=np.mean(cov), cov_h1=cov[0], cov_h24=cov[23], width_h1=wid[0], width_h24=wid[23]))
                covh[f'{s}|{nm}|{variant}|{1 - alpha:.2f}'] = np.array(cov)
    Xt = Xf[te]; Yt = Y[te]; mp = np.mean((d['X'][te][:, -1:] - Yt) ** 2, 0)
    mse_h = lambda G: np.mean(((last[te] + ls[te] * G) * sd + mu - Yt) ** 2, 0)
    Xtr = Xf[d['tr']]; A_tr = np.c_[Xtr, np.ones(len(Xtr))]; A_te = np.c_[Xt, np.ones(len(Xt))]
    for nm in FAM:
        m = load_model(nm, 'holdout_seed0', s); G0 = fwd(m, Xt); m0 = mse_h(G0); rng = np.random.default_rng(0); imp = np.zeros((len(GROUPS), 20, 24))
        for gi, cols in enumerate(GROUPS.values()):
            for r in range(20):
                Xp = Xt.copy(); Xp[:, cols] = Xt[rng.permutation(len(Xt))][:, cols]; imp[gi, r] = (mse_h(fwd(m, Xp)) - m0) / mp
        perm[f'{s}|{nm}'] = imp.mean(1)
        # linear-surrogate fidelity: how much of the network output a linear map of the inputs reproduces on the test windows
        W = np.linalg.lstsq(A_tr, fwd(m, Xtr), rcond=None)[0]; fid = r2m(G0, A_te @ W)
        row = dict(station=s, model=nm, test_R2_seed0=r2m(Yt, (last[te] + ls[te] * G0) * sd + mu), linear_fidelity=fid)
        if nm in ('KAN', 'HC'):
            att, gb, gx = ig_signed(m, Xt); igs[f'{s}|{nm}'] = np.abs(att).mean(0)
            row['ig_completeness_corr'] = float(np.corrcoef(att.sum(1).ravel(), (gx - gb).ravel())[0, 1])
            a = np.abs(att).mean(0)[:71][::-1]; a = a / a.sum(0, keepdims=True); row['ig_last6_h1'] = float(a[:6, 0].sum()); row['ig_last6_h24'] = float(a[:6, 23].sum())
        if nm == 'KAN':
            m2 = load_model(nm, 'holdout_seed0', s)
            with torch.no_grad():
                for l in m2.layers: l.spline_s.zero_()
            row['knockout_dR2'] = r2m(Yt, (last[te] + ls[te] * fwd(m2, Xt)) * sd + mu) - row['test_R2_seed0']
            # response of the 1-h and 24-h outputs to one relative lag, other lags at the persistence input, level/scale/calendar at their test medians
            xs = np.linspace(-3, 3, 61); base = np.median(Xt, 0); base[:72] = 0; curves = {}
            for lag, col in [(1, 70), (6, 65), (24, 47), (48, 23)]:
                Xc = np.tile(base, (len(xs), 1)).astype(np.float32); Xc[:, col] = xs; g = fwd(m, Xc); curves[lag] = g[:, [0, 23]]
            np.savez(f'{OUT}/xai_kan_response_{s}.npz', xs=xs, **{f'lag{k}': v for k, v in curves.items()})
        if nm == 'SNN':
            with torch.no_grad():
                x = torch.from_numpy(Xt[:2000]); w = x[:, :72]; dw = torch.cat([torch.zeros_like(w[:, :1]), w[:, 1:] - w[:, :-1]], 1)
                seq = m.enc(torch.cat([w.reshape(len(w), 24, 3), dw.reshape(len(w), 24, 3)], -1)); s1 = m.l1(seq); s2 = m.l2(s1)
            row['spike_rate_l1'] = float(s1.mean()); row['spike_rate_l2'] = float(s2.mean())
        probe.append(row)
    print(s, 'hold-out analyses done', flush=True)
if ST_A:
    ACC = pd.DataFrame(acc); CONF = pd.DataFrame(conf); PROBE = pd.DataFrame(probe)
    ACC.to_csv(OUT + '/Table_framework_holdout_accuracy.csv', index=False); CONF.to_csv(OUT + '/Table_conformal_families.csv', index=False); PROBE.to_csv(OUT + '/Table_family_probes.csv', index=False)
    np.savez(OUT + '/xai_conformal_by_horizon.npz', **covh); np.savez(OUT + '/xai_permutation_families.npz', groups=np.array(list(GROUPS)), **perm); np.savez(OUT + '/xai_ig_families.npz', **igs)
    print('max difference from stored hold-out forecasts:', ACC.max_diff_stored.max())
    print(ACC.pivot_table(index='model', columns='station', values='val_R2').assign(mean=lambda x: x.mean(axis=1)).round(4).to_string())
    print(ACC.pivot_table(index='model', columns='station', values='test_R2').assign(mean=lambda x: x.mean(axis=1)).round(4).to_string())
    print('CONFORMAL mean coverage (rows model/variant/nominal; cols station):')
    print(CONF.pivot_table(index=['model', 'variant', 'nominal'], columns='station', values='cov_mean').round(3).to_string())
    CONF['ace'] = (CONF.cov_mean - CONF.nominal).abs(); print('mean absolute coverage error:'); print(CONF.pivot_table(index='model', columns=['variant', 'nominal'], values='ace').round(3).to_string())
    print(CONF[(CONF.variant == 'scale-adaptive')].pivot_table(index=['model', 'nominal'], columns='station', values=['cov_h1', 'cov_h24', 'width_h1', 'width_h24']).round(3).to_string())
    print('PERMUTATION mean loss of skill over 24 h:')
    for s in ST: print(s); print(pd.DataFrame({nm: perm[f'{s}|{nm}'].mean(1) for nm in FAM}, index=list(GROUPS)).round(3).to_string())
    print(PROBE.round(4).to_string())

# ================= B. cross-validation: residual tests and abrupt rises for every model =================
ALLM = ['Persistence', 'Ridge', 'MLP', 'LSTM', 'SNN', 'KAN', 'HC', 'HC_KAN']
def pooled(s):
    parts = [dict(np.load(f'{PRED}/pred_cv{k}_{s}.npz')) for k in range(K5)]; out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    o = np.argsort(out['t']); out = {k: v[o] for k, v in out.items()}; out['Ensemble'] = np.mean([out[m] for m in ['SNN', 'KAN', 'HC', 'HC_KAN']], 0); return out
CV = {s: pooled(s) for s in ST}; SC = {}; XL = {}; FOLD = {}
for s in ST:   # local scale and fold of every out-of-fold window, as in rf_exp_cv.py
    base = split_station(H[s]); n = len(base['t']); tt = base['times']; purge = pd.Timedelta(hours=L + HZ); edges = np.linspace(0, n, K5 + 1).astype(int)
    sc = np.zeros(n); fo = np.zeros(n, int)
    for k in range(K5):
        te = np.zeros(n, bool); te[edges[k]:edges[k + 1]] = True; t0, t1 = tt[edges[k]], tt[edges[k + 1] - 1]
        trall = (~te) & ((tt < t0 - purge) | (tt > t1 + purge)); idx = np.where(trall)[0]; cut = idx[int(0.85 * len(idx))]; tr = trall & (tt < tt[cut] - purge)
        d = dict(base); d.update(tr=tr); Xf, T, last, ls, mu, sd = prep(d); sc[te] = sd * ls[te, 0]; fo[te] = k
        FOLD[(s, k)] = (Xf, te)
    assert (tt.values.astype('datetime64[ns]').astype(np.int64) == CV[s]['t']).all(); SC[s] = sc; XL[s] = base['X'][:, -1]; CV[s]['fold'] = fo; CV[s]['times'] = tt
res = []; resE = []
for s in ST:
    for mname in ['SNN', 'KAN', 'HC', 'HC_KAN', 'Ensemble']:
        P = CV[s]; t = pd.to_datetime(P['t']) + pd.Timedelta(hours=24); ser = pd.Series(P['Y'][:, 23] - P[mname][:, 23], index=t).sort_index()
        daily = (ser / (1.4826 * np.median(np.abs(ser - ser.median())))).resample('1D').mean(); roll = daily.abs().rolling(7, min_periods=5).mean().dropna()
        for _, e in big.iterrows():
            d0 = e['dt'].normalize(); w = daily.loc[d0 - pd.Timedelta(days=7):d0 - pd.Timedelta(days=1)]
            if w.notna().sum() >= 5:
                v = w.abs().mean(); row = dict(station=s, model=mname.replace('_', '-'), event=e['dt'], M=e['M'], place=e['place'], mean_abs_z_7d_before=v, null_percentile=float((roll < v).mean()))
                res.append(row); resE += [row] if mname == 'Ensemble' else []
RES = pd.DataFrame(res); RES.to_csv(OUT + '/Table_residual_events_by_model.csv', index=False); pd.DataFrame(resE).to_csv(OUT + '/Table_exploratory_residual_events.csv', index=False)
print('RESIDUAL TEST: event-station pairs, number at or above the 95th percentile, and the highest percentile, per model')
print(RES.groupby('model').null_percentile.agg(n='size', above=lambda x: int((x >= 0.95).sum()), highest='max').round(3).to_string())
print(pd.DataFrame(resE).sort_values('null_percentile', ascending=False).head(3)[['station', 'event', 'M', 'null_percentile']].round(3).to_string())
rise = []; sens = []
for k, floor in SETTINGS:
    E = describe(H, k, floor); E['rid'] = np.arange(len(E))
    for s in ST:
        P = CV[s]; pos = {t: i for i, t in enumerate(P['times'])}; ref = {m: (P[m] - XL[s][:, None]) / SC[s][:, None] for m in ALLM[1:] + ['Ensemble']}
        for r in E[E.station == s].itertuples():
            for h in (1, 6, 24):
                o = r.tpk - pd.Timedelta(hours=h)
                if o not in pos: continue
                i = pos[o]; rr = r.peak - r.base
                for m in ALLM + ['Ensemble']:
                    row = dict(k=k, floor=floor, station=s, rid=r.rid, h=h, model=m.replace('_', '-'), share_total=(P[m][i, h - 1] - r.base) / rr, share_persistence=(XL[s][i] - r.base) / rr)
                    if m != 'Persistence': g = ref[m][i, h - 1]; row['pct_signed'] = float((ref[m][:, h - 1] < g).mean()); row['learned_positive'] = bool(g > 0)
                    rise.append(row)
RISE = pd.DataFrame(rise); RISE['share_learned'] = RISE.share_total - RISE.share_persistence; RISE.to_csv(OUT + '/Table_rise_shares_by_model.csv', index=False)
M = RISE[(RISE.k == 5) & (RISE.floor == 1)]
print('RISES, main setting: median and mean share forecast, mean learned share, by model and hours before the peak; n per h', M[M.model == 'HC'].groupby('h').size().to_dict())
print(M.groupby(['model', 'h']).agg(med_total=('share_total', 'median'), mean_total=('share_total', 'mean'), mean_learned=('share_learned', 'mean'), learned_pos=('learned_positive', 'mean'), med_pct=('pct_signed', 'median')).round(3).unstack('h').to_string())
print('persistence share: mean', M[M.model == 'HC'].groupby('h').share_persistence.mean().round(3).to_dict(), 'median', M[M.model == 'HC'].groupby('h').share_persistence.median().round(3).to_dict())
for h in (1, 6, 24):
    x = M[(M.model == 'Ensemble') & (M.h == h)]; print(f'ensemble h={h}: n={len(x)} learned>0 in {int(x.learned_positive.sum())}; IQR of share {x.share_total.quantile(.25):.3f}–{x.share_total.quantile(.75):.3f}; KS of percentiles vs uniform p={stats.kstest(x.pct_signed, "uniform").pvalue:.4f}')
print('SENSITIVITY: median share forecast by setting (rows k,floor; cols model at 1 h and 24 h)')
print(RISE[RISE.h.isin([1, 24]) & RISE.model.isin(['SNN', 'KAN', 'HC', 'HC-KAN', 'Ensemble'])].groupby(['k', 'floor', 'model', 'h']).share_total.median().round(3).unstack(['model', 'h']).to_string())
# signed lag attributions of the KAN and hyper-connection forecasters before the peaks (main setting)
E = describe(H, 5, 1); E['rid'] = np.arange(len(E)); dec = []; IGr = {}
for nm in ['KAN', 'HC']:
    for s in ST:
        P = CV[s]; pos = {t: i for i, t in enumerate(P['times'])}
        for k in range(K5):
            Xf, te = FOLD[(s, k)]; m = load_model(nm, f'cv{k}', s)
            for h in (1, 6, 24):
                sel = [(r, pos[r.tpk - pd.Timedelta(hours=h)]) for r in E[E.station == s].itertuples() if (r.tpk - pd.Timedelta(hours=h)) in pos and te[pos[r.tpk - pd.Timedelta(hours=h)]]]
                if not sel: continue
                ii = np.array([i for _, i in sel]); att, gb, gx = ig_signed(m, Xf[ii], h); att = att[:, :, 0]
                for j, (r, i) in enumerate(sel):
                    f = SC[s][i] / (r.peak - r.base); fc = XL[s][i] + SC[s][i] * gx[j, h - 1]
                    dec.append(dict(model=nm, station=s, rid=r.rid, h=h, check_forecast=abs(fc - P[nm][i, h - 1]), share_calendar_level=f * gb[j, h - 1], share_l1_6=f * att[j, 65:71].sum(), share_l7_24=f * att[j, 47:65].sum(), share_l25_71=f * att[j, 0:47].sum(),
                                    resid=abs(gx[j, h - 1] - gb[j, h - 1] - att[j].sum())))
                    IGr.setdefault(f'{nm}|{h}', []).append(att[j, :72] * f)
DEC = pd.DataFrame(dec); DEC.to_csv(OUT + '/Table_rise_lag_attribution.csv', index=False); np.savez(OUT + '/xai_rise_ig_families.npz', **{k: np.array(v) for k, v in IGr.items()})
print('fold models reproduce the stored forecasts: max abs diff (Bq m-3)', float(DEC.check_forecast.max()), '| completeness residual max', float(DEC.resid.max()), '| n', DEC.groupby(['model', 'h']).size().to_dict())
print(DEC.groupby(['model', 'h'])[['share_calendar_level', 'share_l1_6', 'share_l7_24', 'share_l25_71']].mean().round(3).to_string())
print('ANALYSIS FINISHED')

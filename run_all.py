"""Single entry point for every experiment of the framework.

    python run_all.py preprocess --workbooks DIR --catalogue DEPREMLER.txt --out OUT [--hampel window|legacy|none]
    python run_all.py holdout    --hourly OUT/radon_hourly_window.csv --out OUT [--split cal|legacy]
    python run_all.py cv         --hourly ... --out OUT
    python run_all.py rolling    --hourly ... --out OUT
    python run_all.py ablation   --hourly ... --out OUT
    python run_all.py tests      --out OUT
    python run_all.py rises      --hourly ... --catalogue OUT/earthquake_catalogue_parsed.csv --out OUT
    python run_all.py hampel     --workbooks DIR --out OUT          (none / legacy / window comparison)
    python run_all.py hc_ablation --hourly ... --out OUT
    python run_all.py fusion     --hourly ... --out OUT

All paths are explicit arguments; nothing is read from environment variables or hidden folders.
"""
import argparse, os, json
import numpy as np, pandas as pd, torch
from radonfw import config as C, preprocess as pp, data as D, training as T, conformal as CF, stats as S, rises as R
from radonfw.representation import prep

torch.set_num_threads(2)


def _save(df, out, name):
    os.makedirs(out, exist_ok=True); df.to_csv(os.path.join(out, name), index=False); print(df.round(4).to_string())


def forecasts(d, seeds, models=None, variant='F'):
    """Forecasts of every reference and learned model for all origins of d (mean over seeds for neural models)."""
    models = models or (['Ridge'] + C.NEURAL)
    P = {'Persistence': T.persistence(d), 'SNaive24': T.seasonal_naive(d, 24), 'SNaive48': T.seasonal_naive(d, 48),
         'AR24': T.fit_ar(d, 24), 'AR72': T.fit_ar(d, 72)}
    info = {}
    for nm in models:
        if nm == 'Ridge':
            P[nm], info[nm] = T.fit_ridge(d, variant)
        else:
            runs = [T.train_torch(nm, d, seed=s, variant=variant) for s in seeds]
            P[nm] = np.mean([r[0] for r in runs], 0); info[nm] = [r[1] for r in runs]
    if all(f in P for f in C.FAMILIES):
        P['Ensemble'] = np.mean([P[f] for f in C.FAMILIES], 0)
    return P, info


def conformal_table(d, P, station, names):
    rows = []; _, _, _, meta = prep(d); scale = meta['scale']
    for nm in names:
        for variant in ('scale-adaptive', 'global'):
            for alpha in (0.10, 0.01):
                lo, hi = CF.intervals(d['Y'], P[nm], scale, d['ca'], d['te'], alpha, variant)
                m = CF.interval_metrics(d['Y'][d['te']], lo, hi, alpha)
                rows.append(dict(station=station, model=nm, variant=variant, nominal=1 - alpha,
                                 PICP=m['PICP'].mean(), PICP_h1=m['PICP'][0], PICP_h24=m['PICP'][23], miss_rate=m['miss_rate'].mean(),
                                 MPIW=m['MPIW'].mean(), MPIW_h1=m['MPIW'][0], MPIW_h24=m['MPIW'][23], NMPIW=m['NMPIW'].mean(),
                                 Winkler=m['Winkler'].mean()))
    return rows


def cmd_holdout(a):
    H = pd.read_csv(a.hourly, index_col=0, parse_dates=True); acc, conf = [], []
    for s in C.STATIONS:
        d = D.chrono_split(D.windows(H[s]), C.SPLIT_CAL if a.split == 'cal' else C.SPLIT_LEGACY)
        P, info = forecasts(d, C.SEEDS_HOLDOUT)
        for nm, p in P.items():
            for part in ('va', 'te'):
                acc.append(dict(station=s, model=nm, set=part, n=int(d[part].sum()), **T.scores(d['Y'], p, d[part], P['Persistence'])))
        conf += conformal_table(d, P, s, ['Persistence', 'SNaive24', 'Ridge', 'MLP'] + C.FAMILIES + ['Ensemble'])
        np.savez_compressed(f'{a.out}/pred_holdout_{s}.npz', Y=d['Y'], t=d['times'].values.astype('datetime64[ns]').astype(np.int64),
                            tr=d['tr'], va=d['va'], ca=d['ca'], te=d['te'], **{k.replace('-', '_'): v for k, v in P.items()})
    _save(pd.DataFrame(acc), a.out, f'holdout_scores_{a.split}.csv'); _save(pd.DataFrame(conf), a.out, f'holdout_conformal_{a.split}.csv')


def _folds(a, gen):
    H = pd.read_csv(a.hourly, index_col=0, parse_dates=True); rows = []
    for s in C.STATIONS:
        base = D.windows(H[s]); OOF = {}
        for d in gen(base):
            P, _ = forecasts(d, (0,))
            for nm, p in P.items():
                OOF.setdefault(nm, np.full_like(base['Y'], np.nan)); OOF[nm][d['te']] = p[d['te']]
                rows.append(dict(station=s, fold=d['fold'], model=nm, **T.scores(d['Y'], p, d['te'], P['Persistence'])))
        np.savez_compressed(f'{a.out}/pred_{a.cmd}_{s}.npz', Y=base['Y'], t=base['times'].values.astype('datetime64[ns]').astype(np.int64),
                            **{k.replace('-', '_'): v for k, v in OOF.items()})
    _save(pd.DataFrame(rows), a.out, f'{a.cmd}_fold_scores.csv')


def cmd_ablation(a):
    H = pd.read_csv(a.hourly, index_col=0, parse_dates=True); rows = []
    for s in C.STATIONS:
        d = D.chrono_split(D.windows(H[s]))
        for v in 'ABCDEF':
            for nm in ('Ridge', 'MLP', 'KAN'):
                if nm == 'Ridge': p, _ = T.fit_ridge(d, v); seeds = [p]
                else: seeds = [T.train_torch(nm, d, seed=k, variant=v)[0] for k in C.SEEDS_HOLDOUT]
                p = np.mean(seeds, 0)
                rows.append(dict(station=s, variant=v, model=nm, val_R2=T.scores(d['Y'], p, d['va'])['R2_mean'],
                                 test_R2=T.scores(d['Y'], p, d['te'])['R2_mean']))
    _save(pd.DataFrame(rows), a.out, 'ablation_representation.csv')


def cmd_tests(a):
    """DM tests (h-1 lags, HLN correction, Holm; truncated uniform window as primary, Bartlett-weighted
    Newey-West as sensitivity, non-positive variances flagged), block bootstrap with paired
    differences against persistence and against the ensemble, Ljung-Box tests of the 1-h and 24-h residuals."""
    dmp, dmf, dme, boot, lb = [], [], [], [], []
    learned = ['SNaive24', 'AR24', 'Ridge', 'MLP', 'LSTM'] + [f.replace('-', '_') for f in C.FAMILIES] + ['Ensemble']
    fam = [f.replace('-', '_') for f in C.FAMILIES]
    for s in C.STATIONS:
        z = dict(np.load(f'{a.out}/pred_holdout_{s}.npz')); te = z['te']; Y = z['Y'][te]; P = {k: z[k][te] for k in z if k not in ('Y', 't', 'tr', 'va', 'ca', 'te')}
        for h in (1, 6, 24):
            e = lambda m: Y[:, h - 1] - P[m][:, h - 1]
            for m in learned:
                st, p, bad = S.dm_test(e('Persistence'), e(m), h); sb, pb, _ = S.dm_test(e('Persistence'), e(m), h, 'bartlett')
                dmp.append(dict(station=s, model=m, h=h, DM=st, p=p, var_nonpositive=bad, DM_bartlett=sb, p_bartlett=pb))
            for i, f1 in enumerate(fam):
                for f2 in fam[i + 1:]:
                    st, p, bad = S.dm_test(e(f1), e(f2), h); dmf.append(dict(station=s, first=f1, second=f2, h=h, DM=st, p=p))
            for m in ('Persistence', 'SNaive24', 'Ridge', 'MLP', 'KAN'):
                st, p, bad = S.dm_test(e(m), e('Ensemble'), h); dme.append(dict(station=s, reference=m, h=h, DM=st, p=p))
        ci, diff = S.block_boot(Y, {k: P[k] for k in ['Persistence'] + learned})
        _, diff_e = S.block_boot(Y, {k: P[k] for k in ['Ensemble', 'Ridge', 'MLP', 'KAN']})
        for k, (lo, hi) in ci.items(): boot.append(dict(station=s, model=k, kind='R2', lo=lo, hi=hi))
        for k, (lo, hi) in {**diff, **diff_e}.items(): boot.append(dict(station=s, model=k, kind='paired difference', lo=lo, hi=hi))
        t = pd.to_datetime(z['t'][te])
        for m in ('Persistence', 'Ridge', 'Ensemble'):
            for h in (1, 24):
                r = pd.Series(Y[:, h - 1] - P[m][:, h - 1], t).asfreq('h')
                runs = r.notna().astype(int).groupby(r.isna().cumsum()).cumsum(); seg_end = runs.idxmax()
                seg = r.loc[seg_end - pd.Timedelta(hours=int(runs.max()) - 1):seg_end].values
                q = S.ljung_box(seg); lb.append(dict(station=s, model=m, h=h, n=len(seg), acf1=S.acf(seg, 1)[1],
                                                     Q24=q[24][0], p24=q[24][1], Q168=q[168][0], p168=q[168][1]))
    dmp, dmf, dme = map(pd.DataFrame, (dmp, dmf, dme))
    for df in (dmp, dmf, dme): df['p_holm'] = S.holm(df.p.values)
    _save(dmp, a.out, 'dm_vs_persistence.csv'); _save(dmf, a.out, 'dm_family_pairs.csv'); _save(dme, a.out, 'dm_ensemble.csv')
    _save(pd.DataFrame(boot), a.out, 'bootstrap_holdout.csv'); _save(pd.DataFrame(lb), a.out, 'ljung_box_residuals.csv')


def cmd_rises(a):
    H = pd.read_csv(a.hourly, index_col=0, parse_dates=True); eq = pd.read_csv(a.catalogue, parse_dates=['dt'])
    big = pd.DatetimeIndex(eq[eq.M >= 4.5].dt.sort_values()); rows = []
    for k, floor in C.RISE_SETTINGS:
        E = R.describe(H, k, floor)
        if (k, floor) == (5, 1): E.to_csv(f'{a.out}/abrupt_rises.csv', index=False)
        cnt = E.station.value_counts().reindex(C.STATIONS).fillna(0).astype(int)
        rows.append(dict(k=k, floor=floor, **cnt.to_dict(), total=len(E), ratio_med=E.ratio.median(), decay_med=E.decay_h.median(),
                         rayleigh_p=R.rayleigh(E.onset_hour)[1], **R.shift_test(E, H, big, k=k, floor=floor)))
    _save(pd.DataFrame(rows), a.out, 'abrupt_rise_sensitivity.csv')


def cmd_hampel(a):
    merged = pp.read_workbooks(a.workbooks); rows = []
    for mode in ('none', 'legacy', 'window'):
        H, cnt = pp.hourly(merged, mode=mode, return_counts=True); H.to_csv(f'{a.out}/radon_hourly_{mode}.csv')
        E = R.describe(H)
        for s in C.STATIONS:
            rows.append(dict(hampel=mode, station=s, replaced=cnt.get(s, 0), rises=int((E.station == s).sum())))
        E.to_csv(f'{a.out}/abrupt_rises_{mode}.csv', index=False)
    _save(pd.DataFrame(rows), a.out, 'hampel_sensitivity.csv')


def cmd_preprocess(a):
    os.makedirs(a.out, exist_ok=True); merged = pp.read_workbooks(a.workbooks); merged.to_csv(f'{a.out}/radon_15min_merged.csv', index=False)
    H, cnt = pp.hourly(merged, mode=a.hampel, return_counts=True); H.to_csv(f'{a.out}/radon_hourly_{a.hampel}.csv'); print('replaced', cnt)
    if a.catalogue: pp.parse_catalogue(a.catalogue).to_csv(f'{a.out}/earthquake_catalogue_parsed.csv', index=False)


def _static(m):
    """Static hyper-connections: dynamic scales fixed at zero (parameter count unchanged)."""
    for b in m.blocks:
        with torch.no_grad(): b.s_a.zero_(); b.s_b.zero_()
        b.s_a.requires_grad_(False); b.s_b.requires_grad_(False)
    return m


def cmd_hc_ablation(a):
    """Hyper-connection design ablation: residual (n = 1, static), static n = 4, dynamic n = 2, 4, 8."""
    from radonfw import models as Mo
    H = pd.read_csv(a.hourly, index_col=0, parse_dates=True); rows = []; orig = Mo.build
    for label, n, static in [('Residual (n = 1, static)', 1, True), ('Static HC (n = 4)', 4, True),
                             ('Dynamic HC (n = 2)', 2, False), ('Dynamic HC (n = 4)', 4, False), ('Dynamic HC (n = 8)', 8, False)]:
        def b(name, din, L=72, n_extra=6, n=n, static=static):
            m = Mo.HyperNet(din, 24, d=128, n=n, depth=4, block='ffn'); return _static(m) if static else m
        T.build = b
        for s in C.STATIONS:
            d = D.chrono_split(D.windows(H[s]))
            for seed in C.SEEDS_HOLDOUT:
                p, info, _ = T.train_torch('HC', d, seed=seed)
                rows.append(dict(variant=label, station=s, seed=seed, params=info['params'],
                                 val_R2=T.scores(d['Y'], p, d['va'])['R2_mean'], test_R2=T.scores(d['Y'], p, d['te'])['R2_mean']))
    T.build = orig
    _save(pd.DataFrame(rows), a.out, 'ablation_hyperconnections.csv')


def cmd_dmsize(a):
    """Size of the DM statistic under an MA(h-1) null for the uniform and Bartlett kernels (synthetic)."""
    rows = [dict(h=h, kernel=k, rejection=r, nonpositive=b) for h in (1, 6, 24) for k, (r, b) in S.dm_size(h).items()]
    _save(pd.DataFrame(rows), a.out, 'dm_size_synthetic.csv')


def cmd_fusion(a):
    """Multi-station ridge: adds, for each other station, its last 24 hourly values relative to its current value,
    its current value (scaled with that station's training mean and SD) and an availability indicator."""
    H = pd.read_csv(a.hourly, index_col=0, parse_dates=True); rows = []
    for s in C.STATIONS:
        d = D.chrono_split(D.windows(H[s])); base_p, _ = T.fit_ridge(d)
        Xf, Tg, inv, meta = prep(d); extra = []
        for o in C.STATIONS:
            if o == s: continue
            v = H[o].reindex(H.index).values; pos = H.index.get_indexer(d['times'])
            win = np.stack([v[pos - 23 + j] for j in range(24)], 1); tr_vals = v[pos[d['tr']]]
            mu, sd = np.nanmean(tr_vals), np.nanstd(tr_vals); win = (win - mu) / sd
            ok = ~np.isnan(win).any(1); cur = win[:, -1:]
            f = np.concatenate([win - cur, cur, ok[:, None].astype(float)], 1); f[~ok] = 0; f[~ok, -1] = 0; extra.append(f)
        Xa = np.concatenate([Xf] + extra, 1).astype(np.float32); best = None
        from sklearn.linear_model import Ridge
        for al in (0.1, 1, 10, 100, 1000):
            r = Ridge(alpha=al).fit(Xa[d['tr']], Tg[d['tr']]); vv = np.mean((r.predict(Xa[d['va']]) - Tg[d['va']]) ** 2)
            if best is None or vv < best[0]: best = (vv, r)
        p = inv(best[1].predict(Xa))
        rows.append(dict(station=s, univariate=T.scores(d['Y'], base_p, d['va'])['R2_mean'], fused=T.scores(d['Y'], p, d['va'])['R2_mean']))
    df = pd.DataFrame(rows); df['difference'] = df.fused - df.univariate; _save(df, a.out, 'fusion_ridge.csv')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--hourly'); ap.add_argument('--catalogue')
    ap.add_argument('--workbooks'); ap.add_argument('--out', required=True); ap.add_argument('--hampel', default='window')
    ap.add_argument('--split', default='cal'); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    {'preprocess': cmd_preprocess, 'holdout': cmd_holdout, 'cv': lambda a: _folds(a, D.blocked_folds),
     'rolling': lambda a: _folds(a, D.rolling_origin_folds), 'ablation': cmd_ablation, 'tests': cmd_tests,
     'rises': cmd_rises, 'hampel': cmd_hampel, 'hc_ablation': cmd_hc_ablation, 'fusion': cmd_fusion, 'dmsize': cmd_dmsize}[a.cmd](a)

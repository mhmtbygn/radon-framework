"""Accuracy of all forecasters and of the family ensemble, Diebold-Mariano tests and block-bootstrap intervals.

Usage: python rf_framework_tests.py PRED_DIR OUT_DIR

PRED_DIR holds the forecast files written by rf_exp_holdout.py and rf_exp_cv.py:
pred_holdout_<station>.npz (mean forecast of three seeds on the hold-out test) and pred_cv<fold>_<station>.npz
(out-of-fold forecasts), each with the targets Y and one array per model, in Bq m-3.
The family ensemble is the equal-weight mean of the SNN, KAN, HC and HC-KAN forecasts.

Outputs (CSV): Table_accuracy_with_ensemble, Table_DM_vs_persistence, Table_DM_family_pairs, Table_bootstrap_CI_holdout_all.
"""
import sys
import numpy as np
import pandas as pd
from scipy import stats

ST = ['Gezin', 'Kosebayir', 'Sivrice', 'Sogukpinar']
FAM = ['SNN', 'KAN', 'HC', 'HC_KAN']
MODELS = ['Persistence', 'Ridge', 'MLP', 'LSTM'] + FAM
HS = (1, 6, 24)


def r2cols(Y, P):
    """Coefficient of determination per horizon."""
    return 1 - np.sum((Y - P) ** 2, 0) / np.sum((Y - Y.mean(0)) ** 2, 0)


def dm_test(e1, e2, h):
    """Diebold-Mariano test of equal squared error with the Harvey-Leybourne-Newbold correction.

    A positive statistic means that the second forecast has the lower squared error."""
    d = e1 ** 2 - e2 ** 2
    T = len(d)
    dbar = d.mean()
    gam = [np.sum((d[k:] - dbar) * (d[:T - k] - dbar)) / T for k in range(h)]
    var = (gam[0] + 2 * sum(gam[1:])) / T
    if var <= 0:
        var = gam[0] / T
    stat = dbar / np.sqrt(var) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return stat, 2 * stats.t.sf(abs(stat), df=T - 1)


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    m = len(p)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m)
    out[o] = adj
    return out


def block_boot_r2(Y, P, block=168, B=1000, seed=0):
    """95% moving-block bootstrap interval of the mean R2 over horizons."""
    rng = np.random.default_rng(seed)
    n = len(Y)
    nb = int(np.ceil(n / block))
    out = []
    for _ in range(B):
        st = rng.integers(0, n - block + 1, nb)
        idx = np.concatenate([np.arange(s_, s_ + block) for s_ in st])[:n]
        y = Y[idx]
        p = P[idx]
        out.append(np.mean(1 - np.sum((y - p) ** 2, 0) / np.sum((y - y.mean(0)) ** 2, 0)))
    return np.percentile(out, [2.5, 97.5])


def load(pred_dir, s):
    ho = dict(np.load(f'{pred_dir}/pred_holdout_{s}.npz', allow_pickle=True))
    folds = [np.load(f'{pred_dir}/pred_cv{k}_{s}.npz', allow_pickle=True) for k in range(5)]
    cv = {k: np.concatenate([f[k] for f in folds]) for k in ['Y'] + MODELS}
    for d in (ho, cv):
        d['ENS'] = np.mean([d[m] for m in FAM], 0)
    return ho, cv


def main(pred_dir, out):
    acc, dmp, dmf, boot = [], [], [], []
    for s in ST:
        ho, cv = load(pred_dir, s)
        Yh, Yc = ho['Y'], cv['Y']
        mse_p = np.mean((Yc - cv['Persistence']) ** 2, 0)
        for m in MODELS + ['ENS']:
            rc = r2cols(Yc, cv[m])
            acc.append(dict(station=s, model=m, test_R2=r2cols(Yh, ho[m]).mean(), cv_R2=rc.mean(), cv_R2_h1=rc[0], cv_R2_h24=rc[23],
                            cv_skill=np.mean(1 - np.mean((Yc - cv[m]) ** 2, 0) / mse_p)))
        for m in MODELS:
            lo, hi = block_boot_r2(Yh, ho[m])
            boot.append(dict(station=s, model=m.replace('_', '-'), R2_mean=r2cols(Yh, ho[m]).mean(), lo=lo, hi=hi))
        for m in MODELS[1:]:
            for h in HS:
                st_, p = dm_test(Yh[:, h - 1] - ho['Persistence'][:, h - 1], Yh[:, h - 1] - ho[m][:, h - 1], h)
                dmp.append(dict(station=s, model=m.replace('_', '-'), h=h, DM=st_, p=p))
        for i, a in enumerate(FAM):
            for b in FAM[i + 1:]:
                for h in HS:
                    st_, p = dm_test(Yh[:, h - 1] - ho[a][:, h - 1], Yh[:, h - 1] - ho[b][:, h - 1], h)
                    dmf.append(dict(station=s, first=a.replace('_', '-'), second=b.replace('_', '-'), h=h, DM=st_, p=p))
    acc, dmp, dmf, boot = map(pd.DataFrame, (acc, dmp, dmf, boot))
    dmp['p_holm'] = holm(dmp.p)
    dmf['p_holm'] = holm(dmf.p)
    acc.to_csv(f'{out}/Table_accuracy_with_ensemble.csv', index=False)
    dmp.to_csv(f'{out}/Table_DM_vs_persistence.csv', index=False)
    dmf.to_csv(f'{out}/Table_DM_family_pairs.csv', index=False)
    boot.to_csv(f'{out}/Table_bootstrap_CI_holdout_all.csv', index=False)
    print('learned models significantly better than persistence (Holm p < 0.05), of 12 tests each:')
    print(dmp[(dmp.p_holm < 0.05) & (dmp.DM > 0)].groupby('model').size().to_string())
    print('significant family pairs:', int((dmf.p_holm < 0.05).sum()), 'of', len(dmf))
    print(acc.groupby('model')[['test_R2', 'cv_R2', 'cv_skill']].mean().round(4).to_string())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])

"""Retrains the four forecaster families of the framework and stores what the calibration,
explanation and rise analyses need (Sections 4.2, 4.3, 4.6 and 4.7).

Hold-out protocol: seeds 0-2 per family and station; the mean forecast for every window
(training, validation and test) and the seed-0 weights are stored. Cross-validation: the
seed-0 weights of the KAN and hyper-connection forecasters of every fold are stored.

Usage: python rf_framework_models.py hourly.csv outdir part     (part: snn | rest | cv)
"""
import os, sys, time, numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
HERE = os.path.dirname(os.path.abspath(__file__))
for f in ['rf_data.py', 'rf_models.py', 'rf_train.py', 'rf_train_local.py']:
    exec(open(os.path.join(HERE, f)).read())
torch.set_num_threads(1)
STATIONS = ['Gezin', 'Kosebayir', 'Sivrice', 'Sogukpinar']
hourly, out, part = sys.argv[1:4]
os.makedirs(out + '/models', exist_ok=True)
H = pd.read_csv(hourly, index_col=0, parse_dates=True)
t00 = time.time()
if part in ('snn', 'rest'):
    fams = ['SNN'] if part == 'snn' else ['KAN', 'HC', 'HC-KAN']
    for s in STATIONS:
        d = split_station(H[s]); Xf, T, last, ls, mu, sd = prep(d)
        if part == 'rest':
            np.savez_compressed(f'{out}/holdout_windows_{s}.npz', Y=d['Y'].astype(np.float32), X_last=d['X'][:, -1].astype(np.float32),
                                scale=(ls[:, 0] * sd).astype(np.float32), tr=d['tr'], va=d['va'], te=d['te'],
                                times=d['times'].values.astype('datetime64[ns]').astype(np.int64))
        for nm in fams:
            P = []
            for seed in (0, 1, 2):
                p, inf, m = train_torch(nm, d, seed=seed, max_epochs=60, patience=10 if nm == 'SNN' else 8, return_model=True)
                P.append(p)
                if seed == 0: torch.save(m.state_dict(), f'{out}/models/{nm}_holdout_seed0_{s}.pt')
            np.save(f'{out}/holdout_pred_{nm}_{s}.npy', np.mean(P, 0).astype(np.float32))
            print(part, s, nm, 'done', round(time.time() - t00), 's', flush=True)
if part == 'cv':
    K = 5
    for s in STATIONS:
        base = split_station(H[s]); n = len(base['t']); tt = base['times']; purge = pd.Timedelta(hours=L + HZ)
        edges = np.linspace(0, n, K + 1).astype(int)
        for k in range(K):
            te = np.zeros(n, bool); te[edges[k]:edges[k + 1]] = True
            t0, t1 = tt[edges[k]], tt[edges[k + 1] - 1]
            trall = (~te) & ((tt < t0 - purge) | (tt > t1 + purge))
            idx = np.where(trall)[0]; cut = idx[int(0.85 * len(idx))]
            va = trall & (tt >= tt[cut]); tr = trall & (tt < tt[cut] - purge)
            d = dict(base); d.update(tr=tr, va=va, te=te)
            for nm in ['KAN', 'HC']:
                p, inf, m = train_torch(nm, d, seed=0, max_epochs=60, patience=8, return_model=True)
                torch.save(m.state_dict(), f'{out}/models/{nm}_cv{k}_{s}.pt')
            print('cv', s, k, 'done', round(time.time() - t00), 's', flush=True)
print(part, 'FINISHED', round(time.time() - t00), 's', flush=True)

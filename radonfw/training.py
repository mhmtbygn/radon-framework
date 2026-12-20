"""Training of the neural forecasters, ridge regression and the training-free and autoregressive references."""
import time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.linear_model import Ridge, LinearRegression
from .config import TRAIN, L, HZ
from .models import build, zero_output_layer
from .representation import prep


def _mse_sum(m, X, T, bs=2048):
    return sum(F.mse_loss(m(X[i:i + bs]), T[i:i + bs], reduction='sum').item() for i in range(0, len(X), bs)) / T.numel()


def train_torch(name, d, seed=0, variant='F', zero_init=False, return_model=False, verbose=False):
    """AdamW, ReduceLROnPlateau on the validation loss, early stopping on the validation origins.
    The calibration and test origins are never used here."""
    torch.manual_seed(seed); np.random.seed(seed)
    Xf, T, inv, meta = prep(d, variant)
    tr, va = d['tr'], d['va']
    Xt, Tt = torch.from_numpy(Xf[tr]), torch.from_numpy(T[tr]); Xv, Tv = torch.from_numpy(Xf[va]), torch.from_numpy(T[va])
    m = build(name, Xf.shape[1], L=L, n_extra=meta['n_extra'])
    if zero_init: zero_output_layer(m)
    opt = torch.optim.AdamW(m.parameters(), lr=TRAIN['lr'], weight_decay=TRAIN['wd'])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    patience = TRAIN['patience_snn'] if name == 'SNN' else TRAIN['patience']
    best, best_state, bad, hist, t0 = np.inf, None, 0, [], time.time()
    for ep in range(TRAIN['max_epochs']):
        m.train(); perm = torch.randperm(len(Xt)); tl = 0.0
        for i in range(0, len(Xt), TRAIN['bs']):
            b = perm[i:i + TRAIN['bs']]; opt.zero_grad(); loss = F.mse_loss(m(Xt[b]), Tt[b]); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), TRAIN['clip']); opt.step(); tl += loss.item() * len(b)
        m.eval()
        with torch.no_grad(): vl = _mse_sum(m, Xv, Tv)
        sched.step(vl); hist.append((ep, tl / len(Xt), vl))
        if verbose: print(name, ep, round(tl / len(Xt), 5), round(vl, 5))
        if vl < best - 1e-6: best, best_state, bad = vl, {k: v.clone() for k, v in m.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    m.load_state_dict(best_state); m.eval()
    with torch.no_grad(): G = np.concatenate([m(torch.from_numpy(Xf[i:i + 2048])).numpy() for i in range(0, len(Xf), 2048)])
    info = dict(epochs=len(hist), best_val_mse=best, train_s=time.time() - t0, params=sum(p.numel() for p in m.parameters()))
    return (inv(G), info, m) if return_model else (inv(G), info, None)


def fit_ridge(d, variant='F', alphas=(0.1, 1, 10, 100, 1000)):
    Xf, T, inv, meta = prep(d, variant); tr, va = d['tr'], d['va']; best = None
    for a in alphas:
        r = Ridge(alpha=a).fit(Xf[tr], T[tr]); v = np.mean((r.predict(Xf[va]) - T[va]) ** 2)
        if best is None or v < best[0]: best = (v, a, r)
    return inv(best[2].predict(Xf)), dict(alpha=best[1], best_val_mse=best[0])


def persistence(d):
    return np.repeat(d['X'][:, -1:], HZ, 1)


def seasonal_naive(d, period=24):
    """x_hat(t+h) = x(t+h-period) for h <= period, repeated with the period beyond it (needs L >= period)."""
    X = d['X']; P = np.empty((len(X), HZ))
    for h in range(1, HZ + 1):
        lag = period - ((h - 1) % period)            # x(t + h - period*ceil(h/period))
        P[:, h - 1] = X[:, -lag]
    return P


def fit_ar(d, p=24):
    """Direct AR(p) reference: one least-squares regression per horizon of x(t+h) on x(t), ..., x(t-p+1)
    and an intercept, fitted on the training origins (no calendar terms, no scaling)."""
    X = d['X'][:, -p:]; tr = d['tr']; P = np.empty((len(X), HZ))
    for h in range(HZ):
        r = LinearRegression().fit(X[tr], d['Y'][tr, h]); P[:, h] = r.predict(X)
    return P


def r2_cols(Y, P):
    return 1 - np.sum((Y - P) ** 2, 0) / np.sum((Y - Y.mean(0)) ** 2, 0)


def scores(Y, P, mask, Pp=None):
    y, p = Y[mask], P[mask]; r2 = r2_cols(y, p)
    out = {f'R2_h{h}': float(r2[h - 1]) for h in (1, 3, 6, 12, 24)}
    out['R2_mean'] = float(r2.mean())
    out['RMSE'] = float(np.sqrt(np.mean((y - p) ** 2))); out['MAE'] = float(np.mean(np.abs(y - p)))
    out['RMSE_h24'] = float(np.sqrt(np.mean((y[:, 23] - p[:, 23]) ** 2))); out['MAE_h24'] = float(np.mean(np.abs(y[:, 23] - p[:, 23])))
    if Pp is not None:
        mp = np.mean((y - Pp[mask]) ** 2, 0); out['skill'] = float(np.mean(1 - np.mean((y - p) ** 2, 0) / mp))
    return out

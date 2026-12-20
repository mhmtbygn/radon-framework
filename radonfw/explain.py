"""Explanation layer: integrated gradients with the persistence input as baseline, grouped permutation
importance and family probes (linear-surrogate fidelity, firing rates over all test windows)."""
import numpy as np
import torch

GROUPS = {'Lags 1-6 h': list(range(65, 71)), 'Lags 7-24 h': list(range(47, 65)), 'Lags 25-48 h': list(range(23, 47)),
          'Lags 49-71 h': list(range(0, 23)), 'Level': [72], 'Local scale': [73], 'Hour of day': [74, 75], 'Day of year': [76, 77]}


def fwd(m, Xf, bs=4096):
    with torch.no_grad():
        return np.concatenate([m(torch.from_numpy(Xf[i:i + bs])).numpy() for i in range(0, len(Xf), bs)])


def ig_signed(m, X, h=None, steps=32):
    """Integrated gradients (midpoint rule). The baseline sets the 72 relative lags to zero and keeps level,
    log scale and calendar terms; the baseline output g(u') is in general not zero, so the attributions explain
    g(u) - g(u') and not the whole departure from persistence."""
    X = torch.from_numpy(X); base = X.clone(); base[:, :72] = 0.0
    hs = range(24) if h is None else [h - 1]; out = []
    for j in hs:
        tot = torch.zeros_like(X)
        for a in (np.arange(steps) + 0.5) / steps:
            xi = (base + a * (X - base)).requires_grad_(True); g, = torch.autograd.grad(m(xi)[:, j].sum(), xi); tot += g
        out.append(((X - base) * tot / steps).numpy())
    with torch.no_grad(): gb = m(base).numpy(); gx = m(X).numpy()
    return np.stack(out, -1), gb, gx


def permutation_importance(m, Xt, mse_fn, mse_p, n_rep=20, seed=0):
    """Loss of skill when a group of columns is permuted jointly across test windows. Permuting correlated
    lags independently of the other inputs can create inputs that never occur in the record."""
    rng = np.random.default_rng(seed); m0 = mse_fn(fwd(m, Xt)); imp = np.zeros((len(GROUPS), n_rep, 24))
    for gi, cols in enumerate(GROUPS.values()):
        for r in range(n_rep):
            Xp = Xt.copy(); Xp[:, cols] = Xt[rng.permutation(len(Xt))][:, cols]; imp[gi, r] = (mse_fn(fwd(m, Xp)) - m0) / mse_p
    return imp


def linear_fidelity(m, Xtr, Xte):
    A_tr = np.c_[Xtr, np.ones(len(Xtr))]; A_te = np.c_[Xte, np.ones(len(Xte))]
    G_tr, G_te = fwd(m, Xtr), fwd(m, Xte); W = np.linalg.lstsq(A_tr, G_tr, rcond=None)[0]
    r2 = lambda Y, P: float(np.mean(1 - np.sum((Y - P) ** 2, 0) / np.sum((Y - Y.mean(0)) ** 2, 0)))
    return dict(fit=r2(G_tr, A_tr @ W), test=r2(G_te, A_te @ W))


def spike_rates(m, Xt, bs=2000):
    """Mean firing rate of both PLIF layers over all test windows (the version 1 used the first 2,000)."""
    s1s, s2s, n = 0.0, 0.0, 0
    with torch.no_grad():
        for i in range(0, len(Xt), bs):
            s1, s2 = m.spikes(torch.from_numpy(Xt[i:i + bs])); k = len(s1)
            s1s += float(s1.mean()) * k; s2s += float(s2.mean()) * k; n += k
    return s1s / n, s2s / n

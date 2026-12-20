"""Diebold-Mariano test (truncated uniform window as primary, Bartlett-weighted Newey-West as sensitivity), Holm correction, paired block bootstrap
and Ljung-Box tests of forecast residuals."""
import numpy as np
from scipy import stats as st


def nw_variance(d, lags, kernel='bartlett'):
    """Long-run variance of the mean of d with `lags` autocovariances.
    kernel='uniform': truncated rectangular window, weights 1 (Diebold and Mariano 1995; the weights used in the
    version-1 code). kernel='bartlett': weights 1 - k/(lags+1) (Newey and West 1987).
    Returns (variance of the mean, flag); flag is True when the estimate was not positive."""
    T = len(d); e = d - d.mean()
    g = np.array([np.sum(e[k:] * e[:T - k]) / T for k in range(lags + 1)])
    if kernel == 'bartlett':
        w = 1 - np.arange(1, lags + 1) / (lags + 1)
    else:
        w = np.ones(lags)
    lrv = g[0] + 2 * np.sum(w * g[1:])
    return lrv / T, bool(lrv <= 0)


def dm_test(e1, e2, h, kernel='uniform'):
    """DM test of equal squared error with h-1 lags and the Harvey-Leybourne-Newbold correction.
    Positive statistic: the second forecast has the lower squared error. A non-positive variance returns
    NaN and flag=True instead of the silent gamma_0 fallback of the version-1 code."""
    d = e1 ** 2 - e2 ** 2; T = len(d)
    var, bad = nw_variance(d, h - 1, kernel)
    if bad or var <= 0:
        return np.nan, np.nan, True
    stat = d.mean() / np.sqrt(var) * np.sqrt((T + 1 - 2 * h + h * (h - 1) / T) / T)
    return float(stat), float(2 * st.t.sf(abs(stat), df=T - 1)), False


def holm(p):
    p = np.asarray(p, float); ok = ~np.isnan(p); out = np.full(len(p), np.nan)
    q = p[ok]; o = np.argsort(q); m = len(q)
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * q[o])); r = np.empty(m); r[o] = adj; out[ok] = r
    return out


def _r2mean(Y, P):
    return np.mean(1 - np.sum((Y - P) ** 2, 0) / np.sum((Y - Y.mean(0)) ** 2, 0))


def block_boot(Y, Ps, block=168, B=1000, seed=0):
    """Moving-block bootstrap of the mean R2 of each forecast in Ps (dict) and of every paired difference
    with the first entry of Ps. Returns dict name -> (lo, hi) and dict 'name-ref' -> (lo, hi)."""
    rng = np.random.default_rng(seed); n = len(Y); nb = int(np.ceil(n / block)); names = list(Ps)
    R = {k: [] for k in names}
    for _ in range(B):
        s = rng.integers(0, n - block + 1, nb); idx = np.concatenate([np.arange(a, a + block) for a in s])[:n]
        for k in names: R[k].append(_r2mean(Y[idx], Ps[k][idx]))
    R = {k: np.array(v) for k, v in R.items()}
    ci = {k: tuple(np.percentile(v, [2.5, 97.5])) for k, v in R.items()}
    diff = {f'{k}-{names[0]}': tuple(np.percentile(R[k] - R[names[0]], [2.5, 97.5])) for k in names[1:]}
    return ci, diff


def ljung_box(resid, lags=(24, 168)):
    """Ljung-Box Q and p for a residual series (NaN-free, consecutive hours)."""
    x = np.asarray(resid, float); x = x - x.mean(); n = len(x); den = np.sum(x ** 2); out = {}
    for m in lags:
        r = np.array([np.sum(x[k:] * x[:n - k]) / den for k in range(1, m + 1)])
        Q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, m + 1)))
        out[m] = (float(Q), float(st.chi2.sf(Q, m)))
    return out


def acf(x, nlags=48):
    x = np.asarray(x, float) - np.mean(x); den = np.sum(x ** 2)
    return np.array([1.0] + [np.sum(x[k:] * x[:-k]) / den for k in range(1, nlags + 1)])


def dm_size(h, T=3000, R=1000, seed=0, alpha=0.05):
    """Rejection rate of |DM| > z_{1-alpha/2} under an MA(h-1) null loss differential, for both kernels.
    Returns {kernel: (rejection rate, number of non-positive variances)}."""
    from scipy.stats import norm
    rng = np.random.default_rng(seed); zc = norm.ppf(1 - alpha / 2); out = {}
    sims = [np.convolve(rng.normal(size=T + h - 1), np.ones(h), 'valid') for _ in range(R)]
    for k in ('uniform', 'bartlett'):
        rej = bad = 0
        for d in sims:
            v, b = nw_variance(d, h - 1, k)
            if b: bad += 1; continue
            rej += abs(d.mean() / np.sqrt(v)) > zc
        out[k] = (rej / R, bad)
    return out

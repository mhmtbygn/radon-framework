"""Input/target representations. 'F' is the scale-adaptive persistence-anchored representation of the
framework; 'B' is the global anchored representation; A-E decompose the difference between them.

Variant  anchor  local input scale  local target scale  log-scale input
A        no      no                 no                  no
B        yes     no                 no                  no
C        yes     yes                no                  no
D        yes     no                 yes                 no
E        yes     yes                yes                 no
F        yes     yes                yes                 yes   (proposed)
"""
import numpy as np
from .config import EPS_LS

FLAGS = dict(A=(0, 0, 0, 0), B=(1, 0, 0, 0), C=(1, 1, 0, 0), D=(1, 0, 1, 0), E=(1, 1, 1, 0), F=(1, 1, 1, 1))


def prep(d, variant='F', tr_mask=None):
    """Returns Xf (N, L + n_extra), T (N, 24) and a function that maps network outputs back to Bq m-3.
    Training mean and SD come from the training origins only."""
    tr = d['tr'] if tr_mask is None else tr_mask
    anc, s_in, s_tg, lg = FLAGS[variant]
    mu = np.nanmean(d['X'][tr]); sd = np.nanstd(d['X'][tr])
    Xn = ((d['X'] - mu) / sd).astype(np.float32); Yn = ((d['Y'] - mu) / sd).astype(np.float32)
    last = Xn[:, -1:]
    ls = np.maximum(Xn[:, -24:].std(1, keepdims=True), EPS_LS).astype(np.float32)
    if not anc:
        Xf = np.concatenate([Xn, d['cal']], 1); T = Yn
        inv = lambda G: G * sd + mu
    else:
        rel = (Xn - last) / (ls if s_in else 1.0)
        parts = [rel, last] + ([np.log(ls)] if lg else []) + [d['cal']]
        Xf = np.concatenate(parts, 1)
        tscale = ls if s_tg else np.ones_like(ls)
        T = (Yn - last) / tscale
        inv = lambda G, last=last, tscale=tscale: (last + tscale * G) * sd + mu
    meta = dict(mu=float(mu), sd=float(sd), last=last, ls=ls, n_extra=Xf.shape[1] - d['X'].shape[1],
                scale=(ls[:, 0] * sd).astype(np.float64))
    return Xf.astype(np.float32), T.astype(np.float32), inv, meta

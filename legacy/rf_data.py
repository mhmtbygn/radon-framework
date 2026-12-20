
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, time, math, os, json
torch.set_num_threads(2)
L=72; HZ=24
def make_windows(v, idx):
    """v: 1D array with NaN (hourly). Returns X (N,L), Y (N,HZ), origin index positions t (last input index)."""
    ok=~np.isnan(v)
    # run lengths of valid
    c=np.convolve(ok.astype(int), np.ones(L+HZ,dtype=int),'valid')  # c[i]=valid count in v[i:i+L+HZ]
    starts=np.where(c==L+HZ)[0]
    X=np.stack([v[s:s+L] for s in starts]); Y=np.stack([v[s+L:s+L+HZ] for s in starts])
    t=starts+L-1
    return X,Y,t
def calendar(times):
    hr=times.hour.values; doy=times.dayofyear.values
    return np.stack([np.sin(2*np.pi*hr/24),np.cos(2*np.pi*hr/24),np.sin(2*np.pi*doy/365.25),np.cos(2*np.pi*doy/365.25)],1).astype(np.float32)
def split_station(series):
    v=series.values.astype(float); times=series.index
    X,Y,t=make_windows(v,times)
    n=len(t); tt=times[t]
    # chronological split by origin time at 70/85 % of the valid-window count, with a purge of L+HZ hours
    i1=int(0.70*n); i2=int(0.85*n)
    t1=tt[i1]; t2=tt[i2]; purge=pd.Timedelta(hours=L+HZ)
    tr=tt<t1-purge; va=(tt>=t1)&(tt<t2-purge); te=tt>=t2
    return dict(X=X,Y=Y,t=t,times=tt,cal=calendar(tt),tr=tr,va=va,te=te)

"""Station workbooks -> 15-min series -> past-only despiking -> hourly series; earthquake list parser."""
import os, re, glob, unicodedata, datetime as dt
import numpy as np
import pandas as pd
from .config import HAMPEL


def station_of(path):
    n = unicodedata.normalize('NFKD', os.path.basename(path).lower())
    if n.startswith(('gz', 'gez')): return 'Gezin'
    if n.startswith(('siv', 'svr')): return 'Sivrice'
    if n.startswith(('sg', 'sog')): return 'Sogukpinar'
    if n.startswith(('ks', 'kose')): return 'Kosebayir'
    return None


def _as_time(col):
    def f(z):
        if isinstance(z, (pd.Timestamp, dt.datetime)): return pd.Timestamp(z)
        if isinstance(z, str) and re.search(r'\d{1,4}[./-]\d{1,2}[./-]\d{1,4}', z):
            try: return pd.Timestamp(pd.to_datetime(z, dayfirst=True))
            except Exception: return pd.NaT
        return pd.NaT
    return pd.to_datetime(col.map(f))


def read_workbooks(folder):
    """Merge every (date column, value column) pair of the monthly workbooks; month-specific sheets win."""
    recs = []
    for p in sorted(glob.glob(os.path.join(folder, '**', '*.xls'), recursive=True)):
        st = station_of(p)
        if st is None: continue
        x = pd.ExcelFile(p)
        for s in x.sheet_names:
            d = pd.read_excel(p, sheet_name=s, header=None)
            for c in range(d.shape[1] - 1):
                t = _as_time(d.iloc[:, c])
                if t.notna().sum() < 100: continue
                v = pd.to_numeric(d.iloc[:, c + 1], errors='coerce'); m = t.notna() & v.notna()
                if m.sum() > 100:
                    recs.append(pd.DataFrame({'station': st, 'time': t[m].values, 'value': v[m].values, 'colstart': t[m].min()}))
    raw = pd.concat(recs, ignore_index=True); raw['time'] = raw['time'].dt.round('15min')
    return raw.sort_values('colstart').groupby(['station', 'time'], as_index=False).last()[['station', 'time', 'value']]


def window_stats(x, w):
    """Median and MAD (unscaled) of the w readings x[k-w], ..., x[k-1]; NaN unless all w are present."""
    v = x.to_numpy(float); n = len(v)
    med = np.full(n, np.nan); mad = np.full(n, np.nan)
    if n > w:
        a = np.lib.stride_tricks.sliding_window_view(v, w)[:-1]       # a[i] = v[i:i+w] -> target k = i+w
        full = ~np.isnan(a).any(1)
        m = np.full(len(a), np.nan); d = np.full(len(a), np.nan)
        m[full] = np.median(a[full], 1); d[full] = np.median(np.abs(a[full] - m[full, None]), 1)
        med[w:] = m; mad[w:] = d
    return pd.Series(med, x.index), pd.Series(mad, x.index)


def hampel(x, w=HAMPEL['w'], k=HAMPEL['k'], floor=HAMPEL['floor'], mode='window'):
    """Past-only Hampel rule.

    mode='window': median m_k and MAD of the w preceding readings, all w present (standard definition).
    mode='legacy': rolling median of the preceding readings and rolling median of the deviations of each
                   reading from its own rolling median, with at least 4 readings (version-1 code).
    mode='none'  : no replacement.
    A reading is replaced by m_k when |x_k - m_k| > k * max(1.4826 MAD_k, floor)."""
    if mode == 'none':
        return x.copy(), pd.Series(False, x.index)
    if mode == 'window':
        med, mad = window_stats(x, w); mad = mad * 1.4826
    elif mode == 'legacy':
        med = x.shift(1).rolling(w, min_periods=4).median()
        mad = (x.shift(1) - med).abs().rolling(w, min_periods=4).median() * 1.4826
    else:
        raise ValueError(mode)
    out = ((x - med).abs() > k * mad.clip(lower=floor)) & med.notna()
    y = x.copy(); y[out] = med[out]
    return y, out


def hourly(merged, mode='window', return_counts=False):
    H, C = {}, {}
    for s, d in merged.groupby('station'):
        d = d.set_index('time').value
        grid = pd.date_range(d.index.min().floor('D'), d.index.max().ceil('D'), freq='15min', inclusive='left')
        x = d.reindex(grid); x[x == 0] = np.nan                       # exact zero = detector dropout
        y, out = hampel(x, mode=mode); C[s] = int(out.sum())
        h = y.resample('1h').agg(['mean', 'count']); H[s] = h['mean'].where(h['count'] >= 2)
    out = pd.DataFrame(H); out.index.name = 'time'
    return (out, C) if return_counts else out


def parse_catalogue(txt_path):
    L_ = [l.strip().lstrip('\ufeff') for l in open(txt_path, encoding='utf-8')]
    ev, i = [], 0
    while i < len(L_):
        if re.fullmatch(r'\d{2}\.\d{2}\.20\d{2}', L_[i]):
            try:
                ev.append(dict(date=L_[i], time=L_[i + 1], lat=float(L_[i + 2]), lon=float(L_[i + 3]), depth=float(L_[i + 4]),
                               M=float(L_[i + 5].replace(',', '.')), place=L_[i + 6])); i += 7; continue
            except ValueError:
                pass
        i += 1
    eq = pd.DataFrame(ev)
    eq['dt'] = pd.to_datetime(eq.date + ' ' + eq.time.str.slice(0, 8), format='%d.%m.%Y %H:%M:%S', errors='coerce')
    return eq

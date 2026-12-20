"""Harmonise the Sivrice Fault Zone soil-radon workbooks into hourly series and parse the earthquake list.

Usage:
    python rf_preprocess.py <folder with the monthly .xls workbooks> <DEPREMLER.txt (UTF-8 text export of DEPREMLER.doc)> <output folder>
Outputs: radon_15min_merged.csv, radon_hourly_clean.csv, earthquake_catalogue_parsed.csv
"""
import sys, os, re, glob, unicodedata, datetime as dt
import numpy as np, pandas as pd


def station_of(path):
    n = unicodedata.normalize('NFKD', os.path.basename(path).lower())
    if n.startswith(('gz', 'gez')): return 'Gezin'
    if n.startswith(('siv', 'svr')): return 'Sivrice'
    if n.startswith(('sg', 'sog')): return 'Sogukpinar'
    if n.startswith(('ks', 'kose')): return 'Kosebayir'
    return None


def as_time(col):
    def f(z):
        if isinstance(z, (pd.Timestamp, dt.datetime)): return pd.Timestamp(z)
        if isinstance(z, str) and re.search(r'\d{1,4}[./-]\d{1,2}[./-]\d{1,4}', z):
            try: return pd.Timestamp(pd.to_datetime(z, dayfirst=True))
            except Exception: return pd.NaT
        return pd.NaT
    return pd.to_datetime(col.map(f))


def read_workbooks(folder):
    recs = []
    for p in sorted(glob.glob(os.path.join(folder, '**', '*.xls'), recursive=True)):
        st = station_of(p)
        if st is None: continue
        x = pd.ExcelFile(p)
        for s in x.sheet_names:
            d = pd.read_excel(p, sheet_name=s, header=None)
            if d.empty: continue
            for c in range(d.shape[1] - 1):          # every (date column, value column) pair
                t = as_time(d.iloc[:, c])
                if t.notna().sum() < 100: continue
                v = pd.to_numeric(d.iloc[:, c + 1], errors='coerce')
                m = t.notna() & v.notna()
                if m.sum() > 100:
                    recs.append(pd.DataFrame({'station': st, 'time': t[m].values, 'value': v[m].values,
                                              'colstart': t[m].min()}))
    raw = pd.concat(recs, ignore_index=True)
    raw['time'] = raw['time'].dt.round('15min')
    # month-specific sheets (later column start) take priority over cumulative sheets
    return raw.sort_values('colstart').groupby(['station', 'time'], as_index=False).last()[['station', 'time', 'value']]


def causal_hampel(x, w=16, k=6.0, floor=5.0):
    med = x.shift(1).rolling(w, min_periods=4).median()
    mad = (x.shift(1) - med).abs().rolling(w, min_periods=4).median() * 1.4826
    out = (x - med).abs() > k * mad.clip(lower=floor)
    y = x.copy(); y[out] = med[out]
    return y, out


def hourly(merged):
    H = {}
    for s, d in merged.groupby('station'):
        d = d.set_index('time').value
        grid = pd.date_range(d.index.min().floor('D'), d.index.max().ceil('D'), freq='15min', inclusive='left')
        x = d.reindex(grid); x[x == 0] = np.nan                 # zero counts = detector dropout
        y, _ = causal_hampel(x)
        h = y.resample('1h').agg(['mean', 'count'])
        H[s] = h['mean'].where(h['count'] >= 2)
    out = pd.DataFrame(H); out.index.name = 'time'
    return out


def parse_catalogue(txt_path):
    L = [l.strip().lstrip('\ufeff') for l in open(txt_path, encoding='utf-8')]
    ev, i = [], 0
    while i < len(L):
        if re.fullmatch(r'\d{2}\.\d{2}\.20\d{2}', L[i]):
            try:
                ev.append(dict(date=L[i], time=L[i + 1], lat=float(L[i + 2]), lon=float(L[i + 3]), depth=float(L[i + 4]),
                               M=float(L[i + 5].replace(',', '.')), place=L[i + 6])); i += 7; continue
            except ValueError:
                pass
        i += 1
    eq = pd.DataFrame(ev)
    eq['dt'] = pd.to_datetime(eq.date + ' ' + eq.time.str.slice(0, 8), format='%d.%m.%Y %H:%M:%S', errors='coerce')
    return eq


if __name__ == '__main__':
    folder, cat_txt, outdir = sys.argv[1:4]
    os.makedirs(outdir, exist_ok=True)
    merged = read_workbooks(folder); merged.to_csv(os.path.join(outdir, 'radon_15min_merged.csv'), index=False)
    hourly(merged).to_csv(os.path.join(outdir, 'radon_hourly_clean.csv'))
    parse_catalogue(cat_txt).to_csv(os.path.join(outdir, 'earthquake_catalogue_parsed.csv'), index=False)

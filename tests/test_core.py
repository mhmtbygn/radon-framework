"""Unit tests on synthetic series. Run: python -m pytest -q tests"""
import numpy as np, pandas as pd, pytest, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from radonfw.preprocess import hampel, window_stats
from radonfw import rises, stats, data, conformal, training


def test_window_stats_definition():
    x = pd.Series(np.arange(40, dtype=float)); med, mad = window_stats(x, 16)
    assert np.isnan(med.iloc[15]) and med.iloc[16] == np.median(np.arange(16))
    w = np.arange(4, 20); assert mad.iloc[20] == np.median(np.abs(w - np.median(w)))


def test_window_requires_all_readings():
    x = pd.Series(100.0 + np.zeros(40)); x.iloc[10] = np.nan; med, _ = window_stats(x, 16)
    assert med.iloc[11:27].isna().all() and med.iloc[27:].notna().all()


@pytest.mark.parametrize('mode', ['window', 'legacy'])
def test_isolated_spike_replaced(mode):
    x = pd.Series(100 + np.random.default_rng(0).normal(0, 1, 100)); x.iloc[60] = 400
    y, out = hampel(x, mode=mode); assert out.iloc[60] and abs(y.iloc[60] - 100) < 5


@pytest.mark.parametrize('mode', ['window', 'legacy'])
def test_step_suppressed_for_half_window(mode):
    """A sustained step larger than k*floor is replaced for w/2 = 8 readings (2 h) by both definitions."""
    x = pd.Series(100.0, index=range(200)); x.iloc[100:] = 200
    _, out = hampel(x, mode=mode); assert int(out.iloc[100:].sum()) == 8 and not out.iloc[108:].any()


def test_small_step_kept():
    x = pd.Series(100.0, index=range(200)); x.iloc[100:] = 125   # below k*floor = 30
    _, out = hampel(x); assert not out.any()


def _hourly(n, pos, amp=50, seed=0):
    idx = pd.date_range('2006-01-01', periods=n, freq='h'); x = pd.Series(100 + np.random.default_rng(seed).normal(0, 1, n), idx)
    x.iloc[pos:] += amp; return x


def test_detector_warmup_corrected():
    """The corrected rule scores any hour whose previous 77 hours are present."""
    for pos in (78, 100, 148):
        ev, _, _ = rises.detect(_hourly(400, pos)); assert len(ev) == 1 and (ev[0] - _hourly(400, pos).index[0]) / pd.Timedelta(hours=1) == pos


def test_detector_warmup_legacy_148h():
    for pos, found in ((78, False), (147, True), (100, False)):
        ev, _, _ = rises.detect(_hourly(400, pos), legacy=True); assert (len(ev) > 0) == found


def test_merge_exactly_24h_apart_kept_separate():
    idx = pd.date_range('2006-01-01', periods=400, freq='h'); x = pd.Series(100 + np.random.default_rng(1).normal(0, 1, 400), idx)
    x.iloc[200] += 60; x.iloc[224] += 60     # two single-hour flags exactly 24 h apart
    ev, _, _ = rises.detect(x); assert len(ev) == 2
    ev_l, _, _ = rises.detect(x, legacy=True); assert len(ev_l) == 1


def test_bartlett_weights():
    rng = np.random.default_rng(0); d = rng.normal(size=500)
    T = len(d); e = d - d.mean(); g = [np.sum(e[k:] * e[:T - k]) / T for k in range(4)]
    v, bad = stats.nw_variance(d, 3); assert not bad
    assert np.isclose(v * T, g[0] + 2 * (0.75 * g[1] + 0.5 * g[2] + 0.25 * g[3]))


def test_dm_null_size():
    rng = np.random.default_rng(1); rej = 0
    for _ in range(300):
        y = rng.normal(size=400); s, p, _ = stats.dm_test(y - rng.normal(size=400) * 0.5, y - rng.normal(size=400) * 0.5, 6); rej += p < 0.05
    assert rej / 300 < 0.10


def test_conformal_coverage_iid():
    rng = np.random.default_rng(2); n = 4000; Y = rng.normal(size=(n, 3)); P = np.zeros_like(Y); sc = np.ones(n)
    ca = np.zeros(n, bool); ca[:2000] = True; te = ~ca
    lo, hi = conformal.intervals(Y, P, sc, ca, te, 0.1); m = conformal.interval_metrics(Y[te], lo, hi, 0.1)
    assert np.all(np.abs(m['PICP'] - 0.9) < 0.03)


def test_split_purge_and_order():
    s = pd.Series(np.random.default_rng(3).normal(size=3000), pd.date_range('2006-01-01', periods=3000, freq='h'))
    d = data.chrono_split(data.windows(s)); t = d['times']
    for a, b in (('tr', 'va'), ('va', 'ca'), ('ca', 'te')):
        assert (t[d[b]].min() - t[d[a]].max()) >= pd.Timedelta(hours=96)


def test_rolling_origin_uses_past_only():
    s = pd.Series(np.random.default_rng(4).normal(size=4000), pd.date_range('2006-01-01', periods=4000, freq='h'))
    for f in data.rolling_origin_folds(data.windows(s)):
        t = f['times']; tmax = max(t[f['tr']].max(), t[f['va']].max(), t[f['ca']].max())
        assert t[f['te']].min() - tmax >= pd.Timedelta(hours=96)


def test_seasonal_naive():
    v = np.arange(200, dtype=float); s = pd.Series(v, pd.date_range('2006-01-01', periods=200, freq='h'))
    d = data.windows(s); P = training.seasonal_naive(d, 24)
    assert np.allclose(P, d['Y'] - 24)


def test_uniform_weights_and_flag():
    rng = np.random.default_rng(0); d = rng.normal(size=500)
    T = len(d); e = d - d.mean(); g = [np.sum(e[k:] * e[:T - k]) / T for k in range(4)]
    v, bad = stats.nw_variance(d, 3, 'uniform'); assert not bad
    assert np.isclose(v * T, g[0] + 2 * (g[1] + g[2] + g[3]))
    s, p, flag = stats.dm_test(np.ones(50), np.ones(50), 6); assert flag and np.isnan(s)

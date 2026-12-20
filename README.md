# Scale-adaptive anchored day-ahead soil-radon forecasting (version 2)

Repository: https://github.com/mhmtbygn/radon-framework

Python 3.11+, PyTorch (CPU), scikit-learn, scipy, statsmodels, pandas, numpy, xlrd. Install with
`pip install -r requirements.txt`. Unit tests: `python -m pytest -q tests` (16 synthetic tests, no data needed).

## Layout
- `radonfw/config.py` fixed settings (stations, window lengths, purge, splits, filter and detector constants).
- `radonfw/preprocess.py` workbook merge, past-only Hampel rule (`window` = standard 16-reading median/MAD,
  `legacy` = version-1 implementation, `none`), hourly averaging, catalogue parser.
- `radonfw/data.py` complete 72 + 24 h windows; purged chronological split 60/10/15/15 (training / validation /
  calibration / test); leave-one-block-out five-fold design; forward-in-time (rolling-origin, expanding) design.
- `radonfw/representation.py` representations A-F (A no anchor ... F scale-adaptive anchored, the framework).
- `radonfw/models.py` spiking (PLIF), Kolmogorov-Arnold, hyper-connection, hybrid, MLP and LSTM forecasters.
- `radonfw/training.py` training, ridge regression, persistence, seasonal naive (24 h, 48 h), direct AR(p), scores (R2, RMSE, MAE, skill).
- `radonfw/conformal.py` split-conformal intervals calibrated on the calibration origins; PICP, MPIW, NMPIW, Winkler score.
- `radonfw/stats.py` Diebold-Mariano test (h-1 lags, Harvey-Leybourne-Newbold correction; truncated uniform window as
  primary, Bartlett-weighted Newey-West as sensitivity, non-positive variances flagged), Holm correction,
  paired moving-block bootstrap, Ljung-Box tests, size check of the DM statistic on synthetic MA(h-1) nulls.
- `radonfw/rises.py` past-only abrupt-rise detector (78 consecutive hours), description, circular-shift tests within the detector's eligible hours.
- `radonfw/explain.py` integrated gradients, grouped permutation importance, surrogate fidelity, firing rates over all test windows.
- `run_all.py` single entry point (`preprocess`, `holdout`, `cv`, `rolling`, `ablation`, `tests`, `rises`, `hampel`, `hc_ablation`, `fusion`, `dmsize`).
- `legacy/` the version-1 scripts, kept unchanged for traceability.

## Order of execution
```
python run_all.py preprocess --workbooks DATA/xls --catalogue DATA/DEPREMLER.txt --out OUT --hampel window
python run_all.py hampel   --workbooks DATA/xls --out OUT
python run_all.py holdout  --hourly OUT/radon_hourly_window.csv --out OUT
python run_all.py cv       --hourly OUT/radon_hourly_window.csv --out OUT
python run_all.py rolling  --hourly OUT/radon_hourly_window.csv --out OUT
python run_all.py ablation --hourly OUT/radon_hourly_window.csv --out OUT
python run_all.py tests    --out OUT
python run_all.py rises    --hourly OUT/radon_hourly_window.csv --catalogue OUT/earthquake_catalogue_parsed.csv --out OUT
python run_all.py hc_ablation --hourly OUT/radon_hourly_window.csv --out OUT
python run_all.py fusion   --hourly OUT/radon_hourly_window.csv --out OUT
python run_all.py dmsize   --out OUT
```
`--split legacy` and `--hampel legacy` reproduce the version-1 settings.

## Data
The station workbooks and the earthquake list are not redistributed here; they are available from the data owners on reasonable request.

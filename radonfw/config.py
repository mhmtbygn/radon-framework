"""Fixed settings of the framework. Every value here is set before any test data are scored."""
STATIONS = ['Gezin', 'Kosebayir', 'Sivrice', 'Sogukpinar']
L, HZ = 72, 24                       # look-back and forecast length (h)
PURGE_H = L + HZ                     # purge between consecutive sets (h)
EPS_LS = 0.05                        # floor of the local scale (training-SD units)
NEURAL = ['MLP', 'LSTM', 'SNN', 'KAN', 'HC', 'HC-KAN']
FAMILIES = ['SNN', 'KAN', 'HC', 'HC-KAN']          # members of the equal-weight family ensemble
SEEDS_HOLDOUT = (0, 1, 2)
# chronological split shares (by forecast origin): training, validation (early stopping, ridge penalty,
# representation choice), calibration (conformal quantiles only), test
SPLIT_CAL = (0.60, 0.10, 0.15, 0.15)
SPLIT_LEGACY = (0.70, 0.15, 0.00, 0.15)            # version 1: validation also used for calibration
HAMPEL = dict(w=16, k=6.0, floor=5.0)              # 15-min readings, past-only
RISE = dict(k=5.0, w=6, base=72, merge_h=24, floor=1.0, pre_h=6, post_h=72)
RISE_SETTINGS = [(4, 1), (5, 1), (6, 1), (8, 1), (5, 5)]
TRAIN = dict(max_epochs=60, patience=8, patience_snn=10, lr=1e-3, wd=1e-4, bs=256, clip=1.0)

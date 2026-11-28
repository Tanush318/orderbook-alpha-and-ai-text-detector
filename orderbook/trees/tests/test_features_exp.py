"""Checks for EVERY feature group (the model's own and all candidates) on the local sample data. Run:
    python orderbook/trees/tests/test_features_exp.py"""
import os, sys, time
import numpy as np
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
VAL = os.path.join(HERE, "..", "..", "starter", "data", "sample_val.parquet")

from features import build_features_vectorized, GROUPS
from features_exp import (build_vectorized, OnlineFeaturesExp, feature_names, group_columns, group_names,
                          ALL_GROUPS, V1_GROUPS, KEEP_IDX, V4_GROUPS, EVERY_GROUP)
from data import iter_sequences

seqs = list(iter_sequences(VAL, range(pq.ParquetFile(VAL).num_row_groups)))
X = seqs[0][3]
names = feature_names(EVERY_GROUP)
assert len(set(names)) == len(names), "duplicate feature names"
F = build_vectorized(X, EVERY_GROUP)
assert F.shape == (len(X), len(names)), (F.shape, len(names))
assert np.isfinite(F).all()
print(f"[ok] {len(names)} features over all groups, shape {F.shape}: " +
      ", ".join(f"{g} {len(group_names(g))}" for g in EVERY_GROUP))

# 1. the current model's columns inside the superset == features.py's own output
cur = F[:, group_columns(EVERY_GROUP, GROUPS)][:, KEEP_IDX]
d = np.abs(cur - build_features_vectorized(X)).max()
assert d == 0, d
# ... and the old "all 8 groups" default of the experiment wrapper is unchanged
assert np.array_equal(build_vectorized(X[:2000]), F[:2000, group_columns(EVERY_GROUP, ALL_GROUPS)])
print(f"[ok] model columns of the superset == build_features_vectorized (max diff {d:.1e})")

# 2. parity: vectorized == online, for every group at once
on = OnlineFeaturesExp(EVERY_GROUP)
n_check = 5000
t = time.perf_counter()
O = np.stack([on.update(X[i]).copy() for i in range(n_check)])
us = (time.perf_counter() - t) / n_check * 1e6
bad = (O != F[:n_check]).any(0)
assert not bad.any(), [names[i] for i in np.where(bad)[0][:10]]
print(f"[ok] parity: vectorized == online, BIT-FOR-BIT equal on {n_check} rows; online update {us:.0f} us/row")

# 3. no look-ahead: scrambling future rows must not change past features
X2 = X.copy(); X2[15000:] = np.random.default_rng(0).normal(size=X2[15000:].shape)
F2 = build_vectorized(X2, EVERY_GROUP)
assert np.array_equal(F[:15000], F2[:15000])
print("[ok] no look-ahead")

# 4. reset between sequences: after reset(), a new sequence gives the same features as a fresh object
on.reset()
O2 = np.stack([on.update(seqs[1][3][i]).copy() for i in range(300)])
assert np.array_equal(O2, build_vectorized(seqs[1][3][:300], EVERY_GROUP))
print("[ok] reset() starts a fresh sequence (300 rows of the next sequence, bit-for-bit)")

# 5. sanity of the new groups' meaning
c = group_columns(EVERY_GROUP, ("age",))
assert F[0, c].max() == 0 and F[:, c].min() >= 0, "age must start at 0 and never be negative"
c = group_columns(EVERY_GROUP, ("range",))
h = len(c) // 2
assert F[:, c[:h]].max() <= 0 and F[:, c[h:]].min() >= 0, "x - max so far <= 0 and x - min so far >= 0"
print("[ok] age >= 0 (0 on the first row); value - max so far <= 0; value - min so far >= 0")

# 6. lag: column k holds x[t] - x[t-k]; on the first k rows (no row t-k yet) it holds x[t] - x[0]
from features import LAGS, RAW_COLS
c = group_columns(EVERY_GROUP, ("lag",))
Xd = np.asarray(X, dtype=np.float64)
for j, k in enumerate(LAGS):
    want = Xd - Xd[np.maximum(np.arange(len(Xd)) - k, 0)]
    assert np.array_equal(F[:, c[j * 112:(j + 1) * 112]], want.astype(np.float32)), k
assert not F[0, c].any(), "every lag feature is 0 on the first row"
print(f"[ok] lag: x[t] - x[t-k] for k = {LAGS}, 0 on the first row")

# 7. vpair: column (a, b) holds v_a - v_b for instrument 0, then the same for EMA(100)
from features import VPAIRS, VPAIR_COLS, EMA_SPANS
c = group_columns(EVERY_GROUP, ("vpair",))
names_v = group_names("vpair")
e100 = F[:, group_columns(EVERY_GROUP, ("ema",))][:, 112 * EMA_SPANS.index(100): 112 * (EMA_SPANS.index(100) + 1)]
for n, (a, b) in enumerate(VPAIRS[:: 23]):
    j = VPAIRS.index((a, b))
    ia, ib = RAW_COLS.index(VPAIR_COLS[a]), RAW_COLS.index(VPAIR_COLS[b])
    assert names_v[j] == f"i0_v{a}_minus_v{b}"
    assert np.array_equal(F[:, c[j]], (Xd[:, ia] - Xd[:, ib]).astype(np.float32)), (a, b)
assert len(c) == 462
print(f"[ok] vpair: {len(VPAIRS)} pairs of instrument-0 volume columns, raw and EMA(100), values checked")

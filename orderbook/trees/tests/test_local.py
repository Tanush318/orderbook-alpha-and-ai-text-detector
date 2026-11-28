"""Local checks on the small sample files (tabular/starter/data). Run:  python orderbook/trees/tests/test_local.py
These test that the CODE is correct, not how good the model is (8 sequences is far too little data)."""
import os, sys, time, tempfile
import numpy as np
import lightgbm as lgb
import pyarrow.parquet as pq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
DATA = os.path.join(HERE, "..", "..", "starter", "data")
VAL, TEST = os.path.join(DATA, "sample_val.parquet"), os.path.join(DATA, "sample_test.parquet")

from metric import score, weighted_pearson
from features import build_features_vectorized, OnlineFeatures, RAW_COLS, N_FEATURES
from data import iter_sequences, load_feature_rows
from model import PredictionModel

all_groups = range(pq.ParquetFile(VAL).num_row_groups)
seqs = list(iter_sequences(VAL, all_groups))
print(f"loaded {len(seqs)} validation sequences")

# 1. metric sanity
y = seqs[0][4][99:]
assert abs(score(y, y)[0] - 1) < 1e-9, "perfect prediction should score 1"
assert score(y, np.zeros_like(y))[0] == 0, "constant prediction should score 0"
assert abs(score(y, -y)[0] + 1) < 1e-9, "opposite prediction should score -1"
print("[ok] metric: perfect=1, constant=0, opposite=-1")

# 2. parity: vectorized (training) == online (inference)
_, _, _, X, _ = seqs[0]
F_vec = build_features_vectorized(X)
online = OnlineFeatures()
F_on = np.stack([online.update(X[i].astype(np.float32)).copy() for i in range(len(X))])
diff = np.abs(F_vec - F_on).max()
print(f"[{'ok' if diff < 1e-5 else 'FAIL'}] parity: max |vectorized - online| = {diff:.2e} over {F_vec.shape}")
assert diff < 1e-5

# 3. no look-ahead: scrambling FUTURE rows must not change PAST features
X2 = X.copy(); X2[15000:] = np.random.default_rng(0).normal(size=X2[15000:].shape)
F2 = build_features_vectorized(X2)
assert np.array_equal(F_vec[:15000], F2[:15000]), "look-ahead detected!"
print("[ok] no look-ahead: rows 0..14999 unchanged when rows 15000+ are scrambled")

# 4. tiny training run (pipeline check only)
Xtr, Ytr, _ = load_feature_rows(VAL, all_groups, row_stride=1, verbose_every=0)
seq_of_row = np.concatenate([np.full(int(s[2].sum()), s[0]) for s in seqs])
tr, va = seq_of_row < 6, seq_of_row >= 6            # split by WHOLE sequence
models = []
for t in range(2):
    yt = np.clip(Ytr[:, t], -2, 2)
    params = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_data_in_leaf=500,
                  feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10, verbose=-1, seed=0)
    b = lgb.train(params, lgb.Dataset(Xtr[tr], yt[tr], weight=np.abs(yt[tr])), num_boost_round=1000)
    models.append(b)
pred = np.column_stack([m.predict(Xtr[va]) for m in models])
s, r0, r1 = score(Ytr[va], pred)
print(f"[info] tiny model (6 train seqs, 1000 trees) on 2 held-out seqs: score={s:.3f} (t0={r0:.3f}, t1={r1:.3f})")

# 5. end-to-end: PredictionModel row by row == batch prediction; and speed
tmp = tempfile.mkdtemp()
p0, p1 = os.path.join(tmp, "model_t0.txt"), os.path.join(tmp, "model_t1.txt")
models[0].save_model(p0); models[1].save_model(p1)
print(f"[info] model size on disk: {(os.path.getsize(p0) + os.path.getsize(p1)) / 1e6:.1f} MB (limit 800 MB)")
pm = PredictionModel(p0, p1)
s_ix, step, need, X, Y = seqs[7]
online_preds = []
t_start = time.perf_counter()
for i in range(len(X)):
    out = pm.predict(s_ix, bool(need[i]), X[i].astype(np.float32))
    if out is not None:
        online_preds.append(out)
elapsed = time.perf_counter() - t_start
online_preds = np.array(online_preds)
batch = np.clip(np.column_stack([m.predict(build_features_vectorized(X)[need]) for m in models]), -2, 2)
d = np.abs(online_preds - batch).max()
print(f"[{'ok' if d < 1e-4 else 'FAIL'}] row-by-row predictions == batch predictions (max diff {d:.2e})")
per_row = elapsed / len(X)
print(f"[info] speed: {per_row * 1e6:.0f} us/row -> projected {per_row * 6_000_000 / 60:.1f} min for 300 test sequences "
      f"(limit 60 min); per 100 rows: {per_row * 100 * 1000:.1f} ms")

# 6. test file columns match what the starter notebook will feed us
tcols = pq.ParquetFile(TEST).schema_arrow.names
starter_cols = [c for c in tcols if c not in ("row_id", "seq_ix", "step_in_seq", "need_prediction")]
assert starter_cols == RAW_COLS, "test feature columns differ from RAW_COLS order!"
print("[ok] test-file feature columns == RAW_COLS (same 112 names, same order)")

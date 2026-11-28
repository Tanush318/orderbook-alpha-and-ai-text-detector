"""v15 check: continue the train-only A twins (lr 0.02) from 3000 to 4000 trees. Based on v14 search (laptop, overnight). All tree models train-only (cached stride-20 rows of the 5,190 training sequences).
Candidates (no early-stopping truncation: each model is trained to a fixed maximum and judged at several tree counts):
  A  lr 0.02, min 500 rows per leaf, up to 3000 trees   (does the lr trend 0.07 -> 0.05 -> 0.03 continue?)
  B  lr 0.03, min 250 rows per leaf, up to 2200 trees   (smaller leaves: the CV only tried 500 / 1000)
Predictions on validation 100-749 (every 2nd scored row) at several cuts are saved to C:\\iml_data\\cache\\v14_preds.npz;
the choice (cut, blend) is made by v14_judge.py on 100-299 / 5-fold CV, verdict on the locked 300-749."""
import os, sys, time, gc
import numpy as np
import lightgbm as lgb
P = r"orderbook\trees"; sys.path.insert(0, os.path.join(P, "src"))
from features import FEATURE_NAMES, plan_features, build_selected
from data import iter_sequences
from model import load_booster
from metric import weighted_pearson as wp
VAL = r"C:\iml_data\validation.parquet"; CACHE = r"C:\iml_data\cache"
T0 = time.time()
N4 = load_booster(os.path.join(P, "models", "v4", "model_t1.txt")).feature_name()
U = list(dict.fromkeys(list(FEATURE_NAMES) + N4)); ug, ui = plan_features(U); pos = {n: i for i, n in enumerate(U)}
COLS = {0: np.array([pos[n] for n in FEATURE_NAMES]), 1: np.array([pos[n] for n in N4])}
X16 = np.load(os.path.join(CACHE, "full_union_tr.npy"), mmap_mode="r"); Y = np.load(os.path.join(CACHE, "full_union_tr_Y.npy"))
XE, YE = [], []
for s_ix, step, need, Xr, Yt in iter_sequences(VAL, np.arange(100)):
    r = need & (step % 4 == 0); XE.append(build_selected(Xr, ug, ui)[r]); YE.append(Yt[r])
XE, YE = np.concatenate(XE).astype(np.float32), np.concatenate(YE)
print(f"data ready {time.time()-T0:.0f}s", flush=True)


class F16(lgb.Sequence):
    def __init__(self, X, cols): self.X, self.cols, self.batch_size = X, cols, 50_000
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)): return self.X[idx, self.cols].astype(np.float64)
        return self.X[idx][:, self.cols].astype(np.float64)


def feval(p, d): return "wp", wp(d.get_label(), p), True



EXTRA, CUTS = 1000, [3250, 3500, 3750, 4000]
M = {}
for k in (0, 1):
    out = os.path.join(CACHE, f"v15_A_lr02_t{k}.txt")
    if os.path.exists(out):
        M[k] = load_booster(out); print(f"t{k}: cached", flush=True); continue
    t = time.time(); cols = COLS[k]; y = np.clip(Y[:, k], -2, 2); ye = np.clip(YE[:, k], -2, 2)
    old = load_booster(os.path.join(CACHE, f"v14_A_lr02_t{k}.txt")); assert old.num_trees() == 3000
    # continue boosting = train new trees starting from the old model's predictions (init score), computed in chunks
    ini = np.concatenate([old.predict(X16[i:i + 200_000][:, cols].astype(np.float32), num_threads=16) for i in range(0, len(X16), 200_000)])
    print(f"t{k}: init score from the 3000-tree model on {len(ini):,} rows, {time.time()-t:.0f}s", flush=True)
    inie = old.predict(np.ascontiguousarray(XE[:, cols]), num_threads=16)
    d = lgb.Dataset([F16(X16, cols)], y, weight=np.abs(y) + 1e-6, init_score=ini).construct()
    de = lgb.Dataset(np.ascontiguousarray(XE[:, cols]), ye, weight=np.abs(ye) + 1e-6, init_score=inie, reference=d).construct()
    prm = dict(objective="regression", learning_rate=0.02, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, metric="None", verbose=-1, seed=43, num_threads=16)
    ev = {}
    m = lgb.train(prm, d, EXTRA, valid_sets=[de], feval=feval,
                  callbacks=[lgb.record_evaluation(ev), lgb.log_evaluation(250)])
    assert m.num_trees() == EXTRA, m.num_trees()   # holds ONLY the new trees 3001..4000
    m.save_model(out); curve = np.array(ev["valid_0"]["wp"])
    print(f"t{k}: +{EXTRA} trees in {time.time()-t:.0f}s | stopping-set (val 0-99) " + " ".join(f"@{c}:{curve[c-3001]:.4f}" for c in CUTS), flush=True)
    M[k] = m; del d, de; gc.collect()

b = np.load(os.path.join(CACHE, "v14_preds.npz")); base = b["A_lr02_3000"].astype(np.float64)
YV, PR = [], {c: [] for c in CUTS}
for s_ix, step, need, Xr, Yt in iter_sequences(VAL, np.arange(100, 750)):
    r = need & (step % 2 == 0); F = build_selected(Xr, ug, ui)[r]
    Fk = {k: np.ascontiguousarray(F[:, COLS[k]]) for k in (0, 1)}
    YV.append(Yt[r]); i = s_ix - 100
    for c in CUTS:   # prediction at c = stored prediction at 3000 + the contribution of trees 3001..c
        PR[c].append(base[i] + np.column_stack([M[k].predict(Fk[k], num_iteration=c - 3000, num_threads=16) for k in (0, 1)]))
    if i == 0:   # check that the stored 3000-tree prediction matches the old model on this sequence
        old0 = load_booster(os.path.join(CACHE, "v14_A_lr02_t0.txt")).predict(Fk[0], num_threads=16)
        print(f"base check (seq 100, t0 @3000): max diff {np.abs(old0 - base[0][:, 0]).max():.2e}", flush=True)
    if (s_ix + 1) % 100 == 0: print(f"  predicted up to validation seq {s_ix}, {time.time()-T0:.0f}s", flush=True)
YV = np.stack(YV); assert np.array_equal(YV, b["YV"]), "row sets differ"
np.savez(os.path.join(CACHE, "v15_preds.npz"), YV=YV, A_lr02_3000=b["A_lr02_3000"], **{f"A_lr02_{c}": np.stack(PR[c]).astype(np.float32) for c in CUTS})
print(f"saved v15_preds.npz | done in {(time.time()-T0)/60:.0f} min", flush=True)

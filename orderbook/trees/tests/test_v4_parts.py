"""Checks for the v4 building blocks (src/postproc.py, src/mlp.py). Run:
    python orderbook/trees/tests/test_v4_parts.py"""
import os, sys, tempfile
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))

from metric import weighted_pearson, score
from postproc import ema_smooth, wp_sums, wp_from_sums, sums2, score_sums, bootstrap_gain
from mlp import Scaler, save_mlp, MLPPredictor

rng = np.random.default_rng(0)
n_seq, n_rows = 6, 500
Y = rng.normal(size=(n_seq, n_rows, 2)) * 1.5
P = 0.3 * Y + rng.normal(size=Y.shape)

# 1. the metric from per-sequence totals == the metric in metric.py
for k in range(2):
    a = wp_from_sums(wp_sums(Y[..., k], P[..., k]).sum(0))
    b = weighted_pearson(Y[..., k].ravel(), P[..., k].ravel())
    assert abs(a - b) < 1e-10, (a, b)
assert abs(score_sums(sums2(Y, P))[0] - score(Y.reshape(-1, 2), P.reshape(-1, 2))[0]) < 1e-10
print("[ok] metric from per-sequence totals == metric.py")

# 2. smoothing: equals the row-by-row update rule, and never looks ahead
span = 5
S = ema_smooth(P, span)
a = 2.0 / (span + 1.0)
s = P[0, 0].copy()
for t in range(1, n_rows):
    s += a * (P[0, t] - s)
    assert np.array_equal(S[0, t], s)
P2 = P.copy(); P2[:, 300:] = 99.0
assert np.array_equal(ema_smooth(P2, span)[:, :300], S[:, :300])
assert np.array_equal(ema_smooth(P, 1), P)
print("[ok] smoothing == row-by-row rule, no look-ahead, span 1 = off")

# 3. bootstrap: an obviously better prediction has a gain range fully above 0; identical ones give exactly 0
good = sums2(Y, 0.6 * Y + rng.normal(size=Y.shape))
g, lo, hi = bootstrap_gain(good, sums2(Y, P))
assert g > 0 and lo > 0, (g, lo, hi)
assert bootstrap_gain(good, good) == (0.0, 0.0, 0.0)
print(f"[ok] bootstrap gain {g:+.3f} [{lo:+.3f}, {hi:+.3f}]")

# 4. MLP: numpy forward pass == scikit-learn, one row == batch, constant feature is ignored
from sklearn.neural_network import MLPRegressor
X = rng.normal(size=(4000, 20)).astype(np.float32) * rng.uniform(0.1, 30, size=20).astype(np.float32)
X[:, 7] = 3.25                                     # a feature that never changes
y = np.column_stack([X[:, 0] - X[:, 1], np.abs(X[:, 2])]).astype(np.float32)
sc = Scaler(X.mean(0), X.std(0))
Z = sc.transform(X)
assert np.all(Z[:, 7] == 0) and np.abs(Z).max() <= 6.0
m = MLPRegressor(hidden_layer_sizes=(16, 8), random_state=0, tol=0.0, n_iter_no_change=10_000)
for _ in range(3):
    m.partial_fit(Z, y)
path = os.path.join(tempfile.mkdtemp(), "mlp.npz")
save_mlp(path, sc, m.coefs_, m.intercepts_)
mp = MLPPredictor(path)
ref = m.predict(Z)
d_batch = np.abs(mp.predict(X) - ref).max()
d_row = max(np.abs(mp.predict_row(X[i]) - ref[i]).max() for i in range(200))
assert d_batch < 1e-4 and d_row < 1e-4, (d_batch, d_row)
print(f"[ok] MLP numpy == scikit-learn (batch diff {d_batch:.1e}, single-row diff {d_row:.1e})")

# 5. the full blended model: PredictionModel (LightGBM v3 + an MLP on a subset of features) row by row == batch
import json
import pyarrow.parquet as pq
from features import FEATURE_NAMES, build_features_vectorized
from data import iter_sequences
from model import PredictionModel, load_booster
MODELS = os.path.join(HERE, "..", "models", "v3")
VAL = os.path.join(HERE, "..", "..", "starter", "data", "sample_val.parquet")
if os.path.exists(os.path.join(MODELS, "model_t0.txt")):
    s_ix, step, need, Xraw, Yraw = next(iter_sequences(VAL, [0]))
    n = 3000
    F = build_features_vectorized(Xraw[:n])
    cols = np.arange(0, len(FEATURE_NAMES), 3)                      # the MLP sees every 3rd feature only
    sc2 = Scaler(F[:, cols].mean(0), F[:, cols].std(0))
    m2 = MLPRegressor(hidden_layer_sizes=(16,), random_state=0, tol=0.0, n_iter_no_change=10_000)
    m2.partial_fit(sc2.transform(F[:, cols]), np.clip(Yraw[:n], -2, 2))
    tmp = tempfile.mkdtemp()
    save_mlp(os.path.join(tmp, "mlp.npz"), sc2, m2.coefs_, m2.intercepts_, names=[FEATURE_NAMES[c] for c in cols])
    w = [0.8, 0.6]
    json.dump(dict(use_mlp=True, blend_w_lgb=w, trees_used=[300, 250]), open(os.path.join(tmp, "info.json"), "w"))
    paths = [os.path.join(MODELS, f"model_t{k}.txt") for k in range(2)]
    pm = PredictionModel(*paths, mlp_path=os.path.join(tmp, "mlp.npz"), info_path=os.path.join(tmp, "info.json"))
    online = np.array([p for p in (pm.predict(s_ix, bool(need[i]), Xraw[i].astype(np.float32)) for i in range(n)) if p is not None])
    lgb_b = np.column_stack([load_booster(p).predict(F[need[:n]], num_iteration=t) for p, t in zip(paths, [300, 250])])
    mlp_b = MLPPredictor(os.path.join(tmp, "mlp.npz")).predict(np.ascontiguousarray(F[need[:n]][:, cols]))
    batch = np.clip(np.array(w) * lgb_b + (1 - np.array(w)) * mlp_b, -2, 2)
    d = np.abs(online - batch).max()
    assert d < 1e-4, d
    print(f"[ok] blended PredictionModel (trees cut to 300/250 + MLP, weights {w}) row by row == batch (max diff {d:.1e})")
    print("     " + pm.describe()[:110])
else:
    print("[skip] blended-model test: models/v3 not found")

# 6. one model per target with DIFFERENT feature lists (v3 for t0, v4 for t1, and the other way round) + the tuned MLP
from features import plan_features, build_selected
V4 = os.path.join(HERE, "..", "models", "v4")
MLP_TUNED = os.path.join(HERE, "..", "models", "mlp_tune", "mlp.npz")
if all(os.path.exists(p) for p in (os.path.join(MODELS, "model_t0.txt"), os.path.join(V4, "model_t1.txt"), MLP_TUNED)):
    s_ix, step, need, Xraw, Yraw = next(iter_sequences(VAL, [0]))
    n = 2000
    mlp = MLPPredictor(MLP_TUNED)
    w = [0.9, 0.7]
    tmp = tempfile.mkdtemp()
    json.dump(dict(use_mlp=True, blend_w_lgb=w), open(os.path.join(tmp, "info.json"), "w"))

    def batch_one(path, k):                       # batch prediction of one model file, from its own feature names
        b = load_booster(path)
        g, idx = plan_features(b.feature_name())
        return b.predict(build_selected(Xraw[:n], g, idx)[need[:n]])

    g, idx = plan_features(mlp.names)
    mlp_b = mlp.predict(np.ascontiguousarray(build_selected(Xraw[:n], g, idx)[need[:n]]))
    for d0, d1 in ((MODELS, V4), (V4, MODELS)):
        p0, p1 = os.path.join(d0, "model_t0.txt"), os.path.join(d1, "model_t1.txt")
        pm = PredictionModel(p0, p1, mlp_path=MLP_TUNED, info_path=os.path.join(tmp, "info.json"))
        online = np.array([p for p in (pm.predict(s_ix, bool(need[i]), Xraw[i].astype(np.float32)) for i in range(n)) if p is not None])
        lgb_b = np.column_stack([batch_one(p0, 0), batch_one(p1, 1)])
        batch = np.clip(np.array(w) * lgb_b + (1 - np.array(w)) * mlp_b, -2, 2)
        d = np.abs(online - batch).max()
        assert d < 1e-4, d
        print(f"[ok] t0 from {os.path.basename(d0)}, t1 from {os.path.basename(d1)}, + tuned MLP: row by row == batch (max diff {d:.1e})")
    print("     " + pm.describe())

    # 7. several models per target, averaged, each with its own tree cut ("ensemble" in model_info.json)
    import shutil
    ens = tempfile.mkdtemp()
    shutil.copy(os.path.join(MODELS, "model_t0.txt"), os.path.join(ens, "model_t0.txt"))
    shutil.copy(os.path.join(V4, "model_t0.txt"), os.path.join(ens, "model_t0_b.txt"))
    shutil.copy(os.path.join(V4, "model_t1.txt"), os.path.join(ens, "model_t1.txt"))
    shutil.copy(os.path.join(MODELS, "model_t1.txt"), os.path.join(ens, "model_t1_b.txt"))
    spec = {"t0": [{"file": "model_t0.txt", "trees": 200}, {"file": "model_t0_b.txt", "trees": 250}],
            "t1": [{"file": "model_t1.txt"}, {"file": "model_t1_b.txt", "trees": 300}]}
    json.dump(dict(use_mlp=True, blend_w_lgb=w, ensemble=spec), open(os.path.join(ens, "model_info.json"), "w"))
    pm = PredictionModel(os.path.join(ens, "model_t0.txt"), os.path.join(ens, "model_t1.txt"), mlp_path=MLP_TUNED,
                         info_path=os.path.join(ens, "model_info.json"))
    online = np.array([p for p in (pm.predict(s_ix, bool(need[i]), Xraw[i].astype(np.float32)) for i in range(n)) if p is not None])

    def batch_cut(path, trees):
        b = load_booster(path)
        g, idx = plan_features(b.feature_name())
        return b.predict(build_selected(Xraw[:n], g, idx)[need[:n]], num_iteration=trees)

    lgb_b = np.column_stack([
        (batch_cut(os.path.join(ens, "model_t0.txt"), 200) + batch_cut(os.path.join(ens, "model_t0_b.txt"), 250)) / 2,
        (batch_cut(os.path.join(ens, "model_t1.txt"), None) + batch_cut(os.path.join(ens, "model_t1_b.txt"), 300)) / 2])
    batch = np.clip(np.array(w) * lgb_b + (1 - np.array(w)) * mlp_b, -2, 2)
    d = np.abs(online - batch).max()
    assert d < 1e-4, d
    assert pm.trees == [[200, 250], [467, 300]], pm.trees
    print(f"[ok] ensemble: 2 averaged models per target with tree cuts + MLP: row by row == batch (max diff {d:.1e})")
    print("     " + pm.describe())
else:
    print("[skip] two-feature-list test: models/v3, models/v4 or models/mlp_tune/mlp.npz not found")

# 8. route: a second model set while at most T distinct i0 price patterns have been seen in the sequence
if all(os.path.exists(p) for p in (os.path.join(MODELS, "model_t0.txt"), os.path.join(V4, "model_t1.txt"), MLP_TUNED)):
    from features import RAW_COLS
    rt = tempfile.mkdtemp()
    for src, dst in ((os.path.join(MODELS, "model_t0.txt"), "model_t0.txt"), (os.path.join(V4, "model_t1.txt"), "model_t1.txt"),
                     (os.path.join(V4, "model_t0.txt"), "model_r0.txt"), (os.path.join(MODELS, "model_t1.txt"), "model_r1.txt")):
        shutil.copy(src, os.path.join(rt, dst))
    T = 3
    json.dump(dict(use_mlp=True, blend_w_lgb=w, route={"max_patterns": T, "t0": [{"file": "model_r0.txt", "trees": 200}],
                                                      "t1": [{"file": "model_r1.txt"}]}), open(os.path.join(rt, "model_info.json"), "w"))
    raw = pq.read_table(VAL).to_pandas()
    seqs = raw.seq_ix.unique()[:3]
    diffs, routed = [], 0
    pm = PredictionModel(os.path.join(rt, "model_t0.txt"), os.path.join(rt, "model_t1.txt"), mlp_path=MLP_TUNED, info_path=os.path.join(rt, "model_info.json"))
    for s_ in seqs:
        dd = raw[raw.seq_ix == s_].sort_values("step_in_seq").iloc[:1500]
        Xs = dd[RAW_COLS].to_numpy(np.float32); nd = dd.need_prediction.to_numpy()
        online = np.array([p for p in (pm.predict(int(s_), bool(nd[i]), Xs[i]) for i in range(len(Xs))) if p is not None])
        keys = np.round(Xs[:, [RAW_COLS.index(f"i0_p{i}") for i in range(22)]].astype(np.float64), 4)
        _, first = np.unique(keys, axis=0, return_index=True)
        cnt = np.cumsum(np.isin(np.arange(len(Xs)), first))[nd]
        def bp(path, trees=None):
            b = load_booster(path); g_, idx_ = plan_features(b.feature_name())
            return b.predict(build_selected(Xs, g_, idx_)[nd], num_iteration=trees)
        g_, idx_ = plan_features(mlp.names); mb = mlp.predict(np.ascontiguousarray(build_selected(Xs, g_, idx_)[nd]))
        main = np.column_stack([bp(os.path.join(rt, "model_t0.txt")), bp(os.path.join(rt, "model_t1.txt"))])
        alt = np.column_stack([bp(os.path.join(rt, "model_r0.txt"), 200), bp(os.path.join(rt, "model_r1.txt"))])
        lg = np.where((cnt <= T)[:, None], alt, main)
        batch = np.clip(np.array(w) * lg + (1 - np.array(w)) * mb, -2, 2)
        diffs.append(np.abs(online - batch).max()); routed += int((cnt <= T).sum())
    assert max(diffs) < 1e-4, diffs
    assert routed > 0, "the test never used the route models"
    print(f"[ok] route (specialist while <= {T} price patterns seen): row by row == batch on {len(seqs)} sequences, "
          f"{routed} routed rows (max diff {max(diffs):.1e}); pattern count resets per sequence")
    print("     " + pm.describe()[:160])

# 9. linear (Ridge) blend member: final = a*LightGBM + b*MLP + c*linear per target, row by row == batch
LIN_SRC = os.path.join(HERE, "..", "models", "linear")
if all(os.path.exists(p) for p in (os.path.join(LIN_SRC, "linear_t0.zip"), os.path.join(MODELS, "model_t0.txt"), os.path.join(V4, "model_t1.txt"), MLP_TUNED)):
    lt = tempfile.mkdtemp()
    shutil.copy(os.path.join(MODELS, "model_t0.txt"), os.path.join(lt, "model_t0.txt"))
    shutil.copy(os.path.join(V4, "model_t1.txt"), os.path.join(lt, "model_t1.txt"))
    tuned = np.load(MLP_TUNED)
    coef = np.stack([np.load(os.path.join(LIN_SRC, f"linear_t{k}.zip"))["coef"] for k in range(2)])
    np.savez(os.path.join(lt, "linear.npz"), mean=tuned["mean"], inv_std=tuned["inv_std"], names=np.array(list(FEATURE_NAMES)), coef=coef)
    LW = [[0.65, 0.25, 0.10], [0.8, 0.2, 0.0]]
    json.dump(dict(use_mlp=True, blend_w_lgb=[0.8, 0.8], linear={"file": "linear.npz", "weights": LW}), open(os.path.join(lt, "model_info.json"), "w"))
    pm = PredictionModel(os.path.join(lt, "model_t0.txt"), os.path.join(lt, "model_t1.txt"), mlp_path=MLP_TUNED, info_path=os.path.join(lt, "model_info.json"))
    s_ix, step, need, Xraw, Yraw = next(iter_sequences(VAL, [0])); n = 2000
    online = np.array([p for p in (pm.predict(s_ix, bool(need[i]), Xraw[i].astype(np.float32)) for i in range(n)) if p is not None])
    F3 = build_features_vectorized(Xraw[:n])[need[:n]]
    g4_, i4_ = plan_features(load_booster(os.path.join(V4, "model_t1.txt")).feature_name())
    lg = np.column_stack([load_booster(os.path.join(lt, "model_t0.txt")).predict(F3),
                          load_booster(os.path.join(lt, "model_t1.txt")).predict(build_selected(Xraw[:n], g4_, i4_)[need[:n]])])
    mb = MLPPredictor(MLP_TUNED).predict(np.ascontiguousarray(F3))
    Z = np.clip((F3 - tuned["mean"]) * tuned["inv_std"], -6, 6).astype(np.float64)
    lin = Z @ coef[:, :-1].T + coef[:, -1]
    LWa = np.array(LW)
    batch = np.clip(LWa[:, 0] * lg + LWa[:, 1] * mb + LWa[:, 2] * lin, -2, 2)
    d = np.abs(online - batch).max()
    assert d < 1e-4, d
    print(f"[ok] linear blend member (t0: 0.65 trees + 0.25 MLP + 0.10 Ridge): row by row == batch (max diff {d:.1e})")
    print("     " + pm.describe()[:200])
else:
    print("[skip] linear test: models/linear/linear_t0.zip not found")

# 10. time governor: tier logic on a simulated clock, then a real 3-tier switch with the v9 package files
from model import Governor
from features import RAW_COLS
def _replay(rates, limit_min=45, hard_min=50):
    g = Governor(300, limit_min * 60, hard_min * 60, decide_after=20, measure=10, n_tiers=3); t = 0.0
    for _ in range(300):
        t += rates[g.next_tier(t)]
    return t / 60, g.switches
t_, sw = _replay([8.08, 5.66, 4.0], limit_min=40)        # the real v9 rehearsal under the OLD 40-min rule
assert sw[0][:2] == (20, 1) and abs(t_ - 29.1) < 0.2, (t_, sw)
t_, sw = _replay([8.08, 5.66, 4.0])                      # same machine, new rule: full model to the end
assert sw == [] and t_ < 41
t_, sw = _replay([16.2, 11.3, 8.0])                      # a machine 2x slower: fallback early, then emergency
assert [x[1] for x in sw] == [1, 2] and t_ < 50, (t_, sw)
print(f"[ok] governor: v9 rehearsal replay 29.1 min with the old rule, no switch with the new one; 2x slower machine -> {t_:.1f} min")

PKG = os.path.join(HERE, "..", "models", "final_v9")
if all(os.path.exists(os.path.join(PKG, f)) for f in ("model_t0.txt", "model_t1.txt", "model_t0_fallback.txt", "mlp.npz", "linear.npz")):
    gt = tempfile.mkdtemp()
    tier_infos = [json.load(open(os.path.join(PKG, "model_info.json")))]
    tier_infos.append(tier_infos[0]["governor"]["fallback"])
    tier_infos.append({"use_mlp": True, "blend_w_lgb": [0.7, 0.75],
                       "ensemble": {"t0": [{"file": "model_t0_fallback.txt", "trees": 150}],
                                    "t1": [{"file": "model_t1.txt", "trees": 200}]}})
    def _tier(i):
        p = os.path.join(gt, f"info{i}.json"); json.dump(tier_infos[i], open(p, "w"))
        return PredictionModel(os.path.join(PKG, "model_t0.txt"), os.path.join(PKG, "model_t1.txt"),
                               mlp_path=os.path.join(PKG, "mlp.npz"), info_path=p)
    tiers = [_tier(i) for i in range(3)]
    for m_ in tiers:                                      # warm-up under a fake id, as in 03_submission
        for i_ in range(150):
            m_.predict(-987654321, i_ >= 99, rng.normal(size=len(RAW_COLS)).astype(np.float32))
    seqs = list(iter_sequences(VAL, [0]))[:3]; n = 1200
    assert len(seqs) == 3, len(seqs)
    g = Governor(3, 1.0, 1.0, decide_after=1, measure=1, n_tiers=3)   # tiny limits: switch at every sequence
    used = []
    for k, (s_ix, step, need, Xraw, Yraw) in enumerate(seqs):
        tier = g.next_tier(elapsed=100.0 * (k + 1)); used.append(tier)
        got = np.array([p for p in (tiers[tier].predict(s_ix, bool(need[i]), Xraw[i].astype(np.float32)) for i in range(n)) if p is not None])
        fresh = _tier(tier)                               # the same tier, never used before
        ref = np.array([p for p in (fresh.predict(s_ix, bool(need[i]), Xraw[i].astype(np.float32)) for i in range(n)) if p is not None])
        assert np.array_equal(got, ref), k
    assert used == [0, 1, 2], used
    print(f"[ok] governor switch full -> fallback -> emergency between sequences: each sequence == a fresh model of its tier")
    print("     emergency: " + tiers[2].describe()[:150])
else:
    print("[skip] governor tier test: models/final_v9 not found")

# 11. pattern memory keys: row by row == whole sequence, reset per sequence; table look-up
from memory import sequence_keys, OnlineKeys, KEY_KINDS, MemoryTable
seqs_m = list(iter_sequences(VAL, [0]))[:2]
ok_ = OnlineKeys(KEY_KINDS)
for s_ix, step, need, Xraw, Yraw in seqs_m:
    B_ = sequence_keys(Xraw[:3000]); ok_.reset()
    for i in range(3000):
        o_ = ok_.update(Xraw[i])
        assert all(o_[k] == B_[k][i] for k in KEY_KINDS), (s_ix, i)
tb_ = MemoryTable(); tb_.add(B_["pattern"], Yraw[:3000]); lk_ = tb_.finish(0.0)
v_ = lk_.get(B_["pattern"][:5]); assert np.isfinite(v_).all()
assert np.isnan(lk_.get(np.array([12345], dtype=np.uint64))).all()
print(f"[ok] pattern memory: 4 key kinds row by row == whole sequence on {len(seqs_m)} sequences; unseen key -> NaN")

# 12. memory blend member in PredictionModel: row by row == model without memory + table formula on whole sequences
from memory import Lookup
PKG10 = os.path.join(HERE, "..", "models", "final_v10")
if os.path.exists(os.path.join(PKG10, "model_t0.txt")):
    mt = tempfile.mkdtemp()
    for f in os.listdir(PKG10):
        shutil.copy(os.path.join(PKG10, f), os.path.join(mt, f))
    seqs_ = list(iter_sequences(VAL, [0]))[:3]; n = 2500
    tb_ = MemoryTable()
    for s_ix, step, need, Xraw, Yraw in seqs_[:2]:                     # the table learns from 2 sequences ...
        tb_.add(sequence_keys(Xraw)["transition"][need], Yraw[need])
    u_, s_ = tb_.sums(); np.savez(os.path.join(mt, "memory.npz"), keys=u_, sums=s_)
    info_ = json.load(open(os.path.join(mt, "model_info.json"))); info_.pop("governor")
    json.dump(info_, open(os.path.join(mt, "plain.json"), "w"))
    SH, WM = [50.0, 10.0], [0.1, 0.05]
    info_["memory"] = {"file": "memory.npz", "kind": "transition", "shrink": SH, "w": WM}
    json.dump(info_, open(os.path.join(mt, "mem.json"), "w"))
    mk = lambda j: PredictionModel(os.path.join(mt, "model_t0.txt"), os.path.join(mt, "model_t1.txt"),
                                   mlp_path=os.path.join(mt, "mlp.npz"), info_path=os.path.join(mt, j))
    pm_mem, pm_plain = mk("mem.json"), mk("plain.json")
    lk_ = Lookup(u_, s_[:, 2:4] / (s_[:, 0:2] + np.array(SH)))
    hits = 0
    for s_ix, step, need, Xraw, Yraw in seqs_:                          # ... and is used on all 3 (the 3rd is unseen)
        nd = need[:n]
        a_ = np.array([p for p in (pm_mem.predict(s_ix, bool(nd[i]), Xraw[i].astype(np.float32)) for i in range(n)) if p is not None])
        b_ = np.array([p for p in (pm_plain.predict(s_ix, bool(nd[i]), Xraw[i].astype(np.float32)) for i in range(n)) if p is not None])
        v_ = lk_.get(sequence_keys(Xraw[:n])["transition"][nd])
        exp_ = np.clip(np.where(np.isnan(v_), b_, b_ + np.array(WM) * (v_ - b_)), -2, 2)
        d = np.abs(a_ - exp_).max(); assert d < 1e-5, d
        hits += int((~np.isnan(v_[:, 0])).sum())
    print(f"[ok] memory blend member: row by row == plain model + table formula on 3 sequences ({hits} rows with a known key), max diff {d:.1e}")
    print("     " + pm_mem.describe()[-120:])
else:
    print("[skip] memory model test: models/final_v10 not found")

# 13. batched prediction per sequence (v12): equal to row by row, for the v11 package (trees + MLP + Ridge + memory)
#     and the v7 package (trees + MLP)
for pkg in ("final_v11", "final_full16"):
    D = os.path.join(HERE, "..", "models", pkg)
    if not os.path.exists(os.path.join(D, "model_t0.txt")):
        print(f"[skip] batch test: models/{pkg} not found"); continue
    mk_ = lambda: PredictionModel(os.path.join(D, "model_t0.txt"), os.path.join(D, "model_t1.txt"),
                                  mlp_path=os.path.join(D, "mlp.npz"), info_path=os.path.join(D, "model_info.json"))
    pr, pb = mk_(), mk_(); dmax = 0.0
    for s_ix, step, need, Xraw, Yraw in list(iter_sequences(VAL, [0]))[:2]:
        n = 3000; X32 = Xraw[:n].astype(np.float32)
        row = np.array([p for p in (pr.predict(s_ix, bool(need[i]), X32[i]) for i in range(n)) if p is not None])
        bat = pb.predict_sequence(s_ix, need[:n], X32, num_threads=4)
        assert row.shape == bat.shape, (row.shape, bat.shape)
        dmax = max(dmax, float(np.abs(row - bat).max()))
    assert dmax < 1e-4, dmax
    print(f"[ok] batched predict_sequence == row by row for {pkg} (2 sequences, max diff {dmax:.1e})")

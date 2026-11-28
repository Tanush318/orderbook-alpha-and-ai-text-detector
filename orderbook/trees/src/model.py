"""Stateful PredictionModel used at inference. It plugs into the starter notebook's loop:
    pred = model.predict(seq_ix, need_prediction, features)   # features = the 112 raw values of one row

What it does on every row:
  1. If seq_ix changed -> new sequence -> reset all state (rules: never carry state across sequences).
  2. Update the running features with this row (also on warm-up rows, as the rules require).
  3. If the row needs a prediction -> run the two LightGBM models (one for t0, one for t1),
     and, if model_info.json switches it on, blend them with the MLP.

Speed: LightGBM's normal booster.predict() has a lot of Python overhead per call (~130 us).
FastPredictor uses LightGBM's own "single row fast" C function instead (same numbers, ~1.7x faster).
"""
import ctypes
import json
import os
import numpy as np
import lightgbm as lgb

from features import OnlineFeatures, N_FEATURES, FEATURE_NAMES, RAW_COLS, plan_features


class FastPredictor:
    """Predict ONE row with a LightGBM model through LightGBM's single-row C API.
    Falls back to booster.predict if the fast API is unavailable."""

    def __init__(self, booster, n_features, num_iteration=-1):
        self.booster = booster
        self.n, self.num_iteration = n_features, (num_iteration if num_iteration and num_iteration > 0 else -1)
        self.fast = False
        try:
            from lightgbm.basic import _LIB, _safe_call, _c_str
            self._LIB, self._safe_call = _LIB, _safe_call
            self.cfg = ctypes.c_void_p()
            _safe_call(_LIB.LGBM_BoosterPredictForMatSingleRowFastInit(
                booster._handle,
                ctypes.c_int(0),               # predict type: normal value
                ctypes.c_int(0),               # start iteration
                ctypes.c_int(self.num_iteration),   # how many trees to use (-1 = all)
                ctypes.c_int(0),               # input dtype: float32
                ctypes.c_int32(n_features),
                _c_str("num_threads=1"),
                ctypes.byref(self.cfg)))
            self.out = np.zeros(1, dtype=np.float64)
            self.out_len = ctypes.c_int64(0)
            self.out_ptr = self.out.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
            self.fast = True
        except Exception as e:  # pragma: no cover
            print("FastPredictor: falling back to booster.predict ->", e)

    def predict(self, row_f32):
        if self.fast:
            self._safe_call(self._LIB.LGBM_BoosterPredictForMatSingleRowFast(
                self.cfg, row_f32.ctypes.data_as(ctypes.c_void_p), ctypes.byref(self.out_len), self.out_ptr))
            return float(self.out[0])
        return float(self.booster.predict(row_f32[:self.n].reshape(1, -1), num_threads=1,
                                          num_iteration=None if self.num_iteration < 0 else self.num_iteration)[0])


def load_booster(path):
    """Load a LightGBM model file, tolerating Windows line endings.
    The file header stores the byte size of every tree, so if a download/upload turned "\\n" into "\\r\\n"
    LightGBM fails with "Model format error, expect a tree here". Normalising the endings fixes it."""
    with open(path, "rb") as f:
        text = f.read().replace(b"\r\n", b"\n").decode("utf-8")
    return lgb.Booster(model_str=text)


class PredictionModel:
    """The stateful model the starter loop calls on every row.

    Which features it computes is read from the model files themselves: a LightGBM file stores the names of
    the features it was trained on, so the model and the feature code cannot disagree.
    Different LightGBM files may use DIFFERENT feature lists (for example v3's model for t0 and v4's model
    for t1): we compute every feature once per row and hand each model its own columns.
    Optional extras, switched on by model_info.json:
      * "trees_used": [n0, n1]   -> use only the first n trees of each model (faster inference)
      * "ensemble": {"t0": [{"file": "model_t0.txt", "trees": 250}, {"file": "model_t0_b.txt", "trees": 250}],
                     "t1": [...]}
                    -> several LightGBM models per target; their predictions are AVERAGED. Averaging models
                       trained with different random seeds cancels part of each one's random error.
                       "trees" (optional) = use only the first n trees. Files sit next to model_t0.txt.
      * "use_mlp": true + mlp.npz -> blend:  final = w * LightGBM + (1 - w) * MLP,  w = "blend_w_lgb" per target
      * "linear": {"file": "linear.npz", "weights": [[a0, b0, c0], [a1, b1, c1]]}  (needs the MLP)
                    -> a third blend member, a linear model (Ridge regression). Per target k:
                       final = a_k * LightGBM + b_k * MLP + c_k * linear. linear.npz holds its own standardization
                       (mean, inv_std, capped at +-6 like the MLP), the feature names, and coef (2, n + 1; last = intercept).
      * "route": {"max_patterns": T, "t0": [members], "t1": [members]}
                    -> a second set of LightGBM models (e.g. a specialist for the slow instruments). On every row we count
                       how many DIFFERENT patterns of instrument 0's 22 price columns this sequence has shown so far
                       (rows 0..t only, reset on every new sequence). While that count is <= T the route models
                       are used, otherwise the normal ones. The MLP blend is the same for both.
      * "memory": {"file": "memory.npz", "kind": "transition", "shrink": [s0, s1], "w": [w0, w1]}
                    -> "pattern memory" (src/memory.py): a look-up table of the average target per order-book pattern
                       key, fitted on training data. memory.npz holds sorted uint64 keys and the weighted sums
                       (n, 4). Where the current key was seen: final_k = p_k + w_k * (table_k - p_k), with
                       table_k = sum(w y) / (sum(w) + s_k). Unseen key: no change. Keys use rows 0..t of the
                       current sequence only and reset on a new sequence.
    """

    def __init__(self, model_t0_path, model_t1_path, mlp_path=None, info_path=None):
        info = {}
        if info_path is not None:
            with open(info_path) as f:
                info = json.load(f)
        trees_used = info.get("trees_used") or [-1, -1]
        default = {"t0": [{"file": model_t0_path, "trees": trees_used[0]}],
                   "t1": [{"file": model_t1_path, "trees": trees_used[1]}]}
        spec = info.get("ensemble") or default
        folders = [os.path.dirname(os.path.abspath(model_t0_path)), os.path.dirname(os.path.abspath(model_t1_path))]

        def locate(name):
            if os.path.exists(name):
                return name
            for d in folders:
                if os.path.exists(os.path.join(d, os.path.basename(name))):
                    return os.path.join(d, os.path.basename(name))
            raise FileNotFoundError(f"{name}: listed in model_info.json but not found next to the model files")

        # load every member: (target, booster, its feature names, number of trees to use, main or route set)
        route = info.get("route")
        sets = [("main", spec)] + ([("route", route)] if route else [])
        members, cache = [], {}
        for which, sp in sets:
          for k, key in enumerate(("t0", "t1")):
            assert sp.get(key), f"model_info.json: no model listed for {key} ({which})"
            for m in sp[key]:
                path = locate(m["file"])
                if path not in cache:
                    cache[path] = load_booster(path)
                b = cache[path]
                names = b.feature_name()
                if names and names[0].startswith("Column_"):          # a model saved without feature names
                    assert len(names) == N_FEATURES, "model was trained with a different feature set"
                    names = list(FEATURE_NAMES)
                n_trees = int(m.get("trees") or -1)
                if n_trees <= 0 or n_trees >= b.num_trees():
                    n_trees = -1
                members.append((k, b, list(names), n_trees, which))

        # one list with every feature anybody needs: in the order the models are listed, then MLP-only ones
        all_names, known = [], set()
        def add(names):
            for n in names:
                if n not in known:
                    all_names.append(n); known.add(n)
        for _, _, names, _, _ in members:
            add(names)
        self.mlp, self.w = None, np.ones(2)
        mlp_names = None
        if info.get("use_mlp") and mlp_path is not None:
            from mlp import MLPPredictor
            self.mlp = MLPPredictor(mlp_path)
            mlp_names = self.mlp.names if self.mlp.names is not None else list(FEATURE_NAMES)
            assert len(mlp_names) == self.mlp.n_features
            add(mlp_names)
            self.w = np.asarray(info.get("blend_w_lgb", [1.0, 1.0]), dtype=np.float64)
        self.lin = None
        if info.get("linear"):
            assert self.mlp is not None, "the linear blend member needs the MLP (use_mlp + mlp.npz)"
            d = np.load(locate(info["linear"]["file"]))
            self.lin = dict(mean=d["mean"].astype(np.float32), inv_std=d["inv_std"].astype(np.float32),
                            W=np.ascontiguousarray(d["coef"][:, :-1].T.astype(np.float64)), b=d["coef"][:, -1].astype(np.float64),
                            names=[str(n) for n in d["names"]])
            self.lin_w = np.asarray(info["linear"]["weights"], dtype=np.float64)       # (2, 3): trees, MLP, linear
            assert self.lin_w.shape == (2, 3)
            add(self.lin["names"])
            self.lin_z = np.empty(len(self.lin["names"]), dtype=np.float32)
        self.mem, self.mem_has = None, False
        if info.get("memory"):
            from memory import Lookup, hash_one, combine_one
            self._hash_one, self._combine_one = hash_one, combine_one
            mi = info["memory"]
            z = np.load(locate(mi["file"]))
            sums = z["sums"].astype(np.float64)
            shrink = np.asarray(mi["shrink"], dtype=np.float64)
            self.mem = Lookup(z["keys"], sums[:, 2:4] / (sums[:, 0:2] + shrink))
            self.mem_kind = mi["kind"]
            assert self.mem_kind in ("pattern", "transition"), "only keys that change with the pattern are supported"
            self.mem_w = np.asarray(mi["w"], dtype=np.float64)
            self.mem_reset()
        pos = {n: i for i, n in enumerate(all_names)}

        # Each DIFFERENT feature list gets one small buffer that is filled once per row. A list that is exactly
        # the first columns of the row needs no buffer: the model reads the row directly.
        self.gather = []                       # [(column positions, buffer)] for the lists that need copying
        slot = {}                              # feature list -> index into self.gather, or None = read the row
        self.members = [[], []]                # per target: [(FastPredictor, slot)]
        self.route_members = [[], []]          # the same for the route set (empty if there is none)
        self.trees = [[], []]
        self.n_lgb = [[], []]
        self.route_trees = [[], []]
        for k, b, names, n_trees, which in members:
            key = tuple(names)
            if key not in slot:
                if names == all_names[:len(names)]:
                    slot[key] = None
                else:
                    slot[key] = len(self.gather)
                    self.gather.append((np.array([pos[n] for n in names]), np.empty(len(names), dtype=np.float32)))
            fp = (FastPredictor(b, len(names), n_trees), slot[key])
            nt = b.num_trees() if n_trees < 0 else n_trees
            if which == "route":
                self.route_members[k].append(fp); self.route_trees[k].append(nt)
                continue
            self.members[k].append(fp)
            self.trees[k].append(nt)
            self.n_lgb[k].append(len(names))
        self.max_patterns = int(route["max_patterns"]) if route else None
        self.p0_idx = np.array([RAW_COLS.index(f"i0_p{i}") for i in range(22)])
        self.patterns = set()
        if self.mlp is not None:
            self.mlp_idx = np.array([pos[n] for n in mlp_names])
        if self.lin is not None:
            self.lin_idx = np.array([pos[n] for n in self.lin["names"]])

        groups, idx = plan_features(all_names)                 # which groups to compute, and which columns to keep
        self.features = OnlineFeatures(groups, keep=idx)       # its output buffer is float32 and contiguous
        self.n_all = len(all_names)
        self.total_trees = sum(self.trees[0]) + sum(self.trees[1])
        self.current_seq_ix = None

    def mem_reset(self):
        # the same logic as memory.OnlineKeys (tested equal), kept minimal because it runs on every row
        self.mem_bytes, self.mem_pat, self.mem_prev = None, None, np.uint64(0)
        self.mem_has, self.mem_val = False, None
        # Within a sequence the book flickers between the same few patterns, so we remember (for THIS sequence
        # only) the hash of each pattern and the table value of each key already seen. Pure caching: the
        # results are exactly those of computing them again.
        self.mem_hcache, self.mem_vcache = {}, {}

    def _mem_step(self, features):
        """Advance the pattern-memory key by one row (same arithmetic for predict and predict_sequence)."""
        pb = np.asarray(features, dtype=np.float32).take(self.p0_idx)
        b = pb.tobytes()
        if b != self.mem_bytes:             # a new pattern starts: new key, new table value
            k = self.mem_hcache.get(b)
            if k is None:
                k = self.mem_hcache[b] = self._hash_one(pb)
            if self.mem_pat is not None:
                self.mem_prev = self.mem_pat
            self.mem_bytes, self.mem_pat = b, k
            pair = (self.mem_prev, k)
            hv = self.mem_vcache.get(pair)
            if hv is None:
                key = k if self.mem_kind == "pattern" else self._combine_one(self.mem_prev, k)
                v = self.mem.get(np.array([key], dtype=np.uint64))[0]
                hv = self.mem_vcache[pair] = (not np.isnan(v[0]), v)
            self.mem_has, self.mem_val = hv

    def describe(self):
        s = (f"LightGBM: t0 = average of {len(self.members[0])} model(s), trees {self.trees[0]}, features {self.n_lgb[0]}"
             f" | t1 = average of {len(self.members[1])} model(s), trees {self.trees[1]}, features {self.n_lgb[1]}"
             f" | {self.total_trees} trees in total")
        if self.mlp is not None:
            if self.lin is not None:
                s += f" | MLP + LINEAR: weights trees/MLP/linear t0 {self.lin_w[0].tolist()}, t1 {self.lin_w[1].tolist()}"
            else:
                s += f" | MLP: {self.mlp.n_features} features, blend weight of LightGBM {self.w.tolist()}"
        if self.mem is not None:
            s += (f" | MEMORY: {self.mem_kind} table, {len(self.mem.keys):,} keys, w {self.mem_w.tolist()}")
        if self.max_patterns is not None:
            s += f" | ROUTE: while <= {self.max_patterns} price patterns seen, t0/t1 use trees {self.route_trees[0]} / {self.route_trees[1]}"
        return (s + f" | {self.n_all} features computed per row, groups {self.features.groups}"
                + f" | feature code: {'compiled (numba)' if self.features.compiled else 'numpy'}")

    def predict(self, seq_ix, need_prediction, features):
        if self.current_seq_ix != seq_ix:
            self.current_seq_ix = seq_ix
            self.features.reset()
            self.patterns.clear()               # the pattern count starts again with every sequence
            if self.mem is not None:
                self.mem_reset()
        f = self.features.update(features)      # every feature any of our models needs, for this row
        if self.mem is not None:                # the memory key follows every row (warm-up rows included)
            self._mem_step(features)
        if self.max_patterns is not None:       # count distinct price patterns of instrument 0 (rows 0..t)
            self.patterns.add(np.round(np.asarray(features, dtype=np.float32)[self.p0_idx].astype(np.float64), 4).tobytes())
        if not need_prediction:
            return None
        for cols, buf in self.gather:           # hand each feature list its own columns (once per row)
            np.take(f, cols, out=buf)
        use = self.route_members if (self.max_patterns is not None and len(self.patterns) <= self.max_patterns) else self.members
        p = np.empty(2)
        for k in range(2):
            total = 0.0
            for pred, sl in use[k]:
                total += pred.predict(f if sl is None else self.gather[sl][1])
            p[k] = total / len(use[k])
        if self.lin is not None:
            m = self.mlp.predict_row(f[self.mlp_idx])
            z = np.subtract(f[self.lin_idx], self.lin["mean"], out=self.lin_z)
            z *= self.lin["inv_std"]
            np.clip(z, -6.0, 6.0, out=z)
            lin = z @ self.lin["W"] + self.lin["b"]
            p = self.lin_w[:, 0] * p + self.lin_w[:, 1] * m + self.lin_w[:, 2] * lin
        elif self.mlp is not None:
            p = self.w * p + (1.0 - self.w) * self.mlp.predict_row(f[self.mlp_idx])
        if self.mem_has:
            p = p + self.mem_w * (self.mem_val - p)
        return np.clip(p.astype(np.float32), -2.0, 2.0)

    def predict_sequence(self, seq_ix, need, X, num_threads=4):
        """Batched twin of predict() for ONE whole sequence, rows in order.

        The state is updated row by row exactly as in predict() (features, pattern-memory key, reset at the start), so
        row t still uses only rows 0..t. Only the arithmetic of the models is done once for all rows that need a
        prediction: LightGBM's batch predict on `num_threads` cores, the MLP and the linear member as matrix products.
        Returns (n_need, 2) float32 in row order; equal to calling predict() row by row (tests/test_v4_parts.py)."""
        assert self.max_patterns is None, "the route option is not supported in batch mode"
        self.current_seq_ix = seq_ix
        self.features.reset(); self.patterns.clear()
        if self.mem is not None:
            self.mem_reset()
        need = np.asarray(need, dtype=bool)
        F = np.empty((int(need.sum()), self.n_all), dtype=np.float32)
        mh = np.zeros(len(F), dtype=bool); mv = np.zeros((len(F), 2))
        k = 0
        for i in range(len(X)):
            f = self.features.update(X[i])
            if self.mem is not None:
                self._mem_step(X[i])
            if need[i]:
                F[k] = f
                if self.mem_has:
                    mh[k] = True; mv[k] = self.mem_val
                k += 1
        p = np.zeros((len(F), 2))
        for t in range(2):
            for pred, sl in self.members[t]:
                Xt = F[:, :pred.n] if sl is None else F[:, self.gather[sl][0]]
                p[:, t] += pred.booster.predict(Xt, num_threads=num_threads,
                                                num_iteration=None if pred.num_iteration < 0 else pred.num_iteration)
            p[:, t] /= len(self.members[t])
        if self.lin is not None:
            m = self.mlp.predict(F[:, self.mlp_idx])
            z = np.clip((F[:, self.lin_idx] - self.lin["mean"]) * self.lin["inv_std"], -6.0, 6.0).astype(np.float32)
            lin = z @ self.lin["W"] + self.lin["b"]
            p = self.lin_w[:, 0] * p + self.lin_w[:, 1] * m + self.lin_w[:, 2] * lin
        elif self.mlp is not None:
            p = self.w * p + (1.0 - self.w) * self.mlp.predict(F[:, self.mlp_idx])
        if self.mem is not None:
            p = np.where(mh[:, None], p + self.mem_w * (mv - p), p)
        return np.clip(p.astype(np.float32), -2.0, 2.0)


class Governor:
    """Time governor: picks which model tier predicts the NEXT sequence, from the time used so far.

    Tiers: 0 = full model, 1 = fallback (fewer trees), 2 = emergency (fewer still). It only ever moves down a tier,
    and only between two sequences (where every model's memory is reset anyway).
    Call next_tier(elapsed_seconds) once at the start of every sequence; it returns the tier to use.
      * tier 0 -> 1 when, after `decide_after` sequences, elapsed + remaining x (seconds per sequence so far)
        would pass `limit_s`. It re-checks at EVERY sequence, so a machine that is only just slow enough keeps the
        full model as long as the projection stays under the limit.
      * tier 1 -> 2 the same way with the fallback's own measured speed and `hard_s`, after `measure` sequences
        on the fallback.
      * A very slow machine is caught early: after `early_after` sequences in a tier, a projection above
        `early_factor` x that tier's limit switches at once instead of waiting for the full measurement.
    """

    def __init__(self, n_total, limit_s, hard_s=None, decide_after=20, measure=10, n_tiers=2,
                 early_after=5, early_factor=1.5):
        self.early_after, self.early_factor = early_after, early_factor
        self.n_total, self.limit_s, self.hard_s = n_total, limit_s, hard_s
        self.decide_after, self.measure, self.n_tiers = decide_after, measure, n_tiers
        self.tier, self.started = 0, 0
        self.tier_seq0, self.tier_t0 = 0, 0.0          # when the current tier began (sequence count, seconds)
        self.switches = []                             # (sequences started before the switch, new tier, projection s)

    def projection(self, elapsed):
        done = self.started - self.tier_seq0
        if done <= 0:
            return None
        rate = (elapsed - self.tier_t0) / done
        return elapsed + (self.n_total - self.started) * rate

    def next_tier(self, elapsed):
        if self.tier + 1 < self.n_tiers:
            limit = self.limit_s if self.tier == 0 else self.hard_s
            need = self.decide_after if self.tier == 0 else self.measure
            done = self.started - self.tier_seq0
            if limit is not None and done >= min(need, self.early_after):
                proj = self.projection(elapsed)
                bar = limit if done >= need else limit * self.early_factor
                if proj is not None and proj > bar:
                    self.tier += 1
                    self.tier_seq0, self.tier_t0 = self.started, elapsed
                    self.switches.append((self.started, self.tier, proj))
        self.started += 1
        return self.tier

    def summary(self):
        if not self.switches:
            return "no switch (full model for every sequence)"
        names = {1: "fallback", 2: "emergency"}
        return "; ".join(f"{names[t]} from sequence {s + 1} (projected {p / 60:.1f} min)" for s, t, p in self.switches)

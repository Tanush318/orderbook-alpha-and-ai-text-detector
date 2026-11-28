"""Hand-crafted causal features for the Alpha Connectome task (Constrained setup).

The SAME features have two implementations:
  * build_features_vectorized(X)  -> training: computes features for a whole sequence at once (fast).
  * OnlineFeatures.update(x)      -> inference: one row at a time, keeps state (what Kaggle needs).
A test checks that both give identical numbers. Both are CAUSAL: features for row t only use
rows 0..t of the same sequence (no look-ahead), as the rules require.

Feature GROUPS (each applied to all 112 raw columns unless noted):
  raw   : the raw values x                                                   (112)
  ema   : EMA of x with spans 10, 100, 1000 ("recent average")              (336)
          EMA = running average where recent rows count more. Update rule:
              ema = ema + alpha * (x - ema),   alpha = 2 / (span + 1),   first row: ema = x
  miss  : 1 if a5/a6/a7 holds the "missing" code -5.199                     (3)
  step  : how many rows of this sequence we have seen so far (0-based)      (1)
  dev   : x - ema_s for s = 10, 100, 1000   ("is it above its normal?")     (336)
  trend : ema10 - ema100, ema100 - ema1000  ("is it rising or falling?")    (224)
  long  : ema3000 and x - ema3000           ("long memory")                 (224)
  vol   : EMA of |x_t - x_{t-1}|, spans 100 and 1000 ("how jumpy is it?")   (224)

v1 used raw + ema + miss + step (452 features).
v2 (GROUPS below) adds dev + trend (1012 features): in our experiments dev gave +0.014 and trend +0.006
validation score, while long and vol did not help, so they are left out.
Why dev/trend help: a tree splits on ONE feature at a time, so it cannot compute "x minus its average"
on its own. Handing it these differences directly makes the patterns much easier to find.
"""
import numpy as np


def _raw_cols():
    # Built explicitly in the file's order. Never sort these names alphabetically!
    cols = []
    for inst in ("i0", "i1"):
        cols += [f"{inst}_p{i}" for i in range(22)]   # order-book prices  (0-10 bid, 11-21 ask)
        cols += [f"{inst}_v{i}" for i in range(22)]   # order-book volumes
        cols += [f"{inst}_dp{i}" for i in range(4)]   # trade prices
        cols += [f"{inst}_dv{i}" for i in range(4)]   # trade volumes
    cols += [f"a{i}" for i in range(8)]               # extra undisclosed features
    return cols


RAW_COLS = _raw_cols()
N_RAW = len(RAW_COLS)                     # 112
EMA_SPANS = (10, 100, 1000)
LONG_SPAN = 3000
VOL_SPANS = (100, 1000)
SENTINEL_COLS = ("a5", "a6", "a7")
SENTINEL_IDX = [RAW_COLS.index(c) for c in SENTINEL_COLS]
SENTINEL_THRESHOLD = -5.0                 # the missing code is -5.1993

ALL_GROUPS = ("raw", "ema", "miss", "step", "dev", "trend", "long", "vol")
V1_GROUPS = ("raw", "ema", "miss", "step")
GROUPS = V1_GROUPS + ("dev", "trend")     # <- the feature set the current model uses (v2)


def group_names(group):
    c = RAW_COLS
    if group == "raw":
        return list(c)
    if group == "ema":
        return [f"{x}_ema{s}" for s in EMA_SPANS for x in c]
    if group == "miss":
        return [f"{x}_missing" for x in SENTINEL_COLS]
    if group == "step":
        return ["step"]
    if group == "dev":
        return [f"{x}_dev{s}" for s in EMA_SPANS for x in c]
    if group == "trend":
        return [f"{x}_tr10_100" for x in c] + [f"{x}_tr100_1000" for x in c]
    if group == "long":
        return [f"{x}_ema{LONG_SPAN}" for x in c] + [f"{x}_dev{LONG_SPAN}" for x in c]
    if group == "vol":
        return [f"{x}_vol{s}" for s in VOL_SPANS for x in c]
    raise ValueError(group)


def feature_names(groups):
    return [n for g in groups for n in group_names(g)]


def group_columns(groups, subset):
    """Column indices (inside a matrix built with `groups`) that belong to the groups in `subset`."""
    idx, start = [], 0
    for g in groups:
        k = len(group_names(g))
        if g in subset:
            idx.extend(range(start, start + k))
        start += k
    return np.array(idx)


FEATURE_NAMES = feature_names(GROUPS)
N_FEATURES = len(FEATURE_NAMES)           # v2: 112 + 336 + 3 + 1 + 336 + 224 = 1012


def _blocks(groups, x, ema, ema_long, vol, step):
    """The formulas, shared by both versions so they cannot drift apart.
    Arrays have a leading row axis (vectorized) or none (online). ema = (ema10, ema100, ema1000)."""
    e10, e100, e1000 = ema
    out = []
    for g in groups:
        if g == "raw":
            out += [x]
        elif g == "ema":
            out += [e10, e100, e1000]
        elif g == "miss":
            out += [x[..., SENTINEL_IDX] < SENTINEL_THRESHOLD]
        elif g == "step":
            out += [step]
        elif g == "dev":
            out += [x - e10, x - e100, x - e1000]
        elif g == "trend":
            out += [e10 - e100, e100 - e1000]
        elif g == "long":
            out += [ema_long, x - ema_long]
        elif g == "vol":
            out += list(vol)
        else:
            raise ValueError(g)
    return out


def _alphas(spans):
    return (2.0 / (np.asarray(spans, dtype=np.float64) + 1.0))[:, None]   # shape (n_spans, 1)


def _ema_paths(X, alphas, start):
    """All EMAs of X, row by row, with EXACTLY the arithmetic the online version uses:
        e += alpha * (x - e)
    Returns (n_spans, n_rows, n_cols). We do not use pandas' ewm here on purpose: it gives the same
    values up to the last rounding bit, but "x - ema" features sit at exactly 0 whenever a column is
    constant, and a last-bit difference there (0 vs 1e-17) can send a row down a different tree branch.
    Using the identical recurrence makes training features and inference features bit-for-bit equal."""
    n = X.shape[0]
    e = np.array(start, dtype=np.float64)
    E = np.empty((len(alphas), n, X.shape[1]))
    E[:, 0] = e
    for t in range(1, n):
        e += alphas * (X[t] - e)
        E[:, t] = e
    return E


def build_vectorized(X, groups=GROUPS):
    """X: (n_rows, 112) raw values of ONE sequence, rows in order (step 0, 1, 2, ...).
    Returns (n_rows, n_features) float32. Row t only depends on rows 0..t."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    ema = tuple(_ema_paths(X, _alphas(EMA_SPANS), np.repeat(X[None, 0], len(EMA_SPANS), axis=0)))
    ema_long = _ema_paths(X, _alphas((LONG_SPAN,)), X[None, 0])[0] if "long" in groups else None
    vol = None
    if "vol" in groups:
        d = np.abs(np.diff(X, axis=0, prepend=X[:1]))                  # |x_t - x_{t-1}|, 0 on the first row
        vol = tuple(_ema_paths(d, _alphas(VOL_SPANS), np.zeros((len(VOL_SPANS), X.shape[1]))))
    step = np.arange(n, dtype=np.float64)[:, None]
    out = np.empty((n, len(feature_names(groups))), dtype=np.float32)
    pos = 0
    for b in _blocks(groups, X, ema, ema_long, vol, step):
        k = b.shape[1]
        out[:, pos:pos + k] = b
        pos += k
    return out


def build_features_vectorized(X):
    """Features of the current model (GROUPS) for one whole sequence."""
    return build_vectorized(X, GROUPS)


class OnlineFeatures:
    """Row-by-row version of build_vectorized. Call reset() when a new sequence starts."""

    def __init__(self, groups=GROUPS):
        self.groups = tuple(groups)
        self.n_features = len(feature_names(self.groups))
        self.use_long, self.use_vol = "long" in self.groups, "vol" in self.groups
        self.a_ema = _alphas(EMA_SPANS)                # shape (3, 1)
        self.a_long = _alphas((LONG_SPAN,))[0]
        self.a_vol = _alphas(VOL_SPANS)
        self.step_arr = np.zeros(1)
        self.out = np.empty(self.n_features, dtype=np.float32)   # float32 + contiguous: what LightGBM's C API needs
        self.reset()

    def reset(self):
        self.ema = None   # (3, 112) running averages, created from the first row
        self.ema_long = self.vol = self.prev = None
        self.step = 0

    def update(self, x):
        """x: the 112 raw values of the current row. Returns this row's feature vector (n_features,).
        NOTE: returns an internal buffer that is overwritten on the next call; copy it to keep it."""
        x = np.asarray(x, dtype=np.float64)
        if self.ema is None:
            self.ema = np.repeat(x[None, :], len(EMA_SPANS), axis=0)
            if self.use_long:
                self.ema_long = x.copy()
            if self.use_vol:
                self.vol = np.zeros((len(VOL_SPANS), N_RAW))
        else:
            self.ema += self.a_ema * (x - self.ema)
            if self.use_long:
                self.ema_long += self.a_long * (x - self.ema_long)
            if self.use_vol:
                self.vol += self.a_vol * (np.abs(x - self.prev) - self.vol)
        if self.use_vol:
            self.prev = x
        self.step_arr[0] = self.step
        out, pos = self.out, 0
        for b in _blocks(self.groups, x, self.ema, self.ema_long, self.vol, self.step_arr):
            k = b.shape[-1]
            out[pos:pos + k] = b
            pos += k
        self.step += 1
        return out

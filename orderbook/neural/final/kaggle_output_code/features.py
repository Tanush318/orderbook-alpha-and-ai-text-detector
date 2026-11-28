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

Candidate groups for v4 (tested in 06_experiments_v4, NOT in the model unless an experiment says so):
  fast  : EMA with spans 3 and 30, and x minus each ("very recent average")  (448)
  age   : rows since this column last changed ("how stale is this value?")   (112)
  range : x - highest so far, x - lowest so far in this sequence             (224)
  agg   : per instrument: mean bid price, mean ask price, ask - bid, mean bid volume, mean ask volume,
          bid - ask volume; plus their EMA(100) and value - EMA(100)         (36)
          Bid = columns 0-10, ask = columns 11-21 (stated by the task). We only use which SIDE a column
          is on, never the column number as a depth or price rank.
  xinst : instrument 0 minus instrument 1, same column; for x and for EMA(100) (104)

Candidate group for v5:
  lag   : x_t - x_(t-k) for k = 1, 2, 5, 10 ("how much did it move over the last k rows?")   (448)
          The plainest form of short-term memory. On the first k rows of a sequence, where row t-k does
          not exist yet, the first row of the sequence is used instead.

Candidate group for v6:
  vpair : for every pair of instrument-0 volume columns (i < j): v_i - v_j, and the same for their
          EMA(100)                                                                            (462)
          Why: in the data the best single volume column predicts t1 with weighted correlation 0.28, the
          best DIFFERENCE of two volume columns with 0.31 (and for t0: 0.08 vs 0.12). A tree splits on one
          feature at a time, so it cannot form a difference by itself; we hand it every pair and let the
          feature ranking keep the useful ones. Every pair is used, so no column is treated as a "level".

v1 used raw + ema + miss + step (452 features).
v2 (GROUPS below) adds dev + trend (1012 features): in our experiments dev gave +0.014 and trend +0.006
validation score, while long and vol did not help, so they are left out.
v3 keeps the 600 of those 1012 features that the v2 trees relied on most (97% of the total "gain") and
drops the other 412 (DROPPED below). This is FEATURE SELECTION: fewer columns means the feature matrix
is smaller, so twice as many training rows fit in memory.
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

FAST_SPANS = (3, 30)
LAGS = (1, 2, 5, 10)
VPAIR_COLS = [f"i0_v{i}" for i in range(22)]
VPAIRS = [(a, b) for a in range(22) for b in range(a + 1, 22)]                    # 231 pairs
VPAIR_I = np.array([RAW_COLS.index(VPAIR_COLS[a]) for a, b in VPAIRS])
VPAIR_J = np.array([RAW_COLS.index(VPAIR_COLS[b]) for a, b in VPAIRS])
AGG_SPAN = 100
I0_IDX = [i for i, c in enumerate(RAW_COLS) if c.startswith("i0_")]     # 52 columns of instrument 0
I1_IDX = [RAW_COLS.index("i1_" + RAW_COLS[i][3:]) for i in I0_IDX]      # the same 52 columns of instrument 1
SIDE_IDX = {(inst, kind, side): [RAW_COLS.index(f"{inst}_{kind}{i}") for i in rng]
            for inst in ("i0", "i1") for kind in ("p", "v")
            for side, rng in (("bid", range(0, 11)), ("ask", range(11, 22)))}
AGG_NAMES = [f"{inst}_{n}" for inst in ("i0", "i1")
             for n in ("pbid", "pask", "pask_minus_pbid", "vbid", "vask", "vbid_minus_vask")]

ALL_GROUPS = ("raw", "ema", "miss", "step", "dev", "trend", "long", "vol")
V4_GROUPS = ("fast", "age", "range", "agg", "xinst")     # candidates for v4
V5_GROUPS = ("lag",)                                     # candidate for v5
V6_GROUPS = ("vpair",)                                   # candidate for v6
EVERY_GROUP = ALL_GROUPS + V4_GROUPS + V5_GROUPS + V6_GROUPS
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
    if group == "fast":
        return [f"{x}_ema{s}" for s in FAST_SPANS for x in c] + [f"{x}_dev{s}" for s in FAST_SPANS for x in c]
    if group == "age":
        return [f"{x}_age" for x in c]
    if group == "range":
        return [f"{x}_below_max" for x in c] + [f"{x}_above_min" for x in c]
    if group == "agg":
        return (list(AGG_NAMES) + [f"{n}_ema{AGG_SPAN}" for n in AGG_NAMES]
                + [f"{n}_dev{AGG_SPAN}" for n in AGG_NAMES])
    if group == "xinst":
        return ([f"{c[i]}_minus_i1" for i in I0_IDX] + [f"{c[i]}_ema100_minus_i1" for i in I0_IDX])
    if group == "lag":
        return [f"{x}_lag{k}" for k in LAGS for x in c]
    if group == "vpair":
        return ([f"{VPAIR_COLS[a]}_minus_v{b}" for a, b in VPAIRS]
                + [f"{VPAIR_COLS[a]}_minus_v{b}_ema100" for a, b in VPAIRS])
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


FULL_NAMES = feature_names(GROUPS)       # v2's 1012 features: 112 + 336 + 3 + 1 + 336 + 224

# Feature selection (v3). The 412 features below got the least "gain" in the trained v2 models
# (gain = how much a feature improved the fit, averaged over the t0 and the t1 model); together they
# carried only 3% of it. The list was computed once from the v2 models (models/v2/feature_gain_v2.csv).
DROPPED = """
i0_dv0 i1_p0 i1_p1 i1_p2 i1_p3 i1_p4 i1_p6 i1_p7 i1_p8 i1_p9 i1_p10 i1_p11 i1_p12 i1_p14 i1_p15 i1_p16 i1_p17
i1_p18 i1_p19 i1_p20 i1_p21 i1_dp0 i1_dp1 i1_dp2 i1_dp3 i1_dv0 i1_dv3 a1 a4 i0_p0_ema10 i0_p6_ema10
i0_p10_ema10 i0_p14_ema10 i0_p21_ema10 i0_dv3_ema10 i1_p0_ema10 i1_p1_ema10 i1_p3_ema10 i1_p4_ema10
i1_p6_ema10 i1_p7_ema10 i1_p9_ema10 i1_p10_ema10 i1_p11_ema10 i1_p14_ema10 i1_p15_ema10 i1_p16_ema10
i1_p18_ema10 i1_p19_ema10 i1_p21_ema10 i1_dp3_ema10 i1_dv0_ema10 i1_dv3_ema10 a1_ema10 a4_ema10 i0_p14_ema100
i0_p15_ema100 i0_p21_ema100 i1_p0_ema100 i1_p2_ema100 i1_p3_ema100 i1_p6_ema100 i1_p8_ema100 i1_p10_ema100
i1_p14_ema100 i1_p15_ema100 i1_p16_ema100 i1_p19_ema100 i1_p20_ema100 i1_p21_ema100 a1_ema100 a5_missing
a6_missing a7_missing i0_p0_dev10 i0_p1_dev10 i0_p2_dev10 i0_p3_dev10 i0_p6_dev10 i0_p7_dev10 i0_p10_dev10
i0_p13_dev10 i0_p14_dev10 i0_p15_dev10 i0_p16_dev10 i0_p18_dev10 i0_p19_dev10 i0_p21_dev10 i0_v1_dev10
i0_v7_dev10 i0_v10_dev10 i0_v11_dev10 i0_v12_dev10 i0_v14_dev10 i0_v18_dev10 i0_dp0_dev10 i0_dp1_dev10
i0_dp2_dev10 i0_dp3_dev10 i0_dv1_dev10 i0_dv3_dev10 i1_p0_dev10 i1_p1_dev10 i1_p2_dev10 i1_p3_dev10
i1_p4_dev10 i1_p6_dev10 i1_p7_dev10 i1_p9_dev10 i1_p10_dev10 i1_p11_dev10 i1_p13_dev10 i1_p14_dev10
i1_p15_dev10 i1_p16_dev10 i1_p17_dev10 i1_p18_dev10 i1_p19_dev10 i1_p20_dev10 i1_p21_dev10 i1_v1_dev10
i1_v2_dev10 i1_v3_dev10 i1_v5_dev10 i1_v6_dev10 i1_v7_dev10 i1_v8_dev10 i1_v9_dev10 i1_v10_dev10 i1_v11_dev10
i1_v12_dev10 i1_v13_dev10 i1_v14_dev10 i1_v16_dev10 i1_v17_dev10 i1_v18_dev10 i1_v20_dev10 i1_v21_dev10
i1_dp0_dev10 i1_dp1_dev10 i1_dp2_dev10 i1_dp3_dev10 i1_dv0_dev10 i1_dv1_dev10 i1_dv2_dev10 i1_dv3_dev10
a0_dev10 a1_dev10 a2_dev10 a4_dev10 a5_dev10 a7_dev10 i0_p1_dev100 i0_p2_dev100 i0_p3_dev100 i0_p4_dev100
i0_p6_dev100 i0_p7_dev100 i0_p8_dev100 i0_p9_dev100 i0_p10_dev100 i0_p12_dev100 i0_p13_dev100 i0_p16_dev100
i0_p18_dev100 i0_p19_dev100 i0_p20_dev100 i0_p21_dev100 i0_v1_dev100 i0_v3_dev100 i0_v8_dev100 i0_v10_dev100
i0_v11_dev100 i0_v12_dev100 i0_v14_dev100 i0_v16_dev100 i0_dp0_dev100 i0_dp1_dev100 i0_dp2_dev100
i0_dp3_dev100 i0_dv0_dev100 i0_dv3_dev100 i1_p0_dev100 i1_p1_dev100 i1_p2_dev100 i1_p3_dev100 i1_p4_dev100
i1_p5_dev100 i1_p6_dev100 i1_p7_dev100 i1_p8_dev100 i1_p9_dev100 i1_p10_dev100 i1_p11_dev100 i1_p12_dev100
i1_p13_dev100 i1_p14_dev100 i1_p15_dev100 i1_p16_dev100 i1_p17_dev100 i1_p18_dev100 i1_p19_dev100
i1_p20_dev100 i1_p21_dev100 i1_v0_dev100 i1_v1_dev100 i1_v2_dev100 i1_v3_dev100 i1_v4_dev100 i1_v5_dev100
i1_v6_dev100 i1_v7_dev100 i1_v8_dev100 i1_v9_dev100 i1_v10_dev100 i1_v11_dev100 i1_v12_dev100 i1_v13_dev100
i1_v14_dev100 i1_v15_dev100 i1_v16_dev100 i1_v17_dev100 i1_v18_dev100 i1_v19_dev100 i1_v20_dev100
i1_v21_dev100 i1_dp0_dev100 i1_dp1_dev100 i1_dp2_dev100 i1_dp3_dev100 i1_dv0_dev100 i1_dv1_dev100
i1_dv2_dev100 i1_dv3_dev100 a0_dev100 a1_dev100 a3_dev100 a4_dev100 a5_dev100 a7_dev100 i0_p0_dev1000
i0_p1_dev1000 i0_p6_dev1000 i0_p7_dev1000 i0_p10_dev1000 i0_p15_dev1000 i0_p16_dev1000 i0_p19_dev1000
i0_v10_dev1000 i1_p0_dev1000 i1_p1_dev1000 i1_p2_dev1000 i1_p3_dev1000 i1_p4_dev1000 i1_p5_dev1000
i1_p6_dev1000 i1_p7_dev1000 i1_p8_dev1000 i1_p9_dev1000 i1_p11_dev1000 i1_p12_dev1000 i1_p13_dev1000
i1_p15_dev1000 i1_p16_dev1000 i1_p18_dev1000 i1_p19_dev1000 i1_p20_dev1000 i1_p21_dev1000 i1_v5_dev1000
i1_v6_dev1000 i1_v7_dev1000 i1_v8_dev1000 i1_v10_dev1000 i1_v11_dev1000 i1_v12_dev1000 i1_v14_dev1000
i1_v18_dev1000 i1_v19_dev1000 i1_dp0_dev1000 i1_dp1_dev1000 i1_dp2_dev1000 i1_dp3_dev1000 a1_dev1000
a4_dev1000 a5_dev1000 i0_p0_tr10_100 i0_p1_tr10_100 i0_p2_tr10_100 i0_p3_tr10_100 i0_p4_tr10_100
i0_p5_tr10_100 i0_p6_tr10_100 i0_p7_tr10_100 i0_p9_tr10_100 i0_p10_tr10_100 i0_p11_tr10_100 i0_p12_tr10_100
i0_p13_tr10_100 i0_p14_tr10_100 i0_p15_tr10_100 i0_p16_tr10_100 i0_p18_tr10_100 i0_p19_tr10_100
i0_p20_tr10_100 i0_p21_tr10_100 i0_v1_tr10_100 i0_v3_tr10_100 i0_v5_tr10_100 i0_v8_tr10_100 i0_v10_tr10_100
i0_v11_tr10_100 i0_v12_tr10_100 i0_v14_tr10_100 i0_v16_tr10_100 i0_v18_tr10_100 i0_dp0_tr10_100
i0_dp3_tr10_100 i0_dv0_tr10_100 i0_dv3_tr10_100 i1_p0_tr10_100 i1_p1_tr10_100 i1_p2_tr10_100 i1_p3_tr10_100
i1_p4_tr10_100 i1_p5_tr10_100 i1_p6_tr10_100 i1_p7_tr10_100 i1_p8_tr10_100 i1_p9_tr10_100 i1_p10_tr10_100
i1_p11_tr10_100 i1_p12_tr10_100 i1_p13_tr10_100 i1_p14_tr10_100 i1_p15_tr10_100 i1_p16_tr10_100
i1_p18_tr10_100 i1_p19_tr10_100 i1_p20_tr10_100 i1_p21_tr10_100 i1_v0_tr10_100 i1_v1_tr10_100 i1_v2_tr10_100
i1_v3_tr10_100 i1_v4_tr10_100 i1_v5_tr10_100 i1_v6_tr10_100 i1_v7_tr10_100 i1_v8_tr10_100 i1_v9_tr10_100
i1_v10_tr10_100 i1_v11_tr10_100 i1_v12_tr10_100 i1_v13_tr10_100 i1_v14_tr10_100 i1_v15_tr10_100
i1_v16_tr10_100 i1_v17_tr10_100 i1_v18_tr10_100 i1_v19_tr10_100 i1_v20_tr10_100 i1_v21_tr10_100
i1_dp0_tr10_100 i1_dp1_tr10_100 i1_dp2_tr10_100 i1_dp3_tr10_100 i1_dv0_tr10_100 i1_dv1_tr10_100
i1_dv3_tr10_100 a1_tr10_100 a2_tr10_100 a3_tr10_100 a4_tr10_100 a5_tr10_100 i0_p0_tr100_1000 i0_p1_tr100_1000
i0_p2_tr100_1000 i0_p3_tr100_1000 i0_p6_tr100_1000 i0_p7_tr100_1000 i0_p10_tr100_1000 i0_p13_tr100_1000
i0_p14_tr100_1000 i0_p15_tr100_1000 i0_p16_tr100_1000 i0_p18_tr100_1000 i0_p19_tr100_1000 i0_p20_tr100_1000
i0_p21_tr100_1000 i0_dp3_tr100_1000 i1_p0_tr100_1000 i1_p1_tr100_1000 i1_p2_tr100_1000 i1_p3_tr100_1000
i1_p4_tr100_1000 i1_p6_tr100_1000 i1_p7_tr100_1000 i1_p9_tr100_1000 i1_p10_tr100_1000 i1_p11_tr100_1000
i1_p14_tr100_1000 i1_p15_tr100_1000 i1_p16_tr100_1000 i1_p18_tr100_1000 i1_p19_tr100_1000 i1_p20_tr100_1000
i1_p21_tr100_1000 i1_dv0_tr100_1000 i1_dv3_tr100_1000 a0_tr100_1000 a4_tr100_1000 a7_tr100_1000
""".split()
assert len(set(DROPPED)) == len(DROPPED) and set(DROPPED) <= set(FULL_NAMES)
_dropped = set(DROPPED)
KEEP_IDX = np.array([i for i, n in enumerate(FULL_NAMES) if n not in _dropped])   # columns of the full matrix we keep
FEATURE_NAMES = [FULL_NAMES[i] for i in KEEP_IDX]
N_FEATURES = len(FEATURE_NAMES)           # v3: 600


# The 8 "sides" in a fixed order: per instrument -> bid prices, ask prices, bid volumes, ask volumes.
AGG_IDX = np.array([SIDE_IDX[(inst, kind, side)] for inst in ("i0", "i1")
                    for kind, side in (("p", "bid"), ("p", "ask"), ("v", "bid"), ("v", "ask"))])   # shape (8, 11)


def _agg(x):
    """Side averages per instrument (12 values): mean bid price, mean ask price, ask - bid,
    mean bid volume, mean ask volume, bid - ask volume. Hands the trees a few column MIXES directly.

    The sums use np.cumsum, which adds strictly left to right, one number at a time. (np.sum may add in a
    different order for a whole matrix than for a single row, which changes the last digit.) So the
    whole-sequence version and the row-by-row version do EXACTLY the same arithmetic."""
    if x.ndim == 1:                                             # one row (inference): a flat take is cheaper
        m = np.cumsum(x.take(_AGG_FLAT).reshape(8, 11), axis=1)[:, -1] / 11.0
    else:
        m = np.cumsum(x[..., AGG_IDX], axis=-1)[..., -1] / 11.0  # (..., 8): the mean of each side
    out = np.empty(m.shape[:-1] + (12,))
    out[..., _AGG_MEAN] = m                                     # pbid, pask, vbid, vask for i0 then i1
    out[..., _AGG_PSPREAD] = m[..., _AGG_ASK_P] - m[..., _AGG_BID_P]   # ask price - bid price
    out[..., _AGG_VDIFF] = m[..., _AGG_BID_V] - m[..., _AGG_ASK_V]     # bid volume - ask volume
    return out


# index arrays for _agg, made once (building them from Python lists on every row cost about 10 us per row)
_AGG_FLAT = AGG_IDX.ravel()
_AGG_MEAN = np.array([0, 1, 3, 4, 6, 7, 9, 10])
_AGG_PSPREAD, _AGG_VDIFF = np.array([2, 8]), np.array([5, 11])
_AGG_ASK_P, _AGG_BID_P = np.array([1, 5]), np.array([0, 4])
_AGG_BID_V, _AGG_ASK_V = np.array([2, 6]), np.array([3, 7])


def _blocks(groups, x, ema, ema_long, vol, step, ex=None):
    """The formulas, shared by both versions so they cannot drift apart.
    Arrays have a leading row axis (vectorized) or none (online). ema = (ema10, ema100, ema1000).
    ex = extra running values needed only by the v4 candidate groups."""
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
        elif g == "fast":
            f3, f30 = ex["fast"]
            out += [f3, f30, x - f3, x - f30]
        elif g == "age":
            out += [ex["age"]]
        elif g == "range":
            out += [x - ex["cmax"], x - ex["cmin"]]
        elif g == "agg":
            out += [ex["agg"], ex["agg_ema"], ex["agg"] - ex["agg_ema"]]
        elif g == "xinst":
            out += [x[..., I0_IDX] - x[..., I1_IDX], e100[..., I0_IDX] - e100[..., I1_IDX]]
        elif g == "lag":
            out += [x - past for past in ex["lag"]]                 # ex["lag"][j] = the row LAGS[j] steps ago
        elif g == "vpair":
            out += [x[..., VPAIR_I] - x[..., VPAIR_J], e100[..., VPAIR_I] - e100[..., VPAIR_J]]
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
    ex = {}
    if "fast" in groups:
        ex["fast"] = tuple(_ema_paths(X, _alphas(FAST_SPANS), np.repeat(X[None, 0], len(FAST_SPANS), axis=0)))
    if "age" in groups:
        t = np.arange(n)[:, None]
        changed = np.ones(X.shape, dtype=bool)                         # the first row counts as "just changed"
        changed[1:] = X[1:] != X[:-1]
        last_change = np.maximum.accumulate(np.where(changed, t, 0), axis=0)   # row of the latest change so far
        ex["age"] = (t - last_change).astype(np.float64)
    if "range" in groups:
        ex["cmax"] = np.maximum.accumulate(X, axis=0)                  # highest value so far (past rows only)
        ex["cmin"] = np.minimum.accumulate(X, axis=0)
    if "agg" in groups:
        A = _agg(X)
        ex["agg"] = A
        ex["agg_ema"] = _ema_paths(A, _alphas((AGG_SPAN,)), A[None, 0])[0]
    if "lag" in groups:
        rows = np.arange(n)
        ex["lag"] = tuple(X[np.maximum(rows - k, 0)] for k in LAGS)    # row t-k, or row 0 while t < k
    step = np.arange(n, dtype=np.float64)[:, None]
    out = np.empty((n, len(feature_names(groups))), dtype=np.float32)
    pos = 0
    for b in _blocks(groups, X, ema, ema_long, vol, step, ex):
        k = b.shape[1]
        out[:, pos:pos + k] = b
        pos += k
    return out


def build_features_vectorized(X):
    """The v3 feature set for one whole sequence: GROUPS, then only the kept columns."""
    return build_vectorized(X, GROUPS)[:, KEEP_IDX]


# ---- feature lists chosen by a model (v4): a model names the features it wants, we work out the rest
MODEL_GROUPS = GROUPS + ("fast", "agg", "range", "lag", "vpair")       # every group a model may take features from


def plan_features(names):
    """names: the features a model was trained on, in the model's order.
    Returns (groups, idx): the feature groups we must compute, and the position of every wanted feature
    inside the vector built from those groups. Groups nobody asked for are not computed at all."""
    names = list(names)
    wanted = set(names)
    assert len(wanted) == len(names), "duplicate feature names"
    groups = tuple(g for g in MODEL_GROUPS if wanted & set(group_names(g)))
    pos = {n: i for i, n in enumerate(feature_names(groups))}
    unknown = [n for n in names if n not in pos]
    assert not unknown, f"unknown features: {unknown[:5]}"
    return groups, np.array([pos[n] for n in names])


def build_selected(X, groups, idx):
    """Whole-sequence twin of OnlineFeatures(groups, keep=idx)."""
    return build_vectorized(X, groups)[:, idx]


# ---- Compiled row update (numba) -------------------------------------------------------------------------------
# The row-by-row update above is many small numpy calls; each costs about a microsecond of Python overhead, which
# adds up to 30-40 us per row for the v4 feature set. The function below does the same arithmetic in one compiled
# loop: the same operations in the same order on the same float64 numbers, so the features are BIT-FOR-BIT equal
# (tests/test_features_exp.py checks this against the whole-sequence version). It covers the groups our final models
# use; any other group, or a machine without numba, uses the numpy path above automatically.
_NB_CODES = {"raw": 0, "ema": 1, "miss": 2, "step": 3, "dev": 4, "trend": 5, "fast": 6, "agg": 7}
try:
    import numba as _nb
except Exception:                                                     # pragma: no cover
    _nb = None

if _nb is not None:
    @_nb.njit(cache=True)
    def _nb_update(x32, first, step, codes, ema, a_ema, fast, a_fast, agg_ema, a_agg, agg_idx, sent_idx, sent_thr,
                   full, keep, out):
        n = x32.shape[0]
        x = np.empty(n)
        for i in range(n):
            x[i] = np.float64(x32[i])
        # running averages: the same recurrence as the numpy path, e += a * (x - e)
        if first:
            for s in range(ema.shape[0]):
                for i in range(n):
                    ema[s, i] = x[i]
            for s in range(fast.shape[0]):
                for i in range(n):
                    fast[s, i] = x[i]
        else:
            for s in range(ema.shape[0]):
                a = a_ema[s]
                for i in range(n):
                    ema[s, i] = ema[s, i] + a * (x[i] - ema[s, i])
            for s in range(fast.shape[0]):
                a = a_fast[s]
                for i in range(n):
                    fast[s, i] = fast[s, i] + a * (x[i] - fast[s, i])
        # side averages (agg): sum left to right like np.cumsum, then / 11
        m = np.empty(8)
        for j in range(8):
            acc = x[agg_idx[j, 0]]
            for q in range(1, agg_idx.shape[1]):
                acc = acc + x[agg_idx[j, q]]
            m[j] = acc / 11.0
        ag = np.empty(12)
        ag[0] = m[0]; ag[1] = m[1]; ag[3] = m[2]; ag[4] = m[3]; ag[6] = m[4]; ag[7] = m[5]; ag[9] = m[6]; ag[10] = m[7]
        ag[2] = m[1] - m[0]; ag[8] = m[5] - m[4]
        ag[5] = m[2] - m[3]; ag[11] = m[6] - m[7]
        if first:
            for j in range(12):
                agg_ema[j] = ag[j]
        else:
            for j in range(12):
                agg_ema[j] = agg_ema[j] + a_agg * (ag[j] - agg_ema[j])
        # write the blocks in the order of `codes` (the model's group order), cast to float32 like the numpy path
        pos = 0
        for c in codes:
            if c == 0:
                for i in range(n):
                    full[pos + i] = np.float32(x[i])
                pos += n
            elif c == 1:
                for s in range(ema.shape[0]):
                    for i in range(n):
                        full[pos + i] = np.float32(ema[s, i])
                    pos += n
            elif c == 2:
                for j in range(sent_idx.shape[0]):
                    full[pos + j] = np.float32(1.0 if x[sent_idx[j]] < sent_thr else 0.0)
                pos += sent_idx.shape[0]
            elif c == 3:
                full[pos] = np.float32(np.float64(step))
                pos += 1
            elif c == 4:
                for s in range(ema.shape[0]):
                    for i in range(n):
                        full[pos + i] = np.float32(x[i] - ema[s, i])
                    pos += n
            elif c == 5:
                for s in range(ema.shape[0] - 1):
                    for i in range(n):
                        full[pos + i] = np.float32(ema[s, i] - ema[s + 1, i])
                    pos += n
            elif c == 6:
                for s in range(fast.shape[0]):
                    for i in range(n):
                        full[pos + i] = np.float32(fast[s, i])
                    pos += n
                for s in range(fast.shape[0]):
                    for i in range(n):
                        full[pos + i] = np.float32(x[i] - fast[s, i])
                    pos += n
            elif c == 7:
                for j in range(12):
                    full[pos + j] = np.float32(ag[j])
                for j in range(12):
                    full[pos + 12 + j] = np.float32(agg_ema[j])
                for j in range(12):
                    full[pos + 24 + j] = np.float32(ag[j] - agg_ema[j])
                pos += 36
        for j in range(keep.shape[0]):
            out[j] = full[keep[j]]


class OnlineFeatures:
    """Row-by-row version of build_vectorized. Call reset() when a new sequence starts.
    OnlineFeatures() with no arguments = the v3 feature set (GROUPS, kept columns only), i.e. the row-by-row
    twin of build_features_vectorized. With `groups` it computes those groups; `keep` (column positions, in any
    order) then picks the columns to return, like build_selected."""

    def __init__(self, groups=None, keep=None):
        if groups is None:                                   # no arguments = the v3 feature set
            keep = KEEP_IDX
        self.keep = None if keep is None else np.asarray(keep)
        self.groups = g = tuple(GROUPS if groups is None else groups)
        self.n_features = len(feature_names(self.groups))
        self.use_long, self.use_vol = "long" in g, "vol" in g
        self.use_fast, self.use_age, self.use_range, self.use_agg = "fast" in g, "age" in g, "range" in g, "agg" in g
        self.use_lag = "lag" in g
        self.use_extra = self.use_fast or self.use_age or self.use_range or self.use_agg or self.use_lag
        self.a_ema = _alphas(EMA_SPANS)                # shape (3, 1)
        self.a_long = _alphas((LONG_SPAN,))[0]
        self.a_vol = _alphas(VOL_SPANS)
        self.a_fast = _alphas(FAST_SPANS)
        self.a_agg = _alphas((AGG_SPAN,))[0]
        self.step_arr = np.zeros(1)
        self.out = np.empty(self.n_features, dtype=np.float32)   # float32 + contiguous: what LightGBM's C API needs
        if self.keep is not None:
            self.selected = np.empty(len(self.keep), dtype=np.float32)
            self.n_features = len(self.keep)
        # compiled path: only for groups it implements, and only if numba is installed
        self.compiled = _nb is not None and set(g) <= set(_NB_CODES)
        if self.compiled:
            self._codes = np.array([_NB_CODES[x] for x in g], dtype=np.int64)
            self._keep = (np.arange(len(self.out)) if self.keep is None else self.keep).astype(np.int64)
            self._res = np.empty(len(self._keep), dtype=np.float32)
            self._a_ema = self.a_ema[:, 0].copy()
            self._a_fast = self.a_fast[:, 0].copy()
            self._agg_idx = AGG_IDX.astype(np.int64)
            self._sent_idx = np.array(SENTINEL_IDX, dtype=np.int64)
            self._ema = np.zeros((len(EMA_SPANS), N_RAW))
            self._fast = np.zeros((len(FAST_SPANS) if self.use_fast else 0, N_RAW))
            self._agg_ema = np.zeros(12)
        self.reset()

    def reset(self):
        self.ema = None   # (3, 112) running averages, created from the first row
        self.ema_long = self.vol = self.prev = None
        self.ema_fast = self.age = self.cmax = self.cmin = self.agg_ema = None
        self.hist = self.row0 = None      # lag: the last max(LAGS) rows (a ring buffer) and the first row
        self.step = 0
        self._first = True                # compiled path: the next row is the first of a sequence

    def update(self, x):
        """x: the 112 raw values of the current row. Returns this row's feature vector (n_features,).
        NOTE: returns an internal buffer that is overwritten on the next call; copy it to keep it."""
        if self.compiled:
            x32 = np.ascontiguousarray(x, dtype=np.float32)
            _nb_update(x32, self._first, self.step, self._codes, self._ema, self._a_ema, self._fast, self._a_fast,
                       self._agg_ema, float(self.a_agg[0]) if np.ndim(self.a_agg) else float(self.a_agg),
                       self._agg_idx, self._sent_idx, SENTINEL_THRESHOLD, self.out, self._keep, self._res)
            self._first = False
            self.step += 1
            return self._res
        x = np.asarray(x, dtype=np.float64)
        first = self.ema is None
        if first:
            self.ema = np.repeat(x[None, :], len(EMA_SPANS), axis=0)
            if self.use_long:
                self.ema_long = x.copy()
            if self.use_vol:
                self.vol = np.zeros((len(VOL_SPANS), N_RAW))
            if self.use_fast:
                self.ema_fast = np.repeat(x[None, :], len(FAST_SPANS), axis=0)
            if self.use_age:
                self.age = np.zeros(N_RAW)
            if self.use_range:
                self.cmax, self.cmin = x.copy(), x.copy()
            if self.use_lag:
                self.hist, self.row0 = np.empty((max(LAGS), N_RAW)), x.copy()
        else:
            self.ema += self.a_ema * (x - self.ema)
            if self.use_long:
                self.ema_long += self.a_long * (x - self.ema_long)
            if self.use_vol:
                self.vol += self.a_vol * (np.abs(x - self.prev) - self.vol)
            if self.use_fast:
                self.ema_fast += self.a_fast * (x - self.ema_fast)
            if self.use_age:
                self.age = np.where(x != self.prev, 0.0, self.age + 1.0)
            if self.use_range:
                np.maximum(self.cmax, x, out=self.cmax)
                np.minimum(self.cmin, x, out=self.cmin)
        ex = None
        if self.use_extra:
            ex = {"fast": self.ema_fast, "age": self.age, "cmax": self.cmax, "cmin": self.cmin}
            if self.use_lag:
                # row t-k sits in slot (t-k) % size of the ring buffer; before row k exists we use the first row.
                # Read first, then store the current row (for k = size the slot read is the one overwritten).
                t, size = self.step, len(self.hist)
                ex["lag"] = tuple(self.hist[(t - k) % size] if t >= k else self.row0 for k in LAGS)
            if self.use_agg:
                a = _agg(x)
                if first:
                    self.agg_ema = a.copy()
                else:
                    self.agg_ema += self.a_agg * (a - self.agg_ema)
                ex["agg"], ex["agg_ema"] = a, self.agg_ema
        if self.use_vol or self.use_age:
            self.prev = x
        self.step_arr[0] = self.step
        out, pos = self.out, 0
        for b in _blocks(self.groups, x, self.ema, self.ema_long, self.vol, self.step_arr, ex):
            k = b.shape[-1]
            out[pos:pos + k] = b
            pos += k
        if self.use_lag:
            self.hist[self.step % len(self.hist)] = x            # after the lag features were written to `out`
        self.step += 1
        if self.keep is not None:
            return np.take(out, self.keep, out=self.selected)    # only the columns the model was trained on
        return out

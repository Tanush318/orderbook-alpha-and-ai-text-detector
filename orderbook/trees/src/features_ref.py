"""Reference feature code ("v3" features of a reference notebook).
Used as a GUIDE: only the feature recipe is taken; every model
we submit is trained on the competition's train.parquet + validation.parquet only.

What it computes per row (all causal: rows 0..t of one sequence, reset per sequence):
  * 131 series = the 112 inputs + 19 linear mixes (side averages, mid, gap, volumes, imbalance, trade means, i0-i1 mid)
  * for each series 13 forms: raw, changes over 5/20/100 rows, deviations from rolling means over 5/20/100/1000/5000
    rows and from the mean since the start, rolling standard deviations over 20/100/1000 rows
  * rolling means of the trade (flow) series
  * a DECODED price path per instrument: ORIENT gives each of the 22 price columns a direction sign, so a change of the
    book can be read as an up or down move; from these moves: net moves, EMAs, activity, run-up, draw-down, ...
Copied unchanged except: INPUT_COLS comes from our features.RAW_COLS (the same 112 names in the same order).
"""
from features import RAW_COLS as INPUT_COLS
# ===== V3-1: all features in one numba "step" function =====
# Needs INPUT_COLS (the 112 input column names) from the setup cell.
import numpy as np, time
from numba import njit

# ---------- part A: settings ----------
S_WINDOWS = np.array([5, 20, 100, 1000, 5000])       # rolling windows (rows)
BUF = 5000                                           # how many past rows we remember
FORMS_V3 = ["raw", "diff5", "diff20", "diff100", "dev5", "dev20", "dev100", "dev1000", "dev5000",
            "devexp", "std20", "std100", "std1000"]
NF = len(FORMS_V3)
MEAN_WINDOWS = [5, 20, 100, 1000]                    # rolling means kept for the flow columns

ORIENT = np.array([-1, 1, 1, -1, 1, -1, 1, -1, -1, 1, -1, 1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1], dtype=np.float64)
HALFLIVES = np.array([5.0, 20.0, 100.0, 500.0, 2000.0])
ACT_HALFLIVES = np.array([20.0, 100.0, 500.0])
ALPHA = 1.0 - np.exp(-np.log(2.0) / HALFLIVES)
ALPHA_A = 1.0 - np.exp(-np.log(2.0) / ACT_HALFLIVES)
NETS = np.array([2, 4, 8, 16, 32])
WINDOWS = np.array([100, 1000])
REG_COLS = np.array([1, 13, 18])
LAG_COLS_I0 = np.array([0, 3, 8, 14, 15, 21])
LAG_COLS_I1 = np.array([0, 15])

def derived_series():
    """Linear combinations of the 112 inputs: name -> {column: weight}. Same as v2."""
    d = {}
    for i in (0, 1):
        p = lambda k: f"i{i}_p{k}"; v = lambda k: f"i{i}_v{k}"
        bid  = {p(k): 1 / 11 for k in range(0, 11)}
        ask  = {p(k): 1 / 11 for k in range(11, 22)}
        bidv = {v(k): 1.0 for k in range(0, 11)}
        askv = {v(k): 1.0 for k in range(11, 22)}
        d[f"i{i}_bid_avg"] = bid
        d[f"i{i}_ask_avg"] = ask
        d[f"i{i}_mid"]     = {c: w / 2 for c, w in {**bid, **ask}.items()}
        d[f"i{i}_gap"]     = {**{c: -w for c, w in bid.items()}, **ask}
        d[f"i{i}_bidvol"]  = bidv
        d[f"i{i}_askvol"]  = askv
        d[f"i{i}_volimb"]  = {**bidv, **{c: -w for c, w in askv.items()}}
        d[f"i{i}_dp_mean"] = {f"i{i}_dp{k}": 0.25 for k in range(4)}
        d[f"i{i}_dv_sum"]  = {f"i{i}_dv{k}": 1.0 for k in range(4)}
    d["x_mid_diff"] = {**d["i0_mid"], **{c: -w for c, w in d["i1_mid"].items()}}
    return d

def decoded_feature_names(inst):
    lag_cols = LAG_COLS_I0 if inst == 0 else LAG_COLS_I1
    n = [f"d{inst}_pend", f"d{inst}_last_dir", f"d{inst}_since"]
    n += [f"d{inst}_net{k}" for k in NETS]
    n += [f"d{inst}_ema{int(h)}" for h in HALFLIVES]
    n += [f"d{inst}_act{int(h)}" for h in ACT_HALFLIVES]
    for w in WINDOWS:
        n += [f"d{inst}_runup{w}", f"d{inst}_drawdown{w}", f"d{inst}_Mdev{w}"]
    n += [f"d{inst}_Mdevexp"]
    n += [f"d{inst}_tick{c}" for c in REG_COLS]
    n += [f"d{inst}_stab{c}_lag{j}" for j in (1, 2, 3) for c in lag_cols]
    return n

# ---------- layout: everything that depends only on the column names (fixed numbers for numba) ----------
_canon = {c: i for i, c in enumerate(INPUT_COLS)}
_der = derived_series()
D_MAT = np.zeros((len(INPUT_COLS), len(_der)))                 # weights that turn 112 inputs into the 19 derived series
for _j, (_name, _weights) in enumerate(_der.items()):
    for _c, _w in _weights.items():
        D_MAT[_canon[_c], _j] = _w
SERIES_NAMES = INPUT_COLS + list(_der)
N_RAW, N_SER = len(INPUT_COLS), len(SERIES_NAMES)
FLOW_NAMES = [s for s in SERIES_NAMES if "_dp" in s or "_dv" in s]
FLOW_IDX = np.array([SERIES_NAMES.index(s) for s in FLOW_NAMES])
FEATURE_NAMES_V3 = [f"{s}_{f}" for s in SERIES_NAMES for f in FORMS_V3]
OFF_FLOW = len(FEATURE_NAMES_V3); FEATURE_NAMES_V3 += [f"{s}_mean{w}" for s in FLOW_NAMES for w in MEAN_WINDOWS]
OFF_D0 = len(FEATURE_NAMES_V3);   FEATURE_NAMES_V3 += decoded_feature_names(0)
OFF_D1 = len(FEATURE_NAMES_V3);   FEATURE_NAMES_V3 += decoded_feature_names(1)
N_FEAT = len(FEATURE_NAMES_V3)
P_IDX = np.array([[_canon[f"i{i}_p{k}"] for k in range(22)] for i in (0, 1)])   # where each instrument's 22 price columns sit
DP1_IDX = np.array([_canon["i0_dp1"], _canon["i1_dp1"]])
MW = int(WINDOWS.max()); CAPQ = MW + 1
# the whole memory lives in two flat arrays: fl (decimals) and il (whole numbers)
DEC_FL = 5 + 3 + 32 + 5 + 3 + 2 + MW + 2 * 2 * CAPQ + 88 + 23    # decimals needed by one decoder
DEC_IL = 2 * 2 * CAPQ + 3 + 8                                    # whole numbers needed by one decoder
SER_FL = N_SER + 44 + BUF * N_SER + 11 * N_SER                   # decimals needed by the rolling features
FL_SIZE, IL_SIZE = SER_FL + 2 * DEC_FL, 1 + 2 * DEC_IL

# ---------- part B: rolling features of the 131 series, one row ----------
@njit
def _z(v):
    return 0.0 if abs(v) < 1e-12 else v

@njit
def series_step(t, x, buf, ssum, ssq, total, flow_idx, out, off_flow, write):
    n = x.shape[0]
    for j in range(n):
        xv = x[j]; x2 = xv * xv
        for i in range(5):
            w = S_WINDOWS[i]
            ssum[i, j] += xv; ssq[i, j] += x2
            if t >= w:
                old = buf[(t - w) % BUF, j]
                ssum[i, j] -= old; ssq[i, j] -= old * old
        total[j] += xv
        if write:
            c = j * NF
            out[c] = _z(xv)
            out[c + 1] = _z(xv - buf[(t - 5) % BUF, j]) if t >= 5 else 0.0
            out[c + 2] = _z(xv - buf[(t - 20) % BUF, j]) if t >= 20 else 0.0
            out[c + 3] = _z(xv - buf[(t - 100) % BUF, j]) if t >= 100 else 0.0
            for i in range(5):
                out[c + 4 + i] = _z(xv - ssum[i, j] / min(t + 1, S_WINDOWS[i]))
            out[c + 9] = _z(xv - total[j] / (t + 1))
            for i in range(1, 4):
                k = min(t + 1, S_WINDOWS[i])
                m = ssum[i, j] / k
                var = ssq[i, j] / k - m * m
                out[c + 9 + i] = np.sqrt(var) if var > 1e-12 else 0.0
        buf[t % BUF, j] = xv
    if write:
        for f in range(flow_idx.shape[0]):
            j = flow_idx[f]
            for i in range(4):
                out[off_flow + f * 4 + i] = _z(ssum[i, j] / min(t + 1, S_WINDOWS[i]))

# ---------- part C: decoded price-move features of one instrument, one row ----------
# sc = [M, last_dir, prov, mtotal, reg_cnt]   ic = [n_moves, last_move_row, pending]
# hd rows = [hmax, tmax, hmin, tmin]          prev = previous row's 22 prices + dp1
@njit
def decode_step(r, x, dp1, lag_cols, dec, out, c, write):
    ema, act, ring, sc, reg_sum, msum, Mbuf, dqxv, dqxr, dqnv, dqnr, ic, hd, stab, prev = dec
    nh, na, nn, nw, nr, nl = len(HALFLIVES), len(ACT_HALFLIVES), len(NETS), len(WINDOWS), len(REG_COLS), len(lag_cols)
    maxw = Mbuf.shape[0]; cap = maxw + 1
    if r == 0:
        for j in range(4):
            for k in range(22):
                stab[j, k] = x[k]
    commit = 0.0
    new_stable = False
    if r > 0:
        ch = False
        for k in range(22):
            if x[k] != prev[k]:
                ch = True
                break
        if not ch:
            if ic[2] >= 0:
                commit = sc[2]; new_stable = True; ic[2] = -1
        else:
            handled = False
            if ic[2] >= 0:
                rev = 0.0
                for k in range(22):
                    dlt = prev[k] - x[k]
                    if dlt > 0: rev += ORIENT[k]
                    elif dlt < 0: rev -= ORIENT[k]
                if abs(rev) >= 18.0:
                    commit = 1.0 if rev > 0 else -1.0
                    for i in range(nr):
                        reg_sum[i] += abs(prev[REG_COLS[i]] - x[REG_COLS[i]])
                    sc[4] += 1.0
                    new_stable = True; ic[2] = -1; handled = True
                else:
                    commit = sc[2]
            if not handled:
                ic[2] = r
                dd = dp1 - prev[22]
                sc[2] = 1.0 if dd > 0 else (-1.0 if dd < 0 else 0.0)
                ic[1] = r
    if commit != 0.0:
        sc[0] += commit; sc[1] = commit
        ring[ic[0] % 32] = commit; ic[0] += 1
    if new_stable:
        for j in range(3, 0, -1):
            for k in range(22):
                stab[j, k] = stab[j - 1, k]
        for k in range(22):
            stab[0, k] = x[k]
    for i in range(nh):
        ema[i] += ALPHA[i] * (commit - ema[i])
    for i in range(na):
        act[i] += ALPHA_A[i] * (abs(commit) - act[i])
    M = sc[0]
    for i in range(nw):
        w = WINDOWS[i]
        if r >= w:
            msum[i] -= Mbuf[(r - w) % maxw]
        msum[i] += M
    sc[3] += M
    Mbuf[r % maxw] = M
    for i in range(nw):
        w = WINDOWS[i]
        while hd[1, i] != hd[0, i] and dqxv[i, (hd[1, i] - 1) % cap] <= M:
            hd[1, i] = (hd[1, i] - 1) % cap
        dqxv[i, hd[1, i]] = M; dqxr[i, hd[1, i]] = r; hd[1, i] = (hd[1, i] + 1) % cap
        while dqxr[i, hd[0, i]] <= r - w:
            hd[0, i] = (hd[0, i] + 1) % cap
        while hd[3, i] != hd[2, i] and dqnv[i, (hd[3, i] - 1) % cap] >= M:
            hd[3, i] = (hd[3, i] - 1) % cap
        dqnv[i, hd[3, i]] = M; dqnr[i, hd[3, i]] = r; hd[3, i] = (hd[3, i] + 1) % cap
        while dqnr[i, hd[2, i]] <= r - w:
            hd[2, i] = (hd[2, i] + 1) % cap
    if write:
        out[c] = sc[2] if ic[2] == r else 0.0; c += 1
        out[c] = sc[1]; c += 1
        out[c] = np.log1p(r - ic[1]); c += 1
        for i in range(nn):
            s = 0.0
            m = min(NETS[i], ic[0])
            for j in range(m):
                s += ring[(ic[0] - 1 - j) % 32]
            out[c] = s; c += 1
        for i in range(nh):
            out[c] = ema[i]; c += 1
        for i in range(na):
            out[c] = act[i]; c += 1
        for i in range(nw):
            w = WINDOWS[i]
            out[c] = M - dqnv[i, hd[2, i]]; c += 1
            out[c] = M - dqxv[i, hd[0, i]]; c += 1
            out[c] = M - msum[i] / min(r + 1, w); c += 1
        out[c] = M - sc[3] / (r + 1); c += 1
        for i in range(nr):
            out[c] = reg_sum[i] / sc[4] if sc[4] > 0 else 0.0; c += 1
        for j in range(1, 4):
            for i in range(nl):
                out[c] = stab[0, lag_cols[i]] - stab[j, lag_cols[i]]; c += 1
    for k in range(22):
        prev[k] = x[k]
    prev[22] = dp1

# ---------- part D: one full row = series features + decoded features ----------
@njit
def dec_views(fl, il, a, b):
    """Cut one decoder's named pieces out of the flat memory (no copying)."""
    ema = fl[a:a + 5]; a += 5
    act = fl[a:a + 3]; a += 3
    ring = fl[a:a + 32]; a += 32
    sc = fl[a:a + 5]; a += 5
    reg_sum = fl[a:a + 3]; a += 3
    msum = fl[a:a + 2]; a += 2
    Mbuf = fl[a:a + MW]; a += MW
    dqxv = fl[a:a + 2 * CAPQ].reshape(2, CAPQ); a += 2 * CAPQ
    dqnv = fl[a:a + 2 * CAPQ].reshape(2, CAPQ); a += 2 * CAPQ
    stab = fl[a:a + 88].reshape(4, 22); a += 88
    prev = fl[a:a + 23]
    dqxr = il[b:b + 2 * CAPQ].reshape(2, CAPQ); b += 2 * CAPQ
    dqnr = il[b:b + 2 * CAPQ].reshape(2, CAPQ); b += 2 * CAPQ
    ic = il[b:b + 3]; b += 3
    hd = il[b:b + 8].reshape(4, 2)
    return (ema, act, ring, sc, reg_sum, msum, Mbuf, dqxv, dqxr, dqnv, dqnr, ic, hd, stab, prev)

@njit
def v3_step(fl, il, row, out, write):
    t = il[0]
    a = 0
    xs = fl[a:a + N_SER]; a += N_SER
    px = fl[a:a + 44].reshape(2, 22); a += 44
    buf = fl[a:a + BUF * N_SER].reshape(BUF, N_SER); a += BUF * N_SER
    ssum = fl[a:a + 5 * N_SER].reshape(5, N_SER); a += 5 * N_SER
    ssq = fl[a:a + 5 * N_SER].reshape(5, N_SER); a += 5 * N_SER
    total = fl[a:a + N_SER]
    for i in range(N_RAW):
        xs[i] = row[i]
    for j in range(N_SER - N_RAW):
        s = 0.0
        for i in range(N_RAW):
            s += row[i] * D_MAT[i, j]
        xs[N_RAW + j] = s
    series_step(t, xs, buf, ssum, ssq, total, FLOW_IDX, out, OFF_FLOW, write)
    for k in range(22):
        px[0, k] = row[P_IDX[0, k]]; px[1, k] = row[P_IDX[1, k]]
    decode_step(t, px[0], row[DP1_IDX[0]], LAG_COLS_I0, dec_views(fl, il, SER_FL, 1), out, OFF_D0, write)
    decode_step(t, px[1], row[DP1_IDX[1]], LAG_COLS_I1, dec_views(fl, il, SER_FL + DEC_FL, 1 + DEC_IL), out, OFF_D1, write)
    il[0] = t + 1

@njit
def v3_reset(fl, il):
    fl[:] = 0.0
    il[:] = 0
    il[1 + DEC_IL - 9] = -1                 # "no move waiting" for instrument 0
    il[1 + 2 * DEC_IL - 9] = -1             # same for instrument 1

@njit
def v3_run(fl, il, X, keep, out):
    """Feed a whole sequence row by row; only rows with keep[r]=True are written to out."""
    v3_reset(fl, il)
    k = 0
    for r in range(X.shape[0]):
        if keep[r]:
            v3_step(fl, il, X[r], out[k], True); k += 1
        else:
            v3_step(fl, il, X[r], out[0], False)
    return k

# ---------- part E: Python wrapper that owns the memory ("state") ----------
class FeatureStateV3:
    def __init__(self, input_cols):
        pos = {c: i for i, c in enumerate(input_cols)}
        self.order = np.array([pos[c] for c in INPUT_COLS])          # reorder incoming columns to our order
        self.feature_names = FEATURE_NAMES_V3
        self.n_features = N_FEAT
        self.fl = np.zeros(FL_SIZE)
        self.il = np.zeros(IL_SIZE, dtype=np.int64)
        self.row_in = np.zeros(N_RAW)
        self.row_out = np.zeros(N_FEAT, dtype=np.float32)
        self.reset()

    def reset(self):
        v3_reset(self.fl, self.il)

    def update(self, features, write=True):
        """One row in (112 numbers, in input_cols order) -> feature vector (valid until the next call)."""
        self.row_in[:] = features[self.order]
        v3_step(self.fl, self.il, self.row_in, self.row_out, write)
        return self.row_out

    def run_sequence(self, X, keep=None):
        """Whole sequence (rows x 112, in input_cols order) -> features for the kept rows."""
        X = np.ascontiguousarray(np.asarray(X, dtype=np.float64)[:, self.order])
        if keep is None:
            keep = np.ones(len(X), dtype=np.bool_)
        out = np.zeros((max(int(keep.sum()), 1), N_FEAT), dtype=np.float32)
        k = v3_run(self.fl, self.il, X, np.ascontiguousarray(keep), out)
        return out[:k]

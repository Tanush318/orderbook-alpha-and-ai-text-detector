"""Pattern memory: a look-up table fitted on TRAINING data only.

Finding (17 Nov): the 22 price columns of instrument 0 describe the SHAPE of the order book, not the price level, and
the same shapes ("patterns") recur across sequences: 95-100% of every sequence's rows have a pattern that also
appears in other sequences. A tree cuts one column at a time and cannot memorise thousands of exact 22-column
combinations; a table can. So for every pattern we store the average target seen with it in the training data
(weighted by |target|, like the metric), and the blend uses it as one more member.

It is a classical look-up / k-NN-style model:
  * fitted only on train (and, for the final package, train + validation) targets,
  * at prediction time it uses only the current row, and the previous pattern of the SAME sequence (reset on a new
    sequence), so no look-ahead, no seq_ix, nothing from other test sequences.

Keys (all uint64 hashes of the exact float32 values, so the same in training and at inference):
  "pattern"        the 22 i0 price columns
  "pattern_trade"  the 22 i0 prices + the 4 i0 trade prices
  "transition"     (previous different pattern, current pattern)
  "pattern_age"    the pattern + how long it has lasted (rows: <100, 100-999, >=1000)
"""
import numpy as np

from features import RAW_COLS

P_IDX = np.array([RAW_COLS.index(f"i0_p{i}") for i in range(22)])
DP_IDX = np.array([RAW_COLS.index(f"i0_dp{i}") for i in range(4)])
KEY_KINDS = ("pattern", "pattern_trade", "transition", "pattern_age")
AGE_EDGES = (100, 1000)

_FNV0, _FNVP = np.uint64(1469598103934665603), np.uint64(1099511628211)
_MIX = np.uint64(0x9E3779B97F4A7C15)


def hash_rows(a):
    """(n, k) values -> (n,) uint64. FNV-1a over the exact float32 bit patterns of each row."""
    u = np.ascontiguousarray(np.asarray(a, dtype=np.float32)).view(np.uint32).astype(np.uint64)
    h = np.full(u.shape[0], _FNV0, dtype=np.uint64)
    with np.errstate(over="ignore"):                         # wrap-around multiplication is intended
        for j in range(u.shape[1]):
            h = (h ^ u[:, j]) * _FNVP
    return h


_M64 = (1 << 64) - 1
_FNV0_I, _FNVP_I, _MIX_I = int(_FNV0), int(_FNVP), int(_MIX)


def hash_one(values):
    """hash_rows for ONE row, in plain Python integers (much faster than numpy for a single row). Same result."""
    h = _FNV0_I
    for u in np.ascontiguousarray(np.asarray(values, dtype=np.float32)).view(np.uint32).tolist():
        h = ((h ^ u) * _FNVP_I) & _M64
    return np.uint64(h)


def combine_one(a, b):
    """combine for two single keys, in plain Python integers. Same result."""
    return np.uint64((((int(a) * _FNVP_I) & _M64) ^ ((int(b) + _MIX_I) & _M64)))


def combine(a, b):
    """Combine two uint64 key arrays into one (order matters)."""
    a = np.asarray(a, dtype=np.uint64); b = np.asarray(b, dtype=np.uint64)
    with np.errstate(over="ignore"):                         # wrap-around arithmetic is intended
        return (a * _FNVP) ^ (b + _MIX)


def _age_bucket(age):
    return np.digitize(age, AGE_EDGES).astype(np.uint64)


def sequence_keys(X):
    """X: (n, 112) raw rows of ONE sequence, in order. Returns {kind: (n,) uint64}. Row t uses rows 0..t only."""
    X = np.asarray(X, dtype=np.float32)
    k = hash_rows(X[:, P_IDX])
    n = len(k)
    changed = np.ones(n, dtype=bool)
    changed[1:] = k[1:] != k[:-1]
    t = np.arange(n)
    start = np.maximum.accumulate(np.where(changed, t, 0))   # row where the current pattern began
    age = t - start
    prev = np.zeros(n, dtype=np.uint64)                      # the pattern before the current one (0 = none yet)
    before = np.zeros(n, dtype=np.uint64)
    before[1:] = k[:-1]
    prev_at_change = np.where(changed & (t > 0), before, np.uint64(0))
    # carry the last change's "previous pattern" forward
    last_change = np.maximum.accumulate(np.where(changed, t, 0))
    prev = prev_at_change[last_change]
    return {"pattern": k,
            "pattern_trade": combine(k, hash_rows(X[:, DP_IDX])),
            "transition": combine(prev, k),
            "pattern_age": combine(k, _age_bucket(age))}


class OnlineKeys:
    """Row-by-row twin of sequence_keys (for inference). Call reset() on a new sequence."""

    def __init__(self, kinds):
        self.kinds = tuple(kinds)
        self.reset()

    def reset(self):
        self.cur_bytes, self.cur, self.prev, self.age = None, None, np.uint64(0), 0
        self.static = {}                                     # keys that only change when the pattern changes

    def update(self, x):
        x = np.asarray(x, dtype=np.float32)
        pb = x[P_IDX]
        b = pb.tobytes()
        if b != self.cur_bytes:                              # a new pattern starts on this row
            k = hash_rows(pb[None, :])[0]
            if self.cur is not None:
                self.prev = self.cur
            self.cur_bytes, self.cur, self.age = b, k, 0
            self.static = {}
        else:
            self.age += 1
        out = {}
        for kind in self.kinds:
            if kind == "pattern":
                out[kind] = self.cur
            elif kind == "pattern_trade":
                out[kind] = combine(self.cur, hash_rows(x[DP_IDX][None, :])[0])
            elif kind == "transition":
                if "transition" not in self.static:
                    self.static["transition"] = combine(self.prev, self.cur)
                out[kind] = self.static["transition"]
            elif kind == "pattern_age":
                out[kind] = combine(self.cur, _age_bucket(self.age))
        return out


class MemoryTable:
    """Weighted mean target per key, for both targets. Weight of a row = |clipped target| (as in the metric).
    value(key) = sum(w * y) / (sum(w) + shrink): a key seen rarely is pulled toward 0."""

    def __init__(self):
        self.parts = []

    def add(self, keys, Y, values=None):
        """keys: (n,) uint64; Y: (n, 2) targets (they give the weights |clipped target|).
        values: (n, 2) what to average per key; default = the clipped targets themselves
        (pass target - prediction to store the average leftover error instead)."""
        y = np.clip(np.asarray(Y, dtype=np.float64), -2, 2)
        w = np.abs(y)
        if values is not None:
            y = np.asarray(values, dtype=np.float64)
        u, inv = np.unique(keys, return_inverse=True)
        sums = np.zeros((len(u), 4))
        for k in range(2):
            sums[:, k] = np.bincount(inv, w[:, k], minlength=len(u))
            sums[:, 2 + k] = np.bincount(inv, w[:, k] * y[:, k], minlength=len(u))
        self.parts.append((u, sums))
        if len(self.parts) >= 64:                            # merge now and then to keep memory small
            self.parts = [self._merge()]

    def _merge(self):
        keys = np.concatenate([p[0] for p in self.parts])
        sums = np.concatenate([p[1] for p in self.parts])
        u, inv = np.unique(keys, return_inverse=True)
        out = np.zeros((len(u), 4))
        for c in range(4):
            out[:, c] = np.bincount(inv, sums[:, c], minlength=len(u))
        return u, out

    def sums(self):
        """(sorted keys, (n, 4) sums: weight t0, weight t1, weight x value t0, weight x value t1)."""
        u, s = self._merge()
        self.parts = [(u, s)]
        return u, s

    def finish(self, shrink):
        u, s = self._merge()
        self.parts = [(u, s)]
        return Lookup(u, s[:, 2:4] / (s[:, 0:2] + shrink), s[:, 0:2])


class Lookup:
    """Sorted keys -> (2,) values. Missing key -> NaN."""

    def __init__(self, keys, values, weights=None):
        order = np.argsort(keys)
        self.keys = np.asarray(keys, dtype=np.uint64)[order]
        self.values = np.asarray(values, dtype=np.float64)[order]
        self.weights = None if weights is None else np.asarray(weights)[order]

    def get(self, keys):
        keys = np.asarray(keys, dtype=np.uint64)
        i = np.searchsorted(self.keys, keys)
        i = np.minimum(i, len(self.keys) - 1)
        hit = self.keys[i] == keys
        out = np.full((len(keys), 2), np.nan)
        out[hit] = self.values[i[hit]]
        return out

    def save(self, path, **meta):
        np.savez(path, keys=self.keys, values=self.values, **meta)

    @staticmethod
    def load(path):
        z = np.load(path)
        return Lookup(z["keys"], z["values"])


def lookup_sums(keys, sums, query):
    """keys: sorted uint64 (n,); sums: (n, 4) from MemoryTable.sums(); query: (m,) uint64.
    Returns (m, 4) sums, zeros for keys never seen (used to build out-of-fold tables as total - one fold)."""
    query = np.asarray(query, dtype=np.uint64)
    out = np.zeros((len(query), sums.shape[1]))
    if len(keys) == 0:
        return out
    i = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
    hit = keys[i] == query
    out[hit] = sums[i[hit]]
    return out


def memory_features(sums, shrink=50.0):
    """(m, 4) weighted sums -> (m, 3) features: average target t0, t1 (shrunk toward 0) and log(1 + weight seen)."""
    w = sums[:, 0:2]
    return np.column_stack([sums[:, 2] / (w[:, 0] + shrink), sums[:, 3] / (w[:, 1] + shrink), np.log1p(w.mean(1))])

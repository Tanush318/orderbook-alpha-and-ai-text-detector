"""Hand-crafted causal features for the Alpha Connectome task (Constrained setup).

The SAME features have two implementations:
  * build_features_vectorized(X)  -> training: computes features for a whole sequence at once (fast).
  * OnlineFeatures.update(x)      -> inference: one row at a time, keeps state (what Kaggle needs).
A test checks that both give identical numbers. Both are CAUSAL: features for row t only use
rows 0..t of the same sequence (no look-ahead), as the rules require.

Feature list (v1 baseline):
  1. raw      : the 112 input columns as they are.
  2. ema{s}   : exponential moving average of each of the 112 columns, spans s = 10, 100, 1000.
                EMA = "running average where recent rows count more". Update rule:
                    ema = ema + alpha * (x - ema),   alpha = 2 / (span + 1)
                span 10 = remembers ~ the last 10 rows, span 1000 = ~ the last 1000 rows.
  3. missing  : 1 if a5/a6/a7 holds the "missing" code -5.199, else 0.
  4. step     : how many rows of this sequence we have seen so far (0-based).
"""
import numpy as np
import pandas as pd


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
SENTINEL_COLS = ("a5", "a6", "a7")
SENTINEL_IDX = [RAW_COLS.index(c) for c in SENTINEL_COLS]
SENTINEL_THRESHOLD = -5.0                 # the missing code is -5.1993

FEATURE_NAMES = (
    list(RAW_COLS)
    + [f"{c}_ema{s}" for s in EMA_SPANS for c in RAW_COLS]
    + [f"{c}_missing" for c in SENTINEL_COLS]
    + ["step"]
)
N_FEATURES = len(FEATURE_NAMES)           # 112 + 336 + 3 + 1 = 452

# where each block starts inside the feature vector
_EMA_START = N_RAW
_MISS_START = _EMA_START + N_RAW * len(EMA_SPANS)
_STEP_POS = _MISS_START + len(SENTINEL_IDX)
assert _STEP_POS == N_FEATURES - 1


def build_features_vectorized(X):
    """X: (n_rows, 112) raw values of ONE sequence, rows in order (step 0, 1, 2, ...).
    Returns (n_rows, N_FEATURES) float32. Row t only depends on rows 0..t."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    out = np.empty((n, N_FEATURES), dtype=np.float32)
    out[:, :N_RAW] = X
    df = pd.DataFrame(X)
    for k, span in enumerate(EMA_SPANS):
        # adjust=False gives exactly: ema_0 = x_0 ; ema_t = (1 - a) * ema_{t-1} + a * x_t
        ema = df.ewm(span=span, adjust=False).mean().to_numpy()
        out[:, _EMA_START + k * N_RAW:_EMA_START + (k + 1) * N_RAW] = ema
    out[:, _MISS_START:_STEP_POS] = X[:, SENTINEL_IDX] < SENTINEL_THRESHOLD
    out[:, _STEP_POS] = np.arange(n)
    return out


class OnlineFeatures:
    """Row-by-row version of build_features_vectorized. Call reset() when a new sequence starts."""

    def __init__(self):
        self.alphas = (2.0 / (np.asarray(EMA_SPANS, dtype=np.float64) + 1.0))[:, None]  # shape (3, 1)
        self.out = np.empty(N_FEATURES, dtype=np.float32)
        self.reset()

    def reset(self):
        self.ema = None   # (3, 112) running averages, created from the first row
        self.step = 0

    def update(self, x):
        """x: the 112 raw values of the current row. Returns this row's feature vector (N_FEATURES,).
        NOTE: returns an internal buffer that is overwritten on the next call; copy it to keep it."""
        x = np.asarray(x, dtype=np.float64)
        if self.ema is None:
            self.ema = np.repeat(x[None, :], len(EMA_SPANS), axis=0)
        else:
            self.ema += self.alphas * (x - self.ema)
        out = self.out
        out[:N_RAW] = x
        out[_EMA_START:_MISS_START] = self.ema.ravel()   # span 10 block, then 100, then 1000
        out[_MISS_START:_STEP_POS] = x[SENTINEL_IDX] < SENTINEL_THRESHOLD
        out[_STEP_POS] = self.step
        self.step += 1
        return out

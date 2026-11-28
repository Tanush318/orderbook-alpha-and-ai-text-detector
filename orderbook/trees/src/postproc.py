"""Tools for judging changes honestly, and for smoothing predictions over time.

1. ema_smooth: a causal moving average of our OWN predictions inside one sequence. The targets barely
   change from one row to the next, but raw predictions jitter; averaging the last few removes jitter.
   Causal = row t only uses predictions of rows 0..t, so there is no look-ahead.
2. wp_sums / wp_from_sums: the competition metric computed from per-sequence totals. Same number as
   metric.weighted_pearson, but once we have the totals per sequence we can re-score any mix of sequences
   instantly.
3. bootstrap_gain: "is this improvement real or luck?" We re-draw whole sequences at random many times
   and look at how much the gain moves. If the whole range is above 0, the gain is real.
"""
import numpy as np

from metric import CLIP
from data import iter_sequences
from features import build_features_vectorized


def ema_smooth(P, span):
    """P: (n_seq, n_rows, ...) predictions, rows in time order. Returns the smoothed copy (float64).
    Update rule (the same one the online model uses):  s = s + a * (p - s),  a = 2 / (span + 1),  first row s = p.
    span <= 1 means no smoothing."""
    P = np.asarray(P, dtype=np.float64)
    if span <= 1:
        return P.copy()
    a = 2.0 / (span + 1.0)
    out = np.empty_like(P)
    s = P[:, 0].copy()
    out[:, 0] = s
    for t in range(1, P.shape[1]):
        s += a * (P[:, t] - s)
        out[:, t] = s
    return out


def wp_sums(Y, P):
    """Y, P: (n_seq, n_rows) targets and predictions of ONE target.
    Returns (n_seq, 6): per sequence the totals  W, W*y, W*p, W*y*y, W*p*p, W*y*p  (W = |clipped y|)."""
    y = np.clip(np.asarray(Y, dtype=np.float64), -CLIP, CLIP)
    p = np.clip(np.asarray(P, dtype=np.float64), -CLIP, CLIP)
    w = np.abs(y)
    return np.stack([w.sum(1), (w * y).sum(1), (w * p).sum(1), (w * y * y).sum(1), (w * p * p).sum(1),
                     (w * y * p).sum(1)], axis=1)


def wp_from_sums(S):
    """S: (6,) totals over all the sequences we want to score -> weighted Pearson (same as metric.py)."""
    W, Wy, Wp, Wyy, Wpp, Wyp = S
    if W < 1e-8:
        return 0.0
    my, mp = Wy / W, Wp / W
    var_y, var_p = Wyy / W - my * my, Wpp / W - mp * mp
    if var_y <= 1e-16 or var_p <= 1e-16:
        return 0.0
    return float(np.clip((Wyp / W - my * mp) / np.sqrt(var_y * var_p), -1.0, 1.0))


def sums2(Y, P):
    """Y, P: (n_seq, n_rows, 2) -> (n_seq, 2, 6): the totals for t0 and for t1."""
    return np.stack([wp_sums(Y[..., k], P[..., k]) for k in range(2)], axis=1)


def score_sums(S2):
    """S2: (n_seq, 2, 6) -> (score, r0, r1), the competition score over these sequences."""
    r0, r1 = wp_from_sums(S2[:, 0].sum(0)), wp_from_sums(S2[:, 1].sum(0))
    return (r0 + r1) / 2.0, r0, r1


def bootstrap_gain(S_new, S_base, n_boot=300, seed=0, target=None):
    """How much better is `new` than `base`, and how sure are we?
    S_new, S_base: (n_seq, 2, 6) totals of the SAME sequences. target = None (final score), 0 (t0) or 1 (t1).
    Returns (gain, low, high): the gain on all sequences, and the 5%..95% range of the gain when whole
    sequences are re-drawn at random with replacement (n_boot times)."""
    def val(S):
        s, r0, r1 = score_sums(S)
        return s if target is None else (r0, r1)[target]
    rng = np.random.default_rng(seed)
    n = len(S_new)
    gains = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, n, n)
        gains[b] = val(S_new[i]) - val(S_base[i])
    lo, hi = np.percentile(gains, [5, 95])
    return val(S_new) - val(S_base), float(lo), float(hi)


def collect_predictions(path, groups, predictors, verbose_every=50):
    """Predict EVERY scored row of the given validation sequences, keeping rows in time order.
    predictors: {name: function(F) -> (n_rows, 2)} where F = our features for the scored rows.
    Returns Y (n_seq, n_rows, 2) and {name: P (n_seq, n_rows, 2)}."""
    Y, P = None, {}
    for i, (s_ix, step, need, X, Yt) in enumerate(iter_sequences(path, groups)):
        first = int(np.argmax(need))
        assert need[first:].all(), "scored rows must be one unbroken run (needed for smoothing over time)"
        F = build_features_vectorized(X)[need]
        if Y is None:
            shape = (len(groups), len(F), 2)
            Y = np.empty(shape, dtype=np.float32)
            P = {k: np.empty(shape, dtype=np.float32) for k in predictors}
        Y[i] = Yt[need]
        for k, fn in predictors.items():
            P[k][i] = fn(F)
        if verbose_every and (i + 1) % verbose_every == 0:
            print(f"  {i + 1} sequences predicted")
    return Y, P


def pick_spans(Y, P, es, spans):
    """Try every smoothing span, pick the best one PER TARGET on the sequences `es` only.
    Returns (chosen spans [t0, t1], smoothed predictions, table rows with the score of every span)."""
    rows, best, best_r = [], [1, 1], [-9.0, -9.0]
    for span in spans:
        Ps = ema_smooth(P, span)
        S = sums2(Y, Ps)
        row = {"span": span}
        for k in range(2):
            r_es = wp_from_sums(S[es, k].sum(0))
            row[f"t{k}_es"] = r_es
            row[f"t{k}_all"] = wp_from_sums(S[:, k].sum(0))
            if r_es > best_r[k]:
                best_r[k], best[k] = r_es, span
        rows.append(row)
    P_best = np.stack([ema_smooth(P[..., k], best[k]) for k in range(2)], axis=-1)
    return best, P_best, rows


def pick_mix(Y, P, es, bs):
    """Cross-target mixing: t0' = t0 - b0 * t1  and  t1' = t1 - b1 * t0. t0 and t1 move opposite to each
    other, so each prediction carries a bit of information about the other target.
    Picks b0 and b1 on the sequences `es` only. Returns ([b0, b1], mixed predictions, table rows)."""
    rows, best, best_r = [], [0.0, 0.0], [-9.0, -9.0]
    for b in bs:
        row = {"b": b}
        for k in range(2):
            mixed = P[es][..., k] - b * P[es][..., 1 - k]
            r = wp_from_sums(wp_sums(Y[es][..., k], mixed).sum(0))
            row[f"t{k}_es"] = r
            if r > best_r[k]:
                best_r[k], best[k] = r, b
        rows.append(row)
    P_mix = np.stack([P[..., k] - best[k] * P[..., 1 - k] for k in range(2)], axis=-1)
    return best, P_mix, rows


def report_gain(name, S_new, S_base, idx):
    """Print the gain of `new` over `base` on the sequences idx, with the bootstrap range."""
    parts = []
    for target, label in ((None, "score"), (0, "t0"), (1, "t1")):
        g, lo, hi = bootstrap_gain(S_new[idx], S_base[idx], target=target)
        parts.append(f"{label} {g:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    s, r0, r1 = score_sums(S_new[idx])
    print(f"{name:<34} WP {s:.4f} (t0 {r0:.4f}, t1 {r1:.4f}) | gain: " + " | ".join(parts))
    return s, r0, r1

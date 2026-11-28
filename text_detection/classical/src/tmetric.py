"""Our copy of the grading rule: TPR at 5% FPR with one threshold per domain (competition description).

For each domain: put the threshold where at most 5% of that domain's HUMAN texts score above it.
Grade = (machine texts above their own domain's threshold) / (all machine texts).
Only the order of scores inside each domain matters, so scores need not be probabilities.
Checked against the official metric.py on Kaggle (notebook 01 prints both)."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def domain_thresholds(y, score, domain, fpr=0.05):
    """{domain: threshold}. Threshold = the (k+1)-th highest human score, k = floor(fpr * n_humans),
    so at most k humans are strictly above it."""
    y, score, domain = np.asarray(y), np.asarray(score, dtype=np.float64), np.asarray(domain)
    out = {}
    for d in np.unique(domain):
        h = np.sort(score[(domain == d) & (y == 0)])[::-1]
        if len(h) == 0:
            out[d] = -np.inf          # no humans in this domain: every machine text counts as caught
            continue
        k = int(np.floor(fpr * len(h)))
        out[d] = h[k] if k < len(h) else -np.inf
    return out


def tpr_at_fpr(y, score, domain, fpr=0.05):
    """The grade: fraction of all machine texts above their domain's threshold.
    Same as the official metric.py: a domain with no human or no machine texts is left out entirely."""
    y, score, domain = np.asarray(y), np.asarray(score, dtype=np.float64), np.asarray(domain)
    thr = domain_thresholds(y, score, domain, fpr)
    hits = n = 0
    for d in np.unique(domain):
        m = (domain == d) & (y == 1)
        if not m.any() or not ((domain == d) & (y == 0)).any():
            continue
        hits += int((score[m] > thr[d]).sum())
        n += int(m.sum())
    return hits / n if n else 0.0


def auroc(y, score):
    return float(roc_auc_score(y, score))


def breakdown(df, score, by, fpr=0.05):
    """Per value of column `by` (e.g. attack, model, domain, set): thresholds are always set per domain on ALL
    human texts of the evaluated set (as in grading); then, inside each slice:
      tpr = share of the slice's machine texts above threshold (what we want high),
      fpr = share of the slice's human texts above threshold (attacked humans flagged by mistake)."""
    y = df["label"].to_numpy()
    s = np.asarray(score, dtype=np.float64)
    dom = df["domain"].to_numpy()
    thr = domain_thresholds(y, s, dom, fpr)
    above = s > np.array([thr[d] for d in dom])
    rows = []
    for g, idx in df.groupby(by, sort=True).indices.items():
        yy, aa = y[idx], above[idx]
        rows.append({by: g, "n_machine": int((yy == 1).sum()), "tpr": aa[yy == 1].mean() if (yy == 1).any() else np.nan,
                     "n_human": int((yy == 0).sum()), "fpr": aa[yy == 0].mean() if (yy == 0).any() else np.nan})
    return pd.DataFrame(rows)


def report(df, score, name="", fpr=0.05):
    """One summary line: grade-style TPR@5%FPR and AUROC."""
    y = df["label"].to_numpy()
    t = tpr_at_fpr(y, score, df["domain"].to_numpy(), fpr)
    a = auroc(y, score)
    return {"name": name, "tpr@5%fpr": round(t, 4), "auroc": round(a, 4), "n": len(df)}

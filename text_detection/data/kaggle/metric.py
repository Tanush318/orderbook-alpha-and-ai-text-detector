"""Official grading metric: TPR @ 5% FPR with per-domain thresholds (COLING 2025 GenAIDetect Task 3 / RAID).

The competition scores every selected submission with  score(solution, submission, "id")  from this file.
Use the same function on your own validation split to compare models and choose your submission.

solution   columns  id, label, domain
             label  = 1 for machine-generated, 0 for human-written   (label = model != "human")
             domain = one of the 8 RAID domains
submission columns  id, score
             score  = any real number, higher = more likely machine-generated

Command line, on a validation split in the training-data format (needs the columns id, model, domain):
  python metric.py --val my_val.csv --pred my_val_predictions.csv      # predictions: id, score

For every domain separately, the threshold is set on the human-written texts so that at most 5% of them
score above it (false positives). The metric is the fraction of all machine-generated texts that score above
their domain's threshold (true positive rate, pooled over domains, as in RAID's run_evaluation).
The test set mixes non-adversarial and adversarial texts; they are scored together as one set.

Two deliberate differences from RAID's run_evaluation:
- Thresholds are calibrated on ALL human texts of a domain, attacked ones included (RAID uses only attack == "none").
  Otherwise flagging every attacked text would raise TPR on attacked machine text at no FPR cost.
- The threshold is exact (FPR <= 5%, never above) instead of RAID's approximate search, which can overshoot 5%
  slightly or fail on scores with many ties (e.g. integer features).
"""

import numpy as np
import pandas as pd

TARGET_FPR = 0.05


class ParticipantVisibleError(Exception):
    """Errors with this type are shown to participants on Kaggle."""


def domain_threshold(human_scores: np.ndarray, target_fpr: float = TARGET_FPR) -> float:
    """Threshold t such that the fraction of human scores > t is at most target_fpr (and as close as possible).

    Ties are resolved conservatively (FPR never exceeds the target).
    """
    h = np.sort(human_scores)[::-1]
    k = int(np.floor(target_fpr * len(h)))  # number of human texts allowed above the threshold
    if k >= len(h):
        return -np.inf
    return h[k]  # texts must score strictly above the (k+1)-th highest human score


def tpr_at_fpr(labels, scores, domains, target_fpr: float = TARGET_FPR):
    labels, scores, domains = np.asarray(labels), np.asarray(scores, dtype=float), np.asarray(domains)
    tp = n_machine = 0
    per_domain = {}
    for d in np.unique(domains):
        m = domains == d
        human, machine = scores[m & (labels == 0)], scores[m & (labels == 1)]
        if len(human) == 0 or len(machine) == 0:
            continue
        t = domain_threshold(human, target_fpr)
        hits = int((machine > t).sum())
        per_domain[d] = {"threshold": float(t), "fpr": float((human > t).mean()), "tpr": hits / len(machine)}
        tp += hits
        n_machine += len(machine)
    return (tp / n_machine if n_machine else 0.0), per_domain


def score(solution: pd.DataFrame, submission: pd.DataFrame, row_id_column_name: str) -> float:
    """TPR at 5% FPR, with the threshold set separately for each domain on the human-written texts.

    solution:   columns id, label (1 = machine-generated, 0 = human-written), domain
    submission: columns id, score (any finite number, higher = more likely machine-generated)
    Returns the fraction of machine-generated texts that score above their domain's threshold (0 to 1, higher is better).

    >>> import pandas as pd
    >>> solution = pd.DataFrame({"id": [1, 2, 3, 4], "label": [0, 0, 1, 1], "domain": ["news"] * 4})
    >>> score(solution, pd.DataFrame({"id": [1, 2, 3, 4], "score": [0.1, 0.2, 0.8, 0.9]}), "id")
    1.0
    >>> score(solution, pd.DataFrame({"id": [1, 2, 3, 4], "score": [0.9, 0.8, 0.2, 0.1]}), "id")
    0.0
    """
    if "score" not in submission.columns:
        raise ParticipantVisibleError("Submission must have the columns: id, score")
    if submission[row_id_column_name].duplicated().any():
        raise ParticipantVisibleError("Submission contains duplicate ids")
    sub = submission[[row_id_column_name, "score"]]
    merged = solution.merge(sub, on=row_id_column_name, how="left")
    if merged["score"].isna().any():
        n = int(merged["score"].isna().sum())
        raise ParticipantVisibleError(f"{n} test ids are missing from the submission (or have an empty score)")
    try:
        scores = merged["score"].astype(float).to_numpy()
    except ValueError:
        raise ParticipantVisibleError("All scores must be numbers")
    if not np.isfinite(scores).all():
        raise ParticipantVisibleError("Scores must be finite numbers (no NaN or inf)")
    value, _ = tpr_at_fpr(merged["label"].to_numpy(), scores, merged["domain"].to_numpy())
    return float(value)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="TPR@5%FPR of your predictions on a validation split")
    ap.add_argument("--val", required=True, help="validation rows in the training-data format (id, model, domain, ...)")
    ap.add_argument("--pred", required=True, help="your predictions for those rows: id, score")
    args = ap.parse_args()

    val = pd.read_csv(args.val, keep_default_na=False, usecols=["id", "model", "domain"])
    sol = pd.DataFrame({"id": val["id"], "label": (val["model"] != "human").astype(int), "domain": val["domain"]})
    pred = pd.read_csv(args.pred, keep_default_na=False)
    print(f"TPR@5%FPR: {score(sol, pred, 'id'):.4f}")
    merged = sol.merge(pred[["id", "score"]], on="id")
    _, per_domain = tpr_at_fpr(merged["label"], merged["score"].astype(float), merged["domain"])
    print(pd.DataFrame(per_domain).T.round(4).to_string())

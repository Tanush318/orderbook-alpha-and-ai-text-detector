"""Competition metric: Global Weighted Pearson correlation (WP).

Written from the description in the competition description (section 2.1, "Evaluation metric"):
  1. Clip targets AND predictions to [-2, 2].
  2. Weight of each row = |clipped target|  (rows with big targets matter more; target 0 -> weight 0).
  3. Weighted Pearson correlation, separately for t0 and t1, over ALL scored rows together.
  4. A correlation is 0 if total weight < 1e-8 or a weighted std <= 1e-8 (constant predictions score 0).
  5. Each correlation is clamped to [-1, 1]. Final score = average of the two.

If we get the official implementation, compare against it with the same inputs.
"""
import numpy as np

CLIP = 2.0


def weighted_pearson(y_true, y_pred):
    """Weighted Pearson correlation for ONE target. Higher is better, max 1."""
    y = np.clip(np.asarray(y_true, dtype=np.float64), -CLIP, CLIP)
    p = np.clip(np.asarray(y_pred, dtype=np.float64), -CLIP, CLIP)
    w = np.abs(y)

    total_w = w.sum()
    if total_w < 1e-8:
        return 0.0

    mean_y = (w * y).sum() / total_w          # weighted average of the targets
    mean_p = (w * p).sum() / total_w          # weighted average of the predictions
    dy, dp = y - mean_y, p - mean_p
    cov = (w * dy * dp).sum() / total_w       # do they move together?
    std_y = np.sqrt((w * dy * dy).sum() / total_w)
    std_p = np.sqrt((w * dp * dp).sum() / total_w)
    if std_y <= 1e-8 or std_p <= 1e-8:
        return 0.0
    return float(np.clip(cov / (std_y * std_p), -1.0, 1.0))


def score(y_true, y_pred):
    """Final competition score. y_true, y_pred: arrays of shape (n_rows, 2) -> columns t0, t1."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    r0 = weighted_pearson(y_true[:, 0], y_pred[:, 0])
    r1 = weighted_pearson(y_true[:, 1], y_pred[:, 1])
    return (r0 + r1) / 2.0, r0, r1

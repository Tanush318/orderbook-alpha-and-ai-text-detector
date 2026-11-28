"""Fast row-by-row evaluation of a CatBoost model (oblivious trees) without the catboost package.

A CatBoost tree is "oblivious": every level asks the same question "is feature f above border b?". With depth d, the d
answers form a d-bit number that picks one of 2^d leaves. The prediction is bias + scale * (sum of the chosen leaves).
We export the model once (CatBoost's JSON format) into flat arrays (catfast.npz) and evaluate them with one compiled
loop. tests/test_v4_parts.py checks that the result equals catboost's own predict().
"""
import json
import numpy as np

try:
    from numba import njit
except Exception:                                                     # pragma: no cover
    def njit(*a, **k):
        return (lambda f: f) if not a or not callable(a[0]) else a[0]


def export_json(json_path, out_path, feature_names=None):
    """CatBoost JSON (model.save_model(path, format="json")) -> npz with flat arrays."""
    m = json.load(open(json_path))
    flat = [f["flat_feature_index"] for f in m["features_info"]["float_features"]]
    trees = m["oblivious_trees"]
    depth = np.array([len(t["splits"]) for t in trees], dtype=np.int64)
    feat, border, leaf_start, leaves = [], [], [], []
    for t in trees:
        for s in t["splits"]:
            assert s["split_type"] == "FloatFeature", "only numeric features are supported"
            feat.append(flat[s["float_feature_index"]]); border.append(s["border"])
        leaf_start.append(len(leaves)); leaves.extend(t["leaf_values"])
    sb = m.get("scale_and_bias", [1.0, [0.0]])
    bias = sb[1][0] if isinstance(sb[1], list) else sb[1]
    np.savez(out_path, depth=depth, feat=np.array(feat, dtype=np.int64), border=np.array(border, dtype=np.float64),
             leaf_start=np.array(leaf_start, dtype=np.int64), leaves=np.array(leaves, dtype=np.float64),
             scale=np.float64(sb[0]), bias=np.float64(bias),
             names=np.array(feature_names if feature_names is not None else [], dtype=object))


@njit(cache=True)
def _predict_row(x, depth, feat, border, leaf_start, leaves, scale, bias):
    total = 0.0
    pos = 0
    for t in range(depth.shape[0]):
        idx = 0
        for j in range(depth[t]):
            if x[feat[pos + j]] > border[pos + j]:
                idx |= 1 << j
        total += leaves[leaf_start[t] + idx]
        pos += depth[t]
    return bias + scale * total


@njit(cache=True)
def _predict_rows(X, depth, feat, border, leaf_start, leaves, scale, bias):
    out = np.empty(X.shape[0])
    for i in range(X.shape[0]):
        out[i] = _predict_row(X[i], depth, feat, border, leaf_start, leaves, scale, bias)
    return out


class CatFast:
    def __init__(self, path):
        z = np.load(path, allow_pickle=True)
        self.depth, self.feat, self.border = z["depth"], z["feat"], z["border"]
        self.leaf_start, self.leaves = z["leaf_start"], z["leaves"]
        self.scale, self.bias = float(z["scale"]), float(z["bias"])
        self.names = [str(n) for n in z["names"]]
        self.n_trees = len(self.depth)

    def predict_row(self, x):
        return _predict_row(np.asarray(x, dtype=np.float64), self.depth, self.feat, self.border, self.leaf_start,
                            self.leaves, self.scale, self.bias)

    def predict(self, X):
        return _predict_rows(np.ascontiguousarray(X, dtype=np.float64), self.depth, self.feat, self.border,
                             self.leaf_start, self.leaves, self.scale, self.bias)

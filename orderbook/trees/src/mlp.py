"""A small MLP (multi-layer perceptron) for the blend with LightGBM.

What an MLP is: layers of "weighted sums followed by a simple bend (ReLU = max(0, x))".
    hidden1 = relu(x @ W1 + b1);  hidden2 = relu(hidden1 @ W2 + b2);  output = hidden2 @ W3 + b3
Why we want one next to the trees: a tree asks about ONE feature at a time, while every MLP unit is a
weighted mix of ALL features. The two kinds of model make different mistakes, so their average is better.

Rules: MLPs are on the Constrained allowed list. We TRAIN it with scikit-learn's MLPRegressor (no PyTorch
or other deep-learning framework). It is a plain feed-forward net: no recurrent, attention or convolution
layers. Its "memory" comes only from our hand-crafted moving-average features.

This file holds the INFERENCE side: the weights scikit-learn learned are stored in one .npz file and the
forward pass is three matrix products in numpy, so predicting one row costs a few microseconds.
"""
import numpy as np

X_CLIP = 6.0   # after standardizing, cap every input at +-6 standard deviations (tames extreme values)
TINY_W = 1e-20  # weights smaller than this are set to exactly 0 when the file is loaded (see _flush)


def _flush(W):
    """Set near-zero weights to exactly 0.
    Why: strong weight decay (alpha) shrinks useless weights towards 0 but never reaches it, leaving numbers
    like 1e-40. Those are "denormal" floats, which the CPU handles with a slow fallback path: the tuned MLP
    took 56 us per row with them and 14 us without. A weight of 1e-20 times an input capped at 6 cannot change
    a float32 sum whose other terms are around 1e-2, so the predictions stay exactly the same."""
    W = np.array(W, dtype=np.float32)
    W[np.abs(W) < TINY_W] = 0.0
    return np.ascontiguousarray(W)


class Scaler:
    """Standardize features: z = (x - mean) / std, then clip to +-X_CLIP.
    An MLP needs inputs on similar scales (trees do not care). mean/std come from the TRAINING rows only."""

    def __init__(self, mean, std):
        self.mean = np.asarray(mean, dtype=np.float32)
        std = np.asarray(std, dtype=np.float64)
        # a feature that never changes (std 0) carries no information: scale it to exactly 0
        self.inv_std = np.where(std > 1e-6, 1.0 / np.maximum(std, 1e-6), 0.0).astype(np.float32)

    def transform(self, X, out=None):
        """X: (n, n_features) or (n_features,) float32. Returns the standardized copy (or fills `out`)."""
        out = np.subtract(X, self.mean, out=out, dtype=np.float32)
        out *= self.inv_std
        np.clip(out, -X_CLIP, X_CLIP, out=out)
        return out


def save_mlp(path, scaler, coefs, intercepts, names=None):
    """Store the scaler and the layers of a trained sklearn MLPRegressor (mlp.coefs_, mlp.intercepts_).
    names = the feature names the MLP was trained on (so inference can feed it the right columns)."""
    arrays = {"mean": scaler.mean, "inv_std": scaler.inv_std, "n_layers": np.array(len(coefs))}
    if names is not None:
        arrays["names"] = np.array(list(names))
    for i, (W, b) in enumerate(zip(coefs, intercepts)):
        arrays[f"W{i}"] = np.asarray(W, dtype=np.float32)
        arrays[f"b{i}"] = np.asarray(b, dtype=np.float32)
    np.savez(path, **arrays)


class MLPPredictor:
    """Loads the .npz and predicts with plain numpy. Gives the same numbers as MLPRegressor.predict."""

    def __init__(self, path):
        d = np.load(path)
        self.mean, self.inv_std = d["mean"], d["inv_std"]
        n = int(d["n_layers"])
        self.W = [_flush(d[f"W{i}"]) for i in range(n)]
        self.b = [_flush(d[f"b{i}"]) for i in range(n)]
        self.n_features = self.W[0].shape[0]
        self.names = [str(n) for n in d["names"]] if "names" in d.files else None
        self.z = np.empty(self.n_features, dtype=np.float32)      # reused buffer for one row

    def _forward(self, h):
        for W, b in zip(self.W[:-1], self.b[:-1]):
            h = h @ W
            h += b
            np.maximum(h, 0.0, out=h)                             # ReLU
        return h @ self.W[-1] + self.b[-1]

    def predict_row(self, x):
        """x: (n_features,) float32 RAW features of one row -> (n_outputs,) predictions."""
        z = np.subtract(x, self.mean, out=self.z)
        z *= self.inv_std
        np.clip(z, -X_CLIP, X_CLIP, out=z)
        return self._forward(z)

    def predict(self, X, chunk=200_000):
        """X: (n, n_features) float32 RAW features -> (n, n_outputs). Done in chunks to save memory."""
        out = []
        for i in range(0, len(X), chunk):
            z = (X[i:i + chunk] - self.mean) * self.inv_std
            np.clip(z, -X_CLIP, X_CLIP, out=z)
            out.append(self._forward(z))
        return np.concatenate(out)

"""The hand-crafted-feature model: style features (tfeat) + word-rarity features + LightGBM.

- LightGBM = many small decision trees, each one fixing the errors of the trees before it.
- Classes are balanced with weights (human texts are rare), as in the laptop screening.
- The number of trees is chosen by early stopping on a separate group of TRAINING source documents
  (never on the validation split we report)."""
import json
import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

import tfeat

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, seed=0)
BASE_COLS = [c for g, cs in tfeat.GROUPS.items() if g != "rarity" for c in cs]
RARITY_COLS = tfeat.GROUPS["rarity"]


def balanced_weights(y):
    y = np.asarray(y)
    return np.where(y == 0, (y == 1).sum() / max((y == 0).sum(), 1), 1.0)


class FeatureModel:
    def __init__(self, use_rarity=True, params=None, n_threads=4):
        self.use_rarity = use_rarity
        self.params = dict(PARAMS, **(params or {}), num_threads=n_threads)
        self.cols = BASE_COLS + (RARITY_COLS if use_rarity else [])
        self.rarity = None
        self.booster = None

    def fit_rarity(self, texts):
        if self.use_rarity:
            self.rarity = tfeat.Rarity().fit(texts)
        return self

    def matrix(self, base, texts):
        """base = tfeat.features(texts) (computed once and reused); adds the rarity columns."""
        x = base[[c for c in self.cols if c not in RARITY_COLS]].reset_index(drop=True)
        if self.use_rarity:
            x = pd.concat([x, self.rarity.transform(texts)], axis=1)
        return x[self.cols].to_numpy(np.float32)

    def fit(self, X, y, X_es=None, y_es=None, rounds=None, max_rounds=3000):
        """With X_es: early stopping (stop when 100 trees in a row bring no gain on the stopping set).
        With rounds: a fixed number of trees (final refit)."""
        dtr = lgb.Dataset(X, y, weight=balanced_weights(y))
        if rounds is None:
            des = lgb.Dataset(X_es, y_es, weight=balanced_weights(y_es), reference=dtr)
            self.booster = lgb.train(self.params, dtr, max_rounds, valid_sets=[des],
                                     callbacks=[lgb.early_stopping(100, verbose=False)])
        else:
            self.booster = lgb.train(self.params, dtr, rounds)
        self.n_trees = self.booster.current_iteration() if rounds is None else rounds
        if rounds is None and self.booster.best_iteration > 0:
            self.n_trees = self.booster.best_iteration
        return self

    def score_X(self, X):
        return self.booster.predict(X, raw_score=True, num_iteration=self.n_trees)

    def score(self, texts, n_jobs=1):
        base = tfeat.features(texts, n_jobs)
        return self.score_X(self.matrix(base, list(texts)))

    def importance(self):
        g = pd.Series(self.booster.feature_importance("gain", iteration=self.n_trees), index=self.cols)
        return (g / g.sum()).sort_values(ascending=False)

    def save(self, folder, name):
        os.makedirs(folder, exist_ok=True)
        self.booster.save_model(os.path.join(folder, f"{name}_lgb.txt"), num_iteration=self.n_trees)
        with open(os.path.join(folder, f"{name}_rarity.pkl"), "wb") as f:
            pickle.dump(self.rarity, f, protocol=4)
        with open(os.path.join(folder, f"{name}_info.json"), "w") as f:
            json.dump({"cols": self.cols, "n_trees": int(self.n_trees), "use_rarity": self.use_rarity}, f)
        return sum(os.path.getsize(os.path.join(folder, f"{name}{s}")) for s in ("_lgb.txt", "_rarity.pkl", "_info.json"))

    @classmethod
    def load(cls, folder, name, n_threads=4):
        """Load a model written by save(). Windows line endings (files downloaded to a laptop and re-uploaded)
        are removed first: LightGBM refuses model files with CRLF."""
        with open(os.path.join(folder, f"{name}_info.json")) as f:
            info = json.load(f)
        m = cls(use_rarity=info["use_rarity"], n_threads=n_threads)
        m.cols, m.n_trees = info["cols"], info["n_trees"]
        with open(os.path.join(folder, f"{name}_lgb.txt"), "rb") as f:
            m.booster = lgb.Booster(model_str=f.read().decode("utf-8").replace("\r\n", "\n"))
        with open(os.path.join(folder, f"{name}_rarity.pkl"), "rb") as f:
            m.rarity = pickle.load(f)
        return m

    def n_params(self):
        """Parameters of a tree model = split thresholds + leaf values (for the size report)."""
        d = self.booster.dump_model(num_iteration=self.n_trees)
        n = 0
        for t in d["tree_info"]:
            stack = [t["tree_structure"]]
            while stack:
                node = stack.pop()
                if "split_index" in node:
                    n += 2
                    stack += [node["left_child"], node["right_child"]]
                else:
                    n += 1
        return n

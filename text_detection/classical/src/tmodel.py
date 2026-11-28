"""Baseline model (suggested in the competition description): TF-IDF on word and character n-grams + logistic regression.

- TF-IDF turns a text into a long vector: one number per word (or word pair) and per short character
  sequence, large when that piece is frequent in this text but rare across all texts.
- Character n-grams (3-5 letters, inside word boundaries) survive misspellings and small edits better
  than whole words, which matters against attacks.
- Logistic regression learns one weight per piece; the score is the weighted sum (higher = more machine-like).
- class_weight="balanced": human texts are rare, so each counts more in training."""
import os
import pickle
import time

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression


class TfidfLR:
    def __init__(self, word_max=300_000, char_max=300_000, C=4.0, max_chars=3000, min_df=3):
        self.max_chars = max_chars
        self.word = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=min_df, max_features=word_max,
                                    sublinear_tf=True, dtype=np.float32, lowercase=True)
        self.char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df, max_features=char_max,
                                    sublinear_tf=True, dtype=np.float32, lowercase=True)
        self.lr = LogisticRegression(C=C, class_weight="balanced", solver="liblinear", max_iter=200)

    def _cut(self, texts):
        return [t[: self.max_chars] for t in texts]

    def _x(self, texts, fit=False):
        texts = self._cut(texts)
        if fit:
            return sp.hstack([self.word.fit_transform(texts), self.char.fit_transform(texts)]).tocsr()
        return sp.hstack([self.word.transform(texts), self.char.transform(texts)]).tocsr()

    def fit(self, texts, y):
        t = time.time()
        x = self._x(texts, fit=True)
        self.lr.fit(x, y)
        self.fit_seconds = time.time() - t
        return self

    def score(self, texts, batch=20_000):
        out = []
        for i in range(0, len(texts), batch):
            out.append(self.lr.decision_function(self._x(texts[i:i + batch])))
        return np.concatenate(out) if out else np.zeros(0)

    def n_params(self):
        return int(self.lr.coef_.size + self.lr.intercept_.size)

    def save(self, path):
        for v in (self.word, self.char):
            v.stop_words_ = None      # list of every DROPPED n-gram: huge and never used for scoring
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=4)
        return os.path.getsize(path)

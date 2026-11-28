"""The "26-feature recipe" (v11): our own implementation of the 26-feature recipe distilled from v1-v6, whose first run scored 0.96070
on the public LB. Same ideas, our code, plus switches for the variants we test.

Pipeline (all CPU):
  clean  -> two views of each text: `light` (newlines kept, for layout) and `flat` (one space between words)
  26 features: layout 6 + punctuation 12 + word lengths 4 + rarity 4 (word frequencies from the training rows)
  LightGBM on all humans + up to 8 chat-model texts per human (per Set and domain), NOT class-weighted
  TF-IDF (word 1-2 + char_wb 3-5) + logistic regression on all humans + 4x as many machine texts (all generators)
  score = 0.8 * rank(LightGBM) + 0.2 * rank(TF-IDF)

What makes it differ from our v6/v8 models (see models/v11/README.md):
  * the final models are trained on the TRAINING PART of the validation split only (no refit on all data), so the
    news domain, mistral-chat and 15% of the sources are never seen; `refit_all=True` is our variant that refits.
  * LightGBM is not class-weighted (the original passes `class_weight` to lgb.train, which ignores it).
  * a fixed look-alike-letter table (we otherwise learn one from the attacked texts).
"""
import math
import re
import unicodedata
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

CHAT = ("chatgpt", "gpt4", "llama-chat", "mistral-chat", "mpt-chat", "cohere-chat")

# ------------------------------------------------------------------ cleaning
# fixed look-alike table (Cyrillic, Greek, full-width letters -> Latin)
_LOOKALIKE = {}
_LOOKALIKE.update(zip("асеорхуіјѕ", "aceopxyijs"))
_LOOKALIKE.update(zip("АВСЕНІЈКМОРЅТХҮ", "ABCEHIJKMOPSTXY"))
_LOOKALIKE.update(zip("αβγεικνορτυχ", "abgeikvoptux"))
_LOOKALIKE.update(zip("ΑΒΕΗΙΚΜΝ", "ABEHIKMN"))
_LOOKALIKE.update({chr(0xFF41 + i): chr(ord("a") + i) for i in range(26)})
_TYPO = {"“": '"', "”": '"', "‘": "'", "’": "'", "«": '"', "»": '"', "—": "-", "–": "-", "―": "-"}
_INVISIBLE = "​‌‍﻿­‎‏‪‫‬‭‮"
_WS = re.compile(r"\s+")


def make_table(extra=None):
    """str.translate table: invisible chars removed, curly quotes/dashes -> ASCII, look-alike letters -> Latin.
    `extra` (e.g. our learned homoglyph map) is added on top of the fixed table."""
    m = {ord(c): None for c in _INVISIBLE}
    m.update({ord(k): v for k, v in _TYPO.items()})
    m.update({ord(k): v for k, v in _LOOKALIKE.items()})
    for k, v in (extra or {}).items():
        if len(k) == 1 and ord(k) not in m:
            m[ord(k)] = v
    return m


TABLE = make_table()


def views(raw, table=None):
    """-> (light, flat). light keeps line breaks and spaces (layout); flat has one space between words."""
    if not isinstance(raw, str):
        return "", ""
    s = unicodedata.normalize("NFKC", raw).translate(table or TABLE)
    return s, _WS.sub(" ", s).strip()


# ------------------------------------------------------------------ the 26 features
WORD = re.compile(r"\b[a-zA-Z0-9']+\b")
_BLANK = re.compile(r"\n\s*\n")
_TRAIL = re.compile(r"[ \t]+$", re.M)
_LEAD = re.compile(r"^[ \t]+", re.M)
_OTHER = re.compile(r"[*#/&%$@_~<>\[\]{}|=+]")
NAMES = ["lines_pw", "blank_lines_pw", "double_spaces_pw", "mean_line_len", "trailing_space", "leading_space",
         "comma_pw", "period_pw", "exclam_pw", "question_pw", "semicolon_pw", "colon_pw", "apostrophe_pw",
         "dquote_pw", "parens_pw", "dash_pw", "digit_share", "other_symbols_pw",
         "word_len_mean", "word_len_std", "words_ge8", "words_le3",
         "rarity_mean", "rarity_p10", "rarity_std", "rarity_oov"]


def word_table(texts, table=None, min_count=2):
    """log relative frequency of each word in `texts` (words seen at least min_count times)."""
    c = Counter()
    for t in texts:
        if isinstance(t, str):
            c.update(WORD.findall(views(t, table)[1].lower()))
    tot = sum(c.values())
    return {w: math.log(n / tot) for w, n in c.items() if n >= min_count}


def features(light, flat, wf):
    words = WORD.findall(flat.lower())
    nw = len(words)
    pw = 1.0 / max(nw, 1)
    lines = [x for x in light.split("\n") if x.strip()]
    out = [len(lines) * pw, len(_BLANK.findall(light)) * pw, light.count("  ") * pw,
           (sum(map(len, lines)) / len(lines)) if lines else 0.0,
           float(bool(_TRAIL.search(light))), float(bool(_LEAD.search(light)))]
    out += [light.count(ch) * pw for ch in ",.!?;:'\""]
    out += [(light.count("(") + light.count(")")) * pw, light.count("-") * pw,
            sum(ch.isdigit() for ch in light) / max(len(light), 1), len(_OTHER.findall(light)) * pw]
    if nw:
        wl = np.fromiter(map(len, words), float, nw)
        out += [wl.mean(), wl.std(), float((wl >= 8).mean()), float((wl <= 3).mean())]
    else:
        out += [0.0, 0.0, 0.0, 0.0]
    if wf is not None and nw:
        lf = [wf[w] for w in words if w in wf]
        if lf:
            a = np.asarray(lf)
            out += [a.mean(), np.percentile(a, 10), a.std()]
        else:
            out += [-20.0, -20.0, 0.0]
        out.append((nw - len(lf)) / nw)
    else:
        out += [-10.0, -10.0, 0.0, 0.0]
    return out


_W = {}


def _init(wf, table):
    _W["wf"], _W["table"] = wf, table


def _rows(texts):
    wf, table = _W["wf"], _W["table"]
    res, lights = [], []
    for t in texts:
        li, fl = views(t, table)
        res.append(features(li, fl, wf))
        lights.append(li)
    return res, lights


def matrix(texts, wf, table=None, n_jobs=1, keep_light=False):
    """26-feature matrix (float32) for a list of texts; optionally also the cleaned `light` texts (for TF-IDF)."""
    texts = list(texts)
    if n_jobs > 1 and len(texts) > 2000:
        step = max(1000, len(texts) // (n_jobs * 8))
        chunks = [texts[i:i + step] for i in range(0, len(texts), step)]
        with Pool(n_jobs, initializer=_init, initargs=(wf, table)) as p:
            parts = p.map(_rows, chunks)
    else:
        _init(wf, table)
        parts = [_rows(texts)]
    X = np.asarray([r for p in parts for r in p[0]], np.float32).reshape(-1, len(NAMES))
    if keep_light:
        return X, [li for p in parts for li in p[1]]
    return X


# ------------------------------------------------------------------ rows
def load(train_path, adv_path):
    a = pd.read_csv(train_path)
    a["source_set"] = "A"
    b = pd.read_csv(adv_path)
    b["source_set"] = "B"
    df = pd.concat([a, b], ignore_index=True)
    df["label"] = (df["model"].astype(str).str.lower() != "human").astype(int)
    return df


def split_mask(df, hold_domain="news", hold_gen="mistral-chat", frac=0.15, seed=42):
    """validation = one whole domain + one whole generator + 15% of the source ids (Set A + B)."""
    src = df["source_id"].dropna().unique()
    np.random.seed(seed)
    val_src = set(np.random.choice(src, size=int(frac * len(src)), replace=False))
    return ((df["domain"] == hold_domain) | (df["model"] == hold_gen) | df["source_id"].isin(val_src)).to_numpy()


def chat_rows(pool, per_human=8, seed=42):
    """all humans of `pool` + up to per_human chat-model texts per human, within each (Set, domain); shuffled."""
    hum = pool[pool["label"] == 0]
    mac = pool[(pool["label"] == 1) & pool["model"].isin(CHAT)]
    parts = [hum]
    for (s, d), g in hum.groupby(["source_set", "domain"]):
        m = mac[(mac["source_set"] == s) & (mac["domain"] == d)]
        n = min(len(m), len(g) * per_human)
        if n:
            parts.append(m.sample(n=n, random_state=seed))
    return pd.concat(parts, ignore_index=True).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def tfidf_rows(pool, per_human=4, seed=42, gens=None):
    """all humans of `pool` + per_human x as many machine texts drawn at random (all generators, or `gens`)."""
    hum = pool[pool["label"] == 0]
    mac = pool[pool["label"] == 1]
    if gens is not None:
        mac = mac[mac["model"].isin(gens)]
    n = min(len(mac), len(hum) * per_human)
    return pd.concat([hum, mac.sample(n=n, random_state=seed)], ignore_index=True) \
        .sample(frac=1.0, random_state=seed).reset_index(drop=True)


# ------------------------------------------------------------------ models
LGB_PARAMS = dict(objective="binary", metric="binary_logloss", learning_rate=0.05, num_leaves=31,
                  min_child_samples=50, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
                  lambda_l2=1.0, random_state=42, verbose=-1, n_jobs=-1)


def fit_lgb(X, y, sources, balanced=False, es_frac=0.10, es_seed=123, patience=40, factor=1.10, log=print,
            weight_h=1.0, params=None, seed=42):
    """early stopping on 10% of the source ids -> best tree count; then refit on all rows with 1.1x trees.
    balanced: humans weighted up to the machines' total; weight_h: a fixed human weight (v12: 2.0);
    params: LightGBM settings on top of LGB_PARAMS (v12: 63 leaves, lr 0.03); seed: the LightGBM random seed."""
    import lightgbm as lgb
    P = dict(LGB_PARAMS, **(params or {}), random_state=seed)
    src = pd.Series(sources).dropna().unique()
    np.random.seed(es_seed)
    es = pd.Series(sources).isin(set(np.random.choice(src, size=int(es_frac * len(src)), replace=False))).to_numpy()

    def w(yy):
        if balanced:
            return np.where(yy == 0, (yy == 1).sum() / max((yy == 0).sum(), 1), 1.0)
        return np.where(yy == 0, weight_h, 1.0) if weight_h != 1.0 else None
    d1 = lgb.Dataset(X[~es], label=y[~es], weight=w(y[~es]))
    d2 = lgb.Dataset(X[es], label=y[es], weight=w(y[es]), reference=d1)
    pre = lgb.train(P, d1, num_boost_round=1000, valid_sets=[d2],
                    callbacks=[lgb.early_stopping(stopping_rounds=patience, verbose=False)])
    n = int(round(pre.best_iteration * factor))
    log(f"  LightGBM: best {pre.best_iteration} trees -> refit with {n} on {len(y):,} rows "
        f"(balanced={balanced}, human weight {weight_h}, seed {seed})")
    return lgb.train(P, lgb.Dataset(X, label=y, weight=w(y)), num_boost_round=n)


class Tfidf:
    """word 1-2 + char_wb 3-5 TF-IDF (first 3,000 characters of the light view) + logistic regression.
    also_nb=True (v12, ours) also trains an NB-SVM on the same matrix: each column multiplied by its Naive-Bayes
    log-ratio "machine vs human" first, then logistic regression. score(..., nb=True) gives the NB-SVM score."""

    def fit(self, lights, y, max_chars=3000, C=4.0, also_nb=False):
        from scipy.sparse import hstack
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        t = [s[:max_chars] for s in lights]
        self.max_chars = max_chars
        self.w = TfidfVectorizer(ngram_range=(1, 2), max_features=300000, sublinear_tf=True, min_df=3)
        self.c = TfidfVectorizer(ngram_range=(3, 5), analyzer="char_wb", max_features=300000, sublinear_tf=True, min_df=3)
        X = hstack([self.w.fit_transform(t), self.c.fit_transform(t)], format="csr")
        y = np.asarray(y)
        self.lr = LogisticRegression(C=C, class_weight="balanced", solver="liblinear", random_state=42, max_iter=200)
        self.lr.fit(X, y)
        self.nb = None
        if also_nb:
            p = np.asarray(X[y == 1].sum(0)).ravel() + 1
            q = np.asarray(X[y == 0].sum(0)).ravel() + 1
            self.r = np.log((p / p.sum()) / (q / q.sum()))
            self.nb = LogisticRegression(C=C, class_weight="balanced", solver="liblinear", random_state=42, max_iter=200)
            self.nb.fit(X.multiply(self.r).tocsr(), y)
        for v in (self.w, self.c):
            v.stop_words_ = None      # the list of dropped n-grams: large and never used for scoring
        return self

    def score(self, lights, nb=False, batch=20000):
        from scipy.sparse import hstack
        out = []
        for i in range(0, len(lights), batch):
            t = [s[:self.max_chars] for s in lights[i:i + batch]]
            X = hstack([self.w.transform(t), self.c.transform(t)], format="csr")
            out.append(self.nb.predict_proba(X.multiply(self.r).tocsr())[:, 1] if nb else self.lr.predict_proba(X)[:, 1])
        return np.concatenate(out) if out else np.zeros(0)


def rank(v):
    return pd.Series(np.asarray(v)).rank(pct=True).to_numpy()


def blend(p_lgb, p_tf, w_tf=0.2):
    return (1 - w_tf) * rank(p_lgb) + w_tf * rank(p_tf)


def blend_many(parts):
    """parts = [(scores, weight), ...] -> sum of weight x rank(scores) (weights add up to 1)."""
    return sum(w * rank(s) for s, w in parts)


def learn_lookalikes(df, min_count=20):
    """v12 (ours): learn look-alike letters from the training data. Each Set B 'homoglyph' text is compared letter by
    letter with its Set A original (same length); a non-ASCII letter that replaced an ASCII one >= min_count times is
    mapped back to it. Returns {look-alike: ASCII letter}."""
    orig = df[df["source_set"] == "A"].set_index("id")["generation"]
    att = df[(df["source_set"] == "B") & (df["attack"] == "homoglyph")]
    cnt = Counter()
    for src, t in zip(att["adv_source_id"], att["generation"]):
        o = orig.get(src)
        if isinstance(o, str) and isinstance(t, str) and len(o) == len(t):
            cnt.update((a, b) for a, b in zip(t, o) if a != b and ord(b) < 128 and ord(a) >= 128)
    best = {}
    for (a, b), n in cnt.most_common():
        if n >= min_count and a not in best:
            best[a] = b
    return best

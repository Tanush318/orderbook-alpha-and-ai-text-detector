"""Step 1 of the 24-25 Nov plan: screen cheap blend/TF-IDF ideas on top of the best recipe (laptop sample).
Base = m_lexical features + rarity, LightGBM on humans + chat models, + TF-IDF on humans + chat models, rank blend 0.2.
Judge: grade on validation humans + chat models, splits 1 and 2 (this check tracked the LB for TF-IDF / row changes).
 (a) TF-IDF variants: C, char-only / word-only, longer text, bigger vocabulary, more chat machines per human
 (b) per-domain rank blending (ranks taken inside each PREDICTED domain; the grade's thresholds are per domain)
 (c) seed bagging: average of 5 LightGBM seeds
 (d) TF-IDF weight 0.1-0.4
Usage: python screen_v9.py      Writes results/screen_v9.txt"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tdata, tfeat, tfmodel, tmetric, tmodel, tnorm, tsplit  # noqa: E402

D = os.path.join(HERE, "..", "..", "data")
OUT = os.path.join(HERE, "results", "screen_v9.txt")
open(OUT, "w").close()
T0 = time.time()
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 80)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
df = pd.read_parquet(os.path.join(D, "sample.parquet"))
df["attack"] = df["attack"].replace("", "none")
F = pd.read_parquet(os.path.join(D, "features_sample.parquet"))
y = df.label.to_numpy()
TEXTS = df.text.tolist()
NORM = [tnorm.normalize(t) for t in TEXTS]
CH = ((df.label == 0) | df.model.isin(CHAT)).to_numpy()
MLEX = [c for g in ["layout", "words", "punct"] for c in tfeat.GROUPS[g]]
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
DOMS = sorted(df.domain.unique())
rows = []


def grade(vdf, s):
    return tmetric.tpr_at_fpr(vdf.label, s, vdf.domain)


def rank_within(scores, groups):
    return pd.Series(scores).groupby(np.asarray(groups)).rank(pct=True).to_numpy()


TFV = {  # name: (TfidfLR kwargs, machines per human, analyzers)
    "base (C4, word+char, 1500 chars, 150k+150k, 2/human)": (dict(C=4.0, max_chars=1500, word_max=150_000, char_max=150_000), 2, "both"),
    "C 1": (dict(C=1.0, max_chars=1500, word_max=150_000, char_max=150_000), 2, "both"),
    "C 16": (dict(C=16.0, max_chars=1500, word_max=150_000, char_max=150_000), 2, "both"),
    "3000 chars": (dict(C=4.0, max_chars=3000, word_max=150_000, char_max=150_000), 2, "both"),
    "300k+300k vocab": (dict(C=4.0, max_chars=1500, word_max=300_000, char_max=300_000), 2, "both"),
    "4 machines/human": (dict(C=4.0, max_chars=1500, word_max=150_000, char_max=150_000), 4, "both"),
    "char only": (dict(C=4.0, max_chars=1500, word_max=150_000, char_max=150_000), 2, "char"),
    "word only": (dict(C=4.0, max_chars=1500, word_max=150_000, char_max=150_000), 2, "word"),
}


def tfidf_scores(kw, per_h, which, tr, vci):
    ti = np.flatnonzero(tdata.subsample_machines(df, tr & CH, per_h, 42))
    m = tmodel.TfidfLR(**kw)
    cut = lambda ts: [t[: m.max_chars] for t in ts]
    xs, xv = [], []
    if which in ("both", "word"):
        xs.append(m.word.fit_transform(cut([NORM[i] for i in ti]))); xv.append(m.word.transform(cut([NORM[i] for i in vci])))
    if which in ("both", "char"):
        xs.append(m.char.fit_transform(cut([NORM[i] for i in ti]))); xv.append(m.char.transform(cut([NORM[i] for i in vci])))
    import scipy.sparse as sp
    m.lr.fit(sp.hstack(xs).tocsr(), y[ti])
    return m.lr.decision_function(sp.hstack(xv).tocsr())


for s in [("news", "mistral-chat"), ("reddit", "gpt4")]:
    k = "s1" if s[0] == "news" else "s2"
    tr, va = tsplit.make_split(df, s[0], s[1], 0.15, 42)
    es = tsplit.subset_sources(df, tr, 0.10, 43)
    rar = tfeat.Rarity().fit([TEXTS[i] for i in np.random.default_rng(42).choice(np.flatnonzero(tr & ~es), 30000, replace=False)])
    R = rar.transform(TEXTS)
    X = pd.concat([F[MLEX], R], axis=1).to_numpy(np.float32)
    vci = np.flatnonzero(va & CH)
    vdf = df.iloc[vci].reset_index(drop=True)
    fi = np.flatnonzero(tdata.subsample_machines(df, tr & ~es & CH, 8, 42))
    ei = np.flatnonzero(tdata.subsample_machines(df, es & CH, 8, 42))
    lgbs = []
    for seed in range(5):
        p = dict(tfmodel.PARAMS, num_threads=12, seed=seed)
        dtr = lgb.Dataset(X[fi], y[fi], weight=tfmodel.balanced_weights(y[fi]))
        m = lgb.train(p, dtr, 3000, valid_sets=[lgb.Dataset(X[ei], y[ei], weight=tfmodel.balanced_weights(y[ei]), reference=dtr)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        lgbs.append(m.predict(X[vci], raw_score=True, num_iteration=m.best_iteration))
    L1 = lgbs[0]
    L5 = np.mean([rank(v) for v in lgbs], axis=0)
    log(f"{k}: LightGBM x5 seeds done | {time.time()-T0:.0f}s")
    # predicted domain for the validation texts (domain classifier trained on the training side only)
    vec = TfidfVectorizer(min_df=3, max_features=50_000, sublinear_tf=True, dtype=np.float32)
    tri = np.flatnonzero(tr)
    clf = LogisticRegression(C=4, max_iter=300).fit(vec.fit_transform([NORM[i][:2000] for i in tri]), df.domain.to_numpy()[tri])
    pdom = clf.predict(vec.transform([NORM[i][:2000] for i in vci]))
    log(f"{k}: domain classifier accuracy on validation {np.mean(pdom == vdf.domain.to_numpy()):.3f} | {time.time()-T0:.0f}s")
    T = {}
    for name, (kw, per_h, which) in TFV.items():
        t = time.time()
        T[name] = tfidf_scores(kw, per_h, which, tr, vci)
        g = grade(vdf, 0.2 * rank(T[name]) + 0.8 * rank(L1))
        rows.append({"split": k, "test": "(a) TF-IDF", "variant": name, "grade": round(g, 4)})
        log(rows[-1], f"| {time.time()-t:.0f}s")
    tb = T["base (C4, word+char, 1500 chars, 150k+150k, 2/human)"]
    for w in (0.1, 0.2, 0.3, 0.4):
        rows.append({"split": k, "test": "(d) TF-IDF weight", "variant": f"w {w}", "grade": round(grade(vdf, w * rank(tb) + (1 - w) * rank(L1)), 4)})
    rows.append({"split": k, "test": "(c) seed bagging", "variant": "1 seed", "grade": round(grade(vdf, 0.2 * rank(tb) + 0.8 * rank(L1)), 4)})
    rows.append({"split": k, "test": "(c) seed bagging", "variant": "5 seeds", "grade": round(grade(vdf, 0.2 * rank(tb) + 0.8 * rank(L5)), 4)})
    for gname, groups in (("predicted domain", pdom), ("true domain (upper bound)", vdf.domain.to_numpy())):
        b = 0.2 * rank_within(tb, groups) + 0.8 * rank_within(L1, groups)
        rows.append({"split": k, "test": "(b) per-domain rank blend", "variant": gname, "grade": round(grade(vdf, b), 4)})
    log(pd.DataFrame([r for r in rows if r["split"] == k]).to_string(index=False))

t = pd.DataFrame(rows)
summ = t.pivot_table(index=["test", "variant"], columns="split", values="grade").reset_index()
summ["mean"] = summ[["s1", "s2"]].mean(axis=1)
summ["both_splits_up_vs_base"] = None
log("\n=== summary (mean of both splits) ===")
log(summ.round(4).to_string(index=False))
log(f"DONE {(time.time()-T0)/60:.1f} min")

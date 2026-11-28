"""Diagnosis for the plan (24 Nov): where does our best recipe (m_lexical features, LightGBM on humans + chat models,
+ chat-trained TF-IDF) still fail, and would a domain-aware model help?
Laptop sample; validation = split 1 and split 2, restricted to humans + chat models (the slice that tracked the LB for
everything except pruning). Nothing is fitted on the test; the test is only described.
1. Error breakdown by domain / generator / attack (machine TPR, human FPR).
2. Domain classifier (TF-IDF word LR, trained on training texts): accuracy, and how confidently it places test texts.
3. Domain-aware LightGBM: + 8 out-of-fold domain probabilities as features (judge: chat-only val, 2 splits).
4. Test description: our scores by predicted domain.
Usage: python diagnose_best.py <folder with test_public.csv>     Writes results/diagnose_best.txt"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tdata, tfeat, tfmodel, tmetric, tmodel, tnorm, tsplit  # noqa: E402

DL = sys.argv[1]
D = os.path.join(HERE, "..", "..", "data")
OUT = os.path.join(HERE, "results", "diagnose_best.txt")
open(OUT, "w").close()
T0 = time.time()
pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 100)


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
G = tfeat.GROUPS
MLEX = [c for g in ["layout", "words", "punct"] for c in G[g]]
DOMS = sorted(df.domain.unique())
test = pd.read_csv(os.path.join(DL, "test_public.csv"), keep_default_na=False)
NORM_T = [tnorm.normalize(t) for t in test.text]
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
log(f"setup {time.time()-T0:.0f}s")

# ---- domain classifier: out-of-fold probabilities on the sample (grouped by source), full-fit for the test
vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 1), min_df=3, max_features=50_000, sublinear_tf=True, dtype=np.float32)
Xw = vec.fit_transform([t[:2000] for t in NORM])
dom_y = df.domain.to_numpy()
oof = np.zeros((len(df), len(DOMS)), dtype=np.float32)
for k, (a, b) in enumerate(GroupKFold(5).split(Xw, dom_y, df.source_id)):
    clf = LogisticRegression(C=4, max_iter=300).fit(Xw[a], dom_y[a])
    oof[b] = clf.predict_proba(Xw[b])
acc = (np.array(DOMS)[oof.argmax(1)] == dom_y).mean()
clf_all = LogisticRegression(C=4, max_iter=300).fit(Xw, dom_y)
PT = clf_all.predict_proba(vec.transform([t[:2000] for t in NORM_T]))
log(f"\n=== domain classifier: out-of-fold accuracy {acc:.3f} (8 domains) | {time.time()-T0:.0f}s ===")
log("accuracy per true domain:", pd.Series(np.array(DOMS)[oof.argmax(1)] == dom_y).groupby(dom_y).mean().round(3).to_dict())
log("test: predicted-domain shares", pd.Series(np.array(DOMS)[PT.argmax(1)]).value_counts(normalize=True).round(3).to_dict())
log(f"test: median top probability {np.median(PT.max(1)):.3f} (training out-of-fold: {np.median(oof.max(1)):.3f}); "
    f"share of test texts with top prob < 0.5: {np.mean(PT.max(1) < 0.5):.3f} (training {np.mean(oof.max(1) < 0.5):.3f})")
DCOLS = [f"dom_{d}" for d in DOMS]
Fd = pd.concat([F, pd.DataFrame(oof, columns=DCOLS)], axis=1)


def fit_eval(cols, s, d, tf_scores):
    X = Fd[cols].to_numpy(np.float32)
    fi = np.flatnonzero(tdata.subsample_machines(df, d["tr"] & ~d["es"] & CH, 8, 42))
    ei = np.flatnonzero(tdata.subsample_machines(df, d["es"] & CH, 8, 42))
    p = dict(tfmodel.PARAMS, num_threads=12)
    dtr = lgb.Dataset(X[fi], y[fi], weight=tfmodel.balanced_weights(y[fi]))
    des = lgb.Dataset(X[ei], y[ei], weight=tfmodel.balanced_weights(y[ei]), reference=dtr)
    m = lgb.train(p, dtr, 3000, valid_sets=[des], callbacks=[lgb.early_stopping(100, verbose=False)])
    vi = d["vci"]
    sc = 0.2 * rank(tf_scores) + 0.8 * rank(m.predict(X[vi], raw_score=True, num_iteration=m.best_iteration))
    return sc


res = []
for s in [("news", "mistral-chat"), ("reddit", "gpt4")]:
    tr, va = tsplit.make_split(df, s[0], s[1], 0.15, 42)
    es = tsplit.subset_sources(df, tr, 0.10, 43)
    rar = tfeat.Rarity().fit([TEXTS[i] for i in np.random.default_rng(42).choice(np.flatnonzero(tr & ~es), 30000, replace=False)])
    R = rar.transform(TEXTS)
    for c in R.columns:
        Fd[c] = R[c].to_numpy()
    vci = np.flatnonzero(va & CH)
    d = dict(tr=tr, es=es, vci=vci)
    ti = np.flatnonzero(tdata.subsample_machines(df, tr & CH, 2, 42))
    tfm = tmodel.TfidfLR(word_max=150_000, char_max=150_000, max_chars=1500).fit([NORM[i] for i in ti], y[ti])
    tsc = tfm.score([NORM[i] for i in vci])
    vdf = df.iloc[vci].reset_index(drop=True)
    base = fit_eval(MLEX + list(R.columns), s, d, tsc)
    dom = fit_eval(MLEX + list(R.columns) + DCOLS, s, d, tsc)
    k = "s1" if s[0] == "news" else "s2"
    res.append({"split": k, "best_recipe": round(tmetric.tpr_at_fpr(vdf.label, base, vdf.domain), 4),
                "+domain_probs": round(tmetric.tpr_at_fpr(vdf.label, dom, vdf.domain), 4)})
    log(f"\n=== {k}: where the best recipe fails (chat-only validation, {time.time()-T0:.0f}s) ===")
    for col in ("domain", "model", "attack"):
        log(tmetric.breakdown(vdf, base, col).round(3).to_string(index=False))
log("\n=== domain-aware LightGBM (chat-only val; laptop TF-IDF) ===")
log(pd.DataFrame(res).to_string(index=False))
log(f"DONE {(time.time()-T0)/60:.1f} min")

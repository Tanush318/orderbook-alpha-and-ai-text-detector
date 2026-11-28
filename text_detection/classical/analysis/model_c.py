"""Model C = feature model WITHOUT the layout group (blank lines / line breaks / spaces), so it cannot use the
training-data artifact "human texts never contain a blank line". Trained on the laptop sample.
1. Validation on split 1 (same split as notebooks 02/03): A_local vs C, alone and blended with TF-IDF.
2. Refit on the whole sample, score test_public -> analysis/results/model_c/submission_C_4367.csv (C + TF-IDF 0.2)
   and submission_C_plain_4367.csv (C alone). ANALYSIS ONLY: submissions always come from a Kaggle notebook (v3).
   Also A_local on test, to check it matches Kaggle's A.
Usage: python model_c.py <folder with test_public.csv>"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tdata, tfeat, tfmodel, tmetric, tnorm, tsplit  # noqa: E402

DL = sys.argv[1]
D = os.path.join(HERE, "..", "..", "data")
M = os.path.join(HERE, "..", "models")
OUTD = os.path.join(HERE, "results", "model_c")
os.makedirs(OUTD, exist_ok=True)
LOG = open(os.path.join(OUTD, "model_c_log.txt"), "w", encoding="utf-8")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n")


df = pd.read_parquet(os.path.join(D, "sample.parquet"))
df["attack"] = df["attack"].replace("", "none")
F = pd.read_parquet(os.path.join(D, "features_sample.parquet"))
y = df.label.to_numpy()
TEXTS = df.text.tolist()
NOLAY = [c for c in tfmodel.BASE_COLS if c not in tfeat.GROUPS["layout"]] + tfmodel.RARITY_COLS
with open(os.path.join(M, "02_features_lgbm", "final_tfidf.pkl"), "rb") as f:
    TF = pickle.load(f)        # TF-IDF + LR refit on ALL data in notebook 02 (cannot see layout: whitespace squashed)
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()


def fit(cols, idx, es_idx, rarity):
    m = tfmodel.FeatureModel(n_threads=8)
    m.rarity, m.cols = rarity, cols
    X = lambda ii: m.matrix(F.iloc[ii], [TEXTS[i] for i in ii])
    m.fit(X(idx), y[idx], X(es_idx), y[es_idx])
    return m, X


# ---- 1. validation, split 1
tr, va = tsplit.make_split(df, "news", "mistral-chat", 0.15, 42)
es = tsplit.subset_sources(df, tr, 0.10, 43)
fit_i, es_i, va_i = np.flatnonzero(tr & ~es), np.flatnonzero(es), np.flatnonzero(va)
rar = tfeat.Rarity().fit([TEXTS[i] for i in np.random.default_rng(42).choice(fit_i, 30000, replace=False)])
vdf = df.iloc[va_i].reset_index(drop=True)
vdf["slice"] = tsplit.slice_name(vdf, "news", "mistral-chat")
s = {}
for name, cols in (("A_local", tfmodel.BASE_COLS + tfmodel.RARITY_COLS), ("C_nolayout", NOLAY)):
    t = time.time()
    m, X = fit(cols, fit_i, es_i, rar)
    s[name] = m.score_X(X(va_i))
    log(f"{name}: {m.n_trees} trees, {time.time()-t:.0f}s")
# NOTE: this TF-IDF was refit on ALL training data (validation included), so blends with it look optimistic here
s["TFIDF(refit-all, optimistic)"] = TF.score([tnorm.normalize(x) for x in vdf.text])
for k in ("A_local", "C_nolayout"):
    s[f"{k}+TFIDF0.2"] = 0.2 * rank(s["TFIDF(refit-all, optimistic)"]) + 0.8 * rank(s[k])
rows = []
for k, v in s.items():
    att = tmetric.breakdown(vdf, v, "attack").set_index("attack")
    sl = tmetric.breakdown(vdf, v, "slice").set_index("slice")
    rows.append({**tmetric.report(vdf, v, k), "paraphrase_tpr": round(att.tpr["paraphrase"], 3),
                 "insert_par_fpr(h)": round(att.fpr["insert_paragraphs"], 3), "unseen_dom": round(sl.tpr["unseen_domain"], 3)})
log(pd.DataFrame(rows).to_string(index=False))

# ---- 2. refit on the whole sample, score the public test
test = pd.read_csv(os.path.join(DL, "test_public.csv"), keep_default_na=False)
FT = tfeat.features(test.text.tolist())
alli = np.arange(len(df))
es_all = np.flatnonzero(tsplit.subset_sources(df, np.ones(len(df), bool), 0.10, 43))
fit_all = np.setdiff1d(alli, es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in np.random.default_rng(42).choice(fit_all, 30000, replace=False)])
tf_te = TF.score([tnorm.normalize(x) for x in test.text])
out = {}
for name, cols in (("A_local", tfmodel.BASE_COLS + tfmodel.RARITY_COLS), ("C", NOLAY)):
    m, _ = fit(cols, fit_all, es_all, rar_all)
    out[name] = m.score_X(m.matrix(FT, test.text.tolist()))
    m.save(OUTD, f"model_{name}")
A_kaggle = pd.read_csv(os.path.join(OUTD, "submission_A_4367.csv")).set_index("id").loc[test.id, "score"].to_numpy()
log("\ncheck: Spearman(A_local+TFIDF, Kaggle submission_A) on test =",
    round(spearmanr(0.2 * rank(tf_te) + 0.8 * rank(out["A_local"]), A_kaggle).correlation, 3))
log("Spearman(C+TFIDF, Kaggle A) on test =", round(spearmanr(0.2 * rank(tf_te) + 0.8 * rank(out["C"]), A_kaggle).correlation, 3))
for name, sc in (("submission_C_4367.csv", 0.2 * rank(tf_te) + 0.8 * rank(out["C"])), ("submission_C_plain_4367.csv", out["C"])):
    sub = pd.DataFrame({"id": test.id, "score": sc})
    assert len(sub) == 4367 and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTD, name), index=False)
    log("wrote", name)
LOG.close()

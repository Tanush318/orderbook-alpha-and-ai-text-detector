"""v10 screen (laptop): new ensemble members / stacking on top of the best recipe.
Base = m_lexical features + rarity, LightGBM on humans + chat models (CH), + chat-trained TF-IDF-LR, rank blend (w 0.3).
Judge: grade on validation humans + chat models, splits 1 and 2 (this check predicted the LB for TF-IDF/row changes).
 (a) NB-SVM: Naive-Bayes log-count-ratio scaled TF-IDF -> logistic regression (a different linear text model)
 (b) MLP (scikit-learn) on the style + rarity features
 (c) stacking: out-of-fold TF-IDF-LR score as an extra LightGBM feature
 (d) DeBERTa (our validate-mode run, split 1 only, on the texts both have) at small weights
Usage: python screen_v10.py     Writes results/screen_v10.txt"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tdata, tfeat, tfmodel, tmetric, tmodel, tnorm, tsplit  # noqa: E402

D = os.path.join(HERE, "..", "..", "data")
M = os.path.join(HERE, "..", "models")
OUT = os.path.join(HERE, "results", "screen_v10.txt")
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
W = 0.3
rows = []


def tfidf_fit(idx):
    m = tmodel.TfidfLR(word_max=150_000, char_max=150_000, max_chars=1500)
    cut = [NORM[i][:1500] for i in idx]
    X = sp.hstack([m.word.fit_transform(cut), m.char.fit_transform(cut)]).tocsr()
    return m, X


def tfidf_X(m, idx):
    cut = [NORM[i][:1500] for i in idx]
    return sp.hstack([m.word.transform(cut), m.char.transform(cut)]).tocsr()


def lgb_fit(X, fi, ei):
    dtr = lgb.Dataset(X[fi], y[fi], weight=tfmodel.balanced_weights(y[fi]))
    return lgb.train(dict(tfmodel.PARAMS, num_threads=12), dtr, 3000,
                     valid_sets=[lgb.Dataset(X[ei], y[ei], weight=tfmodel.balanced_weights(y[ei]), reference=dtr)],
                     callbacks=[lgb.early_stopping(100, verbose=False)])


deb = np.load(os.path.join(M, "03_deberta", "val_scores_03.npz"))
deb = pd.Series(deb["deberta"], index=deb["id"].astype(str))
for s in [("news", "mistral-chat"), ("reddit", "gpt4")]:
    k = "s1" if s[0] == "news" else "s2"
    tr, va = tsplit.make_split(df, s[0], s[1], 0.15, 42)
    es = tsplit.subset_sources(df, tr, 0.10, 43)
    rar = tfeat.Rarity().fit([TEXTS[i] for i in np.random.default_rng(42).choice(np.flatnonzero(tr & ~es), 30000, replace=False)])
    FR = pd.concat([F[MLEX], rar.transform(TEXTS)], axis=1)
    X = FR.to_numpy(np.float32)
    vci = np.flatnonzero(va & CH)
    vdf = df.iloc[vci].reset_index(drop=True)
    g = lambda sc: round(tmetric.tpr_at_fpr(vdf.label, sc, vdf.domain), 4)
    fi = np.flatnonzero(tdata.subsample_machines(df, tr & ~es & CH, 8, 42))
    ei = np.flatnonzero(tdata.subsample_machines(df, es & CH, 8, 42))
    ti = np.flatnonzero(tdata.subsample_machines(df, tr & CH, 2, 42))
    # base
    L = lgb_fit(X, fi, ei).predict(X[vci], raw_score=True)
    tfm, Xt = tfidf_fit(ti)
    Xv = tfidf_X(tfm, vci)
    T = tfm.lr.fit(Xt, y[ti]).decision_function(Xv)
    base = W * rank(T) + (1 - W) * rank(L)
    rows.append({"split": k, "test": "base", "variant": f"LGB + chat TF-IDF w{W}", "grade": g(base)})
    log(rows[-1], f"| {time.time()-T0:.0f}s")
    # (a) NB-SVM on the same TF-IDF vectors
    yt = y[ti]
    p = np.asarray(Xt[yt == 1].sum(0)).ravel() + 1
    q = np.asarray(Xt[yt == 0].sum(0)).ravel() + 1
    r = np.log((p / p.sum()) / (q / q.sum()))
    nb = LogisticRegression(C=4, class_weight="balanced", solver="liblinear", max_iter=300).fit(Xt.multiply(r).tocsr(), yt)
    NB = nb.decision_function(Xv.multiply(r).tocsr())
    rows.append({"split": k, "test": "(a) NB-SVM", "variant": "NB-SVM alone", "grade": g(NB)})
    for wn in (0.15, 0.3):
        rows.append({"split": k, "test": "(a) NB-SVM", "variant": f"+ NB-SVM {wn}", "grade": g((1 - wn) * base + wn * rank(NB))})
    rows.append({"split": k, "test": "(a) NB-SVM", "variant": "NB-SVM instead of TF-IDF-LR", "grade": g(W * rank(NB) + (1 - W) * rank(L))})
    log(f"{k}: NB-SVM done | {time.time()-T0:.0f}s")
    # (b) MLP on the style + rarity features
    sc = StandardScaler().fit(X[fi])
    w_bal = tfmodel.balanced_weights(y[fi])
    rep = np.repeat(fi[y[fi] == 0], int(round(w_bal.max())) - 1)          # balance by repeating human rows
    fi_b = np.concatenate([fi, rep])
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True, max_iter=200, random_state=0)
    mlp.fit(np.clip(sc.transform(X[fi_b]), -6, 6), y[fi_b])
    MP = mlp.predict_proba(np.clip(sc.transform(X[vci]), -6, 6))[:, 1]
    rows.append({"split": k, "test": "(b) MLP", "variant": "MLP alone", "grade": g(MP)})
    for wm in (0.15, 0.3):
        rows.append({"split": k, "test": "(b) MLP", "variant": f"+ MLP {wm}", "grade": g((1 - wm) * base + wm * rank(MP))})
    log(f"{k}: MLP done | {time.time()-T0:.0f}s")
    # (c) stacking: out-of-fold TF-IDF score as a LightGBM feature
    oof = np.zeros(len(df))
    lab = np.flatnonzero(tr & CH)             # every training-side row that LightGBM might use
    grp = df.source_id.to_numpy()
    for a, b in GroupKFold(4).split(lab, groups=grp[lab]):
        tr_rows = np.intersect1d(ti, lab[a])
        m4, X4 = tfidf_fit(tr_rows)
        m4.lr.fit(X4, y[tr_rows])
        oof[lab[b]] = m4.lr.decision_function(tfidf_X(m4, lab[b]))
    oof[vci] = T                              # validation: the TF-IDF model fitted on the whole training side
    Xs = np.column_stack([X, oof]).astype(np.float32)
    LS = lgb_fit(Xs, fi, ei).predict(Xs[vci], raw_score=True)
    rows.append({"split": k, "test": "(c) stacking", "variant": "LGB with TF-IDF feature", "grade": g(LS)})
    for ws in (0.15, 0.3):
        rows.append({"split": k, "test": "(c) stacking", "variant": f"stacked LGB + TF-IDF {ws}", "grade": g(ws * rank(T) + (1 - ws) * rank(LS))})
    log(f"{k}: stacking done | {time.time()-T0:.0f}s")
    # (d) DeBERTa at small weights (split 1, texts that also have a DeBERTa validation score)
    if k == "s1":
        ids = vdf.id.astype(str)
        has = ids.isin(deb.index).to_numpy()
        sub = vdf[has]
        Dv = deb.loc[ids[has]].to_numpy()
        gs = lambda sc: round(tmetric.tpr_at_fpr(sub.label, sc, sub.domain), 4)
        log(f"s1: {has.sum():,} validation texts also scored by DeBERTa")
        b_sub = W * rank(T[has]) + (1 - W) * rank(L[has])
        rows.append({"split": k, "test": "(d) DeBERTa (overlap)", "variant": "base on overlap", "grade": gs(b_sub)})
        for wd in (0.05, 0.1, 0.2):
            rows.append({"split": k, "test": "(d) DeBERTa (overlap)", "variant": f"+ DeBERTa {wd}", "grade": gs((1 - wd) * rank(b_sub) + wd * rank(Dv))})
    log(pd.DataFrame([x for x in rows if x["split"] == k]).to_string(index=False))

t = pd.DataFrame(rows)
summ = t.pivot_table(index=["test", "variant"], columns="split", values="grade", sort=False).reset_index()
summ["mean"] = summ[[c for c in ("s1", "s2") if c in summ]].mean(axis=1)
log("\n=== summary ===")
log(summ.round(4).to_string(index=False))
log(f"DONE {(time.time()-T0)/60:.1f} min")

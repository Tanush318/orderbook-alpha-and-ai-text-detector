"""v12 screen, part 2 (laptop): the single wins of screen_v12 COMBINED, on the recipe's validation split.
LightGBM: R0 (recipe) / big (63 leaves, lr 0.03) / big+w2 (humans x2) / big+w2+homo (learned look-alike letters) / bag3 of it.
Text models: TF-IDF on all generators (recipe) or chat models, NB-SVM on chat rows; blend weights around the screen's best.
Structure features left out: they moved the test ranking far from the recipe (Spearman 0.91) for +0.000 after blending.
Usage: python screen_v12b.py      Writes results/screen_v12b.txt and results/v12b_test_scores.parquet"""
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tnorm, trecipe as R  # noqa: E402
import screen_v12 as S  # noqa: E402

S.OUT = os.path.join(HERE, "results", os.environ.get("V12_OUT", "screen_v12b.txt"))
log, grade = S.log, S.grade


def main():
    open(S.OUT, "w").close()
    df = R.load(os.path.join(S.K, "train.csv"), os.path.join(S.K, "train_adversarial.csv"))
    test = pd.read_csv(os.path.join(S.K, "test_public.csv"))
    va = R.split_mask(df)
    pool, val = df[~va].reset_index(drop=True), df[va].reset_index(drop=True)
    chat_va = ((val.label == 0) | val.model.isin(R.CHAT)).to_numpy()
    rows = R.chat_rows(pool)
    y = rows["label"].to_numpy()
    learned, _ = tnorm.learn_map(df.rename(columns={"generation": "text", "source_set": "set"}))
    tables = {"fixed": R.TABLE, "homo": R.make_table({k: v for k, v in learned.items() if ord(k) not in R.TABLE})}
    F = {}
    for tn, tab in tables.items():
        wf = R.word_table(rows["generation"].dropna(), tab)
        Xa = R.matrix(rows["generation"], wf, tab, n_jobs=S.NJ)
        Xv, Lv = R.matrix(val["generation"], wf, tab, n_jobs=S.NJ, keep_light=True)
        Xt, Lt = R.matrix(test["text"], wf, tab, n_jobs=S.NJ, keep_light=True)
        F[tn] = (Xa, Xv, Xt, Lv, Lt)
        log(f"features [{tn}] | {time.time()-S.T0:.0f}s")

    BIG = dict(num_leaves=63, learning_rate=0.03)
    V = {"R0": ("fixed", 1.0, None, (42,)), "big": ("fixed", 1.0, BIG, (42,)), "big_w2": ("fixed", 2.0, BIG, (42,)),
         "big_w2_homo": ("homo", 2.0, BIG, (42,)), "big_w2_homo_bag3": ("homo", 2.0, BIG, (42, 7, 2024))}
    PV, PT = {}, {}
    for name, (tn, wh, prm, seeds) in V.items():
        Xa, Xv, Xt = F[tn][:3]
        pv = pt = 0
        for sd in seeds:
            m, bi = S.fit_lgb(Xa, y, rows["source_id"].to_numpy(), wh, prm, sd)
            pv, pt = pv + R.rank(m.predict(Xv)), pt + R.rank(m.predict(Xt))
        PV[name], PT[name] = R.rank(pv), R.rank(pt)
        log(f"LGB {name:17s}: trees {bi:4d} | val {grade(val.label, pv, val.domain):.4f} | "
            f"chat-only {grade(val.label[chat_va], pv[chat_va], val.domain[chat_va]):.4f}")

    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    TV, TT = {}, {}
    Lval, Ltest = F["fixed"][3], F["fixed"][4]
    for tn, gens in (("all", None), ("chat", R.CHAT)):
        tr = R.tfidf_rows(pool, gens=gens)
        txt = [R.views(x)[0][:3000] for x in tr["generation"]]
        w = TfidfVectorizer(ngram_range=(1, 2), max_features=300000, sublinear_tf=True, min_df=3, dtype=np.float32)
        c = TfidfVectorizer(ngram_range=(3, 5), analyzer="char_wb", max_features=300000, sublinear_tf=True, min_df=3,
                            dtype=np.float32)
        Xtr = sp.hstack([w.fit_transform(txt), c.fit_transform(txt)], format="csr")
        ytr = tr["label"].to_numpy()
        tx = lambda L: sp.hstack([w.transform([s[:3000] for s in L]), c.transform([s[:3000] for s in L])], format="csr")
        Xv, Xt = tx(Lval), tx(Ltest)
        lr = LogisticRegression(C=4.0, class_weight="balanced", solver="liblinear", max_iter=200).fit(Xtr, ytr)
        TV[tn], TT[tn] = R.rank(lr.decision_function(Xv)), R.rank(lr.decision_function(Xt))
        p = np.asarray(Xtr[ytr == 1].sum(0)).ravel() + 1
        q = np.asarray(Xtr[ytr == 0].sum(0)).ravel() + 1
        rr = np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)
        nb = LogisticRegression(C=4.0, class_weight="balanced", solver="liblinear", max_iter=200)
        nb.fit(Xtr.multiply(rr).tocsr(), ytr)
        TV["nb_" + tn] = R.rank(nb.decision_function(Xv.multiply(rr).tocsr()))
        TT["nb_" + tn] = R.rank(nb.decision_function(Xt.multiply(rr).tocsr()))
        log(f"TF-IDF/NB-SVM {tn} done | {time.time()-S.T0:.0f}s")

    res, TS = [], {}
    BL = {"tfall20": {"all": 0.2}, "tfall20_nbchat15": {"all": 0.2, "nb_chat": 0.15},
          "tfall20_nbchat10": {"all": 0.2, "nb_chat": 0.10}, "tfall20_nbchat25": {"all": 0.2, "nb_chat": 0.25},
          "tfall15_nbchat15": {"all": 0.15, "nb_chat": 0.15}, "tfall25_nbchat15": {"all": 0.25, "nb_chat": 0.15},
          "tfall20_nball15": {"all": 0.2, "nb_all": 0.15}, "tfchat20_nbchat15": {"chat": 0.2, "nb_chat": 0.15}}
    for lg in PV:
        for bn, ws in BL.items():
            v = (1 - sum(ws.values())) * PV[lg] + sum(wt * TV[k] for k, wt in ws.items())
            t = (1 - sum(ws.values())) * PT[lg] + sum(wt * TT[k] for k, wt in ws.items())
            n = f"{lg}+{bn}"
            res.append(dict(name=n, val=grade(val.label, v, val.domain),
                            chat=grade(val.label[chat_va], v[chat_va], val.domain[chat_va])))
            TS[n] = t
    tab = pd.DataFrame(res)
    b = tab.set_index("name").loc["R0+tfall20"]
    tab["d_val"], tab["d_chat"] = tab.val - b.val, tab.chat - b.chat
    tab["rho_R0"] = [spearmanr(TS[n], TS["R0+tfall20"])[0] for n in tab.name]
    pd.set_option("display.width", 200, "display.max_rows", 200)
    log("\n" + tab.sort_values("chat", ascending=False).round(4).to_string(index=False))
    out = pd.DataFrame(TS)
    out.insert(0, "id", test["id"].to_numpy())
    out.to_parquet(os.path.join(HERE, "results", "v12b_test_scores.parquet"), index=False)
    log(f"total {(time.time()-S.T0)/60:.1f} min")


if __name__ == "__main__":
    main()

"""v11 analysis (laptop): rebuild the 0.96070 recipe run with our own code (src/trecipe.py), check that it gives
the same numbers as its Kaggle log, then find out WHICH of its differences to our v6/v8 models moves the test ranking.
Judge = Spearman rank agreement on the public test texts with (a) that run (scored 0.96070) and (b) our v6 m_lexical
(0.92864). A variant that stays close to (a) should score close to 0.96 on the LB.
Usage: python reproduce_096.py      Writes results/reproduce_096.txt and results/v11_test_scores.parquet"""
import os
import sys
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import trecipe as R  # noqa: E402

K = os.path.join(HERE, "..", "..", "data", "kaggle")
M = os.path.join(HERE, "..", "models")
OUT = os.path.join(HERE, "results", "reproduce_096.txt")
NJ = max(1, (os.cpu_count() or 2) - 2)
T0 = time.time()
# her printed test scores (first 10 test rows) and validation numbers from her Kaggle log
HER_HEAD = [0.581177, 0.745958, 0.088436, 0.224456, 0.453263, 0.021433, 0.868102, 0.503046, 0.865033, 0.067140]
HER_VAL = dict(lgb=0.9143, tfidf=0.8211, blend=0.9492, chat=0.9817)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


def grade(lab, s, dom):
    lab, s, dom = np.asarray(lab), np.asarray(s, float), np.asarray(dom)
    out = []
    for d in np.unique(dom):
        h = np.sort(s[(dom == d) & (lab == 0)])[::-1]
        m = s[(dom == d) & (lab == 1)]
        if len(h) and len(m):
            out.append(float(np.mean(m > h[min(int(np.floor(0.05 * len(h))), len(h) - 1)])))
    return float(np.mean(out))


def main():
    open(OUT, "w").close()
    df = R.load(os.path.join(K, "train.csv"), os.path.join(K, "train_adversarial.csv"))
    test = pd.read_csv(os.path.join(K, "test_public.csv"))
    log(f"loaded {len(df):,} training texts, {len(test):,} test | {time.time()-T0:.0f}s")
    va = R.split_mask(df)
    tr_pool, val = df[~va].reset_index(drop=True), df[va].reset_index(drop=True)
    feat = R.chat_rows(tr_pool)
    log(f"train pool {len(tr_pool):,} | validation {len(val):,} | LightGBM rows {len(feat):,} "
        f"(humans {(feat.label == 0).sum():,})   [hers: 474,827 / 250,723 / 137,853 (15,317)]")

    wf = R.word_table(feat["generation"].dropna())
    log(f"word table {len(wf):,} words [hers 100,263] | {time.time()-T0:.0f}s")
    Xtr = R.matrix(feat["generation"], wf, n_jobs=NJ)
    Xva, Lva = R.matrix(val["generation"], wf, n_jobs=NJ, keep_light=True)
    Xte, Lte = R.matrix(test["text"], wf, n_jobs=NJ, keep_light=True)
    log(f"features done | {time.time()-T0:.0f}s")
    ytr = feat["label"].to_numpy()
    chat = ((val.label == 0) | val.model.isin(R.CHAT)).to_numpy()

    tf_rows = R.tfidf_rows(tr_pool)
    t = time.time()
    tf = R.Tfidf().fit([R.views(x)[0] for x in tf_rows["generation"]], tf_rows["label"].to_numpy())
    p_tf_va, p_tf_te = tf.score(Lva), tf.score(Lte)
    log(f"TF-IDF on {len(tf_rows):,} texts [hers 76,585] in {time.time()-t:.0f}s")

    scores = {}
    for name, bal in (("R0_recipe", False), ("R1_balanced", True)):
        m = R.fit_lgb(Xtr, ytr, feat["source_id"].to_numpy(), balanced=bal, log=log)
        pv, pt = m.predict(Xva), m.predict(Xte)
        bv = R.blend(pv, p_tf_va)
        log(f"{name}: validation LightGBM {grade(val.label, R.rank(pv), val.domain):.4f} | TF-IDF "
            f"{grade(val.label, R.rank(p_tf_va), val.domain):.4f} | blend {grade(val.label, bv, val.domain):.4f} | "
            f"chat-only {grade(val.label[chat], bv[chat], val.domain[chat]):.4f}")
        scores[name] = R.blend(pt, p_tf_te)
        scores[name + "_lgbonly"] = pt
    log("her validation:", HER_VAL)
    log("first 10 test scores, ours R0:", np.round(scores["R0_recipe"][:10], 6).tolist())
    log("                    hers     :", HER_HEAD)
    log(f"max |diff| first 10: {np.abs(scores['R0_recipe'][:10] - np.array(HER_HEAD)).max():.6f}")

    # R2: the same recipe refit on ALL training data (news, mistral-chat and the 15% sources included)
    t = time.time()
    feat2 = R.chat_rows(df)
    wf2 = R.word_table(feat2["generation"].dropna())
    X2 = R.matrix(feat2["generation"], wf2, n_jobs=NJ)
    Xte2, Lte2 = R.matrix(test["text"], wf2, n_jobs=NJ, keep_light=True)
    m2 = R.fit_lgb(X2, feat2["label"].to_numpy(), feat2["source_id"].to_numpy(), log=log)
    tf_rows2 = R.tfidf_rows(df)
    tf2 = R.Tfidf().fit([R.views(x)[0] for x in tf_rows2["generation"]], tf_rows2["label"].to_numpy())
    pt2 = m2.predict(Xte2)
    scores["R2_refit_all"] = R.blend(pt2, tf2.score(Lte2))
    scores["R2_refit_all_lgbonly"] = pt2
    scores["R0_tfidf_only"] = p_tf_te
    log(f"R2 refit-all: LightGBM rows {len(feat2):,}, TF-IDF rows {len(tf_rows2):,} | {time.time()-t:.0f}s")

    ref = {"v6_mlex_0.92864": os.path.join(M, "v6", "submission_PCH_m_lexical_tf.csv"),
           "v8_mlex_tfCH30": os.path.join(M, "v8", "submission_mlex_tfCH30.csv")}
    for k, p in ref.items():
        s = pd.read_csv(p).set_index("id").loc[test["id"], "score"].to_numpy()
        scores[k] = s
    sc = pd.DataFrame(scores)
    sc.insert(0, "id", test["id"].to_numpy())
    sc.to_parquet(os.path.join(HERE, "results", "v11_test_scores.parquet"), index=False)
    log("\nSpearman rank agreement on the public test texts:")
    cols = [c for c in sc.columns if c != "id"]
    log(pd.DataFrame([[spearmanr(sc[a], sc[b])[0] for b in cols] for a in cols], index=cols, columns=cols).round(3)
        .to_string())
    log(f"total {(time.time()-T0)/60:.1f} min")


if __name__ == "__main__":
    main()

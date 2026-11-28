"""v12 screen (laptop): start from the 26-feature recipe (0.96070 on the LB, src/trecipe.py) and test OUR ideas on top,
one at a time, on the recipe's own validation split (news + mistral-chat + 15% of sources held out).
Judge: grade on the validation humans + chat models ("chat-only", tracked the LB for row/TF-IDF changes), the full
validation grade, and the Spearman rank agreement of the test scores with the recipe (R0).
Ideas:
  homo   : our homoglyph table learned from Set B (on top of the fixed one)
  struct : + our 8 markdown/structure features (bullets, numbered lines, headings, bold, ...)
  w2/bal : humans weighted x2 / fully balanced (the recipe is unweighted)
  rows4/16: 4 or 16 chat-model texts per human instead of 8
  big    : LightGBM 63 leaves, lr 0.03
  bag3   : average of 3 LightGBM seeds
  TF-IDF : trained on chat models only (our v8 finding), weight 0.2/0.3/0.4; + NB-SVM (our v10 finding)
Usage: python screen_v12.py      Writes results/screen_v12.txt and results/v12_test_scores.parquet"""
import os
import sys
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tfeat, tnorm, trecipe as R  # noqa: E402

K = os.environ.get("V12_DATA", os.path.join(HERE, "..", "..", "data", "kaggle"))
OUT = os.path.join(HERE, "results", os.environ.get("V12_OUT", "screen_v12.txt"))
NJ = max(1, (os.cpu_count() or 2) - 2)
T0 = time.time()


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


def structure_matrix(lights):
    return np.asarray([[d[c] for c in tfeat.STRUCTURE] for d in map(tfeat.structure, lights)], np.float32)


def fit_lgb(X, y, src, weight_h=1.0, params=None, seed=42):
    import lightgbm as lgb
    P = dict(R.LGB_PARAMS, **(params or {}), random_state=seed)
    s = pd.Series(src)
    u = s.dropna().unique()
    np.random.seed(123)
    es = s.isin(set(np.random.choice(u, size=int(0.1 * len(u)), replace=False))).to_numpy()
    w = lambda yy: np.where(yy == 0, weight_h, 1.0)
    d1 = lgb.Dataset(X[~es], y[~es], weight=w(y[~es]))
    pre = lgb.train(P, d1, 1000, valid_sets=[lgb.Dataset(X[es], y[es], weight=w(y[es]), reference=d1)],
                    callbacks=[lgb.early_stopping(40, verbose=False)])
    return lgb.train(P, lgb.Dataset(X, y, weight=w(y)), int(round(pre.best_iteration * 1.1))), pre.best_iteration


def main():
    open(OUT, "w").close()
    df = R.load(os.path.join(K, "train.csv"), os.path.join(K, "train_adversarial.csv"))
    test = pd.read_csv(os.path.join(K, "test_public.csv"))
    va = R.split_mask(df)
    pool, val = df[~va].reset_index(drop=True), df[va].reset_index(drop=True)
    pool["_i"] = np.arange(len(pool))
    chat_va = ((val.label == 0) | val.model.isin(R.CHAT)).to_numpy()
    rows = {k: R.chat_rows(pool, per_human=k) for k in (4, 8, 16)}
    need = np.unique(np.concatenate([r["_i"].to_numpy() for r in rows.values()]))
    log(f"pool {len(pool):,} | val {len(val):,} | rows 4/8/16 per human: "
        f"{', '.join(f'{len(r):,}' for r in rows.values())} | feature rows {len(need):,}")

    # learned homoglyph table (ours), on top of the fixed one
    hd = df.rename(columns={"generation": "text", "source_set": "set"})
    learned, _ = tnorm.learn_map(hd)
    extra = {k: v for k, v in learned.items() if ord(k) not in R.TABLE}
    log(f"learned look-alike letters: {len(learned)} ({len(extra)} not in the fixed table)")
    tables = {"fixed": R.TABLE, "homo": R.make_table(extra)}

    wf = R.word_table(rows[8]["generation"].dropna())
    F = {}
    for tn, tab in tables.items():
        Xp, Lp = R.matrix(pool["generation"].iloc[need], wf, tab, n_jobs=NJ, keep_light=True)
        Xv, Lv = R.matrix(val["generation"], wf, tab, n_jobs=NJ, keep_light=True)
        Xt, Lt = R.matrix(test["text"], wf, tab, n_jobs=NJ, keep_light=True)
        F[tn] = (Xp, Xv, Xt)
        if tn == "fixed":
            Sp, Sv, St = structure_matrix(Lp), structure_matrix(Lv), structure_matrix(Lt)
            Lval, Ltest = Lv, Lt
        log(f"features [{tn}] done | {time.time()-T0:.0f}s")
    pos = pd.Series(np.arange(len(need)), index=need)

    def X_of(r, tn="fixed", struct=False):
        i = pos.loc[r["_i"].to_numpy()].to_numpy()
        Xp, Xv, Xt = F[tn]
        if struct:
            return np.hstack([Xp[i], Sp[i]]), np.hstack([Xv, Sv]), np.hstack([Xt, St])
        return Xp[i], Xv, Xt

    # ---- LightGBM variants
    V = {"R0": {}, "homo": dict(tn="homo"), "struct": dict(struct=True), "w2": dict(wh=2.0), "bal": dict(wh="bal"),
         "rows4": dict(rows=4), "rows16": dict(rows=16), "big": dict(params=dict(num_leaves=63, learning_rate=0.03)),
         "bag3": dict(seeds=(42, 7, 2024))}
    PV, PT = {}, {}
    for name, o in V.items():
        r = rows[o.get("rows", 8)]
        Xa, Xv, Xt = X_of(r, o.get("tn", "fixed"), o.get("struct", False))
        y = r["label"].to_numpy()
        wh = o.get("wh", 1.0)
        if wh == "bal":
            wh = (y == 1).sum() / (y == 0).sum()
        pv, pt = 0, 0
        for sd in o.get("seeds", (42,)):
            m, bi = fit_lgb(Xa, y, r["source_id"].to_numpy(), wh, o.get("params"), sd)
            pv, pt = pv + R.rank(m.predict(Xv)), pt + R.rank(m.predict(Xt))
        PV[name], PT[name] = pv, pt
        log(f"LGB {name:7s}: trees {bi:4d} | val {grade(val.label, pv, val.domain):.4f} | "
            f"chat-only {grade(val.label[chat_va], pv[chat_va], val.domain[chat_va]):.4f} | {time.time()-T0:.0f}s")

    # ---- text models: TF-IDF on all generators (recipe) / chat models only (ours) + NB-SVM on the chat rows
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    TV, TT = {}, {}
    for tn, gens in (("all", None), ("chat", R.CHAT)):
        t = time.time()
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
        if tn == "chat":
            p = np.asarray(Xtr[ytr == 1].sum(0)).ravel() + 1
            q = np.asarray(Xtr[ytr == 0].sum(0)).ravel() + 1
            rr = np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)
            nb = LogisticRegression(C=4.0, class_weight="balanced", solver="liblinear", max_iter=200)
            nb.fit(Xtr.multiply(rr).tocsr(), ytr)
            TV["nb"], TT["nb"] = R.rank(nb.decision_function(Xv.multiply(rr).tocsr())), \
                R.rank(nb.decision_function(Xt.multiply(rr).tocsr()))
        log(f"TF-IDF {tn}: {len(tr):,} texts | alone val {grade(val.label, TV[tn], val.domain):.4f} | {time.time()-t:.0f}s")

    # ---- blends
    res, TS = [], {}

    def add(name, v, t):
        res.append(dict(name=name, val=grade(val.label, v, val.domain),
                        chat=grade(val.label[chat_va], v[chat_va], val.domain[chat_va])))
        TS[name] = t
    for lg in PV:
        add(f"{lg}+tfall20", 0.8 * R.rank(PV[lg]) + 0.2 * TV["all"], 0.8 * R.rank(PT[lg]) + 0.2 * TT["all"])
    for lg in PV:
        for tn in ("all", "chat"):
            for wt in (0.3, 0.4):
                add(f"{lg}+tf{tn}{int(wt*100)}", (1 - wt) * R.rank(PV[lg]) + wt * TV[tn],
                    (1 - wt) * R.rank(PT[lg]) + wt * TT[tn])
        for tn in ("all", "chat"):
            add(f"{lg}+tf{tn}20+nb15", 0.65 * R.rank(PV[lg]) + 0.2 * TV[tn] + 0.15 * TV["nb"],
                0.65 * R.rank(PT[lg]) + 0.2 * TT[tn] + 0.15 * TT["nb"])
    tab = pd.DataFrame(res)
    base = tab.set_index("name").loc["R0+tfall20"]
    tab["d_chat"] = tab.chat - base.chat
    tab["d_val"] = tab.val - base.val
    tab["rho_R0"] = [spearmanr(TS[n], TS["R0+tfall20"])[0] for n in tab.name]
    pd.set_option("display.width", 200, "display.max_rows", 200)
    log("\n" + tab.sort_values("chat", ascending=False).round(4).to_string(index=False))
    out = pd.DataFrame(TS)
    out.insert(0, "id", test["id"].to_numpy())
    out.to_parquet(os.path.join(HERE, "results", "v12_test_scores.parquet"), index=False)
    log(f"total {(time.time()-T0)/60:.1f} min")


if __name__ == "__main__":
    main()

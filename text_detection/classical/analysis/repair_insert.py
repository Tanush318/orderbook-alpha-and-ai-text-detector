"""'Repair' the insert_paragraphs attack before scoring (like undoing look-alike letters).
1. Detector (LightGBM, training side only): was this text hit by insert_paragraphs? Trained on Set B rows (attack known)
   + Set A rows (unattacked), using layout + paragraph-shape features (inserted blank lines fall at random sentence ends,
   giving short, irregular paragraphs).
2. Validation texts with detector probability > t: blank lines removed (all line breaks -> spaces), features recomputed,
   then scored by the unchanged best-recipe model. Judge: grade on humans + chat models, splits 1 and 2.
Usage: python repair_insert.py     Writes results/repair_insert.txt"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import taug, tdata, tfeat, tfmodel, tmetric, tmodel, tnorm, tsplit  # noqa: E402

D = os.path.join(HERE, "..", "..", "data")
OUT = os.path.join(HERE, "results", "repair_insert.txt")
open(OUT, "w").close()
T0 = time.time()
pd.set_option("display.width", 250, "display.max_columns", 30)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
df = pd.read_parquet(os.path.join(D, "sample.parquet"))
df["attack"] = df["attack"].replace("", "none")
F = pd.concat([pd.read_parquet(os.path.join(D, "features_sample.parquet")),
               pd.read_parquet(os.path.join(D, "para_sample.parquet"))], axis=1)
y = df.label.to_numpy()
TEXTS = df.text.tolist()
NORM = [tnorm.normalize(t) for t in TEXTS]
CH = ((df.label == 0) | df.model.isin(CHAT)).to_numpy()
G = tfeat.GROUPS
MLEX = [c for g in ["layout", "words", "punct"] for c in G[g]]
DET_COLS = G["layout"] + tfeat.PARAGRAPH + ["log_words", "log_sents", "sent_len_mean"]
is_ins = (df.attack == "insert_paragraphs").to_numpy()
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
res = []
for s in [("news", "mistral-chat"), ("reddit", "gpt4")]:
    k = "s1" if s[0] == "news" else "s2"
    tr, va = tsplit.make_split(df, s[0], s[1], 0.15, 42)
    es = tsplit.subset_sources(df, tr, 0.10, 43)
    # detector: training side only, balanced
    dt = np.flatnonzero(tr)
    Xd = F[DET_COLS].to_numpy(np.float32)
    det = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, verbose=-1,
                         num_threads=12, seed=0), lgb.Dataset(Xd[dt], is_ins[dt], weight=tfmodel.balanced_weights(1 - is_ins[dt])), 400)
    vci = np.flatnonzero(va & CH)
    pdet = det.predict(Xd[vci])
    vdf = df.iloc[vci].reset_index(drop=True)
    vins = is_ins[vci]
    log(f"{k}: detector on validation: attacked texts with p>0.5: {np.mean(pdet[vins] > 0.5):.3f} | "
        f"other texts with p>0.5: {np.mean(pdet[~vins] > 0.5):.4f} (machines {np.mean(pdet[~vins & (y[vci] == 1)] > 0.5):.4f})")
    # best-recipe model (unchanged)
    rar = tfeat.Rarity().fit([TEXTS[i] for i in np.random.default_rng(42).choice(np.flatnonzero(tr & ~es), 30000, replace=False)])
    R = rar.transform(TEXTS)
    cols = MLEX + list(R.columns)
    X = pd.concat([F, R], axis=1)[cols].to_numpy(np.float32)
    fi = np.flatnonzero(tdata.subsample_machines(df, tr & ~es & CH, 8, 42))
    ei = np.flatnonzero(tdata.subsample_machines(df, es & CH, 8, 42))
    dtr = lgb.Dataset(X[fi], y[fi], weight=tfmodel.balanced_weights(y[fi]))
    m = lgb.train(dict(tfmodel.PARAMS, num_threads=12), dtr, 3000,
                  valid_sets=[lgb.Dataset(X[ei], y[ei], weight=tfmodel.balanced_weights(y[ei]), reference=dtr)],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    ti = np.flatnonzero(tdata.subsample_machines(df, tr & CH, 2, 42))
    tsc = tmodel.TfidfLR(word_max=150_000, char_max=150_000, max_chars=1500).fit([NORM[i] for i in ti], y[ti]).score([NORM[i] for i in vci])
    raw = m.predict(X[vci], raw_score=True, num_iteration=m.best_iteration)
    for t in (None, 0.5, 0.7, 0.9):
        sc = raw.copy()
        if t is not None:
            fix = np.flatnonzero(pdet > t)
            if len(fix):
                new = [taug.strip_newlines(TEXTS[vci[j]]) for j in fix]
                Xn = pd.concat([tfeat.features(new), rar.transform(new)], axis=1)[cols].to_numpy(np.float32)
                sc[fix] = m.predict(Xn, raw_score=True, num_iteration=m.best_iteration)
        b = 0.2 * rank(tsc) + 0.8 * rank(sc)
        br = tmetric.breakdown(vdf, b, "attack").set_index("attack")
        r = {"split": k, "repair_if_p>": t, "grade": round(tmetric.tpr_at_fpr(vdf.label, b, vdf.domain), 4),
             "repaired_share": round(float(np.mean(pdet > t)) if t else 0.0, 4),
             "fpr_h_insert_par": round(br.fpr["insert_paragraphs"], 3), "tpr_m_insert_par": round(br.tpr["insert_paragraphs"], 3),
             "tpr_m_none": round(br.tpr["none"], 3)}
        res.append(r)
        log(r, f"| {time.time()-T0:.0f}s")
t = pd.DataFrame(res)
log("\n" + t.to_string(index=False))
log("\nmean over both splits:")
log(t.groupby("repair_if_p>", dropna=False)[["grade", "fpr_h_insert_par", "tpr_m_insert_par", "tpr_m_none"]].mean().round(4).to_string())
log(f"DONE {(time.time()-T0)/60:.1f} min")

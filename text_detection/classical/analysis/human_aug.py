"""Can we stop flagging ATTACKED HUMAN texts (they use up most of the 5% false-alarm budget)?
Rule-based augmentation of HUMAN training texts only (allowed: our own scripts on the provided texts):
copies of training human texts with blank lines inserted at sentence ends, the way RAID's insert_paragraphs attack does.
Judge: grade on validation humans + chat models of split 1 and split 2 (best recipe = m_lexical features + rarity,
LightGBM on humans + chat models, + chat-trained TF-IDF 0.2), plus the human false-alarm rate per attack.
Step 0 measures how the real attack inserts paragraphs (from training pairs). Writes results/human_aug.txt
Usage: python human_aug.py"""
import os
import re
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import taug, tdata, tfeat, tfmodel, tmetric, tmodel, tnorm, tsplit  # noqa: E402

D = os.path.join(HERE, "..", "..", "data")
OUT = os.path.join(HERE, "results", "human_aug.txt")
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
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()

# ---- step 0: how does the real insert_paragraphs attack work? (training pairs: attacked copy vs its original)
orig = df[df.set == "A"].set_index("id")["text"]
att = df[(df.set == "B") & (df.attack == "insert_paragraphs")]
SENT_END = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z\"'])")
rates = []
for src, t in zip(att.adv_source_id, att.text):
    o = orig.get(src)
    if isinstance(o, str):
        ends = len(SENT_END.findall(o))
        if ends:
            rates.append((t.count("\n\n") - o.count("\n\n")) / ends)
P_INS = float(np.clip(np.median(rates), 0.05, 0.9)) if rates else 0.35
log(f"real insert_paragraphs attack: {len(rates)} pairs, median share of sentence ends turned into a blank line "
    f"{np.median(rates):.3f} (mean {np.mean(rates):.3f}) -> augmentation p = {P_INS:.3f}")


def augmented_humans(idx, seed, kind):
    """Feature rows for augmented copies of the human texts in idx."""
    rng = np.random.default_rng(seed)
    texts = [TEXTS[i] for i in idx]
    if kind == "insert":
        new = [taug.insert_paragraphs(t, rng, p=P_INS) for t in texts]
    elif kind == "strip":
        new = [taug.strip_newlines(t) for t in texts]
    base = tfeat.features(new)
    return base, new


res = []
for s in [("news", "mistral-chat"), ("reddit", "gpt4")]:
    k = "s1" if s[0] == "news" else "s2"
    tr, va = tsplit.make_split(df, s[0], s[1], 0.15, 42)
    es = tsplit.subset_sources(df, tr, 0.10, 43)
    rar = tfeat.Rarity().fit([TEXTS[i] for i in np.random.default_rng(42).choice(np.flatnonzero(tr & ~es), 30000, replace=False)])
    R = rar.transform(TEXTS)
    FR = pd.concat([F, R], axis=1)
    RC = list(R.columns)
    vci = np.flatnonzero(va & CH)
    vdf = df.iloc[vci].reset_index(drop=True)
    ti = np.flatnonzero(tdata.subsample_machines(df, tr & CH, 2, 42))
    tsc = tmodel.TfidfLR(word_max=150_000, char_max=150_000, max_chars=1500).fit([NORM[i] for i in ti], y[ti]).score([NORM[i] for i in vci])
    fi = np.flatnonzero(tdata.subsample_machines(df, tr & ~es & CH, 8, 42))
    ei = np.flatnonzero(tdata.subsample_machines(df, es & CH, 8, 42))
    h_fi = fi[y[fi] == 0]
    h_ei = ei[y[ei] == 0]
    A_ins, T_ins = augmented_humans(h_fi, 1, "insert")
    A_ins_e, T_ins_e = augmented_humans(h_ei, 2, "insert")
    log(f"{k}: {len(h_fi):,} human training texts augmented | {time.time()-T0:.0f}s")

    def run(name, cols, extra=None, extra_es=None, wB=1.0):
        X = FR[cols].to_numpy(np.float32)
        Xt, yt, wt = X[fi], y[fi], tfmodel.balanced_weights(y[fi]).astype(float)
        Xe, ye = X[ei], y[ei]
        if wB != 1.0:   # up-weight the attacked human texts of Set B in training
            wt = wt * np.where((df.set.to_numpy()[fi] == "B") & (y[fi] == 0), wB, 1.0)
        if extra is not None:
            ax = pd.concat([extra.reset_index(drop=True), rar.transform(T_ins)], axis=1)[cols].to_numpy(np.float32)
            Xt = np.vstack([Xt, ax]); yt = np.concatenate([yt, np.zeros(len(ax))])
            wt = np.concatenate([wt, np.full(len(ax), wt[yt[:len(fi)] == 0].mean())])
            ae = pd.concat([extra_es.reset_index(drop=True), rar.transform(T_ins_e)], axis=1)[cols].to_numpy(np.float32)
            Xe = np.vstack([Xe, ae]); ye = np.concatenate([ye, np.zeros(len(ae))])
        p = dict(tfmodel.PARAMS, num_threads=12)
        dtr = lgb.Dataset(Xt, yt, weight=wt)
        des = lgb.Dataset(Xe, ye, weight=tfmodel.balanced_weights(ye), reference=dtr)
        m = lgb.train(p, dtr, 3000, valid_sets=[des], callbacks=[lgb.early_stopping(100, verbose=False)])
        sc = 0.2 * rank(tsc) + 0.8 * rank(m.predict(X[vci], raw_score=True, num_iteration=m.best_iteration))
        b = tmetric.breakdown(vdf, sc, "attack").set_index("attack")
        r = {"split": k, "variant": name, "grade": round(tmetric.tpr_at_fpr(vdf.label, sc, vdf.domain), 4),
             "fpr_h_insert_par": round(b.fpr["insert_paragraphs"], 3), "fpr_h_paraphrase": round(b.fpr["paraphrase"], 3),
             "fpr_h_none": round(b.fpr["none"], 3), "tpr_m_none": round(b.tpr["none"], 3), "tpr_m_paraphrase": round(b.tpr["paraphrase"], 3)}
        log(r, f"| {time.time()-T0:.0f}s")
        res.append(r)

    base_cols = MLEX + RC
    para_cols = MLEX + tfeat.PARAGRAPH_SAFE + RC
    run("best recipe", base_cols)
    run("+ human insert-paragraph copies", base_cols, A_ins, A_ins_e)
    run("+ copies + paragraph-shape features", para_cols, A_ins, A_ins_e)
    run("+ Set B attacked humans x5 weight", base_cols, wB=5.0)
    run("+ copies + Set B humans x5", base_cols, A_ins, A_ins_e, wB=5.0)

t = pd.DataFrame(res)
log("\n" + t.to_string(index=False))
log("\nmean over both splits:")
log(t.groupby("variant")[["grade", "fpr_h_insert_par", "fpr_h_paraphrase", "tpr_m_none"]].mean().round(4).sort_values("grade", ascending=False).to_string())
log(f"DONE {(time.time()-T0)/60:.1f} min")

"""A validation that imitates the test: leave ONE chat model out.
For each of the 6 chat models g: train on the training-side sources WITHOUT g (humans + the other generators allowed by the
config), judge on the validation-side humans + g's texts (grade = TPR@5%FPR per domain, official metric). Average over g.
The test is written by chat models our training never saw; this asks the same question with the data we have.
Step 1 checks the judge against the KNOWN public-LB order of our versions; step 2 screens new layout features.
Usage: python logo_chat.py [step2]      Writes results/logo_chat.txt"""
import os
import re
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tdata, tfeat, tfmodel, tmetric, tsplit  # noqa: E402

D = os.path.join(HERE, "..", "..", "data")
OUT = os.path.join(HERE, "results", "logo_chat.txt")
STEP2 = len(sys.argv) > 1 and sys.argv[1] == "step2"
T0 = time.time()


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


if not STEP2:
    open(OUT, "w").close()
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
df = pd.read_parquet(os.path.join(D, "sample.parquet"))
df["attack"] = df["attack"].replace("", "none")
F = pd.concat([pd.read_parquet(os.path.join(D, "features_sample.parquet")),
               pd.read_parquet(os.path.join(D, "structure_sample.parquet"))], axis=1)
y = df.label.to_numpy()
model = df.model.to_numpy()
TEXTS = df.text.tolist()
G = tfeat.GROUPS

# one source-grouped split: 25% of the source documents = validation side (all domains)
rng = np.random.default_rng(7)
src = np.sort(df.source_id.unique())
val_src = set(src[rng.random(len(src)) < 0.25])
va = df.source_id.isin(val_src).to_numpy()
tr = ~va
es = tsplit.subset_sources(df, tr, 0.10, 8)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in np.random.default_rng(42).choice(pool, 30000, replace=False)])
F = pd.concat([F, rar.transform(TEXTS)], axis=1)
chat_or_h = (y == 0) | np.isin(model, CHAT)
log(f"setup {time.time()-T0:.0f}s | val side {va.sum():,} texts ({int((va & (y == 0)).sum()):,} humans)")


def cols(groups, extra=()):
    return [c for g in groups for c in G[g]] + list(extra)


ALL = [g for g in G if g != "rarity"] + ["rarity"]
P = ["layout", "words", "lexical", "punct", "rarity"]
C = [g for g in ALL if g != "layout"]


def judge(name, cs, chat_only_train, Fm=None):
    Fm = F if Fm is None else Fm
    X = Fm[cs].to_numpy(np.float32)
    per = {}
    for g in CHAT:
        keep = (model != g) & (chat_or_h if chat_only_train else True)
        fi = np.flatnonzero(tdata.subsample_machines(df, tr & ~es & keep, 8, 42))
        ei = np.flatnonzero(tdata.subsample_machines(df, es & keep, 8, 42))
        p = dict(tfmodel.PARAMS, num_threads=12)
        dtr = lgb.Dataset(X[fi], y[fi], weight=tfmodel.balanced_weights(y[fi]))
        des = lgb.Dataset(X[ei], y[ei], weight=tfmodel.balanced_weights(y[ei]), reference=dtr)
        m = lgb.train(p, dtr, 2000, valid_sets=[des], callbacks=[lgb.early_stopping(100, verbose=False)])
        vi = np.flatnonzero(va & ((y == 0) | (model == g)))
        s = m.predict(X[vi], raw_score=True, num_iteration=m.best_iteration)
        v = df.iloc[vi]
        per[g] = tmetric.tpr_at_fpr(v.label, s, v.domain)
    r = {"config": name, "mean": round(np.mean(list(per.values())), 4), **{k: round(v, 3) for k, v in per.items()}}
    log(r, f"| {time.time()-T0:.0f}s")
    return r


if not STEP2:
    log("\n=== step 1: does the judge reproduce the known public-LB order? (feature models, no TF-IDF) ===")
    KNOWN = [("C (no layout)", cols(C), False, 0.42605), ("A", cols(ALL), False, 0.85832),
             ("A + structure", cols(ALL, tfeat.STRUCTURE), False, 0.86659), ("A_CH", cols(ALL), True, 0.89451),
             ("P", cols(P), False, 0.91106), ("PCH", cols(P), True, 0.91830)]
    rows = []
    for name, cs, ch, lb in KNOWN:
        r = judge(name, cs, ch)
        r["public_LB"] = lb
        rows.append(r)
    t = pd.DataFrame(rows)
    log(t.to_string(index=False))
    rho = spearmanr(t["mean"], t["public_LB"]).correlation
    rho5 = spearmanr(t["mean"][1:], t["public_LB"][1:]).correlation
    log(f"rank correlation judge vs public LB: all 6 versions {rho:.3f} | without C {rho5:.3f}")
    log("(the old split-1 validation ranked A_CH above PCH and A above P: both wrong)")
else:
    log("\n=== step 2: finer layout features on top of PCH (judge = leave-one-chat-model-out) ===")
    PARA = re.compile(r"\n\s*\n")
    SENT = re.compile(r"(?<=[.!?])\s+")
    WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

    def para_feats(text):
        light = tfeat.clean_light(text)
        paras = [p.strip() for p in PARA.split(light) if p.strip()]
        pw = np.array([len(WORD.findall(p)) for p in paras] or [0], dtype=float)
        ps = np.array([len([s for s in SENT.split(p) if s]) for p in paras] or [0], dtype=float)
        lines = [ln for ln in light.split("\n") if ln.strip()]
        first = lines[0].strip() if lines else ""
        inner = sum(p.count("\n") for p in paras)
        return {"n_paras": np.log1p(len(paras)), "para_words_mean": pw.mean(), "para_words_cv": pw.std() / (pw.mean() + 1e-9),
                "para_words_max_share": pw.max() / max(pw.sum(), 1), "sents_per_para": ps.mean(),
                "first_line_words": len(WORD.findall(first)), "first_line_no_end_punct": float(bool(first) and first[-1] not in ".!?\"'"),
                "inner_breaks_per_para": inner / max(len(paras), 1), "last_para_words_share": pw[-1] / max(pw.sum(), 1),
                "one_sentence_paras": float(np.mean(ps <= 1)) if len(paras) else 0.0}

    cache = os.path.join(D, "para_sample.parquet")
    if os.path.exists(cache):
        PF = pd.read_parquet(cache)
    else:
        t = time.time()
        PF = pd.DataFrame([para_feats(x) for x in TEXTS], dtype=np.float32)
        PF.to_parquet(cache, index=False)
        log(f"paragraph features: {time.time()-t:.0f}s")
    F2 = pd.concat([F, PF], axis=1)
    PFC = list(PF.columns)
    # descriptive shift of the new features (KS test vs training humans / chat machines; nothing fitted on the test)
    from scipy.stats import ks_2samp
    test = pd.read_csv(sys.argv[2], keep_default_na=False) if len(sys.argv) > 2 else None
    if test is not None:
        PT = pd.DataFrame([para_feats(x) for x in test.text], dtype=np.float32)
        a = (df.set == "A").to_numpy()
        hm, cm = a & (y == 0), a & np.isin(model, CHAT)
        sh = {c: round(min(ks_2samp(PF[c][hm], PT[c]).statistic, ks_2samp(PF[c][cm], PT[c]).statistic), 3) for c in PFC}
        log("shift of the new features on the test (kept groups average 0.082, dropped 0.126):", sh)
    rows = [judge("PCH", cols(P), True, F2), judge("PCH + paragraph feats", cols(P, PFC), True, F2)]
    for c in PFC:
        rows.append(judge(f"PCH + {c}", cols(P, [c]), True, F2))
    rows.append(judge("PCH - punct", cols([g for g in P if g != "punct"]), True, F2))
    rows.append(judge("PCH + structure", cols(P, tfeat.STRUCTURE), True, F2))
    log(pd.DataFrame(rows).sort_values("mean", ascending=False).to_string(index=False))
log(f"DONE {(time.time()-T0)/60:.1f} min")

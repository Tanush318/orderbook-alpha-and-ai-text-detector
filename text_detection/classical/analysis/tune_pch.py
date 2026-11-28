"""Laptop tuning around P + CH (pruned features, trained on humans + chat models only). Background run, ~1 h.
Judge: grade (TPR@5%FPR, official metric) on the validation side of split 1 AND split 2, restricted to humans + chat
models ("chat-only val": the slice that predicted the public LB in v3-v5); all-val printed for information.
Stages: (1) drop one more group / add structure; (2) LightGBM settings; (3) machine texts per human; (4) TF-IDF weight
and TF-IDF trained on all vs chat only. Results are appended to results/tune_pch.txt after every stage.
Usage: python tune_pch.py"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tdata, tfeat, tfmodel, tmetric, tmodel, tnorm, tsplit  # noqa: E402

D = os.path.join(HERE, "..", "..", "data")
OUT = os.path.join(HERE, "results", "tune_pch.txt")
open(OUT, "w").close()
T0 = time.time()


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(s + "\n")


CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
df = pd.read_parquet(os.path.join(D, "sample.parquet"))
df["attack"] = df["attack"].replace("", "none")
F = pd.read_parquet(os.path.join(D, "features_sample.parquet"))
cache = os.path.join(D, "structure_sample.parquet")
if os.path.exists(cache):
    S = pd.read_parquet(cache)
else:
    S = pd.DataFrame([tfeat.structure(tfeat.clean_light(x)) for x in df.text], dtype=np.float32)
    S.to_parquet(cache, index=False)
F = pd.concat([F, S], axis=1)
y = df.label.to_numpy()
TEXTS = df.text.tolist()
is_chat_or_h = ((df.label == 0) | df.model.isin(CHAT)).to_numpy()
G = tfeat.GROUPS
P_GROUPS = ["layout", "words", "lexical", "punct"]
log(f"sample {len(df):,} texts, chat/human rows {is_chat_or_h.sum():,} | setup {time.time()-T0:.0f}s")

# per split: masks, rarity table (fit on training side), rarity features for all rows
SPL = {}
for s in [("news", "mistral-chat"), ("reddit", "gpt4")]:
    tr, va = tsplit.make_split(df, s[0], s[1], 0.15, 42)
    es = tsplit.subset_sources(df, tr, 0.10, 43)
    rng = np.random.default_rng(42)
    pool = np.flatnonzero(tr & ~es)
    rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, 30000, replace=False)])
    R = rar.transform(TEXTS)
    vm = va & is_chat_or_h
    SPL[s] = dict(tr=tr, va=va, es=es, R=R, vi=np.flatnonzero(va), vci=np.flatnonzero(vm))
    log(f"split {s}: val {va.sum():,}, chat-only val {vm.sum():,} (humans {int((vm & (y == 0)).sum()):,})")


def cols_for(groups, structure=False):
    return [c for g in groups for c in G[g]] + (tfeat.STRUCTURE if structure else [])


def run(name, groups, structure=False, params=None, per_human=8, chat=True, ret=False):
    res = {"config": name}
    scores = {}
    for s, d in SPL.items():
        mask = d["tr"] & ~d["es"] & (is_chat_or_h if chat else True)
        esm = d["es"] & (is_chat_or_h if chat else True)
        fi = np.flatnonzero(tdata.subsample_machines(df, mask, per_human, 42))
        ei = np.flatnonzero(tdata.subsample_machines(df, esm, per_human, 42))
        X = pd.concat([F[cols_for(groups, structure)], d["R"]], axis=1).to_numpy(np.float32)
        p = dict(tfmodel.PARAMS, num_threads=6, **(params or {}))
        dtr = lgb.Dataset(X[fi], y[fi], weight=tfmodel.balanced_weights(y[fi]))
        des = lgb.Dataset(X[ei], y[ei], weight=tfmodel.balanced_weights(y[ei]), reference=dtr)
        m = lgb.train(p, dtr, 3000, valid_sets=[des], callbacks=[lgb.early_stopping(100, verbose=False)])
        sc = m.predict(X, raw_score=True, num_iteration=m.best_iteration)
        scores[s] = sc
        vdf_c = df.iloc[d["vci"]]
        vdf_a = df.iloc[d["vi"]]
        k = "s1" if s[0] == "news" else "s2"
        res[f"{k}_chat"] = round(tmetric.tpr_at_fpr(vdf_c.label, sc[d["vci"]], vdf_c.domain), 4)
        res[f"{k}_all"] = round(tmetric.tpr_at_fpr(vdf_a.label, sc[d["vi"]], vdf_a.domain), 4)
        res[f"{k}_trees"] = m.best_iteration
    res["chat_mean"] = round((res["s1_chat"] + res["s2_chat"]) / 2, 4)
    log(res, f"| {time.time()-T0:.0f}s")
    return (res, scores) if ret else res


# ---- stage 1: which groups
log("\n=== stage 1: groups (all PCH: chat-only training, 8 machines per human) ===")
rows = [run("A_CH (all groups)", list(G)[:-1] if "rarity" in G else list(G))]
rows.append(run("PCH", P_GROUPS))
for g in P_GROUPS:
    rows.append(run(f"PCH - {g}", [x for x in P_GROUPS if x != g]))
rows.append(run("PCH + structure", P_GROUPS, structure=True))
rows.append(run("P (all generators)", P_GROUPS, chat=False))
log(pd.DataFrame(rows).sort_values("chat_mean", ascending=False).to_string(index=False))

# ---- stage 2: LightGBM settings on PCH
log("\n=== stage 2: LightGBM settings (PCH) ===")
rows = []
for nl in (15, 31, 63):
    for md in (20, 50, 200):
        for ff in (0.5, 0.8):
            rows.append(run(f"leaves {nl} min_leaf {md} ff {ff}", P_GROUPS,
                            params=dict(num_leaves=nl, min_data_in_leaf=md, feature_fraction=ff)))
log(pd.DataFrame(rows).sort_values("chat_mean", ascending=False).to_string(index=False))

# ---- stage 3: machine texts per human
log("\n=== stage 3: machine texts per human (PCH) ===")
rows = [run(f"per_human {k}", P_GROUPS, per_human=k) for k in (4, 8, 16)]
log(pd.DataFrame(rows).to_string(index=False))

# ---- stage 4: TF-IDF weight, TF-IDF trained on all vs chat only (laptop-sized TF-IDF)
log("\n=== stage 4: TF-IDF (rank blend with PCH) ===")
_, base_scores = run("PCH (for blend)", P_GROUPS, ret=True)
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
rows = []
for s, d in SPL.items():
    k = "s1" if s[0] == "news" else "s2"
    vdf_c = df.iloc[d["vci"]]
    for tf_name, msk in (("tfidf_all", d["tr"]), ("tfidf_chat", d["tr"] & is_chat_or_h)):
        ti = np.flatnonzero(tdata.subsample_machines(df, msk, 2, 42))
        t = time.time()
        tf = tmodel.TfidfLR(word_max=150_000, char_max=150_000, max_chars=1500).fit([tnorm.normalize(TEXTS[i]) for i in ti], y[ti])
        tsc = tf.score([tnorm.normalize(TEXTS[i]) for i in d["vci"]])
        log(f"{k} {tf_name}: {len(ti):,} texts, {time.time()-t:.0f}s")
        for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
            b = w * rank(tsc) + (1 - w) * rank(base_scores[s][d["vci"]])
            rows.append({"split": k, "tfidf": tf_name, "w": w, "chat_val": round(tmetric.tpr_at_fpr(vdf_c.label, b, vdf_c.domain), 4)})
t4 = pd.DataFrame(rows).pivot_table(index=["tfidf", "w"], columns="split", values="chat_val")
t4["mean"] = t4.mean(axis=1)
log(t4.round(4).to_string())
log(f"\nDONE in {(time.time()-T0)/60:.1f} min")

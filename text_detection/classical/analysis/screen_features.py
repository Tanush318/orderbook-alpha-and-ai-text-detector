"""Feature screening on the laptop sample: power, robustness to attacks, and model evidence (ablation).
Usage: python screen_features.py        (needs text_detection/data/sample.parquet from make_sample.py)
Writes text_detection/classical/analysis/results/screen.txt and features_sample.parquet (cache)."""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tfeat, tmetric, tmodel, tnorm, tsplit, tdata  # noqa: E402

D = os.path.join(HERE, "..", "..", "data")
R = os.path.join(HERE, "results")
os.makedirs(R, exist_ok=True)
OUT = open(os.path.join(R, "screen.txt"), "w", encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.write(s + "\n")
    OUT.flush()


df = pd.read_parquet(os.path.join(D, "sample.parquet"))
df["attack"] = df["attack"].replace("", "none")
cache = os.path.join(D, "features_sample.parquet")
if os.path.exists(cache):
    F = pd.read_parquet(cache)
else:
    t = time.time()
    F = tfeat.features(df.text.tolist())
    F.to_parquet(cache, index=False)
    log(f"features for {len(df):,} texts in {time.time()-t:.0f}s ({1000*(time.time()-t)/len(df):.2f} ms/text)")
BASE = [c for g in tfeat.GROUPS.values() for c in g if c in F.columns]

SPLITS = [("news", "mistral-chat"), ("reddit", "gpt4")]
splits = {s: tsplit.make_split(df, s[0], s[1], 0.15, 42) for s in SPLITS}

# rarity table: fitted on the TRAINING side of split 1 only
tr1 = splits[SPLITS[0]][0]
t = time.time()
rar = tfeat.Rarity().fit(df.text[tr1].sample(30000, random_state=0).tolist())
F = pd.concat([F, rar.transform(df.text.tolist())], axis=1)
log(f"rarity features in {time.time()-t:.0f}s")
ALL = BASE + tfeat.GROUPS["rarity"]
y = df.label.to_numpy()
dom = df.domain.to_numpy()

# ------------------------------------------------------------ 1. power (Set A, unattacked)
log("\n=== 1. POWER: each feature alone, Set A texts (no attack) ===")
log("auc = AUROC pooled; dom_auc = mean over domains of per-domain AUROC (direction fixed by the pooled sign);")
log("tpr = TPR@5%FPR with per-domain thresholds (the grade), feature used in its better direction")
a = (df.set == "A").to_numpy()
rows = []
for c in ALL:
    v = F[c].to_numpy()[a]
    auc = roc_auc_score(y[a], v)
    sgn = 1 if auc >= 0.5 else -1
    da = np.mean([roc_auc_score(y[a][dom[a] == d], sgn * v[dom[a] == d]) for d in np.unique(dom[a])])
    rows.append({"feature": c, "group": next(g for g, cs in tfeat.GROUPS.items() if c in cs), "auc": auc,
                 "dir": "+machine" if sgn > 0 else "+human", "dom_auc": da, "tpr": tmetric.tpr_at_fpr(y[a], sgn * v, dom[a])})
power = pd.DataFrame(rows).sort_values("dom_auc", ascending=False)
log(power.round(3).to_string(index=False))

# ------------------------------------------------------------ 2. robustness
log("\n=== 2. ROBUSTNESS: attacked text vs its own original (pairs via adv_source_id) ===")
log("cell = Spearman rank correlation between the feature on the original and on the attacked copy (1 = untouched)")
orig_idx = pd.Series(np.flatnonzero(a), index=df.id[a].to_numpy())
b = np.flatnonzero((df.set == "B").to_numpy())
pairs = pd.DataFrame({"b": b, "attack": df.attack.to_numpy()[b], "o": orig_idx.reindex(df.adv_source_id.to_numpy()[b]).to_numpy()}).dropna()
pairs["o"] = pairs.o.astype(int)
log(f"{len(pairs):,} pairs")
rob = {}
for att, g in pairs.groupby("attack"):
    rob[att] = {c: spearmanr(F[c].to_numpy()[g.o], F[c].to_numpy()[g.b]).correlation for c in ALL}
rob = pd.DataFrame(rob)
rob["min"] = rob.min(axis=1)
rob["worst_attack"] = rob.drop(columns="min").idxmin(axis=1)
log(rob.round(2).to_string())

# ------------------------------------------------------------ 3. models
P = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=0)


def fit_lgb(cols, tr, va, rounds=600):
    w = np.where(y[tr] == 0, (y[tr] == 1).sum() / max((y[tr] == 0).sum(), 1), 1.0)   # balance classes
    dtr = lgb.Dataset(F.loc[tr, cols].to_numpy(), y[tr], weight=w)
    m = lgb.train(P, dtr, rounds)
    return m, m.predict(F.loc[va, cols].to_numpy(), raw_score=True)


log("\n=== 3. MODELS (train side -> validation side of each split; TPR@5%FPR = official grade) ===")
res, gains = [], None
for s in SPLITS:
    tr, va = splits[s]
    tr_i, va_i = np.flatnonzero(tr), np.flatnonzero(va)
    vdf = df.iloc[va_i]
    m, sc = fit_lgb(ALL, tr_i, va_i)
    res.append({"split": s, "model": "LGB all features", **tmetric.report(vdf, sc)})
    if gains is None:
        gains = pd.Series(m.feature_importance("gain"), index=ALL).sort_values(ascending=False)
        lgb_scores, lgb_vdf = sc, vdf
    for g, cs in tfeat.GROUPS.items():
        _, sg = fit_lgb([c for c in ALL if c not in cs], tr_i, va_i)
        r = tmetric.report(vdf, sg)
        res.append({"split": s, "model": f"  without {g}", **r})
    log(pd.DataFrame(res[-1 - len(tfeat.GROUPS):]).to_string(index=False))

log("\nablation summary (TPR change when the group is REMOVED; negative = the group helps):")
rr = pd.DataFrame(res)
rr["split"] = rr.split.astype(str)
full = rr[rr.model == "LGB all features"].set_index("split")["tpr@5%fpr"]
abl = rr[rr.model.str.startswith("  without")].assign(delta=lambda x: x["tpr@5%fpr"] - x.split.map(full))
log(abl.pivot_table(index="model", columns="split", values="delta").round(4).to_string())
log("\nLightGBM gain importance (split 1), top 25:")
log((gains / gains.sum()).head(25).round(4).to_string())

# TF-IDF baseline + blend on split 1 (sample of the train side to fit laptop memory)
log("\n=== 4. TF-IDF + LR vs features vs blend (split 1) ===")
tr, va = splits[SPLITS[0]]
fit = np.flatnonzero(tdata.subsample_machines(df, tr, 2, 0))
norm = df.text.map(tnorm.normalize)
t = time.time()
tf = tmodel.TfidfLR(word_max=150_000, char_max=150_000, max_chars=1500).fit(norm.iloc[fit].tolist(), y[fit])
tf_sc = tf.score(norm[va].tolist())
log(f"TF-IDF fitted on {len(fit):,} texts in {time.time()-t:.0f}s")
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
cands = {"TF-IDF + LR": tf_sc, "LGB features": lgb_scores}
for w in (0.3, 0.5, 0.7):
    cands[f"blend {w:.1f} TF-IDF + {1-w:.1f} LGB (rank avg)"] = w * rank(tf_sc) + (1 - w) * rank(lgb_scores)
out = []
for k, v in cands.items():
    out.append({"model": k, **tmetric.report(lgb_vdf, v)})
log(pd.DataFrame(out).to_string(index=False))
log("\nper attack (TPR on machine texts / FPR on human texts):")
bd = {k: tmetric.breakdown(lgb_vdf, v, "attack").set_index("attack")[["tpr", "fpr"]] for k, v in list(cands.items())[:2] + [list(cands.items())[3]]}
log(pd.concat(bd, axis=1).round(3).to_string())
log("\nper slice:")
lgb_vdf = lgb_vdf.assign(slice=tsplit.slice_name(lgb_vdf, *SPLITS[0]))
bd = {k: tmetric.breakdown(lgb_vdf, v, "slice").set_index("slice")[["tpr"]] for k, v in list(cands.items())[:2] + [list(cands.items())[3]]}
log(pd.concat(bd, axis=1).round(3).to_string())
OUT.close()

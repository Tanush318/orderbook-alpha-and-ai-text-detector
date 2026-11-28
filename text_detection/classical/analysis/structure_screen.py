"""v5 screen: document-structure features (lists, headings, markdown). Laptop sample.
1. how common each pattern is: training humans / machines / test (descriptive only)
2. power on Set A (per-domain AUROC) and robustness to attacks (attacked copy vs its original)
3. model gain: LightGBM with the v3 columns (A) vs A + structure, on split 1 and split 2 (official grade)
Usage: python structure_screen.py <folder with test_public.csv>    Writes results/structure_screen.txt"""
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
import tfeat, tfmodel, tmetric, tsplit  # noqa: E402

DL = sys.argv[1]
D = os.path.join(HERE, "..", "..", "data")
OUT = open(os.path.join(HERE, "results", "structure_screen.txt"), "w", encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 40)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.write(s + "\n")


df = pd.read_parquet(os.path.join(D, "sample.parquet"))
df["attack"] = df["attack"].replace("", "none")
F = pd.read_parquet(os.path.join(D, "features_sample.parquet"))
t = time.time()
S = pd.DataFrame([tfeat.structure(tfeat.clean_light(x)) for x in df.text], dtype=np.float32)
test = pd.read_csv(os.path.join(DL, "test_public.csv"), keep_default_na=False)
ST = pd.DataFrame([tfeat.structure(tfeat.clean_light(x)) for x in test.text], dtype=np.float32)
log(f"structure features for {len(df):,} + {len(test):,} texts in {time.time()-t:.0f}s")
y = df.label.to_numpy()
a = (df.set == "A").to_numpy()
dom = df.domain.to_numpy()

log("\n=== 1. share of texts where the feature is > 0 ===")
log(pd.DataFrame({"human A": (S[a & (y == 0)] > 0).mean(), "machine A": (S[a & (y == 1)] > 0).mean(),
                  "test": (ST > 0).mean()}).round(3).to_string())
log("\nmachine A, share > 0 by generator:")
log((S[a & (y == 1)] > 0).groupby(df.model[a & (y == 1)].to_numpy()).mean().round(3).to_string())

log("\n=== 2. power (Set A, per-domain AUROC, better direction) and robustness (min Spearman over attacks) ===")
orig = pd.Series(np.flatnonzero(a), index=df.id[a].to_numpy())
b = np.flatnonzero((df.set == "B").to_numpy())
pairs = pd.DataFrame({"b": b, "attack": df.attack.to_numpy()[b], "o": orig.reindex(df.adv_source_id.to_numpy()[b]).to_numpy()}).dropna()
pairs["o"] = pairs.o.astype(int)
rows = []
for c in tfeat.STRUCTURE:
    v = S[c].to_numpy()
    auc = roc_auc_score(y[a], v[a])
    sg = 1 if auc >= 0.5 else -1
    da = np.mean([roc_auc_score(y[a & (dom == d)], sg * v[a & (dom == d)]) for d in np.unique(dom[a])])
    rob = {att: spearmanr(v[g.o], v[g.b]).correlation for att, g in pairs.groupby("attack")}
    rob = {k: r for k, r in rob.items() if np.isfinite(r)}
    worst = min(rob, key=rob.get) if rob else "-"
    rows.append({"feature": c, "dir": "+machine" if sg > 0 else "+human", "dom_auc": round(da, 3),
                 "min_rob": round(rob.get(worst, np.nan), 2), "worst_attack": worst})
log(pd.DataFrame(rows).to_string(index=False))

log("\n=== 3. model gain (LightGBM, no rarity, 600 rounds; official grade on the validation side) ===")
P = dict(tfmodel.PARAMS, num_threads=8)
A_COLS = tfmodel.BASE_COLS
X = pd.concat([F[A_COLS], S], axis=1)
res = []
for s in [("news", "mistral-chat"), ("reddit", "gpt4")]:
    tr, va = tsplit.make_split(df, s[0], s[1], 0.15, 42)
    vdf = df[va]
    for name, cols in (("A (v3 columns)", A_COLS), ("A + structure", A_COLS + tfeat.STRUCTURE)):
        m = lgb.train(P, lgb.Dataset(X.loc[tr, cols].to_numpy(), y[tr], weight=tfmodel.balanced_weights(y[tr])), 600)
        sc = m.predict(X.loc[va, cols].to_numpy(), raw_score=True)
        att = tmetric.breakdown(vdf, sc, "attack").set_index("attack")
        res.append({"split": str(s), "model": name, **{k: v for k, v in tmetric.report(vdf, sc).items() if k != "name"},
                    "paraphrase": round(att.tpr["paraphrase"], 3), "insert_par_fpr(h)": round(att.fpr["insert_paragraphs"], 3)})
        if name == "A + structure":
            g = pd.Series(m.feature_importance("gain"), index=cols)
            log(f"{s}: structure share of gain {g[tfeat.STRUCTURE].sum() / g.sum():.3f}:",
                (g[tfeat.STRUCTURE] / g.sum()).round(3).to_dict())
log(pd.DataFrame(res).to_string(index=False))
OUT.close()

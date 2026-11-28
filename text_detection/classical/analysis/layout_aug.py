"""Follow-up to screen_features.py: is the layout signal (paragraph breaks) safe to use?
Compares, on both validation splits, LightGBM on hand-crafted features:
  A = all features, no augmentation          (the screening model)
  B = all features + layout augmentation      (training copies with paragraphs inserted / newlines stripped / spaces doubled)
  C = all features except the layout group
Watch: overall TPR@5%FPR (grade), paraphrase TPR, insert_paragraphs human FPR, unseen-domain TPR.
Writes results/layout_aug.txt"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import taug, tfeat, tmetric, tsplit  # noqa: E402

D = os.path.join(HERE, "..", "..", "data")
OUT = open(os.path.join(HERE, "results", "layout_aug.txt"), "w", encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 40)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.write(s + "\n")
    OUT.flush()


df = pd.read_parquet(os.path.join(D, "sample.parquet"))
df["attack"] = df["attack"].replace("", "none")
F = pd.read_parquet(os.path.join(D, "features_sample.parquet"))
y = df.label.to_numpy()
COLS = [c for g, cs in tfeat.GROUPS.items() if g != "rarity" for c in cs]
NOLAY = [c for c in COLS if c not in tfeat.GROUPS["layout"]]
P = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=8, seed=0)


def train(X, yy, Xv):
    w = np.where(yy == 0, (yy == 1).sum() / (yy == 0).sum(), 1.0)
    m = lgb.train(P, lgb.Dataset(X, yy, weight=w), 600)
    return m.predict(Xv, raw_score=True)


rows = []
for s in [("news", "mistral-chat"), ("reddit", "gpt4")]:
    tr, va = tsplit.make_split(df, s[0], s[1], 0.15, 42)
    tri, vai = np.flatnonzero(tr), np.flatnonzero(va)
    vdf = df.iloc[vai].assign(slice=lambda x: tsplit.slice_name(x, *s))
    t = time.time()
    aug_txt, used = taug.augment(df.text.to_numpy()[tri].tolist(), seed=1, share=0.5)
    Fa = tfeat.features(aug_txt)
    log(f"{s}: augmented {sum(u != 'none' for u in used):,} of {len(tri):,} training texts, features in {time.time()-t:.0f}s")
    Xtr_aug = np.vstack([F.loc[tri, COLS].to_numpy(), Fa[COLS].to_numpy()])
    ytr_aug = np.concatenate([y[tri], y[tri]])
    models = {
        "A all, no aug": train(F.loc[tri, COLS].to_numpy(), y[tri], F.loc[vai, COLS].to_numpy()),
        "B all + layout aug": train(Xtr_aug, ytr_aug, F.loc[vai, COLS].to_numpy()),
        "C no layout": train(F.loc[tri, NOLAY].to_numpy(), y[tri], F.loc[vai, NOLAY].to_numpy()),
    }
    for k, sc in models.items():
        att = tmetric.breakdown(vdf, sc, "attack").set_index("attack")
        sl = tmetric.breakdown(vdf, sc, "slice").set_index("slice")
        rows.append({"split": str(s), "model": k, **{x: v for x, v in tmetric.report(vdf, sc).items() if x != "name"},
                     "tpr_none": att.tpr["none"], "tpr_paraphrase": att.tpr["paraphrase"],
                     "fpr_insert_par(h)": att.fpr["insert_paragraphs"], "fpr_paraphrase(h)": att.fpr["paraphrase"],
                     "tpr_unseen_domain": sl.tpr.get("unseen_domain", np.nan)})
    log(pd.DataFrame(rows[-3:]).round(4).to_string(index=False))
log("\n" + pd.DataFrame(rows).round(4).to_string(index=False))
OUT.close()

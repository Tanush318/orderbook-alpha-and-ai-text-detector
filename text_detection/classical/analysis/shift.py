"""Why does validation (~0.92-0.96) not predict the public leaderboard (~0.67-0.78)?
Descriptive only: nothing is fitted on test text.
1. Feature distributions: test vs training humans vs training machines (where does the test sit?).
2. Model scores on test vs validation: how many test texts each model calls 'machine' at the validation threshold,
   and how much the models agree with each other on test vs on validation.
Usage: python shift.py <folder with test_public.csv>     Writes results/shift.txt"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tfeat  # noqa: E402

DL = sys.argv[1]
D = os.path.join(HERE, "..", "..", "data")
M = os.path.join(HERE, "..", "models")
OUT = open(os.path.join(HERE, "results", "shift.txt"), "w", encoding="utf-8")
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    OUT.write(s + "\n")


df = pd.read_parquet(os.path.join(D, "sample.parquet"))
F = pd.read_parquet(os.path.join(D, "features_sample.parquet"))
test = pd.read_csv(os.path.join(DL, "test_public.csv"), keep_default_na=False)
FT = tfeat.features(test.text.tolist())
a = (df.set == "A").to_numpy()
H, Mc = F[a & (df.label.to_numpy() == 0)], F[a & (df.label.to_numpy() == 1)]

log("=== 1. Where does the test sit? (medians; 'pos' = test median as a position between human (0) and machine (1)) ===")
rows = []
for c in [c for c in F.columns if c in FT.columns]:
    h, m, t = H[c].median(), Mc[c].median(), FT[c].median()
    q = lambda s, v: float((s < v).mean())
    rows.append({"feature": c, "human": h, "machine": m, "test": t,
                 "pos": (t - h) / (m - h) if abs(m - h) > 1e-9 else np.nan,
                 "test_pct_in_human": q(H[c], t), "test_pct_in_machine": q(Mc[c], t)})
r = pd.DataFrame(rows)
log(r.round(3).to_string(index=False))
log("\nshare of texts with ANY blank line ('\\n\\n'): human", round((H.para_pw > 0).mean(), 3), "| machine",
    round((Mc.para_pw > 0).mean(), 3), "| test", round((FT.para_pw > 0).mean(), 3))

log("\n=== 2. Test texts, by kind (first 120 chars of 12 random texts) ===")
for x in test.text.sample(12, random_state=3):
    log(repr(x[:120]))

log("\n=== 3. Model scores on test vs validation ===")
v2 = np.load(os.path.join(M, "02_features_lgbm", "val_scores_02.npz"))
vid = pd.Series(np.arange(len(v2["split1_id"])), index=v2["split1_id"])
s3 = np.load(os.path.join(M, "03_deberta", "val_scores_03.npz")) if os.path.exists(os.path.join(M, "03_deberta", "val_scores_03.npz")) else None
lab = df.set_index("id")
A_te = pd.read_csv(os.path.join(M, "02_features_lgbm", "submission_A.csv")).set_index("id").loc[test.id, "score"].to_numpy()
B_te = pd.read_csv(os.path.join(M, "02_features_lgbm", "submission_B.csv")).set_index("id").loc[test.id, "score"].to_numpy()
D_te = pd.read_csv(os.path.join(M, "03_deberta", "test_scores_03.csv")).set_index("id").loc[test.id, "score"].to_numpy()
log("Spearman agreement between models ON TEST:  A vs DeBERTa", round(spearmanr(A_te, D_te).correlation, 3),
    "| A vs B", round(spearmanr(A_te, B_te).correlation, 3))
if s3 is not None:
    ids3 = s3["id"]
    A_va = v2["split1_A_sub_TFIDF"][vid.loc[ids3].to_numpy()]
    log("Spearman agreement ON VALIDATION:            A vs DeBERTa", round(spearmanr(A_va, s3["deberta"]).correlation, 3))
    # share of texts called 'machine' at the validation 5%-FPR threshold (pooled over domains)
    full = pd.concat([pd.read_csv(f"{DL}/{f}", usecols=["id", "model"], keep_default_na=False) for f in ("train.csv", "train_adversarial.csv")]).set_index("id")
    yv = (full.loc[ids3, "model"] != "human").to_numpy()
    for name, va, te in (("A+TFIDF", A_va, None), ("DeBERTa", s3["deberta"], D_te)):
        thr = np.quantile(va[~yv], 0.95)
        log(f"{name}: validation -> {np.mean(va > thr):.3f} of texts above the 5%-FPR threshold (true machine share {yv.mean():.3f})",
            "" if te is None else f"| test -> {np.mean(te > thr):.3f}")
OUT.close()

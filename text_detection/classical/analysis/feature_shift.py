"""Descriptive only (nothing is fitted on the test): how far does each feature's test distribution move away from the
training distribution? KS statistic (0 = same distribution, 1 = no overlap) between the 4,367 public test texts and the
training texts of each class. Question: were the 4 groups dropped in v4 (length, sentences, case, repetition: +0.053 on
the LB) the most shifted ones? If yes, the same rule suggests which remaining feature to drop next.
Usage: python feature_shift.py <folder with test_public.csv>   Writes results/feature_shift.txt"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
import tfeat  # noqa: E402

DL = sys.argv[1]
D = os.path.join(HERE, "..", "..", "data")
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
df = pd.read_parquet(os.path.join(D, "sample.parquet"))
F = pd.read_parquet(os.path.join(D, "features_sample.parquet"))
test = pd.read_csv(os.path.join(DL, "test_public.csv"), keep_default_na=False)
FT = tfeat.features(test.text.tolist())
a = (df.set == "A").to_numpy()
h = a & (df.label == 0).to_numpy()
mc = a & df.model.isin(CHAT).to_numpy()
group_of = {c: g for g, cs in tfeat.GROUPS.items() for c in cs}
DROPPED = ["length", "sentences", "case", "repetition"]
rows = []
for c in F.columns:
    if c not in FT.columns:
        continue
    ks_h = ks_2samp(F[c][h], FT[c]).statistic
    ks_m = ks_2samp(F[c][mc], FT[c]).statistic
    rows.append({"feature": c, "group": group_of.get(c, "?"), "dropped_in_v4": group_of.get(c) in DROPPED,
                 "KS_vs_train_humans": round(ks_h, 3), "KS_vs_train_chat": round(ks_m, 3), "shift": round(min(ks_h, ks_m), 3)})
r = pd.DataFrame(rows).sort_values("shift", ascending=False)
lines = ["shift = min(KS vs training humans, KS vs training chat machines): how far the test sits from BOTH classes",
         r.to_string(index=False), "",
         "mean shift, groups dropped in v4: %.3f | groups kept: %.3f" % (r[r.dropped_in_v4]["shift"].mean(), r[~r.dropped_in_v4]["shift"].mean()),
         "per group (mean shift):", r.groupby("group")["shift"].mean().sort_values(ascending=False).round(3).to_string()]
out = "\n".join(lines)
print(out)
open(os.path.join(HERE, "results", "feature_shift.txt"), "w", encoding="utf-8").write(out + "\n")

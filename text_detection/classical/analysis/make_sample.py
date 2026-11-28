"""Laptop analysis sample (the full files do not fit comfortably in memory).
Reads train.csv / train_adversarial.csv in chunks and keeps:
  - Set A: every human text + 8 machine texts per (domain, generator) cell per chunk-share (~60k machines in total);
  - Set B: every text of 120 random source documents (all attacks, humans and machines) -> pairs with Set A originals,
    plus the Set A rows of those sources (the unattacked originals) are always kept.
Also counts every (set, domain, model, attack, decoding) cell over the FULL files.
Output: text_detection/data/sample.parquet, counts.csv
Usage: python text_detection/classical/analysis/make_sample.py C:/Users/.../Downloads"""
import os
import sys

import numpy as np
import pandas as pd

DL = sys.argv[1]
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "data")
os.makedirs(OUT, exist_ok=True)
COLS = ["id", "adv_source_id", "source_id", "model", "decoding", "repetition_penalty", "attack", "domain", "generation"]
rng = np.random.default_rng(0)
MACHINE_RATE_A = 60_000 / 454_614

# pass 1 over Set B: choose the 120 sources
b_src = pd.read_csv(os.path.join(DL, "train_adversarial.csv"), usecols=["source_id", "domain"]).drop_duplicates()
pick = set(b_src.groupby("domain", group_keys=False).apply(lambda g: g.sample(15, random_state=0)).source_id)
print("Set B sources:", b_src.source_id.nunique(), "| picked", len(pick))

keep, counts = [], []
for name, set_name in [("train.csv", "A"), ("train_adversarial.csv", "B")]:
    for ch in pd.read_csv(os.path.join(DL, name), usecols=COLS, chunksize=40_000, keep_default_na=False):
        counts.append(ch.assign(set=set_name).groupby(["set", "domain", "model", "attack", "decoding", "repetition_penalty"]).size())
        human = ch.model == "human"
        in_pick = ch.source_id.isin(pick)
        if set_name == "A":
            m = human | in_pick | (rng.random(len(ch)) < MACHINE_RATE_A)
        else:
            m = in_pick | (human & (rng.random(len(ch)) < 0.35))
        keep.append(ch[m].assign(set=set_name, picked=in_pick[m]))
        print(name, "chunk kept", int(m.sum()), flush=True)

df = pd.concat(keep, ignore_index=True)
df = df.rename(columns={"generation": "text"})
df["label"] = (df.model != "human").astype(np.int8)
df.to_parquet(os.path.join(OUT, "sample.parquet"), index=False)
pd.concat(counts).groupby(level=[0, 1, 2, 3, 4, 5]).sum().rename("n").reset_index().to_csv(os.path.join(OUT, "counts.csv"), index=False)
print("sample rows", len(df), df.groupby(["set", "label"]).size().to_dict())

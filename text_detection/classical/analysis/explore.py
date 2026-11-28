"""Facts about the data (laptop). Usage: python explore.py <Downloads folder>"""
import os
import re
import sys

import numpy as np
import pandas as pd

DL = sys.argv[1]
D = os.path.join(os.path.dirname(__file__), "..", "..", "data")
pd.set_option("display.width", 220, "display.max_columns", 40, "display.max_rows", 300)
c = pd.read_csv(os.path.join(D, "counts.csv"), keep_default_na=False)
print("== full-file counts ==")
print(c.groupby(["set"]).n.sum())
print(c.assign(h=c.model == "human").pivot_table(index="domain", columns=["set", "h"], values="n", aggfunc="sum", fill_value=0))
print(c.pivot_table(index="model", columns="set", values="n", aggfunc="sum", fill_value=0))
print(c[c.set == "B"].pivot_table(index="attack", columns=c.model[c.set == "B"] == "human", values="n", aggfunc="sum"))
print(c.pivot_table(index=["decoding", "repetition_penalty"], columns="set", values="n", aggfunc="sum", fill_value=0))

df = pd.read_parquet(os.path.join(D, "sample.parquet"))
t = pd.read_csv(os.path.join(DL, "test_public.csv"), keep_default_na=False)
s = pd.read_csv(os.path.join(DL, "sample_submission.csv"))
print("\n== public test ==", t.shape, "| sample_submission", s.shape, "| same ids:", set(t.id) == set(s.id))
NA = re.compile(r"[^\x00-\x7f]")
ZW = re.compile("[​-‏⁠-⁤﻿­]")
def stats(x):
    return pd.Series({"chars": x.str.len().median(), "words": x.str.split().str.len().median(),
                      "nonascii>0": (x.map(lambda v: len(NA.findall(v))) > 0).mean(),
                      "zw>0": x.str.contains(ZW).mean(), "dblspace": x.str.contains("  ").mean(),
                      "newline": x.str.contains("\n").mean()})
print(pd.DataFrame({"test": stats(t.text), "A_human": stats(df.text[(df.set == "A") & (df.label == 0)]),
                    "A_machine": stats(df.text[(df.set == "A") & (df.label == 1)]), "B_all": stats(df.text[df.set == "B"])}).round(3))
print("\n== Set B attack signatures ==")
b = df[df.set == "B"]
print(b.groupby("attack").text.apply(stats).unstack().round(3))
print("\n== length by domain x label (Set A, median words) ==")
a = df[df.set == "A"].assign(words=lambda x: x.text.str.split().str.len())
print(a.pivot_table(index="domain", columns="label", values="words", aggfunc="median"))
print(a.groupby("model").words.median())
print("\n== one example per attack (first 160 chars) ==")
for att, g in b[b.label == 1].groupby("attack"):
    print(f"[{att}]", repr(g.text.iloc[0][:160]))

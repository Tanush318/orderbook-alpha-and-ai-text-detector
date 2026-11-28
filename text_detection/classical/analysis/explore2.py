"""Test-vs-train character check + id check (descriptive only, nothing is fitted on test)."""
import collections
import os
import sys

import pandas as pd

DL = sys.argv[1]
D = os.path.join(os.path.dirname(__file__), "..", "..", "data")
df = pd.read_parquet(os.path.join(D, "sample.parquet"))
t = pd.read_csv(os.path.join(DL, "test_public.csv"), keep_default_na=False)
s = pd.read_csv(os.path.join(DL, "sample_submission.csv"))
print("test ids inside sample_submission:", t.id.isin(s.id).mean(), "| share of submission ids with text:", round(len(t) / len(s), 4))
print("test ids also in train sample:", t.id.isin(df.id).mean())


def top_chars(texts, n=25):
    c = collections.Counter()
    docs = collections.Counter()
    for x in texts:
        na = [ch for ch in x if ord(ch) > 127]
        c.update(na)
        docs.update(set(na))
    tot = len(texts)
    return pd.DataFrame([(f"U+{ord(k):04X} {k!r}", docs[k] / tot) for k, _ in docs.most_common(n)], columns=["char", "doc_share"])


a = df[(df.set == "A")]
for name, texts in [("test", t.text), ("A human", a.text[a.label == 0]), ("A machine", a.text[a.label == 1].sample(13000, random_state=0))]:
    print(f"\n== {name}: non-ASCII characters, share of texts containing each ==")
    print(top_chars(list(texts)).round(4).to_string(index=False))
nl = lambda x: x.str.count("\n").median()
print("\nmedian newlines per text: test", nl(t.text), "| A human", nl(a.text[a.label == 0]), "| A machine", nl(a.text[a.label == 1]))
print("\n== 3 test texts (first 300 chars) ==")
for x in t.text.sample(3, random_state=1):
    print(repr(x[:300]))

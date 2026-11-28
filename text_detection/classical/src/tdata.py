"""Loading the Text competition files (Kaggle paths found automatically)."""
import glob
import os

import numpy as np
import pandas as pd

TRAIN_COLS = ["id", "source_id", "adv_source_id", "model", "decoding", "repetition_penalty", "attack", "domain", "generation"]


def find_file(name, roots=("/kaggle/input", ".")):
    for r in roots:
        hits = sorted(glob.glob(os.path.join(r, "**", name), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(name)


def list_inputs(roots=("/kaggle/input",)):
    """Every file under the input folders, with its size in MB (to see what the competition really ships)."""
    out = []
    for r in roots:
        for p in sorted(glob.glob(os.path.join(r, "**", "*"), recursive=True)):
            if os.path.isfile(p):
                out.append((p, round(os.path.getsize(p) / 1e6, 1)))
    return out


def find_test(roots=("/kaggle/input",)):
    """The test file, or None if none is attached. Any CSV with 'test' in its name that is not a sample submission,
    a submission or a score file; if there are several (e.g. test_public.csv AND the full test released on the final
    day), the LARGEST one wins, so the final run predicts the full test."""
    hits = []
    for r in roots:
        for p in glob.glob(os.path.join(r, "**", "*test*.csv"), recursive=True):
            b = os.path.basename(p).lower()
            if not any(w in b for w in ("sample", "score", "submission")):
                hits.append(p)
    return max(sorted(hits), key=os.path.getsize) if hits else None


def _read(path, cols):
    have = pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, usecols=[c for c in cols if c in have])


def load_train(path_a, path_b):
    """Set A + Set B in one frame with `set`, `label` (1 = machine) and `text`."""
    a = _read(path_a, TRAIN_COLS)
    a["set"] = "A"
    b = _read(path_b, TRAIN_COLS)
    b["set"] = "B"
    df = pd.concat([a, b], ignore_index=True)
    df["text"] = df.pop("generation").fillna("").astype(str)
    df["label"] = (df["model"] != "human").astype(np.int8)
    df["attack"] = df["attack"].fillna("none")
    return df


def load_homoglyph_pairs(path_a, path_b, chunksize=50_000):
    """Only the rows tnorm.learn_map needs (homoglyph-attacked Set B texts + their Set A originals), read in chunks:
    much lighter than load_train when only the look-alike table is wanted (final-day prediction)."""
    cols = ["id", "adv_source_id", "attack", "generation"]
    b = pd.concat([c[c.attack == "homoglyph"] for c in pd.read_csv(path_b, usecols=cols, chunksize=chunksize, keep_default_na=False)])
    want = set(b.adv_source_id)
    a = pd.concat([c[c.id.isin(want)] for c in pd.read_csv(path_a, usecols=cols, chunksize=chunksize, keep_default_na=False)])
    df = pd.concat([a.assign(set="A"), b.assign(set="B")], ignore_index=True)
    df["text"] = df.pop("generation").astype(str)
    return df


def load_test(path):
    t = pd.read_csv(path)
    if "text" not in t.columns and "generation" in t.columns:
        t = t.rename(columns={"generation": "text"})
    t["text"] = t["text"].fillna("").astype(str)
    return t


def subsample_machines(df, mask, per_human=4, seed=0):
    """Training rows: all human texts in `mask`, plus at most `per_human` machine texts per human text,
    drawn separately inside each (set, domain) cell so Set B and every domain keep their share.
    Why: there are ~34 machine texts per human; a smaller, balanced set trains faster and loses little."""
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero(mask)
    sub = df.iloc[idx]
    keep = []
    for _, g in sub.groupby(["set", "domain"]).indices.items():
        rows = idx[g]
        y = df["label"].to_numpy()[rows]
        h, m = rows[y == 0], rows[y == 1]
        n = min(len(m), per_human * max(len(h), 1))
        keep.append(h)
        keep.append(rng.choice(m, size=n, replace=False) if n < len(m) else m)
    out = np.zeros(len(df), dtype=bool)
    out[np.concatenate(keep)] = True
    return out

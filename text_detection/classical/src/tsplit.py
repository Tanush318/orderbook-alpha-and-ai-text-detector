"""Validation split (competition description task notes): split by source_id, hold out at least one generator and one domain,
with Set A and Set B texts in the holdout.

- Every text (human, machine, attacked) belongs to one source document (`source_id`). All texts of one
  source go to the SAME side, so the model never sees a near-copy of a validation text.
- Holdout domain: ALL sources of that domain go to validation (an unseen domain).
- Holdout generator: its texts are removed from training everywhere (an unseen generator); its texts in the
  validation sources stay in validation.
- Plus a random share of the other sources, so every domain has validation humans (the metric needs them)."""
import numpy as np
import pandas as pd


def make_split(df, holdout_domain, holdout_generator, frac=0.15, seed=0):
    rng = np.random.default_rng(seed)
    src_dom = df.groupby("source_id")["domain"].first()
    other = src_dom.index[src_dom.to_numpy() != holdout_domain].to_numpy()
    other = np.sort(other)
    pick = other[rng.random(len(other)) < frac]
    val_src = set(src_dom.index[src_dom.to_numpy() == holdout_domain]) | set(pick)
    is_val = df["source_id"].isin(val_src).to_numpy()
    is_train = (~is_val) & (df["model"].to_numpy() != holdout_generator)
    return is_train, is_val


def subset_sources(df, mask, frac, seed):
    """Boolean mask: the rows of `mask` whose source document falls in a random `frac` of its sources.
    Used for (a) an early-stopping set carved out of TRAINING sources, (b) halves of the validation set."""
    rng = np.random.default_rng(seed)
    src = np.sort(df.loc[mask, "source_id"].unique())
    pick = set(src[rng.random(len(src)) < frac])
    return mask & df["source_id"].isin(pick).to_numpy()


def slice_name(df, holdout_domain, holdout_generator):
    """Label every validation row: seen / unseen_domain / unseen_generator / unseen_both (humans: by domain)."""
    ud = df["domain"].to_numpy() == holdout_domain
    ug = df["model"].to_numpy() == holdout_generator
    out = np.where(ud & ug, "unseen_both", np.where(ud, "unseen_domain", np.where(ug, "unseen_generator", "seen")))
    return out


def describe(df, is_train, is_val):
    rows = []
    for name, m in [("train", is_train), ("val", is_val)]:
        d = df[m]
        rows.append({"part": name, "rows": len(d), "human": int((d.label == 0).sum()), "machine": int((d.label == 1).sum()),
                     "setA": int((d.set == "A").sum()), "setB": int((d.set == "B").sum()),
                     "sources": d.source_id.nunique(), "domains": d.domain.nunique(), "generators": d.model.nunique()})
    shared = set(df.source_id[is_train]) & set(df.source_id[is_val])
    assert not shared, f"{len(shared)} source_ids on both sides"
    return pd.DataFrame(rows)

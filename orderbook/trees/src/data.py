"""Reading the big parquet files one sequence at a time (the train file is far too big to load whole)."""
import numpy as np
import pyarrow.parquet as pq

from features import RAW_COLS, build_features_vectorized

SEQ_LEN = 20_000


def iter_sequences(path, row_groups, with_targets=True):
    """Yield (seq_ix, step_in_seq, need_prediction, X_raw (n,112), Y (n,2) or None) per sequence.
    A row group is a chunk of the file; we check that each chunk holds complete sequences."""
    pf = pq.ParquetFile(path)
    cols = ["seq_ix", "step_in_seq", "need_prediction"] + RAW_COLS + (["t0", "t1"] if with_targets else [])
    for g in row_groups:
        t = pf.read_row_group(int(g), columns=cols, use_threads=True)
        seq = t["seq_ix"].to_numpy()
        for s in np.unique(seq):
            m = seq == s
            step = t["step_in_seq"].to_numpy()[m]
            if len(step) != SEQ_LEN or not np.array_equal(step, np.arange(SEQ_LEN)):
                raise ValueError(f"row group {g}: sequence {s} is not one complete, ordered sequence")
            X = np.column_stack([t[c].to_numpy()[m] for c in RAW_COLS])
            Y = np.column_stack([t["t0"].to_numpy()[m], t["t1"].to_numpy()[m]]) if with_targets else None
            yield int(s), step, t["need_prediction"].to_numpy()[m], X, Y


def load_feature_rows(path, row_groups, row_stride=1, verbose_every=100, builder=build_features_vectorized):
    """Build features for whole sequences, then keep only scored rows with step % row_stride == 0.
    Subsampling rows (stride) saves memory; neighbouring rows are nearly identical anyway.
    `builder` = the function that turns one raw sequence into features (the current model's by default).

    Memory: the big feature matrix is allocated ONCE and filled in place. (Collecting pieces in a list and
    joining them at the end would need twice the memory for a moment, which matters at ~10 GB.)"""
    feats = None
    targets, seq_ids, pos = [], [], 0
    for i, (s, step, need, X, Y) in enumerate(iter_sequences(path, row_groups)):
        F = builder(X)                            # computed on ALL rows, so the EMAs are correct
        keep = need & (step % row_stride == 0)     # then keep a subset of rows
        k = int(keep.sum())
        if feats is None:                          # every sequence keeps the same number of rows
            feats = np.empty((len(row_groups) * k, F.shape[1]), dtype=np.float32)
        if pos + k > len(feats):                   # safety net (a row group with more than one sequence)
            feats = np.concatenate([feats, np.empty((max(k, len(feats) // 4), F.shape[1]), dtype=np.float32)])
        feats[pos:pos + k] = F[keep]
        pos += k
        targets.append(Y[keep].astype(np.float32)); seq_ids.append(np.full(k, s))
        if verbose_every and (i + 1) % verbose_every == 0:
            print(f"  {i + 1} sequences loaded")
    if pos < len(feats):
        feats = feats[:pos]
    return feats, np.concatenate(targets), np.concatenate(seq_ids)

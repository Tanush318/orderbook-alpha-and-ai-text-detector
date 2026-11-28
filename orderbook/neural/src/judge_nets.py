"""Tabular UNCONSTRAINED: judge networks and AVERAGES of networks on their own (no v13), on the laptop.

Why this file: on 24 Nov the laptop cache (C:/iml_data, with the train-only v13 predictions) was deleted to free space.
The validation targets were re-extracted into orderbook/data/val_targets_100_749.npz (sequences 100-749, rows 100, 102, ...,
19998: the same rows as every val_preds_*.npz). With them we can score every network and every average exactly.
The blend with v13 still needs the train-only v13 predictions (src/blend.py).

Rules of judging (same as always): choose on sequences 100-299; the verdict is on the LOCKED 300-749 with a 5%-95% bootstrap
range over whole sequences; also per instrument kind (step size from census.csv).
Usage: python judge_nets.py   (reads models/experiments/**/val_preds_*.npz)
"""
import csv, glob, itertools, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trees", "src"))
from postproc import sums2, score_sums, bootstrap_gain  # noqa: E402

TARGETS = os.path.join(HERE, "..", "..", "data", "val_targets_100_749.npz")
CENSUS = os.path.join(HERE, "..", "..", "data", "census.csv")
EXP = os.path.join(HERE, "..", "models", "experiments")
CHOOSE = np.arange(0, 200)          # sequences 100-299
LOCKED = np.arange(200, 650)        # sequences 300-749


def load(names=None):
    nets = {}
    for f in sorted(glob.glob(os.path.join(EXP, "**", "val_preds_*.npz"), recursive=True)):
        n = os.path.basename(f)[10:-4]
        if names is not None and n not in names:
            continue
        z = np.load(f)
        assert np.array_equal(z["seq_ix"], np.arange(100, 750)) and np.array_equal(z["rows"], np.arange(100, 20000, 2)), f
        nets[n] = z["P"].astype(np.float32)
    return nets


def average(nets, sub):
    """Each member put on unit spread (measured on the choosing sequences), averaged, then given the members' mean spread."""
    sd = [nets[n][CHOOSE].reshape(-1, 2).std(0) for n in sub]
    avg = np.mean([nets[n] / s for n, s in zip(sub, sd)], axis=0)
    return np.clip(avg * np.mean(sd, axis=0), -2, 2)


def per_kind(S, kinds, idx):
    return " | ".join(f"{u:.3f}: {score_sums(S[idx[kinds[idx] == u]])[0]:.3f}" for u in sorted(set(kinds[idx])))


def main():
    Y = np.load(TARGETS)["YV"].astype(np.float32)
    unit = {int(r["seq_ix"]): float(r["unit"]) for r in csv.DictReader(open(CENSUS)) if r["file"] == "validation"}
    kinds = np.array([unit[s] for s in range(100, 750)])
    groups = {
        "U02a: 5 weight-averaged 256 seeds": ["S1_b3w", "S3_b3w", "S5_b3w", "S7_b3w", "S9_b3w"],
        "U02a: 5 plain 256 seeds": ["S2_b3", "S4_b3", "S6_b3", "S8_b3", "S10_b3"],
        "U02a: all 10 seeds": ["S1_b3w", "S3_b3w", "S5_b3w", "S7_b3w", "S9_b3w", "S2_b3", "S4_b3", "S6_b3", "S8_b3", "S10_b3"],
        "5 wavg seeds + W1": ["S1_b3w", "S3_b3w", "S5_b3w", "S7_b3w", "S9_b3w", "W1_gru512"],
        "5 wavg seeds + T2": ["S1_b3w", "S3_b3w", "S5_b3w", "S7_b3w", "S9_b3w", "T2_tcn192"],
        "5 wavg seeds + W1 + T2": ["S1_b3w", "S3_b3w", "S5_b3w", "S7_b3w", "S9_b3w", "W1_gru512", "T2_tcn192"],
        "W1 + T2": ["W1_gru512", "T2_tcn192"],
        "W1 + T1 + T2": ["W1_gru512", "T1_tcn128", "T2_tcn192"],
        "S7 + T2 (one 256 GRU + TCN)": ["S7_b3w", "T2_tcn192"],
        "B3 (v1's network)": ["B3_gru256_raw"],
    }
    want = set(n for g in groups.values() for n in g) | {"H2_hindsight_s2", "R1_b3_reg", "T1_tcn128"}
    nets = load(want)
    base = sums2(Y, np.clip(nets["B3_gru256_raw"], -2, 2))
    print("ALONE, single networks (score on choosing 100-299 | LOCKED 300-749):")
    for n in sorted(nets):
        S = sums2(Y, np.clip(nets[n], -2, 2))
        print(f"  {n:<18} {score_sums(S[CHOOSE])[0]:.4f} | {score_sums(S[LOCKED])[0]:.4f}")
    print("\nAVERAGES (gain vs B3 = v1's network, on LOCKED with bootstrap range):")
    for g, sub in groups.items():
        S = sums2(Y, average(nets, sub))
        gl = bootstrap_gain(S[LOCKED], base[LOCKED])
        print(f"  {g:<36} choose {score_sums(S[CHOOSE])[0]:.4f} | LOCKED {score_sums(S[LOCKED])[0]:.4f} "
              f"| vs B3 {gl[0]:+.4f} [{gl[1]:+.4f}, {gl[2]:+.4f}]")
        print(f"      per kind (locked): {per_kind(S, kinds, LOCKED)}")
    # weight of the TCN next to the 5 wavg seeds, chosen on 100-299
    gru = average(nets, groups["U02a: 5 weight-averaged 256 seeds"] + ["W1_gru512"])
    tcn = nets["T2_tcn192"]
    sg, st = gru[CHOOSE].reshape(-1, 2).std(0), tcn[CHOOSE].reshape(-1, 2).std(0)
    print("\nShare of T2 next to (5 wavg seeds + W1):  w -> choose | locked")
    for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        P = np.clip(((1 - w) * gru / sg + w * tcn / st) * sg, -2, 2)
        S = sums2(Y, P)
        print(f"  {w:.1f} -> {score_sums(S[CHOOSE])[0]:.4f} | {score_sums(S[LOCKED])[0]:.4f}")


if __name__ == "__main__":
    main()

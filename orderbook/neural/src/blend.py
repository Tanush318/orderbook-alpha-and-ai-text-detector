"""Tabular UNCONSTRAINED: judge our networks against (and blended with) v13, honestly, on the laptop.

Data: C:/iml_data/cache/v13_preds.npz = the TRAIN-ONLY v13 parts on validation sequences 100-749, rows 100, 102, ..., 19998
(YV targets, lr03 v13 trees, MM SWA MLP, R Ridge t0). The pattern memory (+0.0005) is not in the cache, so "v13" here is
v13 without it. Each network's val_preds_*.npz has the same sequences and rows (checked below).

Rules of judging (same as Constrained): everything is CHOSEN on sequences 100-299; the verdict is the gain on the
LOCKED 300-749 with a 5%-95% bootstrap range over whole sequences. Also per instrument kind (step size, census.csv).
"""
import glob, itertools, json, os, sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "trees", "src"))
from postproc import sums2, score_sums, bootstrap_gain, wp_sums, wp_from_sums  # noqa: E402

CACHE = os.path.join(HERE, "..", "models", "experiments", "U04", "v13_preds.npz")   # from notebooks/U04_v13_twin (24 Nov)
if not os.path.exists(CACHE):
    CACHE = r"C:\iml_data\cache\v13_preds.npz"                                    # the old laptop cache (deleted 24 Nov)
CENSUS = os.path.join(HERE, "..", "..", "data", "census.csv")
CHOOSE = np.arange(0, 200)          # sequences 100-299 (index 0 = sequence 100)
LOCKED = np.arange(200, 650)        # sequences 300-749
GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)


def v13_blend(d):
    """The v13 weights: t0 = 0.65 trees + 0.25 MLP + 0.10 Ridge; t1 = 0.8 trees + 0.2 MLP (clipped like the submission)."""
    P = np.empty_like(d["lr03"])
    P[..., 0] = 0.65 * d["lr03"][..., 0] + 0.25 * d["MM"][..., 0] + 0.10 * d["R"]
    P[..., 1] = 0.80 * d["lr03"][..., 1] + 0.20 * d["MM"][..., 1]
    return np.clip(P, -2, 2)


def load_nets(exp_dir):
    nets = {}
    for f in sorted(glob.glob(os.path.join(exp_dir, "**", "val_preds_*.npz"), recursive=True)):
        z = np.load(f)
        assert np.array_equal(z["seq_ix"], np.arange(100, 750)), f
        assert np.array_equal(z["rows"], np.arange(100, 20000, 2)), f
        nets[os.path.basename(f)[10:-4]] = z["P"].astype(np.float64)
    return nets


def standardize(P, idx):
    """Put each target on unit spread (|y|-weighting is not needed for a scale); measured on the choosing sequences."""
    return P / P[idx].reshape(-1, 2).std(0)


def mix(base, other, a):
    """Per target: (1 - a) * base + a * other, both already on comparable spread; clipped like the submission."""
    return np.clip((1 - a) * base + a * other, -2, 2)


def choose_a(Y, base_s, other_s, scale, idx):
    """Per target, the share a (on GRID) that maximises the weighted Pearson on sequences idx."""
    best = []
    for k in range(2):
        sc = []
        for a in GRID:
            P = ((1 - a) * base_s[idx, :, k] + a * other_s[idx, :, k]) * scale[k]
            sc.append(wp_from_sums(wp_sums(Y[idx, :, k], np.clip(P, -2, 2)).sum(0)))
        best.append(GRID[int(np.argmax(sc))])
    return np.array(best)


def blend_with(Y, v13, net, idx_choose):
    """v13 + one prediction (or an average of networks): shares chosen on idx_choose. Returns (P, a)."""
    sd = v13[idx_choose].reshape(-1, 2).std(0)
    base_s, other_s = v13 / sd, standardize(net, idx_choose)
    a = choose_a(Y, base_s, other_s, sd, idx_choose)
    return np.clip(((1 - a) * base_s + a * other_s) * sd, -2, 2), a


def gain_line(name, S_new, S_base, idx):
    s, r0, r1 = score_sums(S_new[idx])
    g = [bootstrap_gain(S_new[idx], S_base[idx], target=t) for t in (None, 0, 1)]
    return (f"{name:<40} {s:.4f} (t0 {r0:.4f}, t1 {r1:.4f}) | gain {g[0][0]:+.4f} [{g[0][1]:+.4f}, {g[0][2]:+.4f}]"
            f"  t0 {g[1][0]:+.4f}  t1 {g[2][0]:+.4f}")


def per_kind(S_new, S_base, kinds, idx):
    out = []
    for u in sorted(set(kinds[idx])):
        j = idx[kinds[idx] == u]
        out.append(f"{u:.3f}: {score_sums(S_base[j])[0]:.3f} -> {score_sums(S_new[j])[0]:.3f} ({len(j)} seqs)")
    return " | ".join(out)


def main(exp_dir):
    d = np.load(CACHE)
    Y = d["YV"].astype(np.float64)
    v13 = v13_blend(d)
    nets = load_nets(exp_dir)
    import csv
    unit = {int(r["seq_ix"]): float(r["unit"]) for r in csv.DictReader(open(CENSUS)) if r["file"] == "validation"}
    kinds = np.array([unit[s] for s in range(100, 750)])
    S_v13 = sums2(Y, v13)
    print(f"v13 (train-only, no memory): 100-299 {score_sums(S_v13[CHOOSE])[0]:.4f} | LOCKED 300-749 {score_sums(S_v13[LOCKED])[0]:.4f}")
    print(f"  per kind (locked): {per_kind(S_v13, S_v13, kinds, LOCKED)}\n")

    res = {}
    print("ALONE (vs v13 on the same sequences):")
    for n, P in nets.items():
        S = sums2(Y, np.clip(P, -2, 2))
        print("  " + gain_line(n, S, S_v13, LOCKED))
    print("\nv13 + ONE network (share chosen on 100-299; LOCKED 300-749 verdict):")
    for n, P in nets.items():
        B, a = blend_with(Y, v13, P, CHOOSE)
        S = sums2(Y, B)
        res[n] = (a.tolist(), score_sums(S[LOCKED])[0])
        print(f"  share a = {a}  " + gain_line(n, S, S_v13, LOCKED))
        print(f"      choosing 100-299: {score_sums(S[CHOOSE])[0]:.4f} vs v13 {score_sums(S_v13[CHOOSE])[0]:.4f}")

    # averages of several networks (each standardized), the subset chosen on 100-299
    names = list(nets)
    std = {n: standardize(nets[n], CHOOSE) for n in names}
    best_sub, best_sc = None, -1
    table = []
    for r in range(1, min(3, len(names)) + 1):
        for sub in itertools.combinations(names, r):
            avg = np.mean([std[n] for n in sub], axis=0)
            B, a = blend_with(Y, v13, avg, CHOOSE)
            sc = score_sums(sums2(Y[CHOOSE], B[CHOOSE]))[0]
            table.append((sc, sub))
            if sc > best_sc:
                best_sc, best_sub = sc, sub
    table.sort(reverse=True)
    print("\nTop network AVERAGES blended with v13, by the choosing score 100-299:")
    for sc, sub in table[:5]:
        print(f"  {sc:.4f}  {'+'.join(sub)}")
    avg = np.mean([std[n] for n in best_sub], axis=0)
    B, a = blend_with(Y, v13, avg, CHOOSE)
    S = sums2(Y, B)
    print(f"\nCHOSEN on 100-299: v13 + average of {best_sub}, share a = {a}")
    print("  LOCKED: " + gain_line("v13 + chosen average", S, S_v13, LOCKED))
    print(f"  per kind (locked): {per_kind(S, S_v13, kinds, LOCKED)}")
    # the networks' average alone (no v13), for the record
    Sa = sums2(Y, np.clip(avg * v13[CHOOSE].reshape(-1, 2).std(0), -2, 2))
    print("  record, the chosen average WITHOUT v13: " + gain_line("networks only", Sa, S_v13, LOCKED))
    out = {"chosen_subset": list(best_sub), "share": a.tolist(), "single": res}
    with open(os.path.join(exp_dir, "blend_report.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "models", "experiments"))

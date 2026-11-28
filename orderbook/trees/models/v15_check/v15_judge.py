"""Judge v15: lr 0.02 trees at 3000 (= v14) vs 3250-4000, all in the v13 blend. Gains are OVER v14 (3000 trees).
Choice of the tree count on 100-299 -> locked 300-749; and 5-fold CV over 100-749. Also vs the v13 trees for reference."""
import os, sys, numpy as np
P = r"orderbook\trees"; sys.path.insert(0, os.path.join(P, "src"))
from postproc import sums2, score_sums, bootstrap_gain, report_gain, wp_from_sums
C = r"C:\iml_data\cache"
a = np.load(os.path.join(C, "v13_preds.npz")); b = np.load(os.path.join(C, "v15_preds.npz"))
YV, MM, R = a["YV"], a["MM"], a["R"]; assert np.array_equal(YV, b["YV"])
W = [(0.65, 0.25, 0.10), (0.8, 0.2, 0.0)]
def S(T):
    p = np.stack([W[k][0] * T[..., k] + W[k][1] * MM[..., k] + (W[k][2] * R if k == 0 else 0.0) for k in range(2)], -1)
    return sums2(YV, p)
DEV, LOCK, ALL = np.arange(200), np.arange(200, 650), np.arange(650); folds = np.arange(650) % 5
cuts = [3000, 3250, 3500, 3750, 4000]; Sc = {c: S(b[f"A_lr02_{c}"]) for c in cuts}; base = Sc[3000]; v13 = S(a["lr03"])
print("gain over v14 (3000) per tree count: " + " ".join(f"@{c}: dev {score_sums(Sc[c][DEV])[0]-score_sums(base[DEV])[0]:+.4f} lock {score_sums(Sc[c][LOCK])[0]-score_sums(base[LOCK])[0]:+.4f} all {score_sums(Sc[c][ALL])[0]-score_sums(base[ALL])[0]:+.4f}" for c in cuts))
for c in cuts[1:]:
    report_gain(f"fixed {c} per target vs 3000, LOCKED", Sc[c], base, LOCK)
for cap in (3500, 4000):
    cc = [c for c in cuts if c <= cap]
    pick = lambda idx: [max(cc, key=lambda c: wp_from_sums(Sc[c][idx, k].sum(0))) for k in range(2)]
    c0, c1 = pick(DEV); Sb = np.stack([Sc[c0][:, 0], Sc[c1][:, 1]], 1)
    report_gain(f"cap {cap}: LOCKED, counts chosen on 100-299 (t0 {c0}, t1 {c1}) vs 3000", Sb, base, LOCK)
    oof = np.zeros_like(base); picks = []
    for f in range(5):
        tr, te = folds != f, folds == f; p = pick(np.where(tr)[0]); picks.append(tuple(p))
        for k in range(2): oof[te, k] = Sc[p[k]][te, k]
    g, lo, hi = bootstrap_gain(oof, base)
    print(f"cap {cap}: 5-fold CV vs 3000: {g:+.4f} [{lo:+.4f}, {hi:+.4f}] | picks per fold {picks} | on all 650: {pick(ALL)}")
report_gain("reference: 4000 vs the v13 trees, LOCKED", Sc[4000], v13, LOCK)

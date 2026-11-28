"""Quick v2 judge (24 Nov): v13 train-only twin (U04) + averages of TRAIN-ONLY networks (U02a/b proxies for U02c).
Shares chosen on 100-299, verdict on locked 300-749 vs v13 alone and vs v1 (v13 + B3)."""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import blend, judge_nets
from postproc import sums2, score_sums, bootstrap_gain
d = np.load(blend.CACHE); Y = d["YV"].astype(np.float64); v13 = blend.v13_blend(d)
C, L = blend.CHOOSE, blend.LOCKED
W5 = ["S1_b3w", "S3_b3w", "S5_b3w", "S7_b3w", "S9_b3w"]; P5 = ["S2_b3", "S4_b3", "S6_b3", "S8_b3", "S10_b3"]
cands = {"v1: B3": ["B3_gru256_raw"], "5 wavg seeds": W5, "10 seeds": W5 + P5, "10 seeds + W1": W5 + P5 + ["W1_gru512"],
         "5 wavg + W1 + T2": W5 + ["W1_gru512", "T2_tcn192"], "10 seeds + W1 + T2": W5 + P5 + ["W1_gru512", "T2_tcn192"]}
nets = judge_nets.load(set(sum(cands.values(), [])))
S13 = sums2(Y, v13); print(f"v13 twin alone: choose {score_sums(S13[C])[0]:.4f} | LOCKED {score_sums(S13[L])[0]:.4f}")
B1, _ = blend.blend_with(Y, v13, nets["B3_gru256_raw"].astype(np.float64), C); S1 = sums2(Y, B1)
for name, sub in cands.items():
    avg = judge_nets.average(nets, sub).astype(np.float64)
    B, a = blend.blend_with(Y, v13, avg, C); S = sums2(Y, B)
    g13 = bootstrap_gain(S[L], S13[L]); g1 = bootstrap_gain(S[L], S1[L])
    print(f"v13 + {name:<20} a={a} choose {score_sums(S[C])[0]:.4f} | LOCKED {score_sums(S[L])[0]:.4f} "
          f"| vs v13 {g13[0]:+.4f} | vs v1 {g1[0]:+.4f} [{g1[1]:+.4f}, {g1[2]:+.4f}]")

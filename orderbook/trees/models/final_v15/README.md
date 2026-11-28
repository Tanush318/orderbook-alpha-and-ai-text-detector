# final_v15 (Kaggle dataset `iml-final-v15`)

**What:** v14 with 1000 more trees per target: **4000 lr 0.02 trees per target** (v14's 3000 + 1000 new trees trained with
v14's predictions as the starting point, appended into one file). Everything else (SWA MLP, Ridge, memory, blend weights,
fallback/emergency trees, governor) = v14 = v13.

**Why:** laptop check 23 Nov (train-only twins continued the same way): 4000 vs 3000 trees **locked +0.0007 [+0.0004, +0.0010]**,
**5-fold CV +0.0007 [+0.0005, +0.0010]** (`models/v15_check/`).

**Made by:** `notebooks/38_train_v15_t0.ipynb` / `38_train_v15_t1.ipynb` (Kaggle 23 Nov, inputs competition data + `iml-final-v14`):
start point 986 s / 1,129 s, 1000 new trees 2,827 s / 3,603 s; merged file == v14 + new trees (max diff 5e-15 / 6e-15);
correlation with v14's trees 0.9989 / 0.9989, spread ratio 1.000; row by row vs batch 6e-08. Logs in `models/v15_trees/`.

**The 8 files to upload (89 MB, limit 800 MB):** `model_t0.txt` (29.2 MB, 4000 trees), `model_t1.txt` (29.2 MB, 4000 trees),
`model_t0_fallback.txt`, `model_t1_v11.txt`, `mlp.npz`, `linear.npz`, `memory.npz`, `model_info.json` (version `final_v15`). Not this README.

**Local dry run (23 Nov, 24 validation sequences as a stand-in test, 4 threads):** runs end to end, no switch; **112 s vs 87 s for v14
(1.29x)** -> rehearsal expected about **38-40 min** (v14: 30.5). The governor switches at a projected 45 min, so the margin is
about 12-15%. Predictions vs v14: correlation 0.999.

**Public (23 Nov):** `v15_submit` 0.44212 (v14 0.44178).

**Rehearsal (24 Nov): 36.9 min, no switch** (loop 2,156 s; projection 2,056-2,149 s = 34-36 min vs the governor's 45-min switch, ~20% margin). **PASSED: MAIN for 25 Nov; BACKUP v13.**

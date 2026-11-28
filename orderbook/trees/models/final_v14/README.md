# final_v14 (Kaggle dataset `iml-final-v14`)

**What:** v13 with slower-learning main trees: learning rate 0.02 and 3000 trees per target (v13 used 0.03 with 1319 / 1337 trees).
Everything else (SWA MLP, Ridge, memory, blend weights, fallback/emergency trees, governor) is the same as v13.

**Why:** laptop check 23 Nov with train-only twins on the same rows: locked 300-749 **+0.0016 [+0.0000, +0.0037]**
over v13's trees, 5-fold CV over validation 100-749 **+0.0016 [+0.0005, +0.0032]**; every CV fold chose 3000 trees.

**Made by:** `notebooks/36_train_v14_t0.ipynb` (3000 trees, 10,916 s) and `36_train_v14_t1.ipynb` (3000 trees, 12,161 s), trained on
train + validation (every 16th row). Logs in `models/v14_trees/`. Checks there: correlation with the v13 trees on held-out
rows 0.9868 (t0) / 0.9896 (t1), spread ratio 1.001 / 0.997, row-by-row vs batch max diff 6e-08. Code deliverable: `37_v14_train_all.ipynb`.

**The 8 files to upload (75 MB, limit 800 MB):** `model_t0.txt` (22.0 MB), `model_t1.txt` (22.0 MB), `model_t0_fallback.txt`,
`model_t1_v11.txt`, `mlp.npz`, `linear.npz`, `memory.npz`, `model_info.json` (version `final_v14`). Not this README.

**Local dry run (23 Nov, 24 validation sequences as a stand-in test, 4 threads):** runs end to end, 477,624 predictions,
no governor switch; **82 s vs 46 s for v13 (1.78x) -> rehearsal expected about 29-30 min** (v13: 16.6 min).
Predictions vs v13: correlation 0.995 (t0) / 0.993 (t1), spread ratio 1.006 / 1.010.

**Status: PASSED.** `v14_submit` public 0.44178 (v13 0.44132). **Rehearsal 23 Nov: 30.5 min, no switch** (log `models/rehearsal/v14-rehearsal.log`). MAIN for 25 Nov; v13 is BACKUP.

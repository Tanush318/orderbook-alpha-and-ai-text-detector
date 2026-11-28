# v7: the notebooks and results (competition data only: train.parquet + validation.parquet)
v7 = public LB **0.44067** (submitted 16-17 Nov as `v7_submission`). Kaggle dataset `iml-final-full16`, files in
`orderbook/trees/models/final_full16/`. It was our first package above 0.44.

## What v7 is
| File | Model | Made by |
|---|---|---|
| `model_t0.txt` | LightGBM t0, v3 recipe: 600 features, 495 trees, learning rate 0.07, 63 leaves, min 1000 rows per leaf, feature fraction 0.5, bagging 0.7, L2 10; every 16th row of all 5,940 train + validation sequences | `19_train_full16_v3.ipynb` |
| `model_t1.txt` | LightGBM t1, v4 recipe: 640 features, 467 trees, same settings | `19_train_full16_v4.ipynb` |
| `model_t0_fallback.txt` | LightGBM t0, v4 recipe, 250 trees (used only if the governor switches) | `19_train_full16_v4.ipynb` |
| `mlp.npz` | scikit-learn MLP 600 -> 256 -> 128 -> 2 (ReLU, Adam, alpha 10), 10 passes of 1.2M rows drawn by abs(target), train + validation | `18_mlp_full.ipynb` |
| `model_info.json` | blend: final = 0.8 x LightGBM + 0.2 x MLP (both targets); governor limit 40 min, fallback t0 v4@250 + t1@350, LightGBM weight 0.7 / 0.8 | written by hand from validation |
Features, tree counts and blend weights were all chosen earlier on validation sequences (train-only models), then the
models were refitted once on train + validation with those fixed settings (no early stopping, nothing chosen in the refit).

## Results
| Check | Result |
|---|---|
| `19_train_full16_v4` | 5,190 train + 750 validation sequences, 7,383,420 rows (every 16th scored row); t1 467 trees in 2,340 s, fallback t0 250 trees in 1,471 s (Kaggle, 4 CPUs); about 2 h 7 min in total |
| Retrained vs validated model (20 public-test sequences, a sanity check only) | t1 correlation 0.969, spread ratio 1.016; fallback t0 0.976, 0.997 |
| Row by row == batch | max difference 5e-8 (t1, fallback t0) |
| `18_mlp_full` | 10 passes (about 5.5 min of fitting after the features); numpy == scikit-learn exactly; correlation with the tuned train-only MLP 0.89 (t0) / 0.90 (t1) |
| `v7_submission` (public test, 75 sequences) | **public LB 0.44067**; 531 s of prediction (7.1 s per sequence), notebook 9 min 39 s, governor did not switch |
| Third rehearsal (300-sequence stand-in) | 34.2 min, no switch (log `models/rehearsal/rehearsal3.log`) |

## How to run (2 notebooks)
1. **`v7_train_all.ipynb`** (ONE notebook, all models). Add Input: the competition data only. Accelerator None. About 4.5-5 h.
   - Part A t0 (v3 recipe), Part B t1 + fallback (v4 recipe), Part C the MLP, Part D `model_info.json` + a check.
   - Output: `model_t0.txt`, `model_t1.txt`, `model_t0_fallback.txt`, `mlp.npz`, `model_info.json`.
   - Made by joining `19_train_full16_v3`, `19_train_full16_v4` and `18_mlp_full` (same settings and code). Only their
     comparisons with the older models were left out, so it needs no extra inputs.
2. Put those 5 files in ONE Kaggle dataset (e.g. `iml-v7-rerun`).
3. **`v7_submission.ipynb`**: Add Input the competition data + that dataset. Accelerator None. About 10 min.
   Expected public LB about 0.4407 (a retrain is never bit-identical, so a few 1e-4 either way).
   - To re-submit the ORIGINAL v7 files instead, attach `iml-final-full16`.

## Rerun on Kaggle (22 Nov): it works
- On Kaggle this run is named **v8**, but it ran only these two v7 notebooks (v7 recipe, no Ridge). It is not the 17 Nov `v8_submit` (0.44143, v7 + Ridge).
- `v7_train_all` (Kaggle name "v8-train"): **4.1 h**, all 5 files written, same rows and trees as the original, total 9.8 MB, numpy MLP == scikit-learn. Log: `v7_train_all.log`.
- `v7_submission` on those files: 1,492,575 predictions in **249 s** (3.3 s per sequence, a fast machine), no governor switch; the notebook's format checks passed and `submission.csv` was written. **The Kaggle submission FAILED**: Cause: Kaggle submitted `features.py` (a helper file the notebook writes to its Output) instead of `submission.csv`, so the metric could not read it ("Evaluation metric raised an unexpected error"). Fix: in the Submit dialog pick `submission.csv` from the Output files. Log: `v7_submission_rerun.log`.
- pip could not install onnxruntime because Internet was off. Harmless: the Constrained model does not use it.

Note: these are regenerated from today's code (same recipe, features tested equal), not the exact files run on
16-17 Nov; the exact originals are in the Kaggle version history of those notebooks. The submission notebook is the
current version (newer governor), which runs v7's `model_info.json` exactly as v7 (40-minute governor, no memory).
Dry run on a few sequences (18 Nov): all 4 parts run, 5 files written, the submission notebook writes a valid file.

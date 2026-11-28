# Tabular Unconstrained v2: v13 + the average of 14 GRUs (GPU)

**What:** Constrained v13 (unchanged, CPU, dataset `iml-final-v13`) blended per target with the average of 14 GRUs
(2 x 256, raw columns, the B3 recipe trained on train + validation for 5 passes: U02c, 10 plain + 4 weight-averaged seeds),
run on the GPU 32 sequences at a time: `final = clip((1 - a) * v13 + a * sum_k w_k * gru_k, -2, 2)`, a = 0.75 (t0) / 0.65 (t1);
w_k puts each net on unit spread, averages, and gives the average v13's spread (`unc_info.json`).

**How it was chosen (honest, train-only stand-ins; `models/experiments/judge_v2.txt`):** v13 twin (U04, train only) + the average
of the 10 train-only seeds (U02a), share chosen on 100-299: locked 300-749 **0.4638** vs v1's recipe 0.4597 (+0.0041 [+0.0022, +0.0062])
and v13 alone 0.4465. The final nets are trained on more data (train + validation), which helped every time in Constrained;
their average agrees 0.991 with the train-only average.

**Files:** `dataset_iml-unc-v2/` = Kaggle dataset `iml-unc-v2` (14 `.pt`, 3.8 MB each, + `unc_info.json`; 53 MB).
Notebook: `../../notebooks/U05_submission_v2.ipynb` (built by `build_notebooks.py` `make_u05`). Size: v13 37 MB + 53 MB = 90 MB (limit 800).

**Local test (24 Nov, stand-in test = validation 300-303, laptop CPU):** runs end to end, 79,604 rows, all finite; the GRU part equals
Kaggle's GPU predictions (implied v13 part correlates 0.987 with the train-only v13 twin, as expected for the final v13).

| Public LB (Unconstrained) | |
|---|---|
| **0.46425** | v1 0.4567: +0.0076 |

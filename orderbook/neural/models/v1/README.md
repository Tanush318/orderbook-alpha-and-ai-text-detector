# Tabular Unconstrained v1: v13 + our GRU (B3)

**What:** Constrained v13 (unchanged: LightGBM lr 0.03 + SWA MLP + Ridge + pattern memory, dataset `iml-final-v13`)
blended per target with B3 = our one-directional GRU 2 x 256 on the raw columns (PyTorch, trained on train only, U01b):
`final = clip((1 - a) * v13 + a * s * gru, -2, 2)`, a = 0.55 (t0) / 0.45 (t1), s = 0.853 / 0.865 (chosen on validation 100-299).

**Validation (locked 300-749, train-only parts):** v13 0.4474 -> **0.4602**, gain +0.0128 [+0.0094, +0.0173].

**Files:** `dataset_iml-unc-v1/` = Kaggle dataset `iml-unc-v1` (`B3_gru256_raw.pt` 3.8 MB, `unc_info.json`).
Notebook: `../../notebooks/U03_submission_v1.ipynb` (built by `build_notebooks.py` from the v13 final notebook + `src/gru_train.py`).

**Local test (23 Nov, stand-in test = validation 300-303, not the test file):** the notebook ran end to end; GRU = Kaggle's
B3 predictions within 8e-6; submission = blend formula within 6e-8; 79,604 rows, all finite; 6.3 s per sequence on the laptop
(about 8 min for the 75 public sequences, about 31 min for 300; a full-size rehearsal is still to do before the final day).

## How to submit
See `orderbook/neural/README.md` ("Submitting v1").

| Public LB (Unconstrained) | |
|---|---|
| **0.4567** | v13 alone was 0.44132 on the same public test: +0.0154, in line with the locked validation gain (+0.0128) |

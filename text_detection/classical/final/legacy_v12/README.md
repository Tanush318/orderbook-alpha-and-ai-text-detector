# Text Constrained: final deliverable (v12) — README and test-day run-book

| Path | What (hand in: report + CSV + both notebooks) |
|---|---|
| `REPORT.md` | **Report**: how we started, every version and score, what led to v12, rules check |
| `1_training_notebook/text_v12_training.ipynb` | **Training notebook**: raw data -> validation -> all model files in `/kaggle/working/` + 3 submissions. CPU ~60 min |
| `2_inference_notebook/text_v12_inference.ipynb` | **Inference notebook**: loads the saved models, predicts only. CPU ~3-6 min for 14,552 texts |
| `3_submission_csv/` | v12 CSVs for test_public (24 Nov run); put the final test-day CSV here |
| `kaggle_dataset_text-v12-models/` | Backup Kaggle dataset with the model files (main + chat; add `v12_ideas_*` after the rerun) |
Both notebooks write the same feature code (`trecipe.py`). The old v6 package was moved to
`text_detection/classical/25nov_package/old_v6_final_day/`.

## The 3 versions of v12
| Kaggle name | File | Blend (ranks) | Validation | Chat-only val | Public LB |
|---|---|---|---|---|---|
| **`v12_main`** (FINAL) | `submission.csv` = `submission_v12_main.csv` | 0.70 LightGBM-big + 0.20 TF-IDF (all) + 0.10 NB-SVM | **0.9534** | 0.9865 | (25 Nov) |
| `v12_all_ideas` | `submission_v12_all_ideas.csv` | 0.65 LightGBM (humans x2, learned letters, 3 seeds) + 0.20 TF-IDF + 0.15 NB-SVM | 0.9503 | 0.9866 | (25 Nov) |
| `v12_chat` | `submission_v12_chat.csv` | 0.65 LightGBM-big + 0.20 chat TF-IDF + 0.15 NB-SVM | 0.9230 | 0.9887 | (25 Nov) |
Reference: the recipe / our v11 = 0.9492 / 0.9817, public LB 0.96070. Expected v12_main ~0.963-0.966 (not yet submitted).
Rule: the final package = whichever scores best on the public LB (if v12 < 0.96070, decide v12 vs v11 with the team).

## Before test day (once, tonight)
1. Kaggle: import `1_training_notebook/text_v12_training.ipynb`, Add Input = competition data, Accelerator None, **Save & Run All**.
   (The 24 Nov run of `v12.ipynb` already saved `v12_main_*`; rerun the latest version so `v12_ideas_*` are saved too.)
2. Log must show `v12_main : validation 0.9534 | chat-only 0.9865` and `R0 first 10 test scores: [0.581177, ...`.
3. Import `2_inference_notebook/text_v12_inference.ipynb`, Add Input = competition data + **the training notebook's output**
   (Add Input -> Notebooks -> your v12 training notebook). Run it on `test_public` and note the time.
   Its log must say `check v12_main: max |difference| vs training output ~1e-16` (same scores as training).

## Test day (25 Nov) — inference only, 1 hour total for BOTH tasks
1. Open the inference notebook -> Input panel -> **update the competition data to the latest version** (adds the full test).
2. Run all (~3-6 min). It picks the largest test file automatically and writes exactly the test ids.
3. Submit `submission.csv` (= `v12_main`); if slots allow, `submission_v12_all_ideas.csv`.

## If something breaks
- `FileNotFoundError: v12_main_lgb.txt` -> the training notebook's output is not added as an input.
- `v12_ideas_* not in the input` -> only v12_main / v12_chat are written; fine for the final submission.
- Old package (v6, 0.92864): `text_detection/classical/25nov_package/old_v6_final_day/` (last resort).
- Training output not attachable -> upload `kaggle_dataset_text-v12-models/` as a private dataset (its README).

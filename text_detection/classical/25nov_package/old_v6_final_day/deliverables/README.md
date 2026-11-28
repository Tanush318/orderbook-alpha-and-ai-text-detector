# Text Constrained: course deliverables (competition description)
**Final model (23 Nov): v6 PCH_m_lexical, public LB 0.92864.**

| # | Deliverable (PDF) | Our file | Status |
|---|---|---|---|
| 1 | **submission.csv**: our predictions (`id,score`, every test id once) | `submission.csv` | **25 Nov:** download it from `../1_MAIN_v6mlex/text_v6mlex_FINAL.ipynb`'s Output (same model as the notebook below) |
| | (until then) | `submission_public_v6mlex.csv` | the public-test version (4,367 rows) = Kaggle submission `v6_PCH_m_lexical`, public LB 0.92864 |
| 2 | **Notebook**: the complete code that reproduces our features, model and predictions from the raw data | `text_constrained_notebook.ipynb` | ready (updated 23 Nov to the final model) |

## The notebook (`text_constrained_notebook.ipynb`)
One notebook, top to bottom: raw `train.csv` + `train_adversarial.csv` -> cleaning (look-alike letters, invisible
characters, curly quotes) -> 22 style features (layout, words, punctuation) + 4 word-rarity features (the rarity ones
listed twice, as in the submitted model: 30 columns) -> validation on split 1 (official metric) -> LightGBM trained on
all human texts + texts of the 6 chat models, TF-IDF logistic regression trained on all humans + all generators ->
rank blend 0.8 / 0.2 -> **`submission.csv` for the test file it finds** (the largest one attached). The first cell
explains the whole method (features, models, hyperparameters, validation, rule compliance).
- **Run on Kaggle (not needed on the day):** Add Input = the Text Constrained competition data, Accelerator None,
  Save & Run All (~50 min). Output: `submission.csv`, model files, `pipeline_log.txt`. With `text-final-model-v6`
  attached the log also prints `check vs ... submission_PCH_m_lexical_tf.csv ... Spearman 1.000000`.
- **Same model as our Kaggle submission:** tested on the laptop, it gives exactly the same predictions, features and
  number of trees as the v6 notebook that produced `v6_PCH_m_lexical` (0.92864).

## Why the submission comes from the fast notebook
Retraining takes ~50 min, too tight inside the 60-minute window. So `../1_MAIN_v6mlex/text_v6mlex_FINAL.ipynb` loads the
model files this pipeline saves (dataset `text-final-model-v6`) and only predicts (~2 min); its `submission.csv` is
submitted and kept here. This notebook is the deliverable that shows how that model is made; it is handed in, not run on the day.

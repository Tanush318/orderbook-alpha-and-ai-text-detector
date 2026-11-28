# v10: saved v8 models + an NB-SVM text model (built 23 Nov night)

Notebook: `notebooks/v10_nbsvm.ipynb` (CPU, ~25-35 min). Inputs: competition data + dataset `text-final-model-v8`
(file list in `models/v9/README.md`). Tested: reproduces v8 `mlex_tfCH30` exactly; writes valid NB-SVM blends.

## Why (laptop screen, `analysis/results/screen_v10.txt`, chat-only validation, base = m_lexical + chat TF-IDF w0.3 = 0.939)
| Idea | Mean | Note |
|---|---|---|
| + NB-SVM 0.15 | 0.944 (+0.005) | both splits up -> v10 |
| + NB-SVM 0.3 | 0.944 | split 1 down |
| stacking (TF-IDF score as LightGBM feature) | 0.942 (+0.003) | small, not built |
| + MLP 0.15 / 0.3 | 0.931 / 0.921 | worse |
| + DeBERTa 0.1-0.2 (split 1 overlap only) | +0.009 / +0.013 | not trusted: DeBERTa's validation was far above its LB (0.67) before |

NB-SVM = TF-IDF counts multiplied by their Naive-Bayes "machine vs human" log-ratio, then logistic regression; trained on
the same rows as v8's chat TF-IDF (all humans + 4 chat-model texts per human), reusing v8's TF-IDF vocabulary.

## Candidates
| File | Kaggle name |
|---|---|
| `submission_mlex_tfCH30_nb15.csv` (= `submission.csv`) | `v10_nb15` |
| `submission_mlex_tfCH_nb15.csv` | `v10_tf20_nb15` |
If one wins: the final-day notebook needs an NB-SVM option (not built yet; small).

## Results
- Kaggle run 23 Nov (7.7 min): `check: mlex_tfCH30 vs v8 file max |difference| 1.11e-16` (exact rebuild);
  NB-SVM trained on 103,650 texts in 409 s; rank agreement with mlex_tfCH30: nb15 0.9963, tf20_nb15 0.9992.
- Public LB: (not submitted yet)

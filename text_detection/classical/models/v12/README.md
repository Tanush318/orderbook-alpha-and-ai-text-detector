# v12: the 26-feature recipe + our own improvements (built 24 Nov)

Notebook: `notebooks/v12.ipynb` (CPU, ~70-90 min, trains from the raw data). Code: `src/trecipe.py`.
Starting point: v11 = our re-implementation of the distilled recipe's 0.96070 run.

## How the ideas were chosen (laptop, the recipe's own validation split)
Validation = news + mistral-chat + 15% of the source ids (250,723 texts, never trained on).
"Chat-only" = the same metric on validation humans + the 6 chat models (closest to the test).
Scripts: `analysis/screen_v12.py` (one idea at a time) and `analysis/screen_v12b.py` (combinations).

| | Validation | Chat-only | Test Spearman vs recipe |
|---|---|---|---|
| recipe (= v11 R0) | 0.9492 | 0.9817 | 1 |
| v11 balanced LightGBM | 0.9468 | 0.9797 | |
| **v12_main**: LightGBM 63 leaves / lr 0.03 + NB-SVM 0.10 | **0.9534** | **0.9865** | 0.983 |
| v12_all_ideas: + humans x2 + learned look-alike letters + 3 seeds, NB-SVM 0.15 | 0.9503 | 0.9866 | 0.978 |
| v12_chat: big LightGBM + chat-trained TF-IDF + NB-SVM 0.15 | 0.9230 | 0.9887 | 0.970 |
| big LightGBM, TF-IDF weight 0.3 (no NB-SVM) | 0.9562 | 0.9825 | 0.983 |

Single ideas, LightGBM alone (recipe 0.9143 / 0.9668): structure features 0.9177 / 0.9689 (but test Spearman 0.91 ->
not used), humans x2 0.9174 / 0.9681, learned letters 0.9164 / 0.9683, big 0.9162 / 0.9685, 3 seeds 0.9160 / 0.9679,
16 per human 0.9153 / 0.9657, balanced 0.9136 / 0.9651, 4 per human 0.9132 / 0.9637.
Combining the LightGBM ideas added almost nothing over "big" alone; NB-SVM is the biggest single gain.

## Candidates
| File | Kaggle name |
|---|---|
| `submission.csv` (= `submission_v12_main.csv`) | `v12_main` |
| `submission_v12_all_ideas.csv` | `v12_all_ideas` |
| `submission_v12_chat.csv` | `v12_chat` (risky: full validation -0.026) |
| `submission_R0.csv` | do not submit (= v11 recipe, check) |

## Checked
- `tests/test_text.py` dry run: 4 valid submissions, R0 equals the v11 recipe exactly, NB-SVM differs from TF-IDF.

## Results
- Kaggle run: (not run yet)
- Public LB: (not submitted yet)

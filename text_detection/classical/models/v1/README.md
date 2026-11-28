# v1 (`v1_submit`, public LB 0.77042, submitted 20 Nov)

Early version; reconstructed from `v1-submit.log` and the other tool's notes

## What v1 is
Notebook `04_blend.ipynb` (GPU), rank blend of two models trained earlier:
| Part | Model | Made by |
|---|---|---|
| 0.6 | DeBERTa-v3-small fine-tuned on the **split-1 training side** (news + mistral-chat held out), 2 epochs, best checkpoint by the grade on the early-stopping set | `03_deberta.ipynb`, `MODE = "validate"` (log `models/03_deberta/03_log.txt`) |
| 0.4 | Feature model A (49 style features + rarity, LightGBM, 413 trees), refit on all data | `02_features_lgbm.ipynb` (`models/02_features_lgbm/final_A_*`) |

The weights 0.6 / 0.4 were chosen on validation half 1 (0.9558) and judged on half 2 (**0.9641**); whole split-1
validation 0.9585. TF-IDF and model B got weight 0.

## Results
| Check | Result |
|---|---|
| Validation (split 1, 38,507 texts) | 0.9585; paraphrase TPR 0.74, insert_paragraphs humans flagged 21%, news (held-out domain) 0.92 |
| Public LB | **0.77042** |
| Size / parameters | 320.6 MB, 142.5M parameters (limits 800 MB, 200M) |
| Time | 3.7 min for the notebook (DeBERTa 36.7 s for 4,367 texts on a T4) |

## How to run
`04_blend.ipynb` on Kaggle, Accelerator GPU, inputs: competition data + the Output of `02_features_lgbm` + the Output
of the `03_deberta` validate run. Note: the current `04_blend` writes a different default blend (see v2); the
0.6 / 0.4 file is `submission_optimal.csv`.

# v2: `v2_deb_train` (public LB 0.67218) and `v2_submit` (public LB **0.78283**, current best), submitted 20 Nov

Early version; reconstructed from the other tool's notes
of both Kaggle notebook versions into this folder** (they are needed to rerun v2 and for v3's DeBERTa blends).

## What v2 is
| Submission | Model | Made by |
|---|---|---|
| `v2_deb_train` | DeBERTa-v3-small fine-tuned on **all** data (no domain or generator held out), 10% of training sources kept for choosing the checkpoint | `03_deberta.ipynb` with `MODE = "final"` (`PER_HUMAN` 6, `bs` 8 x `grad_accum` 2, lr 2e-5) |
| `v2_submit` | v1's rank blend, with this all-data DeBERTa in place of the split-1 one | `04_blend.ipynb` (Version 3 on Kaggle) |

Known issue found on 21 Nov: with `grad_accum = 2` the learning-rate schedule in `tdeberta.train` ran at half length
(warm-up twice as long, the rate never fell below about half). Fixed in `src/tdeberta.py`; the v2 DeBERTa was trained
before the fix. Not yet known whether `v2_submit` used 04's "optimal" (0.6 DeBERTa + 0.4 A) or "robust"
(0.50 / 0.25 A / 0.15 B / 0.10 TF-IDF) file: check the Kaggle version's log.

## Results
| Check | Result |
|---|---|
| DeBERTa alone, public LB | 0.67218 (its validate-mode twin scored 0.924 on our validation) |
| Blend, public LB | **0.78283** (+0.012 over v1: a DeBERTa that also saw news and mistral-chat) |
| Why the LB is far below validation | the test is written mostly by newer AI models + the blank-line artifact (analysis, 21 Nov) |

## How to run
1. `03_deberta.ipynb` with `MODE = "final"`, Accelerator GPU, Internet ON, input: competition data (~70 min).
2. `04_blend.ipynb`, Accelerator GPU, inputs: competition data + Output of `02_features_lgbm` + Output of step 1.

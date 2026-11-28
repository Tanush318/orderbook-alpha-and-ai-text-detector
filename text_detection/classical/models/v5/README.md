# v5 (check only): `v5_CH_tf` 0.89451, `v5_S_tf` 0.86659; v4 P_tf (0.91106) stays final

Notebook: `notebooks/v5_structure_chat.ipynb` (dry-run tested in `tests/test_text.py`, incl. "saved S model reproduces
its submission"). Goal: close the gap to the leaderboard leader (0.89; we are 2nd with v3 A 0.85832).

## Constrained rules
LightGBM + logistic regression on TF-IDF, trained only on `train.csv` + `train_adversarial.csv` (CH uses a subset of
those rows); nothing fitted on the test; ~30 MB, < 1M parameters.

## Why (laptop analysis 22 Nov, `analysis/structure_screen.py` -> `analysis/results/structure_screen.txt`)
- Structure patterns, share of texts: bullets human 0.6% / machine 8.1% / test 14.5%; numbered lines 0.5% / 8.9% / 8.8%;
  headings 0% / 1.6% / 13.2%; markdown bold 0.5% / 0.7% / 22.6%.
- But: each alone is weak in training (per-domain AUROC ~0.54), adding them changed validation by -0.019 / +0.002
  (noise), and v3 A already ranks the test's markdown texts high (mean rank 0.63-0.73 vs 0.50; they nearly all also
  contain blank lines). Expected effect of S: small (+0 to +0.01).
- The test reads like modern chat assistants; training mixes in old completion models (gpt2, gpt3, cohere, mistral,
  mpt) that write very differently. CH trains on humans vs the 6 chat models only. Untested idea: could go either way.

## Candidates (each exactly the 4,367 test ids)
| File | Kaggle name | Guess (not a measurement) |
|---|---|---|
| `submission_S_tf.csv` (= `submission.csv`) | `v5_S_tf` | 0.85-0.87 |
| `submission_CH_tf.csv` | `v5_CH_tf` | 0.82-0.90 (the bigger bet) |
| `submission_A_tf.csv` | do not submit (= v3 A) | ~0.858 |

## How to run
1. Kaggle: import `v5_structure_chat.ipynb`, Accelerator **None**, input: the competition data only. ~50 min.
2. Submit `submission_CH_tf.csv` as `v5_CH_tf` and `submission_S_tf.csv` as `v5_S_tf` (pick files in the submit dialog).
3. Download the whole Output into this folder; paste `v5_log.txt` + both scores.

## Results (22 Nov, Kaggle "v5_structure_chat" Version 1, 57.3 min; v4 P_tf stays FINAL)
| | A_tf (= v3 A) | S_tf | CH_tf |
|---|---|---|---|
| Validation split 1 (all) | 0.9215 | 0.9076 | 0.8717 |
| Validation, humans + chat models only | 0.9251 | 0.9133 | **0.9797** |
| Paraphrase TPR | 0.536 | 0.517 | **0.752** |
| Trees (refit) | 413 | 317 | 263 |
| **Public LB** | 0.85832 | **0.86659** (`v5_S_tf`) | **0.89451** (`v5_CH_tf`) |
Rank agreement on test: A vs S 0.947, A vs CH 0.934, S vs CH 0.879. Structure features: 3.4% of the gain.

What it means:
- **Chat-only training: +0.036 over A on the test.** The test's machine texts behave like the chat-model slice of
  validation (0.980 there vs 0.925 for A). Validation as a whole (0.872) hid this, because it is full of old
  completion-model texts that CH never learned.
- Structure features: +0.008 on the test (validation -0.014): small, as the laptop screen predicted.
- Neither beats v4 P_tf (0.91106). Untested combination: P + CH (two different fixes; could add up). Built only if
  another team passes 0.911.

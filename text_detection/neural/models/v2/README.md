# v2: v1's best (PCH) + language-model ("perplexity") features

**Notebook:** `text_detection/neural/notebooks/v2_pch_lm.ipynb` (built by `build_notebooks.py`; LM code in
`unconstrained/src/tlm.py`).

## What
| File | Kaggle name | Model |
|---|---|---|
| `submission.csv` (= `submission_PCH_LM_tf.csv`) | **`v2_PCH_LM_tf`** | v1_PCH_tf's 39 features + 9 GPT-2 features, LightGBM on humans + 6 chat models, rank-blended 0.8 / 0.2 with TF-IDF + LR |
| `submission_PCH_tf.csv` | (do not submit) | v1_PCH_tf rebuilt (must equal v1; check line in the log) |

**The 9 LM features** (GPT-2, 124M parameters, reads the cleaned text, first 256 tokens): mean / spread / 10th and 90th
percentile of the log-probability of each real token, mean entropy, mean log-rank, share of first guesses, share in
the top 10, and the Fast-DetectGPT number. `tlm.py` explains each in simple words.

**Why:** machine text is usually very predictable for another language model, whoever wrote it. So these features
may carry over to the test's newer chat models better than wording features do.

**Rules:** GPT-2 only makes features; our LightGBM gives the score (competition description own example). Trained only on the two
training files, nothing fitted on the test. Size: GPT-2 124M + ours ~1M parameters, ~250 MB fp16 (limit 1B / 2 GB).

## How to run (Kaggle)
1. New notebook -> File -> Import Notebook -> `v2_pch_lm.ipynb`.
2. Add Input: the Text **Unconstrained** competition data. Optional: v1's notebook Output (adds a check line
   "Spearman vs v1 submission_PCH_tf.csv", should be 1.000000).
3. Settings: Accelerator **GPU T4 x2** (P100 also works, a bit slower), **Internet ON** (GPT-2 is downloaded).
   Save Version -> Save & Run All (~60-90 min).
4. Submit on the Unconstrained page: `submission.csv` -> **`v2_PCH_LM_tf`**.
5. Download the Output into this folder (`v2_log.txt` is the important one) and report the public score.

**What to look at in the log:** the validation table (PCH_tf vs PCH_LM_tf, mainly **chat_only_val** and
paraphrase_tpr), the LM features' share of the gain, each LM feature's AUROC, the LM speed line.

## Local check (done 22 Nov)
`tests/test_lm.py` (torch venv) with a tiny random GPT-2 on fake data: LM features batched == one at a time, mean
log-prob == the model's own loss, 2 GPUs == 1; v2 runs end to end, valid files with exactly the test ids; its PCH_tf
== v1's PCH_tf; the saved PCH_LM model + saved test LM features reproduce `submission.csv`.

## Results
**Kaggle run (22 Nov, GPU T4 x2, 60.0 min)**: features + cleaning 666 s; GPT-2 read 292,498 texts in 26.4 min
(185 texts/s on two T4s; 44 texts with no tokens -> missing values, LightGBM handles them); LightGBM + refit ~22 min.
Output (unzipped from `results.zip`): `v2_log.txt`, the 3 submission files, models, `v2_test_lm.csv`.

Validation (split 1, all humans + 8 machine texts per human = 49,509 texts; the same rows for every model):
| Model | Split 1 TPR@5%FPR | AUROC | chat_only_val | paraphrase_tpr | Trees (val / final) | Public LB |
|---|---|---|---|---|---|---|
| `PCH_tf` (= v1_PCH_tf) | 0.8444 | 0.9336 | 0.9688 | 0.6115 | 281 / 310 | 0.91830 (v1) |
| **`PCH_LM_tf`** | **0.9135** | **0.9746** | **0.9896** | **0.8288** | 364 / 401 | **0.92140** |
| `LM_tf` (GPT-2 features alone, diagnostic) | 0.8247 | 0.9524 | 0.8580 | 0.7467 | 461 | - |

- **Public LB `v2_PCH_LM_tf` = 0.92140** (+0.0031 over v1_PCH_tf), the new best. Every validation number rose a lot
  (chat-only +0.021, paraphrase +0.217), the LB less: the public test's machine texts are newer models than any we
  can validate on.
- LM features = 23.6% of the model's gain; `lm_fdg` (Fast-DetectGPT) is the 2nd most used feature (0.182, after
  `para_pw` 0.415).
- Each LM feature alone (AUROC; below 0.5 = higher means more human): fdg 0.785, logp_p10 0.797, logp_mean 0.756,
  top10 0.754, top1 0.718, logp_p90 0.602; logp_std 0.192 (= 0.808 reversed), logrank 0.231 (0.769), entropy 0.345.
  So machine text: higher log-probability, less spread, lower rank, lower entropy, as expected.
- Check vs v1's `submission_PCH_tf.csv`: Spearman 0.999999 (tiny float differences from a different machine).
- Rank agreement PCH_tf vs PCH_LM_tf on test: 0.921.
- Size: our models 31.6 MB / 664,702 parameters + GPT-2 124,439,808 (~249 MB fp16) = 125M (limit 1B / 2 GB).
- Harmless warning in the log: "sequence length 2090 > 1024": the tokenizer sees the whole first 2,000 characters
  before we cut to 256 tokens; the model never gets more than 256.

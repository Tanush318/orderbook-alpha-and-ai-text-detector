# v1: bank Text Constrained's final model + probe "P + chat-only"

**Notebook:** `text_detection/neural/notebooks/v1_bank_pch.ipynb` (built by `build_notebooks.py`).

## What
| File | Kaggle name | Model |
|---|---|---|
| `submission.csv` (= `submission_P_tf.csv`) | `v1_P_tf` | v4 P_tf recipe: 35 style + 4 rarity features (no length / sentences / case / repetition groups), LightGBM, rank-blended 0.8 / 0.2 with TF-IDF + logistic regression; all humans + 8 machine texts per human |
| `submission_PCH_tf.csv` | `v1_PCH_tf` | same features, but the machine side uses only the 6 chat models (chatgpt, gpt4, llama-chat, mistral-chat, cohere-chat, mpt-chat) |

**Why:** `v1_P_tf` banks a known-good score (Constrained public LB 0.91106) on this leaderboard; if it gets the same
number, the test and metric are the same as in Constrained. `v1_PCH_tf` tests whether the two Constrained wins add up
(pruning +0.053, chat-only training +0.036; never tried together).

**Rules:** classical models, trained only on the two training files, nothing fitted on the test; ~1-60 MB (limit 2 GB).

## How to run (Kaggle)
1. New notebook -> File -> Import Notebook -> `v1_bank_pch.ipynb`.
2. Join the Text Unconstrained competition first (button on its page). Add Input: its own data if the Data tab has
   files, otherwise the Text Constrained competition data (the competition description lists one dataset for both). Only ONE copy. Optional: the Constrained `v4_probes` Output
   (adds a check line "Spearman vs Constrained v4 submission_P_tf.csv", should be ~1.0).
3. Settings: Accelerator **None**. Save Version -> Save & Run All (~40-50 min).
4. Submit on the **Unconstrained** competition page -> Submit Predictions: pick this notebook's Output file if the
   dialog offers it; otherwise download it from the notebook's Output and upload it **unchanged** (it is still the
   Kaggle notebook's own file, trained from raw data). `submission.csv` -> `v1_P_tf`; `submission_PCH_tf.csv` ->
   `v1_PCH_tf`. **Check the file name** (the Output also has `.py`, `.pkl`, `.json` files).
5. Download the whole Output into this folder and report both public scores.

## Local check (done 22 Nov)
Dry run on fake data passed: valid files with exactly the test-file ids; **v1 P_tf == Constrained v4 P_tf** on the same
data (identical scores); saved models reproduce both files.

## Results
**Kaggle run (22 Nov, CPU, 51 min)** on the Unconstrained competition's OWN data
(`/kaggle/input/competitions/robust-detection-of-machine-generated-text-unconstrained/`; test_public 4,367 texts,
sample_submission 14,552 ids). Train 725,550 texts, features + cleaning 794 s, 33 look-alike characters.

| Model | Split 1 TPR@5%FPR | AUROC | chat_only_val | paraphrase_tpr | Trees (val / final) | Public LB |
|---|---|---|---|---|---|---|
| `v1_P_tf` | **0.9482** | 0.9860 | 0.9582 | 0.5796 | 353 / 389 | 0.91106 |
| `v1_PCH_tf` | 0.8479 | 0.9363 | **0.9705** | **0.6284** | 281 / 310 | **0.91830** (best) |

- Public LB (22 Nov): `v1_P_tf` 0.91106 = exactly the Constrained score (same test, same metric); `v1_PCH_tf`
  **0.91830** (+0.0072), 1st on the Text Unconstrained LB (top before: 0.90486). The chat-only slice predicted the
  winner; split 1 pointed the wrong way. Kaggle: up to 2 final picks (auto-picks the best if fewer are selected).

- **Spearman vs Constrained v4 `submission_P_tf.csv` = 1.000000**: v1_P_tf is exactly the Constrained final, retrained
  from raw data on this competition's files (so the Unconstrained public test = the Constrained public test).
- Rank agreement P_tf vs PCH_tf on the test: 0.939 (different enough that the LB can separate them).
- Both use the same number of training rows (all humans + 8 machine texts per human); PCH just draws the machine
  texts only from the 6 chat models.
- Why PCH is lower on split 1 but higher on chat_only: split 1's held-out machine texts include the old generators
  (GPT-2, GPT-3, MPT, Mistral base ...) that PCH never saw; on chat models only (which look like the test) PCH is better,
  and it also catches more paraphrased texts.

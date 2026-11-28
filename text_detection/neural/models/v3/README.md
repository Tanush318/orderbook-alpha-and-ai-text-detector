# v3: v2 + features from a second, modern language model (Qwen2.5-0.5B) + final-day mode

**Notebook:** `text_detection/neural/notebooks/v3_pch_lm2.ipynb` (built by `build_notebooks.py`; LM code
`unconstrained/src/tlm.py`).

## What
| File | Kaggle name | Model |
|---|---|---|
| `submission.csv` (= `submission_PCH_LM2_tf.csv`) | **`v3_PCH_LM2_tf`** | v2's features (PCH + 9 GPT-2) + the same 9 features from Qwen2.5-0.5B |
| `submission_PCH_QW_tf.csv` | `v3_PCH_QW_tf` (only if validation favours it) | PCH + the 9 Qwen features (no GPT-2) |
| `submission_PCH_LM_tf.csv` | (do not submit) | v2 rebuilt: must equal v2's file (check line) |

**Why:** v2's GPT-2 features gave validation +0.02 chat-only and +0.22 on paraphrased texts, but only +0.003 on the
public LB. GPT-2 is from 2019; the test is written by newer chat assistants. Qwen2.5-0.5B (2024) has seen that kind
of text, so "how predictable is this text for Qwen" should separate modern AI text from human text better.

**Size:** GPT-2 124M + Qwen 494M + ours ~1M = ~620M parameters, ~1.24 GB in fp16 (limit 1B / 2 GB; margin 800M / 1.6 GB).
**Precision check:** some Qwen versions overflow in fp16; the notebook compares fp16 with fp32 on 64 texts and uses
fp32 if they disagree (log line `fp16 vs fp32`). fp32 would be ~3x slower.

## How to run (Kaggle)
1. New notebook -> File -> Import Notebook -> `v3_pch_lm2.ipynb`.
2. Add Input: the Text **Unconstrained** competition data. Optional: v2's Output (check line, should be ~1.0).
3. Settings: **GPU T4 x2**, **Internet ON**. Save & Run All. Expected **~2.5-3 h** (GPT-2 ~26 min as in v2; Qwen
   ~4x slower, ~1.5-2 h). Kaggle's limit is 12 h.
4. Submit on the Unconstrained page: `submission.csv` -> **`v3_PCH_LM2_tf`**. If the log's validation says PCH_QW is
   clearly better on chat_only_val, also submit `submission_PCH_QW_tf.csv` -> `v3_PCH_QW_tf`.
5. Download the Output into this folder; send the score + `v3_full_log.txt`.
6. **Then (me):** copy the log line `V3_FINAL_ROUNDS = {...}` into `build_notebooks.py`, rebuild. That turns on
   the **final-day mode** (`TEXT_MODE` / `MODE = "final"`): no validation, the LMs read only the ~186k final training
   texts + the test, ~1.5-2 h.

## Local check (done 22 Nov)
`tests/test_lm.py` (torch venv), two tiny random GPT-2s standing in for GPT-2 and Qwen, fake data: v3 full mode runs,
valid files with exactly the test ids, its PCH_LM_tf == v2's file; final mode with the full run's tree counts gives
the same test LM features (within 0.001) and files that agree at Spearman 0.977-0.993. Not bit-identical: the LM's
numbers shift by ~1e-6 when other texts share its batch, and on 300 fake texts that can move a tree split. On real
data (186k training rows) this is noise.

## Results
(to fill in: log numbers, public LB)

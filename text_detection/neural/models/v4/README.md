# v4: v2 (GPT-2 features) + Text Constrained's two leaderboard wins

**Notebook:** `text_detection/neural/notebooks/v4_lm_constrained_wins.ipynb` (built by `build_notebooks.py` from v2's
tested cells; dry run: its `PCH_LM_tf` equals v2's file exactly).

## Why (Text Constrained, 23 Nov, read-only from `text_detection/classical/`)
- **TF-IDF trained on humans + the 6 chat models** instead of all 11 generators: Constrained `v6_PCH_tfCH` 0.92657
  (vs ~0.918 for PCH with the old TF-IDF).
- **Drop the lexical group** (`ttr200`, `hapax200`, `stop_share`, `pronoun_i_share`, `pronoun_you_share`):
  Constrained `v6_PCH_m_lexical` **0.92864**. It is the most "shifted" group still in the model: the test's newer
  models use a richer vocabulary than anything in training. Validation called it harmful (-0.042); the LB said +.
- Our v2 (PCH + GPT-2, 0.92140) has neither. Constrained's best (0.92864) is above us, so v4 adds both on top of GPT-2.

## Candidates (each exactly the test ids)
| File | Kaggle name | What |
|---|---|---|
| `submission.csv` = `submission_PCHm_LM_tfCH.csv` | **`v4_PCHm_LM_tfCH`** | v2 - lexical + chat TF-IDF (weight 0.2): MAIN, both changes LB-proven |
| `submission_PCHLm_LM_tfCH.csv` | `v4_PCHLm_LM_tfCH` | MAIN + 8 paragraph-layout features (Constrained v7 idea, not on the LB yet) |
| `submission_PCHm_LM_tfCH35.csv` | `v4_PCHm_LM_tfCH35` | MAIN with TF-IDF weight 0.35 |
| `submission_PCH_LM_tfCH.csv` | `v4_PCH_LM_tfCH` | v2 + chat TF-IDF only |
| `submission_PCH_LM_tf.csv` | do not submit | v2 rebuilt (check line) |

## How to run (Kaggle)
Import the notebook; Add Input: Text **Unconstrained** data (optional: v2's Output -> check line Spearman ~1.0);
GPU T4 x2, Internet ON; Save & Run All (~90 min). Submit `submission.csv` as `v4_PCHm_LM_tfCH` first, then the others in
table order as daily submissions allow. Save the Output here; send scores + `v4_log.txt`.

## Results
**Kaggle run (23 Nov, GPU T4 x2, 79.6 min)**: features 797 s; GPT-2 292,498 texts in 26.4 min; check vs v2's
`submission_PCH_LM_tf.csv`: **Spearman 1.000000** (v2 reproduced). Size 59.9 MB / 1.3M parameters + GPT-2 124M = 126M.

| Candidate | Split 1 | AUROC | chat_only_val | paraphrase | Rank agreement with v2 (test) | Public LB |
|---|---|---|---|---|---|---|
| `PCH_LM_tf` (= v2) | 0.9135 | 0.9746 | 0.9896 | 0.8288 | 1.000 | 0.92140 (v2) |
| `PCH_LM_tfCH` | 0.9090 | 0.9732 | **0.9937** | 0.8316 | 0.995 | 0.92037 |
| **`PCHm_LM_tfCH`** (submission.csv) | 0.8812 | 0.9603 | 0.9832 | 0.7612 | 0.969 | 0.91726 |
| `PCHm_LM_tfCH35` | 0.8701 | 0.9618 | 0.9843 | 0.7502 | 0.965 | **0.87590** |
| `PCHLm_LM_tfCH` | 0.9102 | 0.9723 | 0.9919 | 0.8316 | 0.941 | **0.92140** (= v2) |

- Trees: PCH_LM 364 -> 401, PCHm_LM 356 -> 392, PCHLm_LM 248 -> 273. GPT-2's share of PCHm_LM's gain 0.270 (lm_fdg 0.207).
- Validation: chat TF-IDF helps (+0.004 chat-only); dropping lexical hurts here (-0.010 chat-only, -0.07 paraphrase),
  exactly as in Text Constrained, where the LB then said the opposite. Paragraph features win back most of it.

**Public LB (23 Nov): no candidate beats v2 (0.92140).** PCHLm_LM_tfCH ties it (0.92140), chat TF-IDF alone 0.92037
(-0.001), - lexical 0.91726 (-0.004), and TF-IDF weight 0.35 instead of 0.2 **0.87590 (-0.041)**.
- Text Constrained's wins do NOT carry over on top of GPT-2: dropping lexical helped them (+0.010 without GPT-2) but
  hurts us with GPT-2 (the GPT-2 features and the lexical ones seem to work together).
- The big signal: more TF-IDF weight is much worse on the test. With GPT-2 the LightGBM part is stronger, and the
  TF-IDF part (word patterns of the 2023 training generators) transfers badly -> next: try LESS TF-IDF (0.1, 0).

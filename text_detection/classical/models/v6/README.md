# v6: P + chat-model training (PCH) and probes around it; `v6_PCH_tfCH` = public LB **0.92657** (best, FINAL MAIN)
Submissions 23 Nov (5 per day): PCH_tfCH, PCH_m_lexical, PCH_m_punct (PCH_tf skipped: its recipe is already measured).

Notebook: `notebooks/v6_pch.ipynb` (dry-run tested in `tests/test_text.py`: its `P_tf` equals v4's `submission_P_tf.csv`
exactly; a model without rarity features saves and reloads for final-day use).
Why: hardik1234 passed us on the public LB (0.93795 vs our 0.91106, 23 Nov morning).

## Constrained rules
LightGBM + logistic regression on TF-IDF, trained only on `train.csv` + `train_adversarial.csv` (CH = humans + the 6 chat
models, a subset of those rows); nothing fitted on the test; ~30-60 MB for all candidates' files.

## Candidates (each exactly the 4,367 test ids)
| File | Kaggle name | Question | Laptop tuning (chat-only val, 2 splits) |
|---|---|---|---|
| `submission_PCH_tf.csv` (= `submission.csv`) | `v6_PCH_tf` | P + CH; the Unconstrained chat measured this recipe at **0.91830** | 0.9355 (base) |
| `submission_PCH_m_punct_tf.csv` | `v6_PCH_m_punct` | drop the punctuation group too | +0.008 (mixed: -0.012 / +0.028) |
| `submission_PCHS_tf.csv` | `v6_PCHS_tf` | + structure features | +0.001 |
| `submission_PCH_tfCH.csv` | `v6_PCH_tfCH` | TF-IDF also trained on chat models only | +0.005 at weight 0.2, **+0.011 at 0.3-0.4** (both splits up): promising |
| `submission_PCH_m_words_tf.csv` | `v6_PCH_m_words` | drop the words group | -0.007 (both splits down): low priority |
| `submission_PCH_m_lexical_tf.csv` | `v6_PCH_m_lexical` | drop lexical | laptop -0.042, BUT lexical is the most test-shifted group still kept (like the groups whose removal gave +0.053): worth one LB probe |
| `submission_PCH_m_rarity_tf.csv` | | drop rarity | skip |
| `submission_P_tf.csv` | do not submit (= v4 P) | reproducibility check | |
Laptop caveat: it ranked "all groups + CH" above PCH, but the LB said the opposite (v5 CH 0.895 < PCH 0.918), so the
leaderboard decides; the v6 log also ranks the candidates by chat-only validation on the full data.

## How to run
1. Kaggle: import `v6_pch.ipynb`, Accelerator **None**, input: the competition data only (optionally a dataset with
   `submission_P_tf.csv` for the reproducibility line). ~80-90 min.
2. Submit, in this order (pick the file in the submit dialog): `submission_PCH_tf.csv`, `submission_PCH_tfCH.csv`
   (laptop tuning: chat-trained TF-IDF is the one clear gain), then `submission_PCH_m_punct_tf.csv`, `submission_PCHS_tf.csv`
   if the daily limit allows.
3. Download the whole Output into this folder; paste `v6_log.txt` + the scores. The winner goes into the final-day package.

## Results (23 Nov, Kaggle "version6", 101 min; Output unpacked in this folder, log `version6.log`)
| Candidate | Chat-only val | All val | Paraphrase TPR | Rank agreement with PCH_tf on test | Public LB |
|---|---|---|---|---|---|
| **PCH_tfCH** | **0.9845** | 0.8401 | 0.676 | 0.995 | **0.92657 (best; new final-day MAIN)** |
| PCH_tf | 0.9705 | 0.8479 | 0.628 | 1.000 | not submitted (same recipe 0.91830 in Text Unconstrained) |
| PCH_m_words | 0.9696 | 0.8521 | 0.622 | 0.972 | |
| PCHS | 0.9669 | 0.8421 | 0.627 | 0.948 | |
| PCH_m_punct | 0.9665 | 0.8494 | 0.592 | 0.906 | 0.89555 (punctuation must stay) |
| PCH_m_rarity | 0.9645 | 0.8327 | 0.613 | 0.970 | |
| P_tf (= v4) | 0.9582 | 0.9482 | 0.580 | 0.939 | 0.91106 (v4) |
| **PCH_m_lexical** | 0.9548 | 0.8123 | 0.558 | 0.953 | **0.92864 (best)**: validation said worst, the shift rule said drop it, the LB agrees with the shift rule |
- `Spearman P_tf vs v4 submission_P_tf.csv: 1.0`: v6 reproduces v4 exactly.
- Chat-trained TF-IDF: +0.014 on chat-only validation (laptop said +0.011): confirmed direction.
- Final trees: P 389, PCH 310, m_words 389, m_punct 269, m_lexical 475, m_rarity 344, PCHS 261. Saved models 72.9 MB (all candidates).

# v8: combine the confirmed wins on top of v6 PCH_m_lexical (built 23 Nov, run now, submit 24 Nov)

Notebook: `notebooks/v8_combine.ipynb` (from v6's tested code via `_from_v6` in `build_notebooks.py`; dry-run test:
its reference candidates equal v4 P_tf, v6 PCH_m_lexical and v6 PCH_tfCH exactly; ENS = rank average).

## Constrained rules
Same hand-made features, LightGBM + logistic regression on TF-IDF, trained only on `train.csv` + `train_adversarial.csv`
(chat models = a subset of those rows); nothing fitted on the test.

## Why
- Confirmed on the public LB: chat-only training (v5, v6), chat-trained TF-IDF (+0.0155), dropping the most test-shifted
  groups (v4 +0.053, lexical +0.002). Not confirmed: paragraph features (v7 -0.035), dropping a stable group (punct -0.03).
- Feature shift of the final model (`analysis`, 23 Nov, descriptive): no remaining group is strongly shifted (all
  <= 0.08), but `colon_pw` 0.123, `comma_pw` 0.119, `short_word_share` 0.112 are as shifted as the dropped groups.

## Candidates (each exactly the 4,367 test ids)
| File | Kaggle name | What | Final-day ready? |
|---|---|---|---|
| `submission_mlex_tfCH.csv` (= `submission.csv`) | `v8_mlex_tfCH` | m_lexical LightGBM + chat-trained TF-IDF (0.2) | yes (PREFIX `v8_MLEX`, `v8_tfidf_chat.pkl`) |
| `submission_ENS.csv` | `v8_ENS` | rank average of m_lexical (0.92864) and PCH_tfCH (0.92657) | needs a 2-model final-day notebook (to build if it wins) |
| `submission_mlex_m3_tfCH.csv` | `v8_mlex_m3` | mlex_tfCH without colon / comma / short-word features | yes (PREFIX `v8_MLEX_M3`) |
| `submission_mlex_tfCH30.csv` | `v8_mlex_tfCH30` | mlex_tfCH, TF-IDF weight 0.3 | yes (TFIDF_W 0.3) |
| references | do not submit | `PCH_m_lexical_tf` (= v6 best), `PCH_tfCH`, `P_tf` | |

## How to run
1. Kaggle: import `v8_combine.ipynb`, Accelerator **None**, input: the competition data (+ optionally
   `text-final-model-v2` for the v4 check line). ~100 min.
2. On 24 Nov (5 submissions; keep 2 free on 25 Nov): submit `mlex_tfCH`, `ENS`, `mlex_m3_tfCH`, `mlex_tfCH30`.
3. Download the whole Output into this folder; paste `v8_log.txt` + scores. A winner above 0.92864 becomes the final-day MAIN.

## Results (23 Nov, Kaggle "v8_combine", 86.8 min; log `v8-combine.log`)
| Candidate | Chat-only val | All val | Paraphrase TPR | Rank agreement with PCH_m_lexical on test | Public LB |
|---|---|---|---|---|---|
| PCH_tfCH (ref, = v6) | 0.9845 | 0.8401 | 0.676 | 0.945 | 0.92657 (v6) |
| mlex_tfCH30 | 0.9766 | 0.8074 | 0.624 | 0.991 | (24 Nov) |
| ENS | 0.9755 | 0.8371 | 0.624 | 0.986 | (24 Nov) |
| mlex_tfCH | 0.9729 | 0.8029 | 0.596 | 0.996 | (24 Nov) |
| mlex_m3_tfCH | 0.9700 | 0.8027 | 0.569 | 0.942 | (24 Nov) |
| P_tf (ref, = v4) | 0.9582 | 0.9482 | 0.580 | 0.937 | 0.91106 (v4) |
| PCH_m_lexical_tf (ref, = v6 best) | 0.9548 | 0.8123 | 0.558 | 1.000 | 0.92864 (v6) |
- Reproducibility: `Spearman P_tf vs v4 submission_P_tf.csv: 1.0`; MLEX refit 475 trees = v6's m_lexical.
- Chat-trained TF-IDF on top of m_lexical: +0.018 (w 0.2) / +0.022 (w 0.3) on chat-only validation. Saved models 64.1 MB.
- Submit order 24 Nov: mlex_tfCH, mlex_tfCH30, ENS, mlex_m3_tfCH (1 spare; 25 Nov has its own 2 for the final runs).

# Text Constrained: final package (the version we submit at the end)

**This is insurance, not the end:** it names the best version we have *right now* plus a rehearsed way to run it on
the final day, so a good submission is always ready. Work continues (v4, v5, ...); this README is updated whenever a
version beats it. (22 Nov: we are 2nd, the leader has 0.89.)
**This README always names the current best version.** Update it only when a new version beats it on the public
leaderboard. The public score is the grade metric itself (TPR at 5% FPR, shown on 22 Nov) on 30% of the test, from the
same mix as the graded 70%: our best guide. Our own validation is NOT, because the test is written by newer AI models.

## 23 Nov (afternoon): CURRENT BEST = v6 PCH_m_lexical (`v6_PCH_m_lexical`, public LB 0.92864) = final-day MAIN
PCH without the lexical group (LightGBM on humans + chat models, TF-IDF on all generators). BACKUP = v6 PCH_tfCH
(0.92657). One Kaggle dataset `text-final-model-v6` (11 files) holds both. Folder + step-by-step:
`final_day_submission/text_constrained/`. v7 (paragraph features + chat TF-IDF 0.35) scored lower (0.893 / 0.889).

## 23 Nov (morning): v6 PCH_tfCH (`v6_PCH_tfCH`, public LB 0.92657)
Pruned features (as v4 P) + LightGBM trained on humans + the 6 chat models + TF-IDF also trained on humans + chat
models (rank blend 0.2). Files: `models/v6/` (`v6_PCH_*`, `v6_tfidf_chat.pkl`, `homoglyph_map.json`,
`submission_PCH_tfCH.csv`). **Final-day notebooks and step-by-step: `final_day_submission/text_constrained/`**
(MAIN v6 PCH, dataset `text-final-model-v6` to upload; BACKUP v4 P, dataset `text-final-model-v2`). Tested: saved
files reproduce `submission_PCH_tfCH.csv` exactly. (Why we kept going: hardik1234 passed 0.911 with 0.93795.)
The sections below describe the earlier v4 P setup (now the backup).

## (Earlier, 22 Nov): v4 P_tf is the FINAL version. v5 only runs as a check; we change course only if another
## team goes above 0.911 on the public leaderboard.

## Current best = FINAL: v4 P_tf (`v4_P_tf`, public LB **0.91106**; Kaggle notebook "v4_probes" Version 1, file `submission_P_tf.csv`)
Pruned feature model P (layout, words, lexical, punct + rarity groups; no length / sentences / case / repetition),
LightGBM, + TF-IDF rank blend 0.2. Files (once the v4 Output is downloaded into `models/v4/`): `v4_P_info.json`,
`v4_P_lgb.txt`, `v4_P_rarity.pkl`, `v4_tfidf.pkl`, `homoglyph_map.json`, `submission_P_tf.csv`.
**TO DO for the final day:**
1. Download the v4 Output into `models/v4/`.
2. Kaggle dataset `text-final-model` -> New Version: upload those 6 files (keep the v3 files too, as fallback).
3. Re-import `notebooks/final_predict.ipynb` (it now defaults to `PREFIX = "v4_P"`, `TFIDF_FILE = "v4_tfidf.pkl"`,
   `CHECK_FILE = "submission_P_tf.csv"`; tested: reproduces `submission_P_tf.csv` exactly, CRLF-safe), attach the
   competition data + the new dataset version, run. The log must show
   `check vs submission_P_tf.csv on 4,367 shared texts: Spearman 1.000000`.
Until that rehearsal passes, the rehearsed v3 A setup below stays the fallback (set the three settings back to
`final05_A` / `final05_tfidf.pkl` / `submission_A.csv`).
**DONE 22 Nov: v4 P rehearsal PASSED** (Kaggle notebook "v4_probes_rehearsal", dataset **`text-final-model-v2`** with
the 6 v4 files; log `models/final_predict_rehearsal/final_log_v4P.txt`): `v4_P (389 trees, 35 features)`,
Spearman 1.000000 vs `submission_P_tf.csv`, **0.572 s per 100 texts**, 0.4 min in total.
**Kaggle selections (22 Nov): `v4_P_tf` (0.91106) + `v5_CH_tf` (0.89451).**

## FINAL DAY: use `final_day_submission/text_constrained/` (22 Nov)
Ready-made notebooks with the settings filled in: `1_MAIN_v4P/text_v4P_FINAL.ipynb` (+ its dataset files) and
`2_BACKUP_v5CH/text_v5CH_FINAL.ipynb` (dataset `text-final-model-ch` still to make from the v5 Output). Step-by-step:
that folder's `README.md`. Both stop at once with a clear message if the wrong model dataset is attached.

## FINAL DAY, short version (older; the folder above replaces it)
1. Open the Kaggle notebook "v4_probes_rehearsal" (= `final_predict`, PREFIX v4_P). Inputs: the competition data
   (now with the full test) + `text-final-model-v2`. Accelerator None. Save & Run All (~2 min).
2. Log: `test file: ... (N texts)` with N = the full test (14,552 expected) and `covered by submission.csv: 1.000`.
3. Submit its `submission.csv` (name it e.g. `final_v4_P`).
4. **Submissions page: RE-SELECT.** The 22 Nov selections only contain the 4,367 public texts, not the graded
   private 70%. Tick the new full-test submission, untick an old public-only one.
5. Optional second full-test pick (CH): download the v5 Output, add `v5_CH_info.json`, `v5_CH_lgb.txt`,
   `v5_CH_rarity.pkl`, `v5_tfidf.pkl`, `submission_CH_tf.csv` to the dataset, set PREFIX `v5_CH`, TFIDF_FILE
   `v5_tfidf.pkl`, CHECK_FILE `submission_CH_tf.csv`, rehearse, and on the day run + select it as the second pick.

## Previous best (still the rehearsed fallback): v3 A (`v3_submit_A`, public LB 0.85832; file `submission_A.csv`)
Feature model A (49 hand-crafted style features + 4 word-rarity features, LightGBM 413 trees, all humans + 8 machines
per human) rank-blended with TF-IDF + logistic regression (weight 0.2). Both trained from the raw data inside the
notebook (CPU, 35.5 min). **No DeBERTa.** Files: `models/v3/` (`final05_A_*`, `final05_tfidf.pkl`), 28.5 MB, ~640k parameters.
Details: `models/v3/README.md`. **Select `v3_submit_A` as one of the 2 final submissions on Kaggle.**

## Final day (assumed from the course timeline: full test released 25 Nov, Constrained due within 1 hour)
`sample_submission.csv` lists 14,552 ids; only 4,367 have text now. Notebook: **`notebooks/final_predict.ipynb`**
(no training; loads the saved model files; picks the LARGEST test file attached, so the full test wins over the
public one; ~3-5 min on CPU).
**Before the day (do once):**
1. Make a Kaggle dataset `text-final-model` from `models/v3/`: `final05_A_info.json`, `final05_A_lgb.txt`,
   `final05_A_rarity.pkl`, `final05_tfidf.pkl`, `submission_A.csv` (+ `homoglyph_map.json` once v4 has made one).
2. Rehearsal: import `final_predict.ipynb`, attach the competition data + `text-final-model`, run. The log must show
   `check vs submission_A.csv on 4,367 shared texts: Spearman 1.000000` (tested on the laptop with the real v3 files:
   identical to `submission_A.csv`, max difference 1e-16). Submitting it is not needed.
   **DONE 22 Nov: rehearsal passed** (log `models/final_predict_rehearsal/final_log.txt`): Spearman 1.000000, 4,367 rows,
   prediction 27 s = **0.615 s per 100 texts** on a Kaggle CPU, 1.0 min in total. Keep that Kaggle notebook for the day.
**On the day:**
3. Open the rehearsed notebook, attach the NEW competition data (full test) + `text-final-model`, Save & Run All.
4. Check the log: `test file: ... (N texts)` with N = the full test size (14,552 expected), and
   `sample_submission ids ... covered by submission.csv: 1.000` (0.300 in the rehearsal = only the public texts).
   Expected time ~2-3 min for 14,552 texts. Submit `submission.csv`.
If `final_predict` fails for any reason: run `v3_layout_ab.ipynb` with the new data (35-40 min, retrains everything)
and submit `submission_A.csv` from its Output (its `submission.csv` is variant C!).
If a v4 candidate beats v3 A, change `PREFIX` / `TFIDF_FILE` / `TFIDF_W` in `final_predict` and the dataset files.

## History
| Date | Version | Public LB |
|---|---|---|
| 20 Nov | v1: 0.6 DeBERTa (split-1) + 0.4 features A | 0.77042 |
| 20 Nov | v2: same blend, all-data DeBERTa | 0.78283 |
| 22 Nov | v3 A: features A + TF-IDF, no DeBERTa | 0.85832 |
| 22 Nov | v4 P_tf: pruned features + TF-IDF | 0.91106 |
| 23 Nov | v6 PCH_tfCH: pruned features, LightGBM + TF-IDF trained on humans + chat models | 0.92657 |
| 23 Nov | v6 PCH_m_lexical: + lexical group dropped (TF-IDF on all generators) | **0.92864** |

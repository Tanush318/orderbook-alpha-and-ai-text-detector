# v9: higher TF-IDF weight on the saved v8 models (built 23 Nov, no retraining)

Notebooks: `notebooks/v9_mlex_tfCH40.ipynb`, `v9_mlex_tfCH50.ipynb` (+ `v9_mlex_tfCH30.ipynb` = reproduces v8 mlex_tfCH30).
They are the final-day notebook with other settings: they LOAD the v8 models (trained from the raw data in the Kaggle
notebook `v8_combine`) and only predict (~2 min). Same model as v8 mlex_tfCH, only the mixing weight of TF-IDF changes.

## Why
Laptop screen (`analysis/screen_v9.py` -> `analysis/results/screen_v9.txt`, chat-only validation, 2 splits, base 0.928):
TF-IDF weight 0.3 -> 0.939 (+0.011), **0.4 -> 0.944 (+0.015)**, both splits up. TF-IDF changes are the kind this check has
predicted correctly on the LB (2/2). Everything else screened gave no gain: TF-IDF C/length/vocabulary/more machines
(+-0.003), char-only (-0.004), per-domain rank blending (-0.016; -0.002 even with the true domains), 5-seed averaging (0.000).

## Checked
- Real v8 files: weight 0.2 / 0.3 reproduce `submission_mlex_tfCH.csv` / `submission_mlex_tfCH30.csv` exactly (1e-16).
- Weight 0.4 / 0.5 rank the test like weight 0.3 at Spearman 0.996 / 0.985.
- `tests/test_text.py`: the 0.3 notebook reproduces v8 mlex_tfCH30 exactly; 0.4 / 0.5 write valid files.

## How to run (only if v8 says weight 0.3 beats 0.2 on the LB)
1. Kaggle -> New Dataset **`text-final-model-v8`** with these files from `models/v8/`: `v8_MLEX_info.json`, `v8_MLEX_lgb.txt`,
   `v8_MLEX_rarity.pkl`, `v8_tfidf_chat.pkl`, `v8_tfidf_all.pkl`, `v8_PCH_info.json`, `v8_PCH_lgb.txt`, `v8_PCH_rarity.pkl`,
   `homoglyph_map.json`, `submission_mlex_tfCH30.csv`, `submission_ENS.csv`. (The same dataset serves `final_predict_ens.ipynb`.)
2. Import `v9_mlex_tfCH40.ipynb`, Add Input: competition data + `text-final-model-v8`, Accelerator None, run (~2 min).
   Log: `model dataset OK: v8_MLEX`, `TF-IDF weight 0.4`.
3. Submit its `submission.csv` as `v9_mlex_tfCH40`. If 0.4 beats 0.3, the same with `v9_mlex_tfCH50.ipynb` (`v9_mlex_tfCH50`).

## Results
- Kaggle run 23 Nov (`v9_mlex_tfCH40`, 0.7 min): v8_MLEX 475 trees, 30 features + v8_tfidf_chat, weight 0.4; 4,367 texts
  in 35 s (0.798 s / 100 texts); Spearman vs v8 mlex_tfCH30 0.996214.
- Public LB: (not submitted yet)

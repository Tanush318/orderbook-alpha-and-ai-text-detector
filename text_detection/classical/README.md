# AI-text detection: classical track

Style features + LightGBM + TF-IDF, robust to attacks and newer generators. Full write-up: [`reports/ai_text_detection_classical.md`](../../reports/ai_text_detection_classical.md).

| Path | What |
|---|---|
| `src/` | `tnorm` cleaning (homoglyphs, invisible chars), `tfeat` style features, `trecipe` final 26-feature recipe, `tfmodel` LightGBM, `tmodel` TF-IDF + LR, `tmetric` TPR@5%FPR, `tsplit` source-grouped split, `taug` rule-based attacks, `tdeberta` fine-tuning |
| `tests/` | `test_text.py` (metric, split, cleaning, features, notebook dry runs), `test_deberta.py` (needs torch) |
| `analysis/` | Data analysis, feature screens, shift analysis, reproduction checks; outputs in `analysis/results/` |
| `build_notebooks.py` | Writes every notebook from `src/` |
| `notebooks/` | `01`-`04` exploration, features, DeBERTa, blends; `v3`-`v12` versions; `final_refit_all_*` |
| `models/vN/` | Every version's README, logs, model files and submission files |
| `final/` | `refit_all_training` / `refit_all_inference` (final); `legacy_v12/` (previous candidate) |
| `25nov_package/` | Legacy v6 inference package |

| Version | Idea | Public |
|---|---|---|
| v2 | DeBERTa-v3-small (+ style features) | 0.67218 / 0.78283 |
| v3 | Style features + TF-IDF, no DeBERTa | 0.85832 |
| v4 | Pruned shifted feature groups | 0.91106 |
| v6 | + chat-model-only training, no lexical group | 0.92864 |
| v11 | 26-feature recipe | 0.96070 |
| v12 | + bigger LightGBM + NB-SVM | 0.94105 |
| **final** | **26-feature recipe refit on all data** | **0.96173** |

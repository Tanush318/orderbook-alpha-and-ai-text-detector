# v11: the "26-feature recipe" (the distilled recipe, re-implemented; built 24 Nov)

Notebook: `notebooks/v11_recipe.ipynb` (CPU, ~45-60 min; trains from the raw data). Code: `src/trecipe.py`.
**Origin:** the recipe distilled from v1-v6; its first run scored **0.96070** on the public
LB in ~29 min. We re-implemented it in our own code and checked it feature by feature (difference 0 on 5,000 texts).

## What the recipe does
1. Cleaning: NFKC, invisible characters removed, curly quotes/dashes -> ASCII, a FIXED look-alike-letter table.
   Two views: `light` (line breaks kept) and `flat` (one space between words).
2. 26 features: layout 6, punctuation 12, word lengths 4, word rarity 4.
3. LightGBM (lr 0.05, 31 leaves, early stopping 40 on 10% of sources, 1.1x trees) on all humans + up to 8 chat-model
   texts per human (per Set and domain).
4. TF-IDF word 1-2 + char_wb 3-5 (first 3,000 chars) + logistic regression C 4 on all humans + 4x machine texts.
5. 0.8 x rank(LightGBM) + 0.2 x rank(TF-IDF).

## How it differs from our v6/v8 models
| | Recipe (0.96) | Our v6 m_lexical (0.929) |
|---|---|---|
| Final training data | ONLY the training part of the validation split (news, mistral-chat, 15% of sources never seen) | everything (refit) |
| LightGBM class weights | none (`class_weight` is passed to `lgb.train`, which ignores it) -> machines outnumber humans 8:1 | balanced |
| Look-alike letters | fixed table | learned from Set B |
| Features | 26 (layout incl. line-end spaces on ANY line, `\n\s*\n` blank lines, digits counted, rarity over known words only) | 30 (our definitions) |
| Early stopping | patience 40, max 1,000 trees | patience 100 |

## Candidates
| File | Kaggle name | What |
|---|---|---|
| `submission.csv` (= `submission_R0.csv`) | `v11_recipe` | the recipe, our code |
| `submission_R1_balanced.csv` | `v11_balanced` | + class-weighted LightGBM |
| `submission_R2_refit_all.csv` | `v11_refit_all` | refit on all training data |

## Laptop check (`analysis/reproduce_096.py` -> `analysis/results/reproduce_096.txt`)
Exact reproduction of the 0.96070 run's Kaggle log: rows 474,827 / 250,723 / 137,853 (15,317 humans), word table
100,263, TF-IDF rows 76,585, LightGBM 315 -> 346 trees, validation LightGBM 0.9143 / TF-IDF 0.8211 / blend 0.9492 /
chat-only 0.9817, first 10 test scores identical (max difference 0.000000).
R1 balanced: validation 0.9468 / chat-only 0.9797 (slightly worse -> "no balancing" helps a little).
R2 refit-all cannot be judged on validation (it trains on it); only the LB can judge it.

## Results
- Kaggle run 24 Nov (37.2 min, 4 CPUs): identical to the laptop and to the 0.96070 run's log (validation 0.9492 /
  chat-only 0.9817, first 10 test scores equal); R1 balanced 0.9468 / 0.9797; R2 refit-all 685 trees on 186,570 rows,
  test Spearman vs R0 0.945 (R1 0.980); R0 model files 32.6 MB. Output saved here.
- Public LB: (not submitted yet)

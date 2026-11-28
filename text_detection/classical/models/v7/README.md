# v7: PCH + finer paragraph features + TF-IDF trained on chat models: 0.893 / 0.889, worse than v6 (not used)

Notebook: `notebooks/v7_paragraph.ipynb` (made from v6's tested code; dry-run test: its `P_tf` equals v4 and its
`PCH_tf` equals v6 exactly). Run it once v6's scores are in (if v6 shows a better base, the candidate list can change).

## Constrained rules
Hand-made features, LightGBM + logistic regression on TF-IDF, trained only on `train.csv` + `train_adversarial.csv`
(chat models = a subset of those rows); nothing fitted on the test.

## Why (laptop, 23 Nov; `analysis/results/logo_chat.txt`, `feature_shift.txt`, `tune_pch.txt`)
- **Paragraph features** (`tfeat.PARAGRAPH`): on a "leave one chat model out" validation, PCH + all 10 = 0.971 vs 0.961,
  better for all 6 held-out chat models. Best single ones: line breaks inside paragraphs (+0.006), title-like first
  line (+0.003 each), one-sentence paragraphs (+0.002). `para_words_mean` and `sents_per_para` shift on the test as
  much as the features dropped in v4 (KS 0.170 / 0.146), so the "safe" set (`PARAGRAPH_SAFE`, 8) leaves them out.
- **TF-IDF trained on humans + chat models, weight 0.35:** laptop +0.011 over the current TF-IDF.
- **Lexical** is the most-shifted group still in P (word variety `ttr200` / `hapax200`: KS 0.24 / 0.21, as high as the
  dropped groups), hence the `_m_lexical` candidate (laptop validation cannot judge this kind of change).
- Caveat: no validation we built reproduces the LB effect of pruning; the leaderboard decides.

## Candidates (each exactly the 4,367 test ids)
| File | Kaggle name | What |
|---|---|---|
| `submission_PCHL_tfCH35.csv` (= `submission.csv`) | `v7_PCHL` | PCH + 8 safe paragraph features, chat TF-IDF 0.35 |
| `submission_PCHL_m_lexical_tfCH35.csv` | `v7_PCHL_m_lex` | the same without the lexical group |
| `submission_PCH_tfCH35.csv` | `v7_PCH_tfCH35` | only the TF-IDF change |
| `submission_PCHLA_tfCH35.csv` | `v7_PCHLA` | all 10 paragraph features |
| `submission_PCH_tf.csv`, `submission_P_tf.csv` | do not submit | references (= v6 PCH_tf, v4 P_tf) |

## How to run
Kaggle: import `v7_paragraph.ipynb`, Accelerator None, input: competition data (+ optionally `text-final-model-v2`),
~90 min. Submit in the order of the table (pick the file in the submit dialog). Save the Output here; paste `v7_log.txt` + scores.

## Results (23 Nov): worse than v6, not used
| Kaggle name | Public LB |
|---|---|
| `v7_PCHL_m_lex` | 0.89348 |
| `v7_PCHL` | 0.88934 |
(v6 PCH_m_lexical 0.92864, PCH_tfCH 0.92657.) Both v7 candidates changed two things at once (paragraph features AND
TF-IDF weight 0.35), so the cause cannot be fully separated; most likely the paragraph features: they are all built
from blank lines, the training-data quirk the model already leans on, so more of it makes the model over-rely on
training layout. The "leave one chat model out" check liked them: it was wrong again (as for pruning).

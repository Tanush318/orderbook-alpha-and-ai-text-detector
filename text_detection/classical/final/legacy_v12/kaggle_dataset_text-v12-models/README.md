# Backup Kaggle dataset: `text-v12-models`

Use this ONLY if the inference notebook cannot use the training notebook's output as an input.
The inference notebook searches everything under `/kaggle/input`, so these files work from a dataset too.

## Put these files here (from the v12 training notebook's Output, after tonight's run)
| File | Needed for |
|---|---|
| `v12_main_lgb.txt` | v12_main, v12_chat |
| `v12_main_text.pkl` | v12_main, v12_chat (word table, TF-IDF, NB-SVM) |
| `v12_ideas_lgb_0.txt`, `v12_ideas_lgb_1.txt`, `v12_ideas_lgb_2.txt` | v12_all_ideas |
| `v12_ideas_text.pkl` | v12_all_ideas |
| `submission_v12_main.csv`, `submission_v12_all_ideas.csv`, `submission_v12_chat.csv` | optional: lets the inference notebook check it reproduces the training scores on test_public |

## How to upload (only if needed)
1. Kaggle -> Datasets -> New Dataset -> name `text-v12-models` -> drag in the files above -> Create (private).
2. Inference notebook -> Add Input -> Datasets -> `text-v12-models`, plus the competition data (latest version).
3. Run. The log must show `check v12_main: max |difference| ... ~1e-16` on test_public.
Do NOT add the training notebook output AND this dataset at the same time (the files would be found twice; the
notebook takes the first match, which is fine only if both come from the same run).

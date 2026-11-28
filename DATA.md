# Data

The raw competition data is not in this repository (it is large and belongs to the competitions). Download it from Kaggle and place it here to run things locally:

| Problem | Files | Put them in |
|---|---|---|
| Order-book forecasting | `train.parquet`, `validation.parquet` (and the starter sample `sample_val.parquet`) | `orderbook/data/` (sample: `orderbook/starter/data/`) |
| AI-text detection | `train.csv`, `train_adversarial.csv`, `test_public.csv`, `sample_submission.csv` | `text_detection/data/kaggle/` |

Training and final inference ran in Kaggle notebooks, which read the data from `/kaggle/input/`.

Not included either:
- the large submission CSVs, which are produced by the final notebooks;
- the GRU validation-prediction caches (`val_preds_*.npz`). The trained `.pt` models and their logs are included.

Kaggle dataset names in the notebooks (`kaggle-user/...`) refer to uploads of the model folders in this repository.

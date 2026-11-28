# Order-book alpha forecasting & AI-text detection

Two machine-learning problems, each worked end to end on Kaggle, from data exploration to a timed final run, under two rule sets: **classical ML only**, and **neural nets allowed**. Every result comes from a notebook that trains from the raw data. (In code and logs the two rule sets are called **Constrained** and **Unconstrained**, the competitions' track names.)

| Problem | Classical ML only | Neural nets allowed |
|---|---|---|
| **Order-book forecasting**: predict two hidden price-move targets, row by row, from a live market data stream (weighted Pearson) | LightGBM + MLP + Ridge + pattern memory: **0.36680 → 0.44212** over 15 versions | Trees + average of 14 causal GRUs: **0.46425** |
| **AI-text detection**: score texts as human or machine-written, robust to attacks and unseen generators (TPR at 5% FPR) | 26 style features + LightGBM + TF-IDF: **0.67218 → 0.96173** | + GPT-2 "predictability" features: **0.92140** alone; final = blend with the classical model |

## Reports

Each report is the full story: what the data showed, every version, what worked, what failed, and why.

- [Order-book forecasting with trees](reports/orderbook_forecasting_trees.md)
- [Order-book forecasting with neural networks](reports/orderbook_forecasting_neural.md)
- [AI-text detection, classical](reports/ai_text_detection_classical.md)
- [AI-text detection with language-model features](reports/ai_text_detection_neural.md)

## Highlights

- **Honest validation under a noisy leaderboard.** A locked set of 450 sequences, bootstrap ranges over whole sequences, and measured seed noise. This caught several "improvements" that were really luck.
- **Speed as a feature.** Under a hard 60-minute inference limit:
  - a numba-compiled causal feature loop (12× faster);
  - batched per-sequence prediction (3.4×);
  - a time governor with fallback tiers.

  The saved time went into slower learning with more trees.
- **Learned memory vs hand-made memory.** A plain 2-layer causal GRU on raw columns beat a heavily engineered tree model on its own. Blending the two gave the largest single gain of the project (+0.013).
- **Distribution shift in text.** The test was written by newer chatbots than any training generator. Pruning feature groups by their train→test shift (KS distance, no labels) and training on chat models only gave +0.09. A fine-tuned DeBERTa *hurt*.
- **Reproducibility.**
  - Training and inference feature code is tested bit-for-bit equal.
  - A no-look-ahead test scrambles the future and checks the past is unchanged.
  - A full retrain from raw data reproduced a leaderboard score exactly.

## Repository layout

```
reports/                      the four write-ups
orderbook/
  trees/                      classical track
    src/                      features (EMA, dev, trend, agg...), model, MLP, pattern memory, metric
    tests/                    parity, no-look-ahead, speed tests
    build_notebooks.py        generates every Kaggle notebook from src/
    notebooks/                02-38: every experiment and training run, in order
    final/                    final training + inference notebooks (v15, v13 backup)
    models/final_v15/         the final model; final_v8..v14, v1-v4 and the rest = earlier versions and experiments
    v7_notebooks/             legacy v7 notebooks and logs
  neural/                     GRU track: src/gru_train.py, notebooks U01-U05, models/
  data/census.csv             instrument kind per sequence
text_detection/
  classical/                  src/ (cleaning, features, models, metric), tests/, notebooks/,
                              analysis/ (data analysis + results), models/v1-v12, final/
  neural/                     src/tlm.py (LM features), src/tgen.py (generated texts), notebooks v1-v6, final/
  data/                       metric + small derived tables (raw data: see DATA.md)
```

**Legacy versions are kept on purpose.** Every `models/vN/` folder has its own README, outputs and logs, so you can follow how the final models were reached step by step. The reports link the versions together.

## Running it

1. Get the data (see [DATA.md](DATA.md)).
2. Run the local tests:
   ```
   python orderbook/trees/tests/test_local.py
   python text_detection/classical/tests/test_text.py
   ```
3. Regenerate the notebooks after any change in `src/`:
   ```
   python orderbook/trees/build_notebooks.py
   ```
4. Training and final inference run on Kaggle. Import a notebook from `final/` and attach the competition data.

**Stack:** Python, NumPy, pandas, LightGBM, scikit-learn, numba, PyTorch (GRUs, TCN), Hugging Face Transformers (GPT-2 features, DeBERTa).

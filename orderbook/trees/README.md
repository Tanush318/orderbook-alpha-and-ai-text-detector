# Order-book forecasting: classical track

LightGBM + MLP + Ridge + pattern memory, with causal row-by-row features. Full write-up: [`reports/orderbook_forecasting_trees.md`](../../reports/orderbook_forecasting_trees.md).

| Path | What |
|---|---|
| `src/features.py` | Causal features (raw, EMA 3-1000, dev, trend, agg), vectorised and row-by-row versions, numba loop |
| `src/model.py` | `PredictionModel`: ensembles, MLP/Ridge blend, pattern memory, batched prediction, time `Governor` |
| `src/mlp.py`, `src/memory.py`, `src/metric.py`, `src/data.py` | numpy MLP forward pass, pattern-memory tables, weighted Pearson, data loading |
| `tests/` | Parity (training == inference features), no look-ahead, reset, speed |
| `build_notebooks.py` | Writes every notebook from `src/` and refuses to finish if one is stale |
| `notebooks/` | 02-38 in order: training runs, experiments, probes, blends, timing tests |
| `final/training/` | `v14_train_all`, `v15_extra_trees_t0/t1` (and `v13_train_all`): raw data -> every model file |
| `final/inference/` | `v15_inference` (final), `v13_inference` (backup) |
| `models/final_v15/` | **Final model** (89 MB) |
| `models/` (everything else) | Earlier versions (`v1`-`v4`, `final_v8`-`final_v14`) and experiment outputs/logs, kept to show the progression |

Public leaderboard by version: v1 0.36680, v2 0.41619, v3 0.42712, v4 0.43195, v5 0.43321, v6 0.43500, v7 0.44067, v8 0.44143, v9/v10 0.43990, v11 0.43978, v12 0.44026, v13 0.44132, v14 0.44178, **v15 0.44212**.

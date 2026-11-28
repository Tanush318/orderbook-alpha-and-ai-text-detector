# Order-book forecasting: neural track

Causal GRUs (PyTorch) blended with the classical tree model. Full write-up: [`reports/orderbook_forecasting_neural.md`](../../reports/orderbook_forecasting_neural.md).

| Path | What |
|---|---|
| `src/gru_train.py` | Data streaming, causal GRU / LSTM / TCN, truncated BPTT, weight averaging, built-in parity and look-ahead checks |
| `src/blend.py`, `src/judge_nets.py`, `src/judge_v2.py` | Judge networks alone and blended with the tree model on locked validation |
| `build_notebooks.py` | Writes the notebooks (reuses `../trees/src/`) |
| `notebooks/` | `U01a/b/c` architectures, `U02a/b/c` seeds, bets and final networks, `U03` v1 submission, `U04` train-only tree twin, `U05` v2 submission |
| `models/experiments/` | Trained networks (`.pt`), logs and judge reports for every run |
| `models/v1/`, `models/v2/` | The two submitted versions |

| Version | What | Locked validation | Public |
|---|---|---|---|
| v1 | Trees + 1 GRU (2x256, raw columns) | 0.4602 | 0.4567 |
| **v2** | **Trees + average of 14 GRUs, GPU inference** | 0.4638 | **0.46425** |

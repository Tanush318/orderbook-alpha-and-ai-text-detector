# Order-book forecasting with trees (classical ML only)

**Result:** public leaderboard **0.36680 → 0.44212** over 15 versions, using LightGBM, a small MLP, Ridge and a look-up "pattern memory". No neural sequence models (RNN, GRU, LSTM, Transformer) were allowed in this track.
**Code:** [`orderbook/trees/`](../orderbook/trees/) · final model [`models/final_v15/`](../orderbook/trees/models/final_v15/) · final notebooks [`final/`](../orderbook/trees/final/)

---

## 1. The problem

A stream of market data for one financial instrument (`i0`) arrives **one row at a time**: the order book (22 price levels and 22 volumes), recent trades, and the same data for a second instrument (`i1`) as context. For every row the model must predict two hidden targets, `t0` and `t1`, which describe where `i0`'s price is about to move.

- Each sequence has 20,000 rows. Rows 0–98 are warm-up; rows 99–19,999 are scored.
- **Metric:** weighted Pearson correlation (weight = |target|), averaged over `t0` and `t1`.
- **Constraints:**
  - causal only, so row *t* may use rows 0..*t* and nothing later;
  - all state is reset at every new sequence;
  - the sequence id may not be used as a feature;
  - model ≤ 800 MB;
  - **predicting the full test (300 sequences, ~6 M rows) must finish in under 60 minutes** on a Kaggle CPU.
- Baseline to beat: a GRU network at **0.421** public. The top of the leaderboard ended near 0.455.

## 2. What the data looked like

Exploration started on 8 sequences on a laptop, then moved to all 5,940 training and validation sequences.

| Finding | Evidence | What I did with it |
|---|---|---|
| **Prices are not real prices**: every column was scaled on its own | "best bid < best ask" held on 0% of rows; some price columns move opposite to each other (corr −0.92); volumes are negative 54% of the time | No spread, mid price or imbalance features. Raw columns go to trees, which don't care about scale |
| `a5`–`a7` use **−5.199** as a "missing" code | 15%, 9% and 35% of rows | Missing flags (they later turned out to carry no gain) |
| Targets are **lumpy and sticky** | 53–67 distinct values; they change about every 4 rows; lag-1 autocorrelation 0.98; `t0` vs `t1` corr −0.81 | Smooth, slowly changing features should fit best |
| **Averages over time carry the signal, row-to-row changes don't** | `i0_v9` raw 0.28 with `t1`, its 100-row average 0.30; one-row changes ~0.01 | Exponential moving averages (EMAs) as the core features |
| **Four kinds of instrument**, by target step size (0.125 / 0.241 / 0.469 / 0.657) | Census of 1,750 sequences | Three quarters of the score comes from the two "slow" kinds, and they are the hardest (0.24–0.38 vs 0.51–0.54 for the busy ones) |
| The target looks about **100 rows ahead** | An offline "hindsight" model estimates the target of row *t−100* with WP 0.58, versus 0.23 for row *t* | The predictions "run about 50 rows late", which explains much of the ceiling |

## 3. The method

1. **Features** (`src/features.py`). For every column: the raw value; EMAs with spans 3/10/30/100/1000; "value minus its EMA" (`dev`); "short EMA minus long EMA" (`trend`); bid/ask side averages (`agg`).
   - Each EMA costs one multiply-add per row, which is what makes 6 M causal rows feasible.
   - Two implementations exist: a vectorised one for training and a row-by-row one for inference. A test checks that they are **bit-for-bit equal**.
2. **Models** (`src/model.py`).
   - One LightGBM per target, trained with sample weight |target| so it focuses on the same rows as the metric.
   - Blended with a scikit-learn MLP (600 → 256 → 128 → 2, inputs standardised, stochastic weight averaging) and a Ridge regression.
3. **Pattern memory** (`src/memory.py`).
   - Order-book *shapes* repeat across sequences: 95–100% of rows show a 22-price pattern also seen in another sequence.
   - A look-up table stores the average target for each "previous pattern → current pattern" transition, built from 697,900 keys over all training sequences.
   - It is lightly blended in (weight 0.10 for `t0`, 0.05 for `t1`).
4. **Inference** (`final/inference/v15_inference.ipynb`).
   - Features and the memory key are updated **row by row** (causal).
   - Only the model arithmetic runs once per sequence: LightGBM batch prediction on 4 threads, and the MLP/Ridge as matrix products. This is 3.4× faster than pure row-by-row.
   - A **time governor** switches to smaller tree tiers if the projected run time passes 45 or 50 minutes.

## 4. How I judged changes (validation discipline)

The public leaderboard has only 75 sequences (about ±0.0025 noise), so it was never used to choose anything.

- **Three groups of validation sequences:**
  - 0–99 for early stopping;
  - 0–299 for choosing settings and blend weights;
  - **300–749 locked**, scored once per candidate.
- **Bootstrap ranges:** whole sequences were redrawn 300 times. A gain counted only if its whole 5–95% range was above zero.
- **Seed noise measured directly:** changing only the random seed moved the score by 0.0024. So any single-run difference below about 0.003 proves nothing.
- **Quick experiments are only for ruling ideas out.** A small bench model gains far more from any change than the full model does (bench +0.0098 → full +0.002 for the same features). Everything I adopted was confirmed at full size.
- **Final refit:** once every choice was frozen on train-only models, the final models were retrained on train + validation with the same settings. Nothing was tuned on the combined data.

## 5. Version history

| Version | What changed | Validation | Public LB |
|---|---|---|---|
| v1 | Raw columns + EMA 10/100/1000 + flags + step, LightGBM, 800 sequences | 0.3739 | **0.36680** |
| v2 | + `dev` and `trend` features (ablation study), 2,400 sequences | 0.4158 | 0.41619 |
| v3 | All 5,190 training sequences; feature selection 1,012 → 600 by gain (97% of the gain kept) to fit in memory | 0.4292 | 0.42712, first score above the GRU baseline |
| v4 | Per target, the better model (v3 for `t0`, v4's `fast` + `agg` features for `t1`) + tuned MLP blend | 0.4354 | 0.43195 |
| v5 | Re-chosen blend weights over 300 sequences | (locked 0.4447) | 0.43321 |
| v6 | Final models refit on train + validation (+14% sequences) | n/a | 0.43500 |
| v7 | Every 16th row instead of every 20th; MLP refit on all data; numba-compiled feature update (12× faster) | n/a | 0.44067 |
| v8 | + Ridge as a third blend member (locked +0.0005) | n/a | 0.44143 |
| v9 | MLP with stochastic weight averaging (locked +0.0009) | n/a | 0.43990 |
| v10 | Same models, a better time governor (three tiers, warm-up, decides every sequence) | n/a | 0.43990 |
| v11 | + pattern memory (locked +0.0005) | n/a | 0.43978 |
| v12 | Batched prediction on 4 cores (3.4× faster), spent on slower learning: lr 0.05, ~1,000 trees | n/a | 0.44026 |
| v13 | lr 0.03, ~1,330 trees per target (locked +0.0012) | n/a | 0.44132 |
| v14 | lr 0.02, 3,000 trees per target (locked +0.0016, 5-fold CV +0.0016) | n/a | 0.44178 |
| **v15** | **v14's trees continued to 4,000 per target** (locked +0.0007); full-size test run 36.9 min | n/a | **0.44212** |

v9–v11 look flat on the public board, but each was a real gain on the 450 locked sequences. The ±0.0025 public noise hides changes of that size.

## 6. What worked, in order of impact

1. **More training sequences.**
   - Halving the sequences cost −0.0094, four times the seed noise. Halving the rows per sequence cost only −0.0017, which is within noise.
   - A model learns from *different* sequences. Neighbouring rows are near-copies of each other.
2. **Refitting on train + validation** at the end: about +0.002.
3. **Blending different model types.** An MLP and a Ridge make different mistakes from trees. They add +0.002 to +0.006, mostly for `t0`.
4. **Slower learning with more trees** (lr 0.07 → 0.05 → 0.03 → 0.02). Every step paid a little. It only became affordable once batched prediction cut the run time by 3.4×.
5. **Engineering for speed.** A numba feature loop (40 → 3.6 µs per row), flushing tiny MLP weights, and batching. Speed was the binding constraint, and every minute saved was spent on more trees.

## 7. What didn't work (and why that was useful)

| Idea | Result | Lesson |
|---|---|---|
| Smoothing predictions over time | Worse at every span | The predictions were already as smooth as they should be. Smoothing only makes them late |
| Mixing the two targets | +0.0017 where it was chosen, −0.0011 where it was judged | Overfitting in miniature. Choose on one set, judge on another |
| `lag`, `range`, `vpair`, z-score, i0−i1, `age` features | ±0.002 | **Gain share is not proof.** `range` took 22% of the trees' gain and didn't improve the score; it only replaced features the trees already had |
| Bigger trees (127 or 255 leaves) | −0.001 to −0.003 | 63 leaves with ≥1,000 rows per leaf was already right |
| A specialist model for the slow instruments | −0.004, even with perfect routing | Data volume beats specialisation |
| A second seed, CatBoost, two MLPs | Bench +0.0065; full size ≈ 0 | Averaging gains on small bench models are inflated by about 10× |
| Feeding past predictions back in, as a GRU would | Noise | Our own past prediction carries no information beyond the features that made it |
| Pattern memory as a tree *input* (out-of-fold target encoding) | −0.0010 locked | The trees leaned on it early and generalised worse. Kept only as a light blend |
| Every 10th row (2× rows) | ±0.001 | The trees already had enough rows |
| "Sorted order-book" features | Negative on all 5 splits | They assume all columns share one scale, and Finding 1 says they don't |

## 8. Bugs that taught me something

- **Training/serving skew.** pandas EMAs and my own update rule differed in the last float digit. `dev = x − ema` is exactly 0 for constant columns, so a split on "dev ≤ 0" flipped, and the parity test failed. Fix: training uses the identical update rule.
- **Windows line endings** corrupted LightGBM model files: the header stores each tree's byte size. The loader now normalises line endings.
- **Denormal floats.** Weight decay left thousands of MLP weights near 1e-40, which the CPU handles on a slow path (133 vs 35 µs per row). Flushing values below 1e-20 to zero gave identical predictions at 4× the speed.
- **A cache effect.** Timed alone, the MLP took 14 µs per row. Inside the real loop it took 108 µs, because the trees pushed its weight matrix out of the CPU cache. Lesson: time components inside the real loop.
- **A stale notebook ran silently.** A submission used an outdated model class that quietly ignored a second model. "Nothing crashed" is not a check. The notebook builder now refuses to finish if any notebook is out of date.
- **A truncated download** (937 of 1,337 trees). Now I always compare file sizes with the training log.

## 9. Final model (v15)

- **`t0`:** LightGBM, 600 features, 4,000 trees (lr 0.02, 63 leaves, ≥500 rows per leaf, feature fraction 0.5, bagging 0.8, L2 10). Blend: 0.65 trees + 0.25 SWA-MLP + 0.10 Ridge, + 0.10 pattern memory.
- **`t1`:** LightGBM, 640 features, 4,000 trees. Blend: 0.80 trees + 0.20 MLP, + 0.05 pattern memory.
- Trained on train + validation (every 16th row). 89 MB in total. A full 300-sequence test run took **36.9 minutes**, with no governor switch.
- Reproducibility: `final/training/v14_train_all.ipynb` and `v15_extra_trees_t0/t1.ipynb` rebuild every model file from the raw data. A full rerun of the earlier `v13_train_all` reproduced its public score exactly (0.44132).

## 10. Takeaways

- Trust a **large, untouched validation set** over a small leaderboard, and measure your own noise (seed, sequence sampling) before believing a gain.
- In a noisy problem, **data volume and model diversity** beat clever features.
- Under a hard time limit, **speed is accuracy**: every optimisation became more trees.
- Tests that compare the training and inference paths bit-for-bit caught the most dangerous bugs.

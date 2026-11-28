# Order-book forecasting with neural networks (GRUs + trees)

**Result:** public leaderboard **0.46425**, up from 0.44212 for the best tree-only model. The final model is the tree model blended with an average of 14 causal GRUs.
**Code:** [`orderbook/neural/`](../orderbook/neural/) (`src/gru_train.py`, `src/blend.py`, `src/judge_v2.py`) · notebooks `U01`–`U05` · models in `models/`

---

## 1. Same problem, more freedom

This is the same task as [the tree track](orderbook_forecasting_trees.md): predict `t0` and `t1` row by row, causally, resetting at each sequence, scored by weighted Pearson. The difference is that **recurrent networks, convolutions and Transformers are allowed**. The 60-minute inference limit still applies. No outside data was used: only the competition's training and validation files.

**Why expect a GRU to help?** Two findings from the tree work point that way:
- The true target from about 100 rows ago would explain much of what the trees still get wrong (correlation 0.49 with their remaining error). But every hand-made way of estimating it failed.
- A recurrent network learns its *own* summary of the past, instead of the fixed moving averages I chose. That learned memory is the one thing the tree track could never try.

## 2. Training a causal GRU on 20,000-row sequences

- **Model:** a one-directional (causal) GRU on the 112 raw columns plus missing flags and a step counter, with a linear head for `t0` and `t1`.
- **Truncated backpropagation through time:**
  - Each batch is 32 whole sequences, cut into chunks of 2,000 rows.
  - The hidden state carries over to the next chunk, but the gradient stops at the chunk border.
- **Loss:** squared error on the scored rows only (row 99 onwards), weighted by |target| to match the metric.
- **Early stopping:**
  - After every pass, compute the full weighted Pearson on validation 0–99 and keep the best pass.
  - If there's no improvement, halve the learning rate. After 3 non-improving passes in a row, stop.
- **Checks on CPU, run for every model variant:**
  - whole sequence vs chunked vs row-by-row agree within about 1e-7;
  - scrambling rows 5,000+ changes nothing before row 5,000 (proof of no look-ahead);
  - GPU and CPU outputs match.
- **Training hardware:** a Kaggle T4 GPU. Inference runs on CPU over whole sequences, or on GPU for many networks.

## 3. How it was judged

The discipline is the same as in the tree track:
- the blend weight is chosen on validation 100–299;
- the verdict is on the **locked 300–749**, with bootstrap ranges over whole sequences;
- the leaderboard is never used to choose.

To judge a GRU blend in seconds, I saved the tree model's train-only predictions on validation once (rows 100, 102, …, 19,998 of sequences 100–749). Each new network only had to predict the same rows.

Blend formula: `final = (1 − a)·trees + a·s·GRU`, where `s` puts the GRU on the trees' spread and `a` is chosen per target.

## 4. Round 1: architectures (six networks)

| Network (train-only) | Alone, locked | Trees + it, locked | Gain over trees |
|---|---|---|---|
| Tree model (v13, train-only) | **0.4474** | n/a | n/a |
| GRU 2×128, raw columns | 0.4379 | 0.4555 | +0.0081 |
| GRU 2×256 + moving-average inputs | 0.4445 | 0.4558 | +0.0084 |
| Same, trained on a Pearson loss | 0.4406 | 0.4529 | +0.0054 |
| LSTM 2×256 + averages | 0.4283 | 0.4487 | +0.0013 |
| GRU 3×384 + averages | 0.4005 | 0.4478 | unstable training |
| **GRU 2×256, raw columns ("B3")** | **0.4530** | **0.4602** | **+0.0128 [+0.0094, +0.0173]** |

What I learned:
- **This was the biggest single gain of the whole project.** The best tree-side improvements were +0.002 to +0.006. One GRU added +0.013 on 450 locked sequences.
- **A plain GRU alone beat the tuned tree model** (0.4530 vs 0.4474), and blending still helped. The two model types make different mistakes.
- **Raw columns beat hand-made moving averages as inputs.** They also train 4× faster. The network builds better summaries itself.
- **Bigger isn't automatically better.** The deep GRU went unstable, and the LSTM was weaker.
- The gain was spread over every instrument kind, including the two slow ones that carry 74% of the weight.

→ **v1 = trees + B3.** **Public 0.4567**, about +0.015 over the trees alone on the same 75 sequences. That matched the locked estimate.

## 5. Round 2: seeds, weight averaging and bets

**Ten seeds of B3**, every second one trained with a running average of its weights (EMA 0.999):

| | Mean alone, locked | Range across seeds |
|---|---|---|
| 5 weight-averaged seeds | **0.4537** | 0.004 |
| 5 plain seeds | 0.4440 | 0.019 |

- **Weight averaging helps a lot and makes runs steady.** Round 1's B3 (0.4530) turned out to be a lucky draw; a typical plain seed scores about 0.444.
- **Averaging seeds:** the 10 seeds averaged reach 0.4611 on locked, with no trees at all. That equals v1's whole blend.

**Bets:**

| Network | Alone, locked | Verdict |
|---|---|---|
| Wide GRU 2×512, weight-averaged | 0.4574 (best single) | Good, but 2× slower on CPU |
| "Hindsight" heads (also learn the target 50/100/300 rows back, as training labels only) | 0.4537 / 0.4438 | No gain |
| B3 + dropout + weight decay | 0.4501 | Slightly worse; early stopping + weight averaging already handle overfitting |
| Causal convolution (TCN), ~4,000-row receptive field | 0.4520 | Weaker, but different and 3–6× faster |

**Choosing v2** (tree model + averaged GRUs, weights chosen on 100–299):

| Mix | GRU share (`t0`/`t1`) | Locked | vs v1 recipe |
|---|---|---|---|
| Trees alone | n/a | 0.4465 | n/a |
| Trees + B3 (= v1) | 0.60 / 0.45 | 0.4597 | n/a |
| Trees + 5 averaged seeds | 0.70 / 0.65 | 0.4632 | +0.0036 |
| **Trees + 10 seeds** | **0.75 / 0.65** | **0.4638** | **+0.0041 [+0.0022, +0.0062]** |
| + wide GRU + TCN | 0.75 / 0.65 | 0.4644 | +0.0047, not clear on the choosing set |

With many GRUs averaged, the network side deserves **more** weight than the trees.

→ **v2 = trees + the average of 14 GRUs** (the B3 recipe retrained on train + validation; 10 seeds + 4 weight-averaged), with `a` = 0.75 / 0.65. 14 GRUs take about 3 minutes for 300 sequences on a GPU, against about 14 minutes *each* on a CPU. So v2 runs inference with a GPU. **Public 0.46425** (+0.0076 over v1).

## 6. Results

| Version | What | Locked validation | Public LB |
|---|---|---|---|
| Tree model only | Best classical model | 0.4474 | 0.44132 (v13) / 0.44212 (v15) |
| v1 | Trees + 1 GRU (B3) | 0.4602 | 0.4567 |
| **v2** | **Trees + average of 14 GRUs (GPU inference)** | 0.4638 (train-only stand-in) | **0.46425** |

## 7. Takeaways

- **A learned memory beats hand-made memory** on this data, but trees and GRUs are best *together*, because their errors differ.
- **Variance is the enemy for networks.** Weight averaging plus several seeds turned a noisy 0.444 into a steady 0.461.
- **Simple inputs, simple architecture.** Raw columns and a 2-layer GRU beat feature engineering, depth, LSTMs and fancy auxiliary losses.
- Fast, honest judging (cached tree predictions plus a locked set) made it possible to compare dozens of networks in minutes.

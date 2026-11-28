# AI-text detection: language-model features

Style features + GPT-2 predictability features (Fast-DetectGPT and others), with LightGBM giving the score. Full write-up: [`reports/ai_text_detection_neural.md`](../../reports/ai_text_detection_neural.md).

| Path | What |
|---|---|
| `src/tlm.py` | 9 LM features per text (log-prob stats, entropy, rank, top-k share, Fast-DetectGPT); features only |
| `src/tgen.py` | Generates modern training texts with small instruct models |
| `build_notebooks.py` | Writes the notebooks (reuses `../classical/src/`) |
| `tests/` | `test_unconstrained.py` (fake-data dry runs), `test_lm.py` / `test_gen.py` / `test_final_day.py` (need torch + transformers) |
| `notebooks/` | `v1_bank_pch`, `v2_pch_lm`, `v3_pch_lm2`, `v4_lm_constrained_wins`, `v5_ens_lesstf`, `gen_modern`, `v6_gen` |
| `models/vN/` | Each version's README, logs and outputs |
| `final/` | `classical_plus_gpt2_final.ipynb` (final blend), `model_v2/` (v2 model files), `legacy/` (earlier inference notebooks) |

| Version | What | Validation (chat-only) | Public |
|---|---|---|---|
| v1 | Pruned features, humans + chat models | 0.971 | 0.91830 |
| **v2** | **+ 9 GPT-2 features** | **0.990** | **0.92140** |
| v4 | + classical-track wins | 0.983-0.994 | 0.91726-0.92140 |
| final | 0.8 classical + 0.2 v2 (rank blend) | n/a | n/a |

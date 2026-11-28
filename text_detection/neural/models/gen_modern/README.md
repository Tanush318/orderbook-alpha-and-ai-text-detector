# gen_modern: modern AI texts generated for training

**Notebook:** `notebooks/gen_modern.ipynb` (code: `src/tgen.py`).
3 ungated 2024 instruct models that fit a T4: Qwen2.5-1.5B-Instruct (`gen-qwen`), SmolLM2-1.7B-Instruct
(`gen-smollm`), Phi-3.5-mini-instruct (`gen-phi`). Each writes for a DIFFERENT sample of training source documents
(1,500 prompts per model, balanced over the 8 domains), using the training rows' own `prompt` text. Sampling:
temperature 0.8, top-p 0.95, up to 450 new tokens. A chat preamble line ("Sure! Here's ...:") is removed; outputs
under 40 words are dropped. Time budget per model 25 / 25 / 40 min, so the run ends in ~1.5 h whatever the speed.

**Rules:** "data generated with LLMs" is allowed in Unconstrained and goes in the report. The generators never see the
test and are not part of the prediction pipeline (not counted in the size limit).
**Run:** Add Input = Text Unconstrained data; GPU T4 x2; Internet ON; Save & Run All. Nothing to submit.
**Then:** v6 takes this notebook's Output (`gen_modern.csv`) as an input.
**Local check:** tiny model on fake data: columns, 3 families, different sources per model, preamble cleaner.

## Results
(to fill in: counts per model, words, markdown / em-dash shares, examples from `gen_log.txt`)

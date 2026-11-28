# Detecting machine-generated text with language-model features

**Result:** best stand-alone model **0.92140** public (style features + GPT-2 "predictability" features). The final submission rank-blends that model (0.2) with the 26-feature classical model (0.8), whose public score is 0.96173.
**Code:** [`text_detection/neural/`](../text_detection/neural/) (`src/tlm.py` for the LM features, `src/tgen.py` for generated training texts) · notebooks `v1`–`v6`, `gen_modern` · final notebook [`final/classical_plus_gpt2_final.ipynb`](../text_detection/neural/final/classical_plus_gpt2_final.ipynb)

---

## 1. Same problem, more freedom

This is the same task and metric as [the classical track](ai_text_detection_classical.md): TPR at 5% FPR per domain. This track additionally allows:
- larger pretrained models (up to 1 B parameters in total);
- language models (LMs) as **feature makers**.

One rule shaped every design choice: **an LM may turn each text into numbers, but a model I train must give the final score.**

## 2. The core idea: how predictable is the text?

A language model guesses each next word. Machine text is full of easy-to-guess words. A human more often writes the surprising one.

In "The capital of France is ___", GPT-2 is nearly sure of "Paris". A person might write "…is, honestly, overrated".

From GPT-2 (124 M parameters) I extract 9 numbers per text (`src/tlm.py`):
- the average log-probability of the real tokens (minus log perplexity), plus its spread and its 10th/90th percentiles;
- entropy;
- the mean rank of the real token;
- the share of tokens that were GPT-2's first guess, and the share in its top 10;
- the **Fast-DetectGPT** score: how much more predictable the text is than text GPT-2 would write itself. This puts easy topics (recipes) and hard ones (poetry) on one scale.

Why this should transfer: predictability doesn't depend on *which* generator wrote the text, and a paraphrase changes the words but leaves the text smooth.

## 3. Version history

| Version | What | Validation (split 1 / chat-only) | Public |
|---|---|---|---|
| v1 P | The classical track's pruned model, retrained here (confirms same test and metric) | 0.948 / 0.958 | 0.91106 |
| v1 PCH | Pruned features + trained on humans and chat models only | 0.848 / 0.971 | 0.91830 |
| **v2** | **v1 PCH + 9 GPT-2 features** | **0.914 / 0.990** | **0.92140** |
| v4 | v2 + the classical track's later wins (drop lexical, chat-trained TF-IDF) | 0.983–0.994 (chat-only) | 0.91726–0.92140 |
| v4 | v2 with TF-IDF weight 0.35 | 0.984 (chat-only) | 0.87590 |
| final | 0.8 × rank(26-feature classical model) + 0.2 × rank(v2) | n/a | n/a |

Experiments that were built and dry-run tested, though not every one reached the leaderboard:
- **v3:** adds the same 9 features from Qwen2.5-0.5B, a 2024 model.
- **v5:** less TF-IDF, plus a rank ensemble with the classical model.
- **v6 + `gen_modern`:** about 4,500 training texts written by three small 2024 instruct models, with one model family held out as a home-made "unseen generator" test.

## 4. What I learned

1. **Split-1 validation pointed the wrong way, and the chat-only slice pointed the right way.** Split 1 preferred P (0.948 vs 0.848); the leaderboard preferred PCH. From then on I chose models by the chat-only slice and the paraphrase TPR.
2. **GPT-2 features helped most where wording fails.** On validation:

   | Slice | Before | After |
   |---|---|---|
   | Paraphrased texts | 0.612 | 0.829 |
   | Chat-only | 0.969 | 0.990 |

   Fast-DetectGPT became the 2nd most used feature in the whole model.
3. **The leaderboard gain was smaller than the validation gain** (+0.003). GPT-2 is from 2019, and the test is written by much newer chat assistants. That motivated the Qwen and generated-data experiments.
4. **Wins don't stack blindly.**
   - Dropping the lexical group gave +0.010 in the classical track but −0.004 here: GPT-2's predictability features and the lexical features seem to work as a pair.
   - Raising the TF-IDF weight to 0.35 cost −0.041. The exact word patterns of 2023 generators transfer badly, and with GPT-2 features the model no longer needed them.
   - Every idea has to be re-measured in context.
5. **Engineering detail that mattered.** Mixing newly generated texts into the same GPT-2 batches shifted the old texts' features by about 1e-6 through rounding, which changed the trees. Generated texts now get their own pass, and v6 rebuilds v2 bit-for-bit.

## 5. Final submission

The 26-feature classical model ended far ahead (0.96173 vs 0.92140), and everything allowed in the classical track is allowed here too. So the final notebook loads both trained models (no retraining) and scores:

`final = 0.8 · rank(classical) + 0.2 · rank(v2 with GPT-2 features)`

GPT-2 only ever produces features. Every score comes from models trained on the labelled data. Files for other weights (1.0 / 0.7 / 0.6 / 0.5 / 0.0) are written alongside.

## 6. Takeaways

- **LM-derived features are a robust, generator-agnostic signal**, especially against paraphrasing. But an old LM transfers only partly to new generators.
- **Re-measure ideas in the model you actually have.** An improvement in one pipeline can be harmful in another.
- If the test's generators are newer than your training data, the best levers are data and validation that look like the test (chat-only slices, held-out generator families). More model capacity on the old data helps much less.

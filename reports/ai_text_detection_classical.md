# Detecting machine-generated text (classical models + small encoders)

**Result:** public score **0.67218 → 0.96173** (TPR at 5% FPR). The final model is a 26-feature style model (LightGBM) rank-blended with TF-IDF + logistic regression. It is 28 MB and scores 100 texts in about 0.6 s on a CPU.
**Code:** [`text_detection/classical/`](../text_detection/classical/) · final notebooks [`final/`](../text_detection/classical/final/) · versions in `models/v1`–`v12`

---

## 1. The problem

Give every text a score: high means machine-written, low means human-written.

- **Training data** (RAID benchmark):
  - 468k unmodified texts: 13k human, 455k from 11 generators (GPT-2 through GPT-4, Llama-2, Mistral, MPT, Cohere) across 8 domains;
  - 258k "attacked" copies under 11 attacks (look-alike letters, invisible characters, extra spaces, synonyms, typos, paraphrasing, inserted paragraphs).
- **Test:** half attacked, half not, with no labels on which is which.
- **Metric: TPR at 5% FPR, per domain.**
  - In each domain, the threshold is set where only 5% of human texts score above it. The score is the share of machine texts above their domain's threshold.
  - So only the *order* inside each domain matters, and only at the strict top end.
- **Allowed in this track:** classical ML and small pretrained *non-generative* encoders (DeBERTa-size, ≤ 200 M parameters in total). No large language models, no ready-made detectors, no outside data.

## 2. What the data looked like

- **Attack fingerprints.** Homoglyph and zero-width attacks always leave non-ASCII characters. Paraphrasing removes every line break.
  - Fix: a **cleaning step** that undoes the mechanical attacks before anything else: NFKC normalisation, invisible characters, a homoglyph table learned from the attacked/original pairs, and curly quotes → ASCII.
- **The biggest signal is layout.** 0.0% of human training texts contain a blank line; 69.5% of machine texts do. "Blank lines per word" alone gives TPR 0.70.
  - This is a quirk of how the human texts were collected. But the test's human texts share it, so it still works on the test.
- **The test is written by newer chatbots than any training generator:**

  | Pattern | Test texts | Training texts |
  |---|---|---|
  | Markdown bold | 21% | 0.5% |
  | Markdown headings | 13% | 0–1.6% |
  | Em dashes | 13% | 3% |
  | Curly quotes | 35% | 6–11% |

  The real problem is **unseen generators**, more than attacks.
- **Validation is grouped by source document.** Every version of one original (the human text, every AI rewrite, every attacked copy) stays on the same side, with a whole domain and a whole generator held out.

## 3. How I judged changes

The validation split held out one generator, but the 2023-era generators resemble each other, so validation looked easy (0.92–0.98) while the leaderboard sat at 0.67–0.86. Two tools made the gap manageable:

1. **A chat-only validation slice** (humans + chat-model texts). It looks more like the test, and it tracked the leaderboard for training-data and TF-IDF changes.
2. **Feature shift (KS distance)** between test and training feature distributions. This is descriptive only, with nothing fitted on test text. The groups that shift most are the ones that hurt on the test, even when validation calls them harmless.

## 4. Version history

| Version | What changed | Validation | Public |
|---|---|---|---|
| v2 | DeBERTa-v3-small fine-tuned, alone | 0.924 | 0.67218 |
| v2 | 0.6 DeBERTa + 0.4 style features | ~0.96 | 0.78283 |
| v3 | Style features + TF-IDF (rank blend 0.8 / 0.2), **no DeBERTa** | 0.9215 | 0.85832 |
| v4 | **Pruned features:** dropped length, sentence, case and repetition groups | 0.9482 | 0.91106 |
| v5 | Trained on humans + the 6 *chat* generators only | chat-only 0.9797 | 0.89451 (alone) |
| v6 | Pruned + chat-only training + dropped the lexical group | chat-only 0.9548 | 0.92864 |
| v7 | + paragraph features | n/a | 0.89348 (worse) |
| v11 | The 26-feature recipe (below), rebuilt in my own code | 0.9492 / chat-only 0.9817 | 0.96070 |
| v12 | + bigger LightGBM + NB-SVM | 0.9534 / chat-only 0.9865 | 0.94105 |
| **final (refit_all)** | **The 26-feature recipe refit on all training data** | n/a | **0.96173** |

## 5. Key findings, in the order they happened

1. **DeBERTa hurt on the test** (alone 0.672). It learned the *wording* of the 11 training generators, which the newer test generators don't share. Simple style features transferred far better. Dropping DeBERTa took the score from 0.78 to 0.86.
2. **Pruning was worth +0.053.**
   - Length, sentence-length variation, capitalisation and repetition had "no effect" on validation, but on the test they were actively harmful.
   - They describe a *generator's habits*, which changed between model generations. Layout, punctuation, word length and word rarity describe the *kind of document*, and those transfer.
3. **Chat-only training was worth +0.036.** Old completion models (GPT-2-style rambling) teach the wrong picture of a machine. On all of validation, chat-only training looked *worse*. On the chat-only slice it was much better, and the leaderboard agreed with the slice.
4. **The feature-shift rule predicted the rest.**
   - The lexical group (word variety, once-only words) was the most-shifted group still in the model. Dropping it helped (+0.002), even though validation ranked it as useful.
   - Punctuation shifted little. Dropping it hurt (−0.03).
5. **Fixing the obvious weakness made things worse.** Attacked *human* texts (inserted paragraphs) used most of the 5% false-alarm budget. Augmenting humans with inserted blank lines cut false alarms from 0.72 to 0.16, but dropped the score from 0.928 to 0.829. The model stopped trusting blank lines everywhere. Always judge a fix by the final metric.
6. **The 26-feature recipe.** I condensed everything v1–v6 taught into one recipe:

   | Recipe part | Learned in |
   |---|---|
   | Cleaning step | v1 / v4 |
   | Layout + punctuation + word lengths + word rarity features | v3 / v6 |
   | Drop the shifted groups | v4 / v6 |
   | Train on humans + chat models | v5 / v6 |
   | Rank-blend with TF-IDF (0.2) | v3 |

   - A separate clean implementation of this recipe scored **0.96070**, about 0.03 above my v6 with the *same feature groups*.
   - I rebuilt it in my own code (`src/trecipe.py`) and **reproduced every number exactly**: row counts, tree counts, validation scores, and the first test scores to six decimals.
   - Then I diffed the two to find which small choices mattered:
     - final models trained on the split's training part;
     - no class weighting;
     - trailing spaces counted on every line;
     - rarity averaged over known words only.
7. **v12** tested my own ideas one at a time on that exact split:
   - **NB-SVM** (TF-IDF columns weighted by their naive-Bayes log-ratio) was the best single addition (+0.005 chat-only);
   - bigger trees, duplicated humans, learned look-alike letters and seed averaging each gave about +0.002 alone, but overlapped when combined.

   Validation went up, but the public score went down (0.941). Validation still under-represented the newest generators.
8. **Final: the recipe refit on all training data** scored **0.96173**, the best result.

## 6. Final model

- **Cleaning:** NFKC, invisible characters, homoglyph map, typographic punctuation → ASCII.
- **26 features:** layout (blank lines, line breaks, trailing spaces), punctuation rates, word-length statistics, and word rarity from a frequency table built on training texts.
- **LightGBM** on those features, plus **TF-IDF** (word and character n-grams) + **logistic regression**.
- **Final score:** 0.8 × rank(LightGBM) + 0.2 × rank(TF-IDF), refit on all training data.
- 28 MB, about 640k parameters, **about 0.6 s per 100 texts** on a 4-core CPU (about 2 minutes for the full test).
- Reproducibility: `final/refit_all_training.ipynb` trains from the raw files; `final/refit_all_inference.ipynb` scores the test.

## 7. Takeaways

- **When the test comes from a different source than training, validation lies quietly.** Find the slice of validation that looks like the test, and measure distribution shift without labels.
- **Fewer, more general features generalise better.** "No effect on validation" doesn't mean harmless.
- A big pretrained encoder isn't automatically better than good features when the test drifts away from the training distribution.
- **Reproduce a strong result exactly before changing it.** Only then does a one-change-at-a-time comparison tell you which ideas are real.

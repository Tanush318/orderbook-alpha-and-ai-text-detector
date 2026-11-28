# v6: + the generated modern AI texts

**Notebook:** `notebooks/v6_gen.ipynb`. Needs the Output of `gen_modern` as an input.
Generated texts become machine training rows (set "G"). They keep their prompt's source document, so the source split
puts them on the same side as that document's human text. 40% also get one attacked copy (our rule-based attacks).
**Our own test:** during validation no model trains on `gen-phi`; `NEW_GEN_phi` = humans vs Phi texts of validation
sources = how well a model catches a generator family it never saw. The final models train on all 3 families.

| File | Kaggle name | What |
|---|---|---|
| `submission.csv` = `submission_G_LM_tf.csv` | **`v6_G_LM_tf`** | v2 + generated texts (TF-IDF too) |
| `submission_G3_LM_tf.csv` | `v6_G3_LM_tf` | generated texts counted 3x |
| `submission_G_ENS.csv` | `v6_G_ENS` | v5's ensemble idea, generated texts in both parts |
| `submission_G_LM_tf10.csv` | `v6_G_LM_tf10` | MAIN with TF-IDF weight 0.1 |
| `submission_LM_tf.csv`, `submission_ENS.csv` | do not submit | references (= v2, v5 ENS) |
If v5 shows a clear winner, the submit order follows it (e.g. ENS won -> `v6_G_ENS` first).

**Run:** Add Input = Text Unconstrained data + `gen_modern`'s Output; GPU T4 x2; Internet ON; ~100 min.
**Local check (23 Nov):** fake data: LM_tf == v2 exactly (GPT-2 reads the generated texts in their own pass, so the
old texts' features and trees do not change); Phi never in validation training; all files valid.

## Results
(to fill in)

# v5: less TF-IDF + ensemble with Text Constrained's best recipe

**Notebook:** `notebooks/v5_ens_lesstf.ipynb` (from v2's tested cells).
**Why:** v4 showed TF-IDF weight 0.2 -> 0.35 = -0.041 on the LB (TF-IDF learns the 2023 generators' exact words);
our v2 and Constrained's best (no GPT-2, no lexical, 0.92864) rank the test only 0.906 alike -> ensemble.

| File | Kaggle name | What |
|---|---|---|
| `submission.csv` = `submission_ENS.csv` | **`v5_ENS`** | 0.5 rank(v2) + 0.5 rank(Constrained-best recipe) |
| `submission_LM_tf10.csv` | `v5_LM_tf10` | v2 with TF-IDF weight 0.1 |
| `submission_LM_tf0.csv` | `v5_LM_tf0` | v2 without TF-IDF |
| `submission_ENS_tf10.csv` | `v5_ENS_tf10` | ensemble, both parts with TF-IDF 0.1 |
| `submission_LM_tf.csv`, `submission_Cbest_tf.csv` | do not submit | references (= v2; = Constrained v6_PCH_m_lexical) |

**Run:** Add Input = Text Unconstrained data; GPU T4 x2; Internet ON; ~75 min. Submit in table order.
`v5_components.npz` = every model's raw validation + test scores.
**Local check (23 Nov):** fake data: LM_tf == v2 exactly; Cbest_tf == Text Constrained's v6 notebook's PCH_m_lexical
file exactly (run on the same data); ENS = their rank average.

## Results
(to fill in)

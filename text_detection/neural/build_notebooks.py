"""Builds the Kaggle notebooks for Text UNCONSTRAINED.
Run after changing anything:   python text_detection/neural/build_notebooks.py

The code is NOT copied: every notebook starts with %%writefile cells made from `text_detection/classical/src/*.py`
(the helpers md/code/writefile come from the Constrained builder), so Constrained and Unconstrained always run the same
cleaning, features, metric and models. New Unconstrained-only modules will live in `unconstrained/src/`."""
import importlib.util
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "notebooks")
_spec = importlib.util.spec_from_file_location(
    "constrained_build", os.path.join(os.path.dirname(HERE), "classical", "build_notebooks.py"))
CB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CB)          # only defines things; its own notebooks are written only under its __main__
md, code, writefile, MODULES02 = CB.md, CB.code, CB.writefile, CB.MODULES02
SRC_UNC = os.path.join(HERE, "src")


def writefile_unc(name):
    """%%writefile cell for an Unconstrained-only module (unconstrained/src/)."""
    with open(os.path.join(SRC_UNC, name), encoding="utf-8") as f:
        return code(f"%%writefile {name}\n" + f.read())


def save(cells, name):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", os.path.join(OUT, name))


# ------------------------------------------------------------------ v1: bank v4 P_tf + probe P + chat-only (PCH)
NB_V1 = [
    md("""
# Text UNCONSTRAINED, v1: bank Text Constrained's final model (v4 P_tf) + probe "P + chat-only" (PCH)
**What it does:** trains from the raw competition data, on Kaggle CPU (~40-50 min), two feature models:
| File | Kaggle name | What | Question |
|---|---|---|---|
| `submission.csv` = `submission_P_tf.csv` | **`v1_P_tf`** | exactly Text Constrained's v4 P_tf recipe (pruned features + TF-IDF 0.2) | banks a safe score here (Constrained public LB 0.91106); same score here = same test and same metric |
| `submission_PCH_tf.csv` | `v1_PCH_tf` | P's features, trained on humans + the 6 chat models only | do the two Constrained wins (pruning +0.053, chat-only +0.036) add up? |

**Open-track rules:** LightGBM + logistic regression on TF-IDF, trained only on
`train.csv` + `train_adversarial.csv`; nothing is fitted on the test; ~60 MB, far below 1B parameters / 2 GB.

**Settings:** Accelerator None (CPU). **Inputs:** ONE copy of the Text competition data: the **Text Unconstrained**
competition's own data if its Data tab has files (join the competition first), otherwise the Text Constrained
competition data (the competition description lists one dataset for both setups). Never attach two copies: files are found by name.
Optional: the Constrained `v4_probes` Output (for a check that P_tf is reproduced).
**Submit to the UNCONSTRAINED competition:** its page -> Submit Predictions -> the CSV from THIS notebook's Output
(pick the notebook version if the dialog offers it, otherwise download the file from the Output and upload it unchanged):
`submission.csv` -> `v1_P_tf`, `submission_PCH_tf.csv` -> `v1_PCH_tf`.
**Save back:** whole Output -> `text_detection/neural/models/v1/`.
"""),
    *[writefile(m) for m in MODULES02],
    code("""
import json, os, sys, time, importlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, ".")
import tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel
for m in (tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel):
    importlib.reload(m)

SUBMIT = "P_tf"                    # submission.csv = the banked Constrained final recipe
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SPLIT = ("news", "mistral-chat")
VAL_FRAC, ES_FRAC, PER_HUMAN, TFIDF_PER_HUMAN, MAX_CHARS, RARITY_TEXTS, SEED = 0.15, 0.10, 8, 4, 3000, 100_000, 42
TFIDF_W = 0.2
NOISE = ["length", "sentences", "case", "repetition"]          # dropped in v4 P (+0.053 on the public LB)
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
P_COLS = [c for g, cs in tfeat.GROUPS.items() if g not in NOISE for c in cs] + tfmodel.RARITY_COLS
VARIANTS = {"P": (P_COLS, None), "PCH": (P_COLS, CHAT)}       # (feature columns, machine generators used; None = all)

LOG = open(os.path.join(OUTDIR, "v1_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
pd.set_option("display.width", 250, "display.max_columns", 40)
T0 = time.time()
log("P keeps", len(P_COLS), "features; dropped groups:", NOISE, "| chat models for PCH:", CHAT)
"""),
    md("## 1. Data, features, look-alike table"),
    code("""
df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
pt = tdata.find_test(ROOTS)
test = tdata.load_test(pt)
learned, _ = tnorm.learn_map(df)
tnorm.set_extra_map(learned)
json.dump(learned, open(os.path.join(OUTDIR, "homoglyph_map.json"), "w", encoding="utf-8"), ensure_ascii=False)
y = df.label.to_numpy()
TEXTS = df.text.tolist()
t = time.time()
F = tfeat.features(TEXTS, N_JOBS)
FT = tfeat.features(test.text.tolist(), N_JOBS)
NORM = [tnorm.normalize(x) for x in TEXTS]
NORM_T = [tnorm.normalize(x) for x in test.text]
log(f"test file {pt}: {len(test):,} texts | train {len(df):,} | features + cleaning {time.time()-t:.0f}s | look-alike chars {len(learned)}")
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
is_human = y == 0

def rows_for(mask, gens):
    # every human text in `mask` + machine texts (only from `gens` if given); subsampled to 8 per human afterwards
    if gens is not None:
        mask = mask & (is_human | df.model.isin(gens).to_numpy())
    return mask

def fit_variant(cols, idx, es_idx, rarity, rounds=None):
    m = tfmodel.FeatureModel(n_threads=N_JOBS)
    m.rarity, m.cols = rarity, cols
    X = lambda ii: m.matrix(F.iloc[ii], [TEXTS[i] for i in ii])
    if rounds is None:
        m.fit(X(idx), y[idx], X(es_idx), y[es_idx])
    else:
        m.fit(X(idx), y[idx], rounds=rounds)
    return m, X
"""),
    md("""
## 2. Honest split-1 validation
`news` + `mistral-chat` held out, split by `source_id`, Set A + B. `chat_only_val` = grade on validation humans +
chat-model texts only: in Text Constrained this slice pointed the right way (CH 0.980 vs A 0.925 -> LB +0.036),
while the full validation did not. The public LB decides.
"""),
    code("""
tr, va = tsplit.make_split(df, SPLIT[0], SPLIT[1], VAL_FRAC, SEED)
es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
va_i = np.flatnonzero(va)
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
vdf = df.iloc[va_i].reset_index(drop=True)
chat_rows = ((vdf.label == 0) | vdf.model.isin(CHAT)).to_numpy()
tf_i = np.flatnonzero(tdata.subsample_machines(df, tr, TFIDF_PER_HUMAN, SEED))
tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i])
s_tf = tf.score([NORM[i] for i in va_i])
rows, trees = [], {}
for v, (cols, gens) in VARIANTS.items():
    fit_i = np.flatnonzero(tdata.subsample_machines(df, rows_for(tr & ~es, gens), PER_HUMAN, SEED))
    es_i = np.flatnonzero(tdata.subsample_machines(df, rows_for(es, gens), PER_HUMAN, SEED))
    m, X = fit_variant(cols, fit_i, es_i, rar)
    trees[v] = m.n_trees
    s = TFIDF_W * rank(s_tf) + (1 - TFIDF_W) * rank(m.score_X(X(va_i)))
    att = tmetric.breakdown(vdf, s, "attack").set_index("attack")
    rows.append({**tmetric.report(vdf, s, f"{v}_tf"),
                 "chat_only_val": round(tmetric.tpr_at_fpr(vdf.label[chat_rows], s[chat_rows], vdf.domain[chat_rows]), 4),
                 "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4), "train_rows": len(fit_i)})
log(pd.DataFrame(rows).to_string(index=False))
log("trees:", trees, "| validation shares the training data's quirks; the public LB decides")
"""),
    md("## 3. Refit on all data, submissions, size"),
    code("""
allm = np.ones(len(df), bool)
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
tf_all_i = np.flatnonzero(tdata.subsample_machines(df, allm, TFIDF_PER_HUMAN, SEED))
tf_all = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_all_i], y[tf_all_i])
r_tf = rank(tf_all.score(NORM_T))
size = tf_all.save(os.path.join(OUTDIR, "v1_tfidf.pkl"))
params = tf_all.n_params()
cand = {}
t = time.time()
for v, (cols, gens) in VARIANTS.items():
    idx = np.flatnonzero(tdata.subsample_machines(df, rows_for(allm, gens), PER_HUMAN, SEED))
    m, _ = fit_variant(cols, idx, None, rar_all, rounds=int(np.ceil(trees[v] * 1.1)))
    size += m.save(OUTDIR, f"v1_{v}")
    params += m.n_params()
    cand[f"{v}_tf"] = TFIDF_W * r_tf + (1 - TFIDF_W) * rank(m.score_X(m.matrix(FT, test.text.tolist())))
    log(f"final {v}: {m.n_trees} trees, {len(idx):,} training rows")
try:   # check: the Constrained v4 P_tf file, if its Output is attached (same recipe -> Spearman ~1.0 on the public texts)
    ref = pd.read_csv(tdata.find_file("submission_P_tf.csv", ROOTS)).set_index("id")["score"]
    common = test.id[test.id.isin(ref.index)]
    if len(common):
        mine = pd.Series(cand["P_tf"], index=test.id).loc[common]
        log(f"check vs Constrained v4 submission_P_tf.csv on {len(common):,} texts: Spearman {spearmanr(mine, ref.loc[common]).correlation:.6f}")
except FileNotFoundError:
    pass
log("rank agreement P_tf vs PCH_tf on test:", round(spearmanr(cand["P_tf"], cand["PCH_tf"]).correlation, 3))
for k, s in cand.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_{k}.csv: {len(sub):,} rows")
import glob
samples = [p for r in ROOTS for p in glob.glob(os.path.join(r, "**", "*sample_submission*.csv"), recursive=True)]
if samples:   # the largest sample file = the full test's id list (its name may change on the final day)
    p_ss = max(sorted(samples), key=os.path.getsize)
    ss = pd.read_csv(p_ss)
    cov = ss.id.isin(test.id).mean()
    log(f"sample_submission ids: {len(ss):,} ({os.path.basename(p_ss)}) | test-file ids: {len(test):,} | covered by submission.csv: {cov:.3f}")
    if cov < 0.999:
        log("NOTE: submission.csv does NOT cover every id of the sample submission. Normal before the final day (public"
            " test only). ON THE FINAL DAY this means the new competition data (full test) is not attached.")
log(f"submission.csv = {SUBMIT} | saved models {size/1e6:.1f} MB, {params:,} parameters (limit 1B / 2 GB)"
    f" | total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ v2: v1's best (PCH) + LM (perplexity) features
NB_V2 = [
    md("""
# Text UNCONSTRAINED, v2: v1's best model (PCH) + language-model ("perplexity") features
**What it does:** v1_PCH_tf (public 0.91830) + 9 features from a small pretrained language model (GPT-2, 124M
parameters): how predictable each text is, word piece by word piece (`tlm.py` explains every feature). Machine text
is usually very predictable for another language model, whatever model wrote it, so this signal may carry over to
the test's newer chat models better than wording does.
| File | Kaggle name | What |
|---|---|---|
| `submission.csv` = `submission_PCH_LM_tf.csv` | **`v2_PCH_LM_tf`** | PCH features + 9 LM features, humans + 6 chat models, TF-IDF 0.2 |
| `submission_PCH_tf.csv` | (do not submit) | v1_PCH_tf rebuilt: must equal v1's file (check line in the log) |

**Open-track rules:** GPT-2 only makes features; our LightGBM gives every score
(competition description: "a classifier trained on LLM-derived features"). Trained only on `train.csv` + `train_adversarial.csv`;
nothing is fitted on the test. Size: GPT-2 124M + our models ~1M parameters (limit 1B / 2 GB).

**Settings:** Accelerator **GPU T4 x2** (or P100), **Internet ON** (GPT-2 is downloaded from Hugging Face).
**Inputs:** the Text **Unconstrained** competition data only. Optional: v1's Output (adds a check line).
Time: ~60-90 min (CPU features ~15 min, GPT-2 on ~330k texts, LightGBM).
**Submit to the UNCONSTRAINED competition:** `submission.csv` -> `v2_PCH_LM_tf`.
**Save back:** whole Output -> `text_detection/neural/models/v2/`.
"""),
    *[writefile(m) for m in MODULES02],
    writefile_unc("tlm.py"),
    code("""
import json, os, sys, time, importlib
import numpy as np, pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ".")
import tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel, tlm
for m in (tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel, tlm):
    importlib.reload(m)

SUBMIT = "PCH_LM_tf"
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SPLIT = ("news", "mistral-chat")
VAL_FRAC, ES_FRAC, PER_HUMAN, TFIDF_PER_HUMAN, MAX_CHARS, RARITY_TEXTS, SEED = 0.15, 0.10, 8, 4, 3000, 100_000, 42
TFIDF_W = 0.2
EVAL_PER_HUMAN = 8           # validation texts: all humans + 8 machine texts per human (saves GPU time; same for every model)
LM_NAME = os.environ.get("TEXT_LM", tlm.DEFAULT_LM)
MAX_TOKENS, LM_BATCH = 256, 16
NOISE = ["length", "sentences", "case", "repetition"]
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
P_COLS = [c for g, cs in tfeat.GROUPS.items() if g not in NOISE for c in cs] + tfmodel.RARITY_COLS
VARIANTS = {"PCH": P_COLS, "PCH_LM": P_COLS + tlm.COLS, "LM": tlm.COLS}   # all: humans + the 6 chat models
SUBMITTED = ["PCH", "PCH_LM"]                                                # "LM" (LM features alone) = diagnostic only
DEVICES = [f"cuda:{k}" for k in range(torch.cuda.device_count())] or ["cpu"]

LOG = open(os.path.join(OUTDIR, "v2_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
pd.set_option("display.width", 250, "display.max_columns", 40)
T0 = time.time()
if not DRY and DEVICES == ["cpu"]:
    raise RuntimeError("No GPU: Settings -> Accelerator -> GPU T4 x2 (or P100), then run again")
log("devices:", DEVICES, [torch.cuda.get_device_name(d) for d in DEVICES] if DEVICES[0] != "cpu" else "",
    "| LM:", LM_NAME, "| P keeps", len(P_COLS), "features | chat models:", CHAT)
"""),
    md("## 1. Data, features, look-alike table (same as v1)"),
    code("""
df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
pt = tdata.find_test(ROOTS)
test = tdata.load_test(pt)
learned, _ = tnorm.learn_map(df)
tnorm.set_extra_map(learned)
json.dump(learned, open(os.path.join(OUTDIR, "homoglyph_map.json"), "w", encoding="utf-8"), ensure_ascii=False)
y = df.label.to_numpy()
TEXTS = df.text.tolist()
t = time.time()
F = tfeat.features(TEXTS, N_JOBS)
FT = tfeat.features(test.text.tolist(), N_JOBS)
NORM = [tnorm.normalize(x) for x in TEXTS]
NORM_T = [tnorm.normalize(x) for x in test.text]
log(f"test file {pt}: {len(test):,} texts | train {len(df):,} | features + cleaning {time.time()-t:.0f}s | look-alike chars {len(learned)}")
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
is_human = y == 0
chat_mask = is_human | df.model.isin(CHAT).to_numpy()
"""),
    md("""
## 2. Which texts need LM features, then GPT-2 reads them
Only the texts some model trains or is judged on (not all 725k): validation training + early-stopping rows,
validation rows (all humans + 8 machine texts per human), final training rows, and the test. The LM reads the
CLEANED text (look-alike letters, invisible characters and extra spaces undone), first 256 tokens.
"""),
    code("""
tr, va = tsplit.make_split(df, SPLIT[0], SPLIT[1], VAL_FRAC, SEED)
es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
fit_i = np.flatnonzero(tdata.subsample_machines(df, tr & ~es & chat_mask, PER_HUMAN, SEED))
es_i = np.flatnonzero(tdata.subsample_machines(df, es & chat_mask, PER_HUMAN, SEED))
va_i = np.flatnonzero(tdata.subsample_machines(df, va, EVAL_PER_HUMAN, SEED))
allm = np.ones(len(df), bool)
fin_i = np.flatnonzero(tdata.subsample_machines(df, allm & chat_mask, PER_HUMAN, SEED))
need = np.unique(np.concatenate([fit_i, es_i, va_i, fin_i]))
log(f"rows: val-train {len(fit_i):,}, val-stop {len(es_i):,}, validation {len(va_i):,}, final {len(fin_i):,}"
    f" -> {len(need):,} distinct texts + {len(test):,} test texts for the LM")
t = time.time()
tok, lm0 = tlm.load(LM_NAME, DEVICES[0])
models = [lm0] + [tlm.load(LM_NAME, d)[1] for d in DEVICES[1:]]
LM_PARAMS = tlm.n_params(lm0)
L = tlm.features([NORM[i] for i in need], tok, models, DEVICES, MAX_TOKENS, LM_BATCH, log=log)
LT = tlm.features(NORM_T, tok, models, DEVICES, MAX_TOKENS, LM_BATCH, log=log)
dt = time.time() - t
log(f"LM features: {len(need) + len(test):,} texts in {dt/60:.1f} min ({(len(need) + len(test))/max(dt, 1e-9):.0f} texts/s)"
    f" | LM {LM_PARAMS:,} parameters | missing values {int(L.isna().any(axis=1).sum())}")
del models, lm0
if DEVICES[0] != "cpu":
    torch.cuda.empty_cache()
LMF = pd.DataFrame(np.full((len(df), len(tlm.COLS)), np.nan, np.float32), columns=tlm.COLS)
LMF.iloc[need] = L.to_numpy()
BASE = pd.concat([F.reset_index(drop=True), LMF], axis=1)
BASE_T = pd.concat([FT.reset_index(drop=True), LT], axis=1)
LT.assign(id=test.id.to_numpy()).to_csv(os.path.join(OUTDIR, "v2_test_lm.csv"), index=False)

def fit_variant(cols, idx, es_idx, rarity, rounds=None):
    use_r = any(c in tfmodel.RARITY_COLS for c in cols)
    m = tfmodel.FeatureModel(use_rarity=use_r, n_threads=N_JOBS)
    m.rarity, m.cols = (rarity if use_r else None), cols
    X = lambda ii: m.matrix(BASE.iloc[ii], [TEXTS[i] for i in ii])
    if rounds is None:
        m.fit(X(idx), y[idx], X(es_idx), y[es_idx])
    else:
        m.fit(X(idx), y[idx], rounds=rounds)
    return m, X
"""),
    md("""
## 3. Honest split-1 validation (news + mistral-chat held out)
Since v1, **chat_only_val** is the main guide (it picked the right v1 model; the full split-1 grade did not).
`PCH_tf` is v1's best model, judged on the same validation rows, so the comparison is fair.
"""),
    code("""
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
vdf = df.iloc[va_i].reset_index(drop=True)
chat_rows = ((vdf.label == 0) | vdf.model.isin(CHAT)).to_numpy()
tf_i = np.flatnonzero(tdata.subsample_machines(df, tr, TFIDF_PER_HUMAN, SEED))
tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i])
s_tf = tf.score([NORM[i] for i in va_i])
rows, trees = [], {}
for v, cols in VARIANTS.items():
    m, X = fit_variant(cols, fit_i, es_i, rar)
    trees[v] = m.n_trees
    s = TFIDF_W * rank(s_tf) + (1 - TFIDF_W) * rank(m.score_X(X(va_i)))
    att = tmetric.breakdown(vdf, s, "attack").set_index("attack")
    rows.append({**tmetric.report(vdf, s, f"{v}_tf"),
                 "chat_only_val": round(tmetric.tpr_at_fpr(vdf.label[chat_rows], s[chat_rows], vdf.domain[chat_rows]), 4),
                 "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4), "train_rows": len(fit_i)})
    if v == "PCH_LM":
        imp = m.importance()
        log(f"PCH_LM: LM features' share of the model's gain {imp[tlm.COLS].sum():.3f}; top 10:",
            imp.head(10).round(3).to_dict())
log(pd.DataFrame(rows).to_string(index=False))
log("trees:", trees)
lv = LMF.iloc[va_i]
auc = {c: round(roc_auc_score(vdf.label, lv[c].fillna(lv[c].median())), 3) for c in tlm.COLS}
log("each LM feature alone on validation, AUROC (0.5 = no signal; below 0.5 = higher means more human):", auc)
"""),
    md("## 4. Refit on all data (same rows as v1's final PCH), submissions, size"),
    code("""
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
tf_all_i = np.flatnonzero(tdata.subsample_machines(df, allm, TFIDF_PER_HUMAN, SEED))
tf_all = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_all_i], y[tf_all_i])
r_tf = rank(tf_all.score(NORM_T))
size = tf_all.save(os.path.join(OUTDIR, "v2_tfidf.pkl"))
params = tf_all.n_params()
cand = {}
for v in SUBMITTED:
    m, _ = fit_variant(VARIANTS[v], fin_i, None, rar_all, rounds=int(np.ceil(trees[v] * 1.1)))
    size += m.save(OUTDIR, f"v2_{v}")
    params += m.n_params()
    cand[f"{v}_tf"] = TFIDF_W * r_tf + (1 - TFIDF_W) * rank(m.score_X(m.matrix(BASE_T, test.text.tolist())))
    log(f"final {v}: {m.n_trees} trees, {len(fin_i):,} training rows")
try:   # check: v1's PCH file, if v1's Output is attached (same recipe -> Spearman 1.0)
    ref = pd.read_csv(tdata.find_file("submission_PCH_tf.csv", ROOTS)).set_index("id")["score"]
    common = test.id[test.id.isin(ref.index)]
    if len(common):
        mine = pd.Series(cand["PCH_tf"], index=test.id).loc[common]
        log(f"check vs v1 submission_PCH_tf.csv on {len(common):,} texts: Spearman {spearmanr(mine, ref.loc[common]).correlation:.6f}")
except FileNotFoundError:
    pass
log("rank agreement PCH_tf vs PCH_LM_tf on test:", round(spearmanr(cand["PCH_tf"], cand["PCH_LM_tf"]).correlation, 3))
for k, s in cand.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_{k}.csv: {len(sub):,} rows")
import glob
samples = [p for r in ROOTS for p in glob.glob(os.path.join(r, "**", "*sample_submission*.csv"), recursive=True)]
if samples:   # the largest sample file = the full test's id list (its name may change on the final day)
    p_ss = max(sorted(samples), key=os.path.getsize)
    ss = pd.read_csv(p_ss)
    cov = ss.id.isin(test.id).mean()
    log(f"sample_submission ids: {len(ss):,} ({os.path.basename(p_ss)}) | test-file ids: {len(test):,} | covered by submission.csv: {cov:.3f}")
    if cov < 0.999:
        log("NOTE: submission.csv does NOT cover every id of the sample submission. Normal before the final day (public"
            " test only). ON THE FINAL DAY this means the new competition data (full test) is not attached.")
log(f"submission.csv = {SUBMIT} | our models {size/1e6:.1f} MB, {params:,} parameters + LM {LM_PARAMS:,} parameters"
    f" (~{LM_PARAMS*2/1e6:.0f} MB in fp16) = {(params + LM_PARAMS)/1e6:.0f}M parameters (limit 1B / 2 GB)"
    f" | total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ v4: v2 + Text Constrained's two LB wins (23 Nov)
def _make_v4():
    """v2's tested cells (data, features, GPT-2) + new config / validation / refit cells with candidate blends."""
    import copy as _copy
    find = lambda needle: next(i for i, c in enumerate(NB_V2) if c["cell_type"] == "code" and needle in "".join(c["source"]))
    i_cfg, i_data, i_lm, i_val = find("SUBMIT = "), find("tdata.load_train("), find("tlm.features("), find("rows, trees = [], {}")
    lm = "".join(NB_V2[i_lm]["source"]).replace("v2_test_lm.csv", "v4_test_lm.csv")
    cfg = "".join(NB_V2[i_cfg]["source"])
    a = cfg[cfg.index('VARIANTS = {"PCH": P_COLS'):cfg.index("DEVICES = [")]
    cfg = cfg.replace(a, '''LEX = tfeat.GROUPS["lexical"]
# LightGBM variants (all: humans + the 6 chat models; all with the 9 GPT-2 features)
VARIANTS = {"PCH_LM": P_COLS + tlm.COLS,                                                   # = v2
            "PCHm_LM": [c for c in P_COLS if c not in LEX] + tlm.COLS,                     # - lexical group
            "PCHLm_LM": [c for c in P_COLS if c not in LEX] + tfeat.PARAGRAPH_SAFE + tlm.COLS}   # + 8 paragraph features
# TF-IDF versions: trained on all generators (v1/v2) or on humans + the 6 chat models (Text Constrained v6)
TFIDF_GENS = {"all": None, "chat": CHAT}
# candidate submission: (LightGBM variant, TF-IDF version, TF-IDF rank-blend weight)
CANDS = {"PCH_LM_tf": ("PCH_LM", "all", 0.2),                 # v2 rebuilt (reference, do not submit)
         "PCH_LM_tfCH": ("PCH_LM", "chat", 0.2),              # + chat TF-IDF
         "PCHm_LM_tfCH": ("PCHm_LM", "chat", 0.2),            # + chat TF-IDF - lexical  (MAIN: both changes are LB-proven)
         "PCHm_LM_tfCH35": ("PCHm_LM", "chat", 0.35),         # same, TF-IDF weight 0.35
         "PCHLm_LM_tfCH": ("PCHLm_LM", "chat", 0.2)}          # same as MAIN + 8 paragraph features
''').replace('SUBMIT = "PCH_LM_tf"', 'SUBMIT = "PCHm_LM_tfCH"').replace("v2_log.txt", "v4_log.txt")
    assert 'SUBMIT = "PCHm_LM_tfCH"' in cfg and "CANDS" in cfg
    val = '''
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
vdf = df.iloc[va_i].reset_index(drop=True)
chat_rows = ((vdf.label == 0) | vdf.model.isin(CHAT)).to_numpy()
s_tf = {}
for name, gens in TFIDF_GENS.items():
    tf_i = np.flatnonzero(tdata.subsample_machines(df, tr & (is_human | (df.model.isin(gens).to_numpy() if gens else True)), TFIDF_PER_HUMAN, SEED))
    s_tf[name] = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i]).score([NORM[i] for i in va_i])
sv, trees = {}, {}
for v, cols in VARIANTS.items():
    m, X = fit_variant(cols, fit_i, es_i, rar)
    trees[v], sv[v] = m.n_trees, m.score_X(X(va_i))
    if v == "PCHm_LM":
        imp = m.importance()
        log(f"PCHm_LM: GPT-2 features' share of the gain {imp[tlm.COLS].sum():.3f}; top 10:", imp.head(10).round(3).to_dict())
rows = []
for k, (v, tfv, w) in CANDS.items():
    s = w * rank(s_tf[tfv]) + (1 - w) * rank(sv[v])
    att = tmetric.breakdown(vdf, s, "attack").set_index("attack")
    rows.append({**tmetric.report(vdf, s, k),
                 "chat_only_val": round(tmetric.tpr_at_fpr(vdf.label[chat_rows], s[chat_rows], vdf.domain[chat_rows]), 4),
                 "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4)})
log(pd.DataFrame(rows).to_string(index=False))
log("trees:", trees, "| main guide: chat_only_val; the public LB decides (Text Constrained: lexical looked bad on validation, helped on the LB)")
'''
    fin = '''
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
r_tf, size, params = {}, 0, 0
for name, gens in TFIDF_GENS.items():
    tf_i = np.flatnonzero(tdata.subsample_machines(df, allm & (is_human | (df.model.isin(gens).to_numpy() if gens else True)), TFIDF_PER_HUMAN, SEED))
    tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i])
    r_tf[name] = rank(tf.score(NORM_T))
    size += tf.save(os.path.join(OUTDIR, f"v4_tfidf_{name}.pkl"))
    params += tf.n_params()
st = {}
for v, cols in VARIANTS.items():
    m, _ = fit_variant(cols, fin_i, None, rar_all, rounds=int(np.ceil(trees[v] * 1.1)))
    size += m.save(OUTDIR, f"v4_{v}")
    params += m.n_params()
    st[v] = rank(m.score_X(m.matrix(BASE_T, test.text.tolist())))
    log(f"final {v}: {m.n_trees} trees, {len(fin_i):,} training rows")
cand = {k: w * r_tf[tfv] + (1 - w) * st[v] for k, (v, tfv, w) in CANDS.items()}
try:   # check: v2's file, if v2's Output is attached (same recipe -> Spearman ~1.0)
    ref = pd.read_csv(tdata.find_file("submission_PCH_LM_tf.csv", ROOTS)).set_index("id")["score"]
    common = test.id[test.id.isin(ref.index)]
    if len(common):
        mine = pd.Series(cand["PCH_LM_tf"], index=test.id).loc[common]
        log(f"check vs v2 submission_PCH_LM_tf.csv on {len(common):,} texts: Spearman {spearmanr(mine, ref.loc[common]).correlation:.6f}")
except FileNotFoundError:
    pass
log("rank agreement on test vs PCH_LM_tf (v2):", {k: round(spearmanr(cand["PCH_LM_tf"], s).correlation, 3) for k, s in cand.items()})
for k, s in cand.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_{k}.csv: {len(sub):,} rows")
log(f"submission.csv = {SUBMIT} | our models {size/1e6:.1f} MB, {params:,} parameters + GPT-2 {LM_PARAMS:,}"
    f" = {(params + LM_PARAMS)/1e6:.0f}M parameters (limit 1B / 2 GB) | total {(time.time()-T0)/60:.1f} min")
LOG.close()
'''
    return [
        md("""
# Text UNCONSTRAINED, v4: v2 (GPT-2 features) + Text Constrained's two leaderboard wins
**Why:** Text Constrained (23 Nov) improved its public score from 0.918 to 0.928 with two changes we did not have:
1. **TF-IDF trained on humans + the 6 chat models** (instead of all 11 generators): `v6_PCH_tfCH` 0.92657.
2. **Drop the "lexical" feature group** (word variety, once-only words, stop words, I/you): `v6_PCH_m_lexical` 0.92864.
   The test's newer models use a richer vocabulary than anything in training, so these features point the wrong way.
v4 puts both on top of our v2 (PCH + 9 GPT-2 features, public 0.92140), plus probes.
| File | Kaggle name | What |
|---|---|---|
| `submission.csv` = `submission_PCHm_LM_tfCH.csv` | **`v4_PCHm_LM_tfCH`** | v2 - lexical + chat TF-IDF (0.2) (MAIN) |
| `submission_PCHLm_LM_tfCH.csv` | `v4_PCHLm_LM_tfCH` | MAIN + 8 paragraph-layout features (Text Constrained v7 idea, LB not known yet) |
| `submission_PCHm_LM_tfCH35.csv` | `v4_PCHm_LM_tfCH35` | MAIN with TF-IDF weight 0.35 |
| `submission_PCH_LM_tfCH.csv` | `v4_PCH_LM_tfCH` | v2 + chat TF-IDF only |
| `submission_PCH_LM_tf.csv` | (do not submit) | v2 rebuilt (check line) |

**Rules:** GPT-2 only makes features; our LightGBM + TF-IDF give every score. ~125M parameters (limit 1B / 2 GB).
**Settings:** GPU T4 x2, Internet ON. Input: the Text Unconstrained data (optional: v2's Output for the check line).
~90 min. **Save back:** Output -> `text_detection/neural/models/v4/`.
"""),
        *_copy.deepcopy(NB_V2[1:i_cfg]),
        code(cfg),
        *_copy.deepcopy(NB_V2[i_cfg + 1:i_lm]),
        code(lm),
        md("## 3. Honest split-1 validation (same rows for every candidate; main guide: chat_only_val)"),
        code(val),
        md("## 4. Refit on all data (same rows as v2's final model), submissions, size"),
        code(fin),
    ]


NB_V4 = _make_v4()


# ------------------------------------------------------------------ v5: less TF-IDF + ensemble with Constrained's best
# A candidate = parts that are rank-averaged; a part = (LightGBM variant, TF-IDF weight); TF-IDF = all generators.
V5_CANDS = {"LM_tf": [("PCH_LM", 0.2)],                       # v2 rebuilt (reference)
            "Cbest_tf": [("PCHm", 0.2)],                      # Text Constrained's best recipe (v6_PCH_m_lexical, 0.92864)
            "ENS": [("PCH_LM", 0.2), ("PCHm", 0.2)],          # MAIN: the two rank-averaged
            "LM_tf10": [("PCH_LM", 0.1)], "LM_tf0": [("PCH_LM", 0.0)],
            "ENS_tf10": [("PCH_LM", 0.1), ("PCHm", 0.1)]}
BLEND_CODE = '''
def blend(parts, s_model, s_tf):
    """One part: w * rank(TF-IDF) + (1 - w) * rank(model), exactly as v1/v2. Several parts: average of their ranks."""
    one = lambda v, w: w * rank(s_tf) + (1 - w) * rank(s_model[v])
    return one(*parts[0]) if len(parts) == 1 else np.mean([rank(one(v, w)) for v, w in parts], axis=0)
'''


def _make_v5():
    import copy as _copy
    find = lambda needle: next(i for i, c in enumerate(NB_V2) if c["cell_type"] == "code" and needle in "".join(c["source"]))
    i_cfg, i_lm = find("SUBMIT = "), find("tlm.features(")
    lm = "".join(NB_V2[i_lm]["source"]).replace("v2_test_lm.csv", "v5_test_lm.csv")
    cfg = "".join(NB_V2[i_cfg]["source"])
    a = cfg[cfg.index('VARIANTS = {"PCH": P_COLS'):cfg.index("DEVICES = [")]
    cfg = cfg.replace(a, f'''LEX = tfeat.GROUPS["lexical"]
# LightGBM variants (both: humans + the 6 chat models)
VARIANTS = {{"PCH_LM": P_COLS + tlm.COLS,                    # = v2 (with the 9 GPT-2 features)
            "PCHm": [c for c in P_COLS if c not in LEX]}}     # = Text Constrained's best (no GPT-2, no lexical group)
CANDS = {V5_CANDS!r}
''').replace('SUBMIT = "PCH_LM_tf"', 'SUBMIT = "ENS"').replace("v2_log.txt", "v5_log.txt")
    assert 'SUBMIT = "ENS"' in cfg and "CANDS" in cfg
    val = BLEND_CODE + '''
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
vdf = df.iloc[va_i].reset_index(drop=True)
chat_rows = ((vdf.label == 0) | vdf.model.isin(CHAT)).to_numpy()
tf_i = np.flatnonzero(tdata.subsample_machines(df, tr, TFIDF_PER_HUMAN, SEED))
s_tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i]).score([NORM[i] for i in va_i])
sv, trees = {}, {}
for v, cols in VARIANTS.items():
    m, X = fit_variant(cols, fit_i, es_i, rar)
    trees[v], sv[v] = m.n_trees, m.score_X(X(va_i))
rows = []
for k, parts in CANDS.items():
    s = blend(parts, sv, s_tf)
    att = tmetric.breakdown(vdf, s, "attack").set_index("attack")
    rows.append({**tmetric.report(vdf, s, k),
                 "chat_only_val": round(tmetric.tpr_at_fpr(vdf.label[chat_rows], s[chat_rows], vdf.domain[chat_rows]), 4),
                 "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4)})
log(pd.DataFrame(rows).to_string(index=False))
log("trees:", trees, "| validation rank agreement PCH_LM vs PCHm:", round(spearmanr(sv["PCH_LM"], sv["PCHm"]).correlation, 3))
'''
    fin = '''
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
tf_all_i = np.flatnonzero(tdata.subsample_machines(df, allm, TFIDF_PER_HUMAN, SEED))
tf_all = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_all_i], y[tf_all_i])
t_tf = tf_all.score(NORM_T)
size, params = tf_all.save(os.path.join(OUTDIR, "v5_tfidf.pkl")), tf_all.n_params()
st = {}
for v, cols in VARIANTS.items():
    m, _ = fit_variant(cols, fin_i, None, rar_all, rounds=int(np.ceil(trees[v] * 1.1)))
    size += m.save(OUTDIR, f"v5_{v}")
    params += m.n_params()
    st[v] = m.score_X(m.matrix(BASE_T, test.text.tolist()))
    log(f"final {v}: {m.n_trees} trees, {len(fin_i):,} training rows")
# every model's raw scores (validation + test): later blends / explanations need no retraining
np.savez(os.path.join(OUTDIR, "v5_components.npz"), val_id=vdf.id.to_numpy().astype(str), val_label=vdf.label.to_numpy(),
         val_domain=vdf.domain.to_numpy().astype(str), val_model=vdf.model.to_numpy().astype(str), val_tf=s_tf,
         **{f"val_{v}": s for v, s in sv.items()}, test_id=test.id.to_numpy().astype(str), test_tf=t_tf,
         **{f"test_{v}": s for v, s in st.items()})
cand = {k: blend(parts, st, t_tf) for k, parts in CANDS.items()}
for name, ref_file, k in (("v2", "submission_PCH_LM_tf.csv", "LM_tf"), ("Constrained v6", "submission_PCH_m_lexical_tf.csv", "Cbest_tf")):
    try:   # checks, if those Outputs are attached: same recipes -> Spearman ~1.0
        ref = pd.read_csv(tdata.find_file(ref_file, ROOTS)).set_index("id")["score"]
        common = test.id[test.id.isin(ref.index)]
        if len(common):
            mine = pd.Series(cand[k], index=test.id).loc[common]
            log(f"check {k} vs {name} {ref_file}: Spearman {spearmanr(mine, ref.loc[common]).correlation:.6f}")
    except FileNotFoundError:
        pass
log("rank agreement on test vs LM_tf (v2):", {k: round(spearmanr(cand["LM_tf"], s).correlation, 3) for k, s in cand.items()})
for k, s in cand.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_{k}.csv: {len(sub):,} rows")
log(f"submission.csv = {SUBMIT} | our models {size/1e6:.1f} MB, {params:,} parameters + GPT-2 {LM_PARAMS:,}"
    f" = {(params + LM_PARAMS)/1e6:.0f}M parameters (limit 1B / 2 GB) | total {(time.time()-T0)/60:.1f} min")
LOG.close()
'''
    return [
        md("""
# Text UNCONSTRAINED, v5: less TF-IDF + ensemble with Text Constrained's best recipe
**Why (analysis after v4, findings 4-5):**
- TF-IDF weight 0.2 -> 0.35 cost 0.041 on the LB (v4): the TF-IDF part learns exact words of the 2023 training
  generators, which transfer badly; with GPT-2 the feature model may not need it -> weights 0.1 and 0.
- Our v2 (GPT-2 features, 0.92140) and Text Constrained's best (no GPT-2, no lexical group, 0.92864) rank the test
  only 0.906 alike: two good models making different mistakes -> their rank average (ensemble) may beat both.
| File | Kaggle name | What |
|---|---|---|
| `submission.csv` = `submission_ENS.csv` | **`v5_ENS`** | 0.5 v2 + 0.5 Constrained-best recipe (rank average) |
| `submission_LM_tf10.csv` | `v5_LM_tf10` | v2 with TF-IDF weight 0.1 |
| `submission_LM_tf0.csv` | `v5_LM_tf0` | v2 without TF-IDF |
| `submission_ENS_tf10.csv` | `v5_ENS_tf10` | ensemble, both parts with TF-IDF 0.1 |
| `submission_LM_tf.csv`, `submission_Cbest_tf.csv` | do not submit | references: v2, Constrained v6_PCH_m_lexical (check lines) |

**Rules:** GPT-2 only makes features; our LightGBM + TF-IDF give every score. ~125M parameters (limit 1B / 2 GB).
**Settings:** GPU T4 x2, Internet ON. Input: the Text Unconstrained data. ~75 min.
**Save back:** Output -> `text_detection/neural/models/v5/` (`v5_components.npz` = every model's raw scores).
"""),
        *_copy.deepcopy(NB_V2[1:i_cfg]),
        code(cfg),
        *_copy.deepcopy(NB_V2[i_cfg + 1:i_lm]),
        code(lm),
        md("## 3. Honest split-1 validation (same rows for every candidate; main guide: chat_only_val)"),
        code(val),
        md("## 4. Refit on all data, submissions, saved component scores, size"),
        code(fin),
    ]


NB_V5 = _make_v5()


# ------------------------------------------------------------------ v6: + generated modern AI texts (gen_modern)
# A part = (LightGBM variant, TF-IDF weight, TF-IDF version); several parts = rank average.
V6_VARIANTS = {"PCH_LM": ("P_COLS + tlm.COLS", 0), "PCHm": ("PCHM_COLS", 0),
               "G_PCH_LM": ("P_COLS + tlm.COLS", 1), "G3_PCH_LM": ("P_COLS + tlm.COLS", 3), "G_PCHm": ("PCHM_COLS", 1)}
V6_CANDS = {"LM_tf": [("PCH_LM", 0.2, "all")],                                   # v2 (reference)
            "ENS": [("PCH_LM", 0.2, "all"), ("PCHm", 0.2, "all")],               # v5 ENS (reference)
            "G_LM_tf": [("G_PCH_LM", 0.2, "gen")],                               # MAIN: v2 + generated texts
            "G3_LM_tf": [("G3_PCH_LM", 0.2, "gen")],                             # generated texts counted 3x
            "G_LM_tf10": [("G_PCH_LM", 0.1, "gen")],
            "G_ENS": [("G_PCH_LM", 0.2, "gen"), ("G_PCHm", 0.2, "gen")]}


def _make_v6():
    import copy as _copy
    cfg = "".join(NB_V2[11]["source"])
    a = cfg[cfg.index('VARIANTS = {"PCH": P_COLS'):cfg.index("DEVICES = [")]
    assert "SUBMIT = \"PCH_LM_tf\"" in cfg
    cfg = cfg.replace(a, "LEX = tfeat.GROUPS[\"lexical\"]\nPCHM_COLS = [c for c in P_COLS if c not in LEX]     # Text Constrained's best recipe (no lexical)\n"
                      "# LightGBM variants: (feature columns, how many times the generated texts are added; 0 = not used)\n"
                      "VARIANTS = {" + ", ".join(f'"{k}": ({c}, {r})' for k, (c, r) in V6_VARIANTS.items()) + "}\n"
                      f"CANDS = {V6_CANDS!r}\n"
                      "HOLD = \"gen-phi\"        # our own test: this generator family is NEVER trained on during validation\n"
                      "GEN_AUG = 0.4            # share of generated texts that also get one attacked copy (like Set B)\n")
    cfg = cfg.replace('SUBMIT = "PCH_LM_tf"', 'SUBMIT = "G_LM_tf"').replace("v2_log.txt", "v6_log.txt")
    cfg = cfg.replace("import tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel, tlm\nfor m in (tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel, tlm):",
                      "import tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel, tlm, taug\nfor m in (tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel, tlm, taug):")
    assert "taug" in cfg and 'SUBMIT = "G_LM_tf"' in cfg
    data = "".join(NB_V2[13]["source"])
    a = 'df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))\n'
    assert a in data
    data = data.replace(a, a + '''try:
    gen = pd.read_csv(tdata.find_file("gen_modern.csv", ROOTS))
except FileNotFoundError:
    raise RuntimeError("gen_modern.csv not found: Add Input -> the Output of the gen_modern notebook")
# generated texts become machine rows of a third set "G"; they keep their prompt's source document, so the
# source-grouped split puts them on the same side as that document's human text (no leakage)
rng_g = np.random.default_rng(SEED + 7)
augs = {**taug.AUGS, **taug.WORD_AUGS}
grows = []
for r in gen.itertuples(index=False):
    grows.append(dict(id=r.id, source_id=r.source_id, adv_source_id=r.id, model=r.model, attack="none", domain=r.domain, text=r.generation))
    if rng_g.random() < GEN_AUG:
        t2, k = taug.augment_one(r.generation, rng_g, augs)
        grows.append(dict(id=f"{r.id}_{k}", source_id=r.source_id, adv_source_id=r.id, model=r.model, attack=k, domain=r.domain, text=t2))
G = pd.DataFrame(grows).assign(set="G", decoding="sampling", repetition_penalty="no", label=np.int8(1))
n_orig = len(df)
df = pd.concat([df, G[df.columns]], ignore_index=True)
is_gen = np.arange(len(df)) >= n_orig
log(f"generated texts: {len(gen):,} + {int((G.attack != 'none').sum()):,} attacked copies", G.groupby("model").size().to_dict())
''')
    data = data.replace("chat_mask = is_human | df.model.isin(CHAT).to_numpy()",
                        "chat_mask = is_human | df.model.isin(CHAT).to_numpy()            # (generated rows are not in it: added explicitly)\nis_hold = is_gen & (df.model == HOLD).to_numpy()")
    lm = "".join(NB_V2[15]["source"])
    for x, z in (("va_i = np.flatnonzero(tdata.subsample_machines(df, va, EVAL_PER_HUMAN, SEED))",
                  "va_i = np.flatnonzero(tdata.subsample_machines(df, va & ~is_gen, EVAL_PER_HUMAN, SEED))\n"
                  "g_tr = np.flatnonzero(is_gen & tr & ~es & ~is_hold)     # generated texts for validation training (no Phi)\n"
                  "g_es = np.flatnonzero(is_gen & es & ~is_hold)\n"
                  "g_va = np.flatnonzero(is_gen & va & ~is_hold)          # seen families, validation sources\n"
                  "g_hold = np.flatnonzero(is_hold & va)                  # OUR OWN TEST: never-seen family, validation sources\n"
                  "g_all = np.flatnonzero(is_gen)                         # final model: every generated text"),
                 ("LT = tlm.features(NORM_T, tok, models, DEVICES, MAX_TOKENS, LM_BATCH, log=log)",
                  "LG = tlm.features([NORM[i] for i in g_all], tok, models, DEVICES, MAX_TOKENS, LM_BATCH)   # own pass: keeps v2's batches identical\n"
                  "LT = tlm.features(NORM_T, tok, models, DEVICES, MAX_TOKENS, LM_BATCH, log=log)"),
                 ("LMF.iloc[need] = L.to_numpy()", "LMF.iloc[need] = L.to_numpy()\nLMF.iloc[g_all] = LG.to_numpy()"),
                 ("v2_test_lm.csv", "v6_test_lm.csv")):
        assert x in lm, x
        lm = lm.replace(x, z)
    lm += '''
def rows_with_gen(base_idx, gen_idx, rep):
    """Training rows: the usual rows + the generated texts `rep` times (rep 3 = they count 3x)."""
    return np.concatenate([base_idx] + [gen_idx] * rep) if rep else base_idx
'''
    val = '''
def blend(parts, s_model, s_tf):
    one = lambda v, w, tv: w * rank(s_tf[tv]) + (1 - w) * rank(s_model[v])
    return one(*parts[0]) if len(parts) == 1 else np.mean([rank(one(*p)) for p in parts], axis=0)

rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es & ~is_gen)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
E = np.concatenate([va_i, g_va, g_hold])          # judged rows: usual validation + generated texts of validation sources
nb = len(va_i)
vdf = df.iloc[E].reset_index(drop=True)
base = np.arange(len(E)) < nb
chat_rows = base & ((vdf.label == 0) | vdf.model.isin(CHAT)).to_numpy()
hum = base & (vdf.label == 0).to_numpy()
new_rows = hum | (vdf.model == HOLD).to_numpy()                       # humans + the never-seen family (Phi)
seen_rows = hum | (~base & (vdf.model != HOLD).to_numpy())            # humans + Qwen / SmolLM texts
tf_i = np.flatnonzero(tdata.subsample_machines(df, tr & ~is_gen, TFIDF_PER_HUMAN, SEED))
s_tf = {}
for tv, extra in (("all", []), ("gen", [g_tr])):
    ii = np.concatenate([tf_i] + extra)
    s_tf[tv] = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in ii], y[ii]).score([NORM[i] for i in E])
sv, trees = {}, {}
for v, (cols, rep) in VARIANTS.items():
    m, X = fit_variant(cols, rows_with_gen(fit_i, g_tr, rep), rows_with_gen(es_i, g_es, rep), rar)
    trees[v], sv[v] = m.n_trees, m.score_X(X(E))
g = lambda mask, s: round(tmetric.tpr_at_fpr(vdf.label[mask], s[mask], vdf.domain[mask]), 4)
rows = []
for k, parts in CANDS.items():
    s = blend(parts, sv, s_tf)
    att = tmetric.breakdown(vdf[base], s[base], "attack").set_index("attack")
    rows.append({**tmetric.report(vdf[base], s[base], k), "chat_only_val": g(chat_rows, s),
                 "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4),
                 "NEW_GEN_phi": g(new_rows, s), "seen_gen": g(seen_rows, s)})
log(pd.DataFrame(rows).to_string(index=False))
log(f"trees: {trees} | judged: {nb:,} usual validation rows, {len(g_va):,} Qwen/SmolLM + {len(g_hold):,} Phi texts of validation sources")
log("NEW_GEN_phi = humans vs texts of a generator family that NO model here trained on (our own 'new generator' test)")
'''
    fin = '''
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all & ~is_gen)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
tf_all_i = np.flatnonzero(tdata.subsample_machines(df, allm & ~is_gen, TFIDF_PER_HUMAN, SEED))
t_tf, size, params = {}, 0, 0
for tv, extra in (("all", []), ("gen", [g_all])):
    ii = np.concatenate([tf_all_i] + extra)
    tfm = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in ii], y[ii])
    t_tf[tv] = tfm.score(NORM_T)
    size += tfm.save(os.path.join(OUTDIR, f"v6_tfidf_{tv}.pkl"))
    params += tfm.n_params()
st = {}
for v, (cols, rep) in VARIANTS.items():
    m, _ = fit_variant(cols, rows_with_gen(fin_i, g_all, rep), None, rar_all, rounds=int(np.ceil(trees[v] * 1.1)))
    size += m.save(OUTDIR, f"v6_{v}")
    params += m.n_params()
    st[v] = m.score_X(m.matrix(BASE_T, test.text.tolist()))
    log(f"final {v}: {m.n_trees} trees, {len(fin_i) + rep * len(g_all):,} training rows")
np.savez(os.path.join(OUTDIR, "v6_components.npz"), val_id=vdf.id.to_numpy().astype(str), val_label=vdf.label.to_numpy(),
         val_domain=vdf.domain.to_numpy().astype(str), val_model=vdf.model.to_numpy().astype(str),
         **{f"val_tf_{k}": s for k, s in s_tf.items()}, **{f"val_{v}": s for v, s in sv.items()},
         test_id=test.id.to_numpy().astype(str), **{f"test_tf_{k}": s for k, s in t_tf.items()}, **{f"test_{v}": s for v, s in st.items()})
cand = {k: blend(parts, st, t_tf) for k, parts in CANDS.items()}
try:
    ref = pd.read_csv(tdata.find_file("submission_PCH_LM_tf.csv", ROOTS)).set_index("id")["score"]
    common = test.id[test.id.isin(ref.index)]
    if len(common):
        log(f"check LM_tf vs v2 submission_PCH_LM_tf.csv: Spearman {spearmanr(pd.Series(cand['LM_tf'], index=test.id).loc[common], ref.loc[common]).correlation:.6f}")
except FileNotFoundError:
    pass
log("rank agreement on test vs LM_tf (v2):", {k: round(spearmanr(cand["LM_tf"], s).correlation, 3) for k, s in cand.items()})
for k, s in cand.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_{k}.csv: {len(sub):,} rows")
log(f"submission.csv = {SUBMIT} | our models {size/1e6:.1f} MB, {params:,} parameters + GPT-2 {LM_PARAMS:,}"
    f" = {(params + LM_PARAMS)/1e6:.0f}M parameters (limit 1B / 2 GB) | total {(time.time()-T0)/60:.1f} min")
LOG.close()
'''
    return [
        md("""
# Text UNCONSTRAINED, v6: + modern AI texts we generated (`gen_modern`)
**Why (option C of the post-v4 analysis):** the test is written by newer chat assistants than our 11 training generators. The
`gen_modern` notebook had 3 small 2024 instruct models (Qwen2.5-1.5B, SmolLM2-1.7B, Phi-3.5-mini) write texts for
the training prompts. v6 adds them to training as machine texts (40% also get one attacked copy, like Set B).
**Our own test:** during validation no model trains on the Phi texts; `NEW_GEN_phi` = humans vs Phi texts = how well
a model catches a generator family it has never seen (the real test's situation). The final models use all 3.
| File | Kaggle name | What |
|---|---|---|
| `submission.csv` = `submission_G_LM_tf.csv` | **`v6_G_LM_tf`** | v2 + generated texts (TF-IDF also sees them) |
| `submission_G3_LM_tf.csv` | `v6_G3_LM_tf` | generated texts counted 3x |
| `submission_G_ENS.csv` | `v6_G_ENS` | ensemble (v5 idea) with generated texts in both parts |
| `submission_G_LM_tf10.csv` | `v6_G_LM_tf10` | as MAIN, TF-IDF weight 0.1 |
| `submission_LM_tf.csv`, `submission_ENS.csv` | do not submit | references (= v2, v5 ENS) |
**Settings:** GPU T4 x2, Internet ON. **Inputs:** the Text Unconstrained data + the Output of `gen_modern`.
~100 min. **Save back:** Output -> `text_detection/neural/models/v6/`.
"""),
        *_copy.deepcopy(NB_V2[1:11]),
        code(cfg),
        md("## 1. Data (+ generated texts), features, look-alike table"),
        code(data),
        md("## 2. Which texts need GPT-2 features (+ all generated texts), then GPT-2 reads them"),
        code(lm),
        md("## 3. Validation: usual rows + our own never-seen-generator test (NEW_GEN_phi)"),
        code(val),
        md("## 4. Refit on all data (+ every generated text), submissions, saved component scores, size"),
        code(fin),
    ]


NB_V6 = _make_v6()


# ------------------------------------------------------------------ gen_modern: generate modern AI training texts
NB_GEN = [
    md("""
# Text UNCONSTRAINED: generate modern AI texts for training (`gen_modern`)
**Why (option C of the post-v4 analysis):** the test is written by newer chat assistants than our 11 training generators. Three
small 2024 instruct models (ungated, fit a T4) write texts for the training rows' own prompts; v6 adds them to
training as machine texts, and keeps one family (Phi) aside as **our own "never-seen generator" test**.
| Family | Model | Size |
|---|---|---|
| `gen-qwen` | Qwen/Qwen2.5-1.5B-Instruct | 1.5B |
| `gen-smollm` | HuggingFaceTB/SmolLM2-1.7B-Instruct | 1.7B |
| `gen-phi` | microsoft/Phi-3.5-mini-instruct | 3.8B |
**Rules:** "data generated with LLMs" is allowed in Unconstrained (described in the report); the generators only
make TRAINING texts, never see the test, and are not part of the prediction pipeline (not counted in the size limit).
Reproducible: fixed prompt sample + seeds, all code below.
**Settings:** GPU T4 x2, Internet ON. Input: the Text Unconstrained data. ~1.5 h (each model has a time budget).
**Output:** `gen_modern.csv` (`id, source_id, model, domain, prompt, generation`) + `gen_log.txt`
-> attach this notebook's Output to v6. Save back: `text_detection/neural/models/gen_modern/`.
"""),
    writefile("tdata.py"),
    writefile_unc("tgen.py"),
    code("""
import os, sys, time, importlib
import numpy as np, pandas as pd
import torch
sys.path.insert(0, ".")
import tdata, tgen
for m in (tdata, tgen):
    importlib.reload(m)

DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
SEED = 42
N_PER_MODEL = 12 if DRY else 1500          # texts asked from each model (balanced over the 8 domains)
MAX_NEW = 30 if DRY else 450               # new tokens per text (~330 words; training chat texts: median 253 words)
MIN_WORDS = 3 if DRY else 40               # shorter outputs (refusals, empty) are dropped
BUDGET_MIN = {"gen-qwen": 25, "gen-smollm": 25, "gen-phi": 40}
MODELS = [(f, os.environ["TEXT_GEN_MODEL"], 4) for f, _, _ in tgen.MODELS] if DRY else tgen.MODELS
DEVICES = [f"cuda:{k}" for k in range(torch.cuda.device_count())] or ["cpu"]
LOG = open(os.path.join(OUTDIR, "gen_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
if not DRY and DEVICES == ["cpu"]:
    raise RuntimeError("No GPU: Settings -> Accelerator -> GPU T4 x2, Internet ON, then run again")
T0 = time.time()
log("devices:", DEVICES, "| models:", [n for _, n, _ in MODELS], "| per model:", N_PER_MODEL)
"""),
    code("""
prompts = tgen.pick_prompts(tdata.find_file("train.csv", ROOTS), N_PER_MODEL, len(MODELS), SEED)
rows = []
for (fam, name, bs), P in zip(MODELS, prompts):
    t = time.time()
    texts = tgen.generate(name, P.prompt.tolist(), DEVICES, bs, MAX_NEW, BUDGET_MIN[fam] * 60, SEED, log)
    kept = 0
    for k, (r, tx) in enumerate(zip(P.itertuples(index=False), texts)):
        c = tgen.clean(tx) if tx is not None else ""
        if len(c.split()) >= MIN_WORDS:
            rows.append({"id": f"{fam}_{k}", "source_id": r.source_id, "model": fam, "domain": r.domain,
                         "prompt": r.prompt, "generation": c})
            kept += 1
    g = pd.DataFrame([x for x in rows if x["model"] == fam])
    st = ""
    if len(g):
        w = g.generation.str.split().str.len()
        st = (f" | words median {w.median():.0f} | markdown {g.generation.str.contains(r'(?m)^#|[*][*]|^[ ]*[-*] ').mean():.2f}"
              f" | em dash {g.generation.str.contains('—').mean():.2f} | blank lines {g.generation.str.contains(chr(10) + chr(10)).mean():.2f}")
    log(f"{fam} ({name}): asked {len(P)}, generated {sum(x is not None for x in texts)}, kept {kept} in {(time.time()-t)/60:.1f} min" + st)
    if len(g):
        log("  example:", g.generation.iloc[0][:300].replace(chr(10), " / "))
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
out = pd.DataFrame(rows)
out.to_csv(os.path.join(OUTDIR, "gen_modern.csv"), index=False)
log(f"gen_modern.csv: {len(out):,} texts", out.groupby(["model", "domain"]).size().unstack(fill_value=0).to_string(),
    f"| total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ v3: v2 + Qwen2.5-0.5B features, + final-day mode
# Filled from the v3 full run's log ("final ...: N trees"); used only by MODE = "final" (skips validation).
V3_FINAL_ROUNDS = {}

NB_V3 = [
    md("""
# Text UNCONSTRAINED, v3: v2 + features from a second, modern language model (Qwen2.5-0.5B)
**What it does:** v2_PCH_LM_tf (public 0.92140) used GPT-2 (2019). v3 adds the same 9 "how predictable is this text"
features from **Qwen2.5-0.5B** (2024, 494M parameters), which has seen modern chat-assistant text, like the test's.
| File | Kaggle name | What |
|---|---|---|
| `submission.csv` = `submission_PCH_LM2_tf.csv` | **`v3_PCH_LM2_tf`** | PCH + GPT-2 + Qwen features (9 + 9) |
| `submission_PCH_QW_tf.csv` | (maybe, if validation says so) | PCH + Qwen features only |
| `submission_PCH_LM_tf.csv` | (do not submit) | v2 rebuilt: must equal v2's file (check line) |

**Rules:** the LMs only make features; our LightGBM gives every score. Size: GPT-2 124M + Qwen 494M + ours ~1M =
~620M parameters, ~1.24 GB in fp16 (limit 1B / 2 GB, our margin 800M / 1.6 GB).

**Settings:** Accelerator **GPU T4 x2**, **Internet ON**. **Inputs:** the Text Unconstrained data. Optional: v2's
Output (check line). `MODE = "full"` (default): validation + submissions, ~2.5-3 h.
`MODE = "final"` (final day, after V3_FINAL_ROUNDS is filled in): no validation, the LMs read only the final
training texts + the test, ~1.5-2 h, same files.
**Submit:** `submission.csv` -> `v3_PCH_LM2_tf` on the Unconstrained page. **Save back:** Output -> `models/v3/`.
"""),
    *[writefile(m) for m in MODULES02],
    writefile_unc("tlm.py"),
    code(f"""
import json, os, sys, time, importlib
import numpy as np, pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
sys.path.insert(0, ".")
import tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel, tlm
for m in (tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel, tlm):
    importlib.reload(m)

MODE = os.environ.get("TEXT_MODE", "full")            # "full" or "final"
FINAL_ROUNDS = json.loads(os.environ.get("TEXT_FINAL_ROUNDS", "null")) or {V3_FINAL_ROUNDS!r}
SUBMIT = "PCH_LM2_tf"
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SPLIT = ("news", "mistral-chat")
VAL_FRAC, ES_FRAC, PER_HUMAN, TFIDF_PER_HUMAN, MAX_CHARS, RARITY_TEXTS, SEED = 0.15, 0.10, 8, 4, 3000, 100_000, 42
TFIDF_W = 0.2
EVAL_PER_HUMAN = 8
MAX_TOKENS = 256
# (prefix, model, batch size): GPT-2 exactly as in v2; Qwen has a 3x bigger vocabulary -> smaller batches
LMS = [("lm", os.environ.get("TEXT_LM", tlm.DEFAULT_LM), 16), ("qw", os.environ.get("TEXT_LM2", tlm.QWEN_LM), 8)]
NOISE = ["length", "sentences", "case", "repetition"]
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
P_COLS = [c for g, cs in tfeat.GROUPS.items() if g not in NOISE for c in cs] + tfmodel.RARITY_COLS
GPT2_COLS, QW_COLS = tlm.cols("lm"), tlm.cols("qw")
VARIANTS = {{"PCH_LM": P_COLS + GPT2_COLS, "PCH_LM2": P_COLS + GPT2_COLS + QW_COLS, "PCH_QW": P_COLS + QW_COLS,
            "LM2": GPT2_COLS + QW_COLS}}           # all: humans + the 6 chat models; "LM2" (LMs alone) = diagnostic
SUBMITTED = ["PCH_LM", "PCH_LM2", "PCH_QW"]
DEVICES = [f"cuda:{{k}}" for k in range(torch.cuda.device_count())] or ["cpu"]

LOG = open(os.path.join(OUTDIR, f"v3_{{MODE}}_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
pd.set_option("display.width", 250, "display.max_columns", 40)
T0 = time.time()
assert MODE in ("full", "final"), MODE
if MODE == "final" and not all(v in FINAL_ROUNDS for v in SUBMITTED):
    raise RuntimeError("MODE='final' needs V3_FINAL_ROUNDS (tree counts) from a full run's log")
if not DRY and DEVICES == ["cpu"]:
    raise RuntimeError("No GPU: Settings -> Accelerator -> GPU T4 x2 (or P100), then run again")
log("mode:", MODE, "| devices:", DEVICES, [torch.cuda.get_device_name(d) for d in DEVICES] if DEVICES[0] != "cpu" else "",
    "| LMs:", [m for _, m, _ in LMS])
"""),
    md("## 1. Data, features, look-alike table (same as v1/v2)"),
    code("""
df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
pt = tdata.find_test(ROOTS)
test = tdata.load_test(pt)
learned, _ = tnorm.learn_map(df)
tnorm.set_extra_map(learned)
json.dump(learned, open(os.path.join(OUTDIR, "homoglyph_map.json"), "w", encoding="utf-8"), ensure_ascii=False)
y = df.label.to_numpy()
TEXTS = df.text.tolist()
t = time.time()
F = tfeat.features(TEXTS, N_JOBS)
FT = tfeat.features(test.text.tolist(), N_JOBS)
NORM = [tnorm.normalize(x) for x in TEXTS]
NORM_T = [tnorm.normalize(x) for x in test.text]
log(f"test file {pt}: {len(test):,} texts | train {len(df):,} | features + cleaning {time.time()-t:.0f}s | look-alike chars {len(learned)}")
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
is_human = y == 0
chat_mask = is_human | df.model.isin(CHAT).to_numpy()
"""),
    md("""
## 2. Which texts need LM features, then GPT-2 and Qwen read them
Full mode: validation training / stopping / judged rows + final training rows + test (as v2). Final mode: only
the final training rows + the test. Qwen runs in fp16 only if a precision check passes (some Qwen versions overflow
in fp16); otherwise fp32 (slower, same numbers).
"""),
    code("""
tr, va = tsplit.make_split(df, SPLIT[0], SPLIT[1], VAL_FRAC, SEED)
es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
fit_i = np.flatnonzero(tdata.subsample_machines(df, tr & ~es & chat_mask, PER_HUMAN, SEED))
es_i = np.flatnonzero(tdata.subsample_machines(df, es & chat_mask, PER_HUMAN, SEED))
va_i = np.flatnonzero(tdata.subsample_machines(df, va, EVAL_PER_HUMAN, SEED))
allm = np.ones(len(df), bool)
fin_i = np.flatnonzero(tdata.subsample_machines(df, allm & chat_mask, PER_HUMAN, SEED))
need = np.unique(np.concatenate([fit_i, es_i, va_i, fin_i] if MODE == "full" else [fin_i]))
log(f"rows: val-train {len(fit_i):,}, val-stop {len(es_i):,}, validation {len(va_i):,}, final {len(fin_i):,}"
    f" -> {len(need):,} distinct texts + {len(test):,} test texts for each LM")
NEED_T = [NORM[i] for i in need]
LM_PARAMS, parts, parts_t = {}, [], []
probe = [t for t in NEED_T[:4000:20] if t][:64]
for prefix, name, bs in LMS:
    t = time.time()
    tok, m0 = tlm.load(name, DEVICES[0])
    half = True
    if DEVICES[0] != "cpu":      # precision check: fp16 vs fp32 on 64 texts
        a = tlm.features(probe, tok, [m0], DEVICES[:1], MAX_TOKENS, bs, prefix=prefix)
        _, m32 = tlm.load(name, DEVICES[0], half=False)
        b = tlm.features(probe, tok, [m32], DEVICES[:1], MAX_TOKENS, bs, prefix=prefix)
        del m32
        torch.cuda.empty_cache()
        diff = float(np.nanmax((a - b).abs().to_numpy() / (b.std().to_numpy() + 1e-3)))   # in units of each feature's spread
        half = bool(a.notna().all().all()) and diff < 0.1
        log(f"{name}: fp16 vs fp32 on {len(probe)} texts: max difference {diff:.4f} std, missing {int(a.isna().sum().sum())}"
            f" -> {'fp16' if half else 'fp32'}")
        if not half:
            del m0
            torch.cuda.empty_cache()
            tok, m0 = tlm.load(name, DEVICES[0], half=False)
    models = [m0] + [tlm.load(name, d, half=half)[1] for d in DEVICES[1:]]
    LM_PARAMS[name] = tlm.n_params(m0)
    parts.append(tlm.features(NEED_T, tok, models, DEVICES, MAX_TOKENS, bs, log=log, every=1000, prefix=prefix))
    parts_t.append(tlm.features(NORM_T, tok, models, DEVICES, MAX_TOKENS, bs, prefix=prefix))
    dt = time.time() - t
    log(f"{name}: {len(need) + len(test):,} texts in {dt/60:.1f} min ({(len(need) + len(test))/max(dt, 1e-9):.0f} texts/s)"
        f" | {LM_PARAMS[name]:,} parameters | texts with missing values {int(parts[-1].isna().any(axis=1).sum())}")
    del models, m0
    if DEVICES[0] != "cpu":
        torch.cuda.empty_cache()
L = pd.concat(parts, axis=1)
LT = pd.concat(parts_t, axis=1)
LMF = pd.DataFrame(np.full((len(df), L.shape[1]), np.nan, np.float32), columns=L.columns)
LMF.iloc[need] = L.to_numpy()
BASE = pd.concat([F.reset_index(drop=True), LMF], axis=1)
BASE_T = pd.concat([FT.reset_index(drop=True), LT], axis=1)
LT.assign(id=test.id.to_numpy()).to_csv(os.path.join(OUTDIR, "v3_test_lm.csv"), index=False)

def fit_variant(cols, idx, es_idx, rarity, rounds=None):
    use_r = any(c in tfmodel.RARITY_COLS for c in cols)
    m = tfmodel.FeatureModel(use_rarity=use_r, n_threads=N_JOBS)
    m.rarity, m.cols = (rarity if use_r else None), cols
    X = lambda ii: m.matrix(BASE.iloc[ii], [TEXTS[i] for i in ii])
    if rounds is None:
        m.fit(X(idx), y[idx], X(es_idx), y[es_idx])
    else:
        m.fit(X(idx), y[idx], rounds=rounds)
    return m, X
"""),
    md("""
## 3. Honest split-1 validation (full mode only)
Main guide: **chat_only_val** (+ paraphrase_tpr). `PCH_LM_tf` = v2's model on the same rows, so v3 vs v2 is fair.
"""),
    code("""
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
pick = rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)     # always drawn: keeps the final refit identical
trees = {}
if MODE == "full":
    rar = tfeat.Rarity().fit([TEXTS[i] for i in pick])
    vdf = df.iloc[va_i].reset_index(drop=True)
    chat_rows = ((vdf.label == 0) | vdf.model.isin(CHAT)).to_numpy()
    tf_i = np.flatnonzero(tdata.subsample_machines(df, tr, TFIDF_PER_HUMAN, SEED))
    tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i])
    s_tf = tf.score([NORM[i] for i in va_i])
    rows = []
    for v, cols in VARIANTS.items():
        m, X = fit_variant(cols, fit_i, es_i, rar)
        trees[v] = m.n_trees
        s = TFIDF_W * rank(s_tf) + (1 - TFIDF_W) * rank(m.score_X(X(va_i)))
        att = tmetric.breakdown(vdf, s, "attack").set_index("attack")
        rows.append({**tmetric.report(vdf, s, f"{v}_tf"),
                     "chat_only_val": round(tmetric.tpr_at_fpr(vdf.label[chat_rows], s[chat_rows], vdf.domain[chat_rows]), 4),
                     "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4), "train_rows": len(fit_i)})
        if v == "PCH_LM2":
            imp = m.importance()
            log(f"PCH_LM2: share of gain GPT-2 {imp[GPT2_COLS].sum():.3f}, Qwen {imp[QW_COLS].sum():.3f}; top 10:",
                imp.head(10).round(3).to_dict())
    log(pd.DataFrame(rows).to_string(index=False))
    log("trees:", trees)
    lv = LMF.iloc[va_i]
    auc = {c: round(float(roc_auc_score(vdf.label, lv[c].fillna(lv[c].median()))), 3) for c in LMF.columns}
    log("each LM feature alone on validation, AUROC (0.5 = no signal; below 0.5 = higher means more human):", auc)
    FINAL_ROUNDS = {v: int(np.ceil(trees[v] * 1.1)) for v in SUBMITTED}
    log("V3_FINAL_ROUNDS =", json.dumps(FINAL_ROUNDS), "(copy into build_notebooks.py for the final-day mode)")
"""),
    md("## 4. Refit on all data, submissions, size"),
    code("""
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
tf_all_i = np.flatnonzero(tdata.subsample_machines(df, allm, TFIDF_PER_HUMAN, SEED))
tf_all = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_all_i], y[tf_all_i])
r_tf = rank(tf_all.score(NORM_T))
size = tf_all.save(os.path.join(OUTDIR, "v3_tfidf.pkl"))
params = tf_all.n_params()
cand = {}
for v in SUBMITTED:
    m, _ = fit_variant(VARIANTS[v], fin_i, None, rar_all, rounds=FINAL_ROUNDS[v])
    size += m.save(OUTDIR, f"v3_{v}")
    params += m.n_params()
    cand[f"{v}_tf"] = TFIDF_W * r_tf + (1 - TFIDF_W) * rank(m.score_X(m.matrix(BASE_T, test.text.tolist())))
    log(f"final {v}: {m.n_trees} trees, {len(fin_i):,} training rows")
try:   # check: v2's file, if v2's Output is attached (same recipe -> Spearman ~1.0)
    ref = pd.read_csv(tdata.find_file("submission_PCH_LM_tf.csv", ROOTS)).set_index("id")["score"]
    common = test.id[test.id.isin(ref.index)]
    if len(common):
        mine = pd.Series(cand["PCH_LM_tf"], index=test.id).loc[common]
        log(f"check vs v2 submission_PCH_LM_tf.csv on {len(common):,} texts: Spearman {spearmanr(mine, ref.loc[common]).correlation:.6f}")
except FileNotFoundError:
    pass
log("rank agreement on test vs PCH_LM_tf (v2):", {k: round(spearmanr(cand["PCH_LM_tf"], s).correlation, 3) for k, s in cand.items()})
for k, s in cand.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_{k}.csv: {len(sub):,} rows")
import glob
samples = [p for r in ROOTS for p in glob.glob(os.path.join(r, "**", "*sample_submission*.csv"), recursive=True)]
if samples:   # the largest sample file = the full test's id list (its name may change on the final day)
    p_ss = max(sorted(samples), key=os.path.getsize)
    ss = pd.read_csv(p_ss)
    cov = ss.id.isin(test.id).mean()
    log(f"sample_submission ids: {len(ss):,} ({os.path.basename(p_ss)}) | test-file ids: {len(test):,} | covered by submission.csv: {cov:.3f}")
    if cov < 0.999:
        log("NOTE: submission.csv does NOT cover every id of the sample submission. Normal before the final day (public"
            " test only). ON THE FINAL DAY this means the new competition data (full test) is not attached.")
lm_total = sum(LM_PARAMS.values())
log(f"submission.csv = {SUBMIT} | our models {size/1e6:.1f} MB, {params:,} parameters + LMs {LM_PARAMS}"
    f" = {(params + lm_total)/1e6:.0f}M parameters, ~{lm_total*2/1e9:.2f} GB in fp16 (limit 1B / 2 GB)"
    f" | total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ FINAL DAY: predict only, from saved models (~3-5 min)
def final_day_nb(prefix, check_file, dataset, title, accel):
    """Loads a SAVED model (trained from the raw data by the vN notebook on Kaggle) and scores the largest test file.
    The LMs it needs (GPT-2 for lm_* columns, Qwen for qw_* columns) are read from the model's own column list."""
    return [
        md(f"""
# {title}
**Nothing to edit on the final day.** Add Input = the NEW Text Unconstrained competition data + dataset `{dataset}`.
Settings: {accel}. Save Version -> Save & Run All (~3-5 min). Then submit `submission.csv`.

Loads the saved model `{prefix}` (trained from the raw training data by the Kaggle notebook of that version; files in
`text_detection/neural/models/`) and scores the **largest** test file attached (on the final day: the full
test). If the model uses language-model features, the same LM (GPT-2 / Qwen) makes them for the test texts here; the
score always comes from our LightGBM + TF-IDF. Output: `submission.csv` + `final_log.txt`.
"""),
        *[writefile(m) for m in ["tdata.py", "tmetric.py", "tnorm.py", "tmodel.py", "tfeat.py", "tfmodel.py"]],
        writefile_unc("tlm.py"),
        code(f"""
import json, os, sys, time, pickle, glob, importlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, ".")
import tdata, tnorm, tmodel, tfeat, tfmodel, tlm
for m in (tdata, tnorm, tmodel, tfeat, tfmodel, tlm):
    importlib.reload(m)

PREFIX = {prefix!r}
TFIDF_FILE = {prefix.split("_")[0] + "_tfidf.pkl"!r}
TFIDF_W = 0.2
CHECK_FILE = {check_file!r}          # this version's own public submission (self-check)
DATASET = {dataset!r}
LM_NAMES = {{"lm": os.environ.get("TEXT_LM", tlm.DEFAULT_LM), "qw": os.environ.get("TEXT_LM2", tlm.QWEN_LM)}}
LM_BATCH = {{"lm": 16, "qw": 8}}
MAX_TOKENS = 256
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
LOG = open(os.path.join(OUTDIR, "final_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
T0 = time.time()

# 1. models + look-alike table (both from the model dataset)
try:
    mdir = os.path.dirname(tdata.find_file(f"{{PREFIX}}_info.json", ROOTS))
    p_tf = tdata.find_file(TFIDF_FILE, ROOTS)
    learned = json.load(open(tdata.find_file("homoglyph_map.json", ROOTS), encoding="utf-8"))
except FileNotFoundError:
    LOG.close()
    raise RuntimeError(f"WRONG OR MISSING MODEL DATASET: {{PREFIX}}_* / {{TFIDF_FILE}} not found. Add Input -> dataset '{{DATASET}}'.")
tnorm.set_extra_map(learned)
fm = tfmodel.FeatureModel.load(mdir, PREFIX, n_threads=N_JOBS)
tf = pickle.load(open(p_tf, "rb"))
need_lm = [p for p in ("lm", "qw") if any(c.startswith(p + "_") for c in fm.cols)]
log(f"model dataset OK: {{PREFIX}} found in {{mdir}} ({{fm.n_trees}} trees, {{len(fm.cols)}} features) | look-alike chars {{len(learned)}}"
    f" | LMs needed: {{[LM_NAMES[p] for p in need_lm] or 'none'}}")
DEVICES = ["cpu"]
if need_lm:
    import torch
    DEVICES = [f"cuda:{{k}}" for k in range(torch.cuda.device_count())] or ["cpu"]
    if not DRY and DEVICES == ["cpu"]:
        LOG.close()
        raise RuntimeError("This model needs a GPU: Settings -> Accelerator -> GPU T4 x2, Internet ON, then run again")

# 2. test
pt = tdata.find_test(ROOTS)
test = tdata.load_test(pt)
log(f"test file: {{pt}} ({{len(test):,}} texts) | devices {{DEVICES}}")
t = time.time()
texts = test.text.tolist()
norm = [tnorm.normalize(x) for x in texts]
base = [tfeat.features(texts, N_JOBS).reset_index(drop=True)]
for p in need_lm:      # same LM, same settings as in training (fp16 on GPU if the fp16-vs-fp32 check passes)
    tok, m0 = tlm.load(LM_NAMES[p], DEVICES[0])
    half = True
    if DEVICES[0] != "cpu":
        probe = [x for x in norm if x][:64]
        a = tlm.features(probe, tok, [m0], DEVICES[:1], MAX_TOKENS, LM_BATCH[p], prefix=p)
        _, m32 = tlm.load(LM_NAMES[p], DEVICES[0], half=False)
        b = tlm.features(probe, tok, [m32], DEVICES[:1], MAX_TOKENS, LM_BATCH[p], prefix=p)
        del m32
        diff = float(np.nanmax((a - b).abs().to_numpy() / (b.std().to_numpy() + 1e-3)))
        half = bool(a.notna().all().all()) and diff < 0.1
        if not half:
            del m0
            tok, m0 = tlm.load(LM_NAMES[p], DEVICES[0], half=False)
        log(f"{{LM_NAMES[p]}}: fp16 vs fp32 max difference {{diff:.4f}} std -> {{'fp16' if half else 'fp32'}}")
    models = [m0] + [tlm.load(LM_NAMES[p], d, half=half)[1] for d in DEVICES[1:]]
    base.append(tlm.features(norm, tok, models, DEVICES, MAX_TOKENS, LM_BATCH[p], prefix=p))
    log(f"{{LM_NAMES[p]}}: {{tlm.n_params(m0):,}} parameters, features for {{len(norm):,}} texts")
    del models, m0
base = pd.concat(base, axis=1)
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
s = TFIDF_W * rank(tf.score(norm)) + (1 - TFIDF_W) * rank(fm.score_X(fm.matrix(base, texts)))
secs = time.time() - t
sub = pd.DataFrame({{"id": test.id, "score": s}})
assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
log(f"submission.csv: {{len(sub):,}} rows | prediction {{secs:.0f}}s = {{100*secs/len(test):.3f}}s per 100 texts")

# 3. checks: vs this version's own public file; coverage of the largest sample submission
try:
    ref = pd.read_csv(tdata.find_file(CHECK_FILE, ROOTS)).set_index("id")["score"]
    common = test.id[test.id.isin(ref.index)]
    if len(common):
        mine = sub.set_index("id").loc[common, "score"]
        log(f"check vs {{CHECK_FILE}} on {{len(common):,}} shared texts: Spearman {{spearmanr(mine, ref.loc[common]).correlation:.6f}}"
            " (~1.0; exactly 1 only when this test file = the public one and no LM is used)")
except FileNotFoundError:
    pass
samples = [p for r in ROOTS for p in glob.glob(os.path.join(r, "**", "*sample_submission*.csv"), recursive=True)]
if samples:
    p_ss = max(sorted(samples), key=os.path.getsize)
    ss = pd.read_csv(p_ss)
    cov = ss.id.isin(sub.id).mean()
    log(f"sample_submission ids: {{len(ss):,}} ({{os.path.basename(p_ss)}}) | covered by submission.csv: {{cov:.3f}}")
    if cov < 0.999:
        log("NOTE: submission.csv does NOT cover every id of the sample submission. Normal before the final day (public"
            " test only). ON THE FINAL DAY this means the new competition data (full test) is not attached.")
log(f"total {{(time.time()-T0)/60:.1f}} min")
LOG.close()
"""),
    ]


PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
FINAL_DAY = os.path.join(PROJECT, "final_day_submission", "text_unconstrained")
FINAL_DATASET = "text-unc-final-v2"
FINAL_DAY_NBS = {
    os.path.join("1_MAIN_v2PCHLM", "textunc_v2PCHLM_FINAL.ipynb"):
        final_day_nb("v2_PCH_LM", "submission_PCH_LM_tf.csv", FINAL_DATASET,
                     "Text UNCONSTRAINED FINAL DAY: MAIN = v2 PCH_LM_tf (public 0.92140)",
                     "Accelerator **GPU T4 x2**, **Internet ON** (GPT-2 is downloaded)"),
    os.path.join("2_BACKUP_v1PCH", "textunc_v1PCH_FINAL.ipynb"):
        final_day_nb("v2_PCH", "submission_PCH_tf.csv", FINAL_DATASET,
                     "Text UNCONSTRAINED FINAL DAY: BACKUP = v1 PCH_tf (public 0.91830; rebuilt in v2 as v2_PCH)",
                     "Accelerator **None** (CPU), Internet not needed"),
}
FINAL_DATASET_FILES = ["v2_PCH_LM_info.json", "v2_PCH_LM_lgb.txt", "v2_PCH_LM_rarity.pkl", "v2_PCH_info.json",
                       "v2_PCH_lgb.txt", "v2_PCH_rarity.pkl", "v2_tfidf.pkl", "homoglyph_map.json",
                       "submission_PCH_LM_tf.csv", "submission_PCH_tf.csv"]


# competition description deliverable 2: "the complete code that reproduces your features, model and predictions from the raw data"
# = the training notebook of the submitted version (v2), with a header saying so. Same code cells as v2_pch_lm.ipynb.
DELIVERABLE_NB = [
    md("""
# Text UNCONSTRAINED: reproducibility notebook (competition description)
**Robust Detection of Machine-Generated Text, Unconstrained setup.** This notebook is the complete code that
reproduces our **features, model and predictions from the raw data** (`train.csv`, `train_adversarial.csv`, the test
file). It is our final model **v2 PCH_LM_tf** (public LB 0.92140).

**Pipeline**
1. Clean the text (undo look-alike letters, invisible characters, extra spaces; the look-alike table is learned from
   the training files).
2. Features: 35 hand-made style features (layout, punctuation, word statistics) + 4 word-rarity features + 9 features
   from GPT-2 (124M, pretrained; how predictable each text is). GPT-2 only makes features, it never gives the score.
3. Training rows: all human texts + 8 machine texts per human, machine texts only from the 6 chat models.
4. Model: LightGBM (trees chosen by early stopping on held-out training sources, refit with x1.1 trees), rank-blended
   0.8 / 0.2 with TF-IDF + logistic regression.
5. Honest validation: split by source, `news` domain + `mistral-chat` generator held out, Set A + Set B.
6. Predictions for the **largest test file attached** (on the final day: the full test, 14,552 texts) ->
   **`submission.csv`** = the final submission (deliverable 1). Also `submission_PCH_tf.csv` = our backup (same
   model without GPT-2 features, public 0.91830).

**Run on Kaggle (final day):** Add Input = the NEW Text Unconstrained competition data (with the full test);
Accelerator GPU T4 x2; Internet ON; Save & Run All (~62 min). Check the log's last lines: `test file ...: 14,552 texts`,
`submission_PCH_LM_tf.csv: 14,552 rows`, `covered by submission.csv: 1.000`, `submission.csv = PCH_LM_tf`.
Size: ~125M parameters (limit 1B / 2 GB). No external data.
"""),
    *NB_V2[1:],
]


def write_final_day():
    import shutil
    dpath = os.path.join(FINAL_DAY, "3_DELIVERABLES", "notebook_text_unconstrained.ipynb")
    os.makedirs(os.path.dirname(dpath), exist_ok=True)
    with open(dpath, "w", encoding="utf-8") as f:
        json.dump({"cells": DELIVERABLE_NB, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                   "name": "python3"}, "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}, f, indent=1)
    print("wrote", dpath)
    for rel, cells in FINAL_DAY_NBS.items():
        p = os.path.join(FINAL_DAY, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        with open(p, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print("wrote", p)
    dst = os.path.join(FINAL_DAY, f"dataset_{FINAL_DATASET}")
    os.makedirs(dst, exist_ok=True)
    for f in FINAL_DATASET_FILES:
        shutil.copy2(os.path.join(HERE, "models", "v2", f), os.path.join(dst, f))
    print("copied", len(FINAL_DATASET_FILES), "files to", dst)


if __name__ == "__main__":
    save(NB_V1, "v1_bank_pch.ipynb")
    save(NB_V2, "v2_pch_lm.ipynb")
    save(NB_V3, "v3_pch_lm2.ipynb")
    save(NB_V4, "v4_lm_constrained_wins.ipynb")
    save(NB_V5, "v5_ens_lesstf.ipynb")
    save(NB_GEN, "gen_modern.ipynb")
    save(NB_V6, "v6_gen.ipynb")
    write_final_day()

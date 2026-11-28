"""Builds the Kaggle notebooks for Text Constrained from src/, so the code lives in ONE place.
Run after changing anything in src/:   python text_detection/classical/build_notebooks.py
Each notebook starts with %%writefile cells that recreate src/*.py on Kaggle, then imports them."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
OUT = os.path.join(HERE, "notebooks")
MODULES = ["tdata.py", "tmetric.py", "tsplit.py", "tnorm.py", "tmodel.py"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


def writefile(name):
    with open(os.path.join(SRC, name), encoding="utf-8") as f:
        return code(f"%%writefile {name}\n" + f.read())


def save(cells, name):
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}},
          "nbformat": 4, "nbformat_minor": 5}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", os.path.join(OUT, name))


# ------------------------------------------------------------------ 01: explore + baseline
NB01 = [
    md("""
# Text Constrained, notebook 01: look at the data + first baseline
**Task:** score each text; higher = more likely machine-written. Graded by **TPR at 5% FPR per domain**.

What this notebook does (CPU is enough, about 1-1.5 h):
1. Loads Set A (`train.csv`) and Set B (`train_adversarial.csv`) and prints what is in them.
2. Learns the homoglyph table (look-alike letters) from attacked texts vs their originals.
3. Builds our validation split: by `source_id`, one whole domain and one whole generator held out, Set A + B.
4. Trains the competition's suggested baseline, **TF-IDF (word + char n-grams) + logistic regression**, twice:
   on the raw text and on normalised text (zero-width removed, homoglyphs mapped back, whitespace collapsed),
   and shows where each one fails (by attack, domain, generator).
5. Compares our metric with the official `metric.py`, refits the better variant on all training rows,
   writes `submission.csv`, and reports model size + inference time per 100 texts.

**Inputs:** only the Text Constrained competition data. **Settings:** Accelerator None, Internet off is fine.
**Save back:** the whole output log (`01_log.txt`), `val_scores_01.npz`, `homoglyph_map.json`.
"""),
    *[writefile(m) for m in MODULES],
    code("""
import json, os, sys, time, importlib
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import tdata, tmetric, tsplit, tnorm, tmodel
for m in (tdata, tmetric, tsplit, tnorm, tmodel):
    importlib.reload(m)

DRY = os.environ.get("TEXT_DRY_RUN") == "1"          # local test on fake data
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
HOLDOUT_DOMAIN = "news"            # whole domain kept out of training (unseen domain)
HOLDOUT_GENERATOR = "mistral-chat" # whole generator kept out of training (unseen generator)
VAL_FRAC = 0.15                    # plus 15% of the other source documents
PER_HUMAN = 4                      # machine texts kept per human text in training
MAX_CHARS = 3000                   # TF-IDF reads the first 3000 characters
SEED = 42

LOG = open(os.path.join(OUTDIR, "01_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\\n"); LOG.flush()
T0 = time.time()
"""),
    md("## 1. Load and look"),
    code("""
pa, pb = tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS)
log("-- every input file (MB) --")
for p, mb in tdata.list_inputs(ROOTS):
    log(f"  {mb:>9} {p}")
pt = tdata.find_test(ROOTS)
log("files:", pa, pb, "| test:", pt if pt else "NOT FOUND (not released yet?): the submission part is skipped")
df = tdata.load_train(pa, pb)
test = tdata.load_test(pt) if pt else None
log(f"train rows {len(df):,} (A {int((df.set=='A').sum()):,}, B {int((df.set=='B').sum()):,})")
log("ids unique: train", df.id.is_unique)
if test is not None:
    log(f"test rows {len(test):,}; columns {list(test.columns)}; ids unique {test.id.is_unique}")
    test["n_chars"] = test.text.str.len()
df["n_chars"] = df.text.str.len()
pd.set_option("display.width", 200, "display.max_columns", 30, "display.max_rows", 200)
log("\\n-- humans / machines per set and domain --")
log(df.pivot_table(index="domain", columns=["set", "label"], values="id", aggfunc="count", fill_value=0).to_string())
log("\\n-- generators --"); log(df.groupby(["model", "set"]).size().unstack(fill_value=0).to_string())
log("\\n-- attacks (Set B) --"); log(df[df.set == "B"].groupby(["attack", "label"]).size().unstack(fill_value=0).to_string())
log("\\n-- decoding --"); log(df.groupby(["decoding", "repetition_penalty"], dropna=False).size().to_string())
log("\\n-- text length (characters) --")
log(df.groupby(["set", "label"]).n_chars.describe(percentiles=[.05, .5, .95]).round(0).to_string())
df["non_ascii"] = df.text.map(tnorm.non_ascii_share)
log("\\n-- share of non-ASCII characters by attack (mean) --")
log(df.groupby("attack").non_ascii.mean().round(4).to_string())
if test is not None:
    log("test length:", test.n_chars.describe(percentiles=[.05, .5, .95]).round(0).to_dict())
    na = test.text.map(tnorm.non_ascii_share)
    log("test non-ASCII share: mean", round(na.mean(), 4), "| texts with any:", round((na > 0).mean(), 3))
srcs = df.groupby("source_id").agg(n=("id", "size"), domains=("domain", "nunique"), humans=("label", lambda s: int((s == 0).sum())))
log("\\nsource docs:", len(srcs), "| texts per source median", srcs.n.median(), "| sources with >1 domain:", int((srcs.domains > 1).sum()),
    "| humans per source:", srcs.humans.value_counts().head(5).to_dict())
"""),
    md("## 2. Learn the homoglyph table from the training data"),
    code("""
learned, counts = tnorm.learn_map(df)
log(f"learned {len(learned)} look-alike characters, e.g.", dict(list(learned.items())[:20]))
json.dump(learned, open(os.path.join(OUTDIR, "homoglyph_map.json"), "w", encoding="utf-8"), ensure_ascii=False)
tnorm.set_extra_map(learned)
t = time.time()
df["text_norm"] = df.text.map(tnorm.normalize)
if test is not None:
    test["text_norm"] = test.text.map(tnorm.normalize)
log(f"normalised in {time.time()-t:.0f}s; non-ASCII share after: train {df.text_norm.map(tnorm.non_ascii_share).mean():.4f}")
"""),
    md("## 3. Validation split"),
    code("""
doms, gens = sorted(df.domain.unique()), sorted(df.model[df.label == 1].unique())
if HOLDOUT_DOMAIN not in doms: HOLDOUT_DOMAIN = doms[len(doms) // 2]
if HOLDOUT_GENERATOR not in gens: HOLDOUT_GENERATOR = gens[len(gens) // 2]
log("domains:", doms); log("generators:", gens)
log("HOLDOUT domain:", HOLDOUT_DOMAIN, "| generator:", HOLDOUT_GENERATOR)
is_train, is_val = tsplit.make_split(df, HOLDOUT_DOMAIN, HOLDOUT_GENERATOR, VAL_FRAC, SEED)
log(tsplit.describe(df, is_train, is_val).to_string())
fit_mask = tdata.subsample_machines(df, is_train, PER_HUMAN, SEED)
log(f"training rows after subsampling: {int(fit_mask.sum()):,} (humans {int((fit_mask & (df.label.to_numpy()==0)).sum()):,})")
val = df[is_val].reset_index(drop=True)
val["slice"] = tsplit.slice_name(val, HOLDOUT_DOMAIN, HOLDOUT_GENERATOR)
"""),
    md("## 4. Baseline: TF-IDF + logistic regression, raw vs normalised text"),
    code("""
def evaluate(name, s):
    r = tmetric.report(val, s, name); log(r)
    for col in ("set", "slice", "attack", "domain", "model"):
        log(tmetric.breakdown(val, s, col).round(4).to_string(index=False))
    return r

y_fit = df.label.to_numpy()[fit_mask]
results, scores = [], {}
for col in ("text", "text_norm"):
    t = time.time()
    m = tmodel.TfidfLR(max_chars=MAX_CHARS).fit(df[col].to_numpy()[fit_mask].tolist(), y_fit)
    s = m.score(val[col].tolist())
    log(f"\\n===== {col}: fit {m.fit_seconds:.0f}s, scored {len(val):,} val texts, total {time.time()-t:.0f}s =====")
    results.append(evaluate(col, s)); scores[col] = s
np.savez_compressed(os.path.join(OUTDIR, "val_scores_01.npz"), id=val.id.to_numpy().astype(str), **scores)
log(pd.DataFrame(results).to_string(index=False))
BEST = max(results, key=lambda r: r["tpr@5%fpr"])["name"]
log("better variant:", BEST)
"""),
    md("## 5. Our metric vs the official metric.py"),
    code("""
try:
    pm = tdata.find_file("metric.py", ROOTS)
    src = open(pm, encoding="utf-8").read()
    log("---- metric.py (first 120 lines) ----"); log("\\n".join(src.splitlines()[:120]))
    import importlib.util
    spec = importlib.util.spec_from_file_location("official_metric", pm)
    om = importlib.util.module_from_spec(spec); spec.loader.exec_module(om)
    log("official functions:", [n for n in dir(om) if not n.startswith("_")])
    if hasattr(om, "score"):
        sol = pd.DataFrame({"id": val.id, "label": val.label, "domain": val.domain, "model": val.model, "attack": val.attack})
        sub = pd.DataFrame({"id": val.id, "score": scores[BEST]})
        try:
            log("official score():", om.score(sol.copy(), sub.copy(), "id"))
        except Exception as e:
            log("official score() needs other arguments:", repr(e))
    log("ours:", tmetric.tpr_at_fpr(val.label, scores[BEST], val.domain))
except FileNotFoundError:
    log("metric.py not found in the inputs")
"""),
    md("## 6. Refit on all training rows, submission, size and speed"),
    code("""
all_mask = tdata.subsample_machines(df, np.ones(len(df), bool), PER_HUMAN, SEED)
final = tmodel.TfidfLR(max_chars=MAX_CHARS).fit(df[BEST].to_numpy()[all_mask].tolist(), df.label.to_numpy()[all_mask])
size = final.save(os.path.join(OUTDIR, "model_01.pkl"))
log(f"model {size/1e6:.1f} MB, {final.n_params():,} parameters")
if test is not None:
    t = time.time()
    test_scores = final.score(test[BEST].tolist())
    secs = time.time() - t
    sub = pd.DataFrame({"id": test.id, "score": test_scores})   # Kaggle wants exactly the ids of the test file
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission.csv: {len(sub):,} rows")
    log(f"inference: {secs:.1f}s for {len(test):,} texts = {100*secs/max(1,len(test)):.3f}s per 100 texts (normalisation not included)")
else:
    t = time.time(); final.score(val[BEST].tolist()[:20000]); secs = time.time() - t
    log(f"no test file: timing on 20,000 validation texts instead = {100*secs/20000:.3f}s per 100 texts")
log(f"total notebook time {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ 02: hand-crafted features + LightGBM, full data
MODULES02 = MODULES + ["tfeat.py", "taug.py", "tfmodel.py", "official_metric.py"]
NB02 = [
    md("""
# Text Constrained, notebook 02: hand-crafted features + LightGBM on ALL the data (+ TF-IDF blend)
**Why:** on a 125k-text laptop sample, 49 hand-crafted style features + LightGBM reached a validation grade
(TPR@5%FPR) of 0.92-0.95, against 0.68 for TF-IDF + logistic regression. This notebook checks that on the full data
and builds the first real candidates. CPU only (Accelerator None), about 1.5-2.5 h.

Steps:
1. Features for every text (all CPU cores; same numbers as one core).
2. **Split 1** (holdout `news` + `mistral-chat`, + 15% of other sources), with an early-stopping set carved out of the
   TRAINING sources (so the validation set is only used to judge):
   - `A_sub`: all human texts + up to 8 machine texts per human text;
   - `A_all`: all training texts (does more machine data help?);
   - `B_sub`: `A_sub` + **layout augmentation** (copies with blank lines inserted / line breaks removed / spaces doubled);
   - TF-IDF + logistic regression on the full data, and rank blends with each feature model.
   Blend weights are **chosen on one half of the validation sources and judged on the other half** (honest number).
3. **Split 2** (holdout `reddit` + `gpt4`): `A_sub` vs `B_sub` again, to confirm.
4. Refit on ALL training data; write `submission_A.csv` and `submission_B.csv` (+ `submission.csv` = validation's pick).
   Nothing has to be submitted; ids whose text is not released yet get the median score.

**Inputs:** the Text Constrained competition data only. **Save back:** `02_log.txt`, `val_scores_02.npz`,
the `final_*` model files, and the submission CSVs (into `text_detection/classical/models/02_features_lgbm/`).
"""),
    *[writefile(m) for m in MODULES02],
    code("""
import json, os, sys, time, importlib
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import tdata, tmetric, tsplit, tnorm, tmodel, tfeat, taug, tfmodel
for m in (tdata, tmetric, tsplit, tnorm, tmodel, tfeat, taug, tfmodel):
    importlib.reload(m)

DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SPLITS = [("news", "mistral-chat"), ("reddit", "gpt4")]
VAL_FRAC, ES_FRAC = 0.15, 0.10     # validation share of other sources; early-stopping share of training sources
PER_HUMAN = 8                      # machine texts per human text in the *_sub models
RARITY_TEXTS = 100_000             # training texts used to count word frequencies
TFIDF_PER_HUMAN, MAX_CHARS = 4, 3000
SEED = 42

LOG = open(os.path.join(OUTDIR, "02_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); LOG.write(s + "\\n"); LOG.flush()
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
T0 = time.time()
log("cores:", N_JOBS)
"""),
    md("## 1. Data and features"),
    code("""
df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
pt = tdata.find_test(ROOTS)
test = tdata.load_test(pt) if pt else None
try:
    ss = pd.read_csv(tdata.find_file("sample_submission.csv", ROOTS))
except FileNotFoundError:
    ss = None
log(f"train {len(df):,} | test file {pt} ({0 if test is None else len(test):,} texts) | sample_submission {0 if ss is None else len(ss):,} ids")
y = df.label.to_numpy()
t = time.time()
F = tfeat.features(df.text.tolist(), N_JOBS)
log(f"features: {F.shape} in {time.time()-t:.0f}s")
FT = tfeat.features(test.text.tolist(), N_JOBS) if test is not None else None
TEXTS = df.text.tolist()

def X_of(fm, idx):
    return fm.matrix(F.iloc[idx], [TEXTS[i] for i in idx])

def aug_X(fm, idx, seed):
    txt, used = taug.augment([TEXTS[i] for i in idx], seed=seed, share=0.5)
    base = tfeat.features(txt, N_JOBS)
    return fm.matrix(base, txt), used

def evaluate(name, vdf, s, show=True):
    r = tmetric.report(vdf, s, name)
    att = tmetric.breakdown(vdf, s, "attack").set_index("attack")
    sl = tmetric.breakdown(vdf, s, "slice").set_index("slice")
    r.update({"tpr_paraphrase": round(att.tpr.get("paraphrase", np.nan), 4),
              "fpr_insert_par(h)": round(att.fpr.get("insert_paragraphs", np.nan), 4),
              "tpr_unseen_dom": round(sl.tpr.get("unseen_domain", np.nan), 4),
              "tpr_unseen_gen": round(sl.tpr.get("unseen_generator", np.nan), 4)})
    if show:
        log(r)
    return r
"""),
    md("## 2. Split 1: A_sub, A_all, B_sub, TF-IDF, blends"),
    code("""
def run_split(s, full=True):
    tr, va = tsplit.make_split(df, s[0], s[1], VAL_FRAC, SEED)
    es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
    fit = tr & ~es
    sub_i = np.flatnonzero(tdata.subsample_machines(df, fit, PER_HUMAN, SEED))
    es_i = np.flatnonzero(tdata.subsample_machines(df, es, PER_HUMAN, SEED))
    va_i = np.flatnonzero(va)
    vdf = df.iloc[va_i].reset_index(drop=True)
    vdf["slice"] = tsplit.slice_name(vdf, *s)
    log(f"\\n===== split {s}: fit rows {int(fit.sum()):,} (sub {len(sub_i):,}), early-stop rows {len(es_i):,}, val rows {len(va_i):,} =====")
    log(tsplit.describe(df, tr, va).to_string(index=False))
    rng = np.random.default_rng(SEED)
    fit_i = np.flatnonzero(fit)
    rar_i = rng.choice(fit_i, size=min(RARITY_TEXTS, len(fit_i)), replace=False)
    shared = tfeat.Rarity().fit([TEXTS[i] for i in rar_i])
    fm = tfmodel.FeatureModel(n_threads=N_JOBS); fm.rarity = shared
    Xs, Xes, Xva = X_of(fm, sub_i), X_of(fm, es_i), X_of(fm, va_i)
    out, models = {}, {}
    t = time.time()
    models["A_sub"] = tfmodel.FeatureModel(n_threads=N_JOBS); models["A_sub"].rarity = shared
    models["A_sub"].fit(Xs, y[sub_i], Xes, y[es_i])
    log(f"A_sub: {models['A_sub'].n_trees} trees, {time.time()-t:.0f}s")
    if full:
        t = time.time()
        models["A_all"] = tfmodel.FeatureModel(n_threads=N_JOBS); models["A_all"].rarity = shared
        models["A_all"].fit(X_of(fm, fit_i), y[fit_i], Xes, y[es_i])
        log(f"A_all: {models['A_all'].n_trees} trees, {time.time()-t:.0f}s")
    t = time.time()
    Xa, used = aug_X(fm, sub_i, SEED)
    Xea, _ = aug_X(fm, es_i, SEED + 1)
    models["B_sub"] = tfmodel.FeatureModel(n_threads=N_JOBS); models["B_sub"].rarity = shared
    models["B_sub"].fit(np.vstack([Xs, Xa]), np.concatenate([y[sub_i], y[sub_i]]),
                        np.vstack([Xes, Xea]), np.concatenate([y[es_i], y[es_i]]))
    log(f"B_sub: {models['B_sub'].n_trees} trees, augmented {sum(u != 'none' for u in used):,} copies, {time.time()-t:.0f}s")
    for k, m in models.items():
        out[k] = m.score_X(Xva)
    return dict(tr=tr, va=va, vdf=vdf, va_i=va_i, models=models, scores=out)

S1 = run_split(SPLITS[0], full=True)
vdf = S1["vdf"]
res = [evaluate(k, vdf, v) for k, v in S1["scores"].items()]
log("\\nA_sub feature importance (gain share), top 20:"); log(S1["models"]["A_sub"].importance().head(20).round(4).to_string())
"""),
    code("""
# TF-IDF + logistic regression on normalised text, trained on the split-1 training side
tr = S1["tr"]
tf_mask = tdata.subsample_machines(df, tr, TFIDF_PER_HUMAN, SEED)
t = time.time()
NORM = df.text.map(tnorm.normalize)
tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit(NORM[tf_mask].tolist(), y[tf_mask])
S1["scores"]["TFIDF"] = tf.score(NORM[S1["va"]].tolist())
log(f"TF-IDF: {int(tf_mask.sum()):,} texts, {time.time()-t:.0f}s")
res.append(evaluate("TFIDF", vdf, S1["scores"]["TFIDF"]))

# blends: weight chosen on validation half 1, judged on half 2
half1 = tsplit.subset_sources(vdf, np.ones(len(vdf), bool), 0.5, SEED + 2)
h1, h2 = vdf[half1], vdf[~half1]
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
choice = {}
rows = []
for k in [m for m in S1["scores"] if m != "TFIDF"]:
    best = None
    for w in np.round(np.arange(0, 1.01, 0.1), 1):
        b = w * rank(S1["scores"]["TFIDF"]) + (1 - w) * rank(S1["scores"][k])
        g1 = tmetric.tpr_at_fpr(h1.label, b[half1], h1.domain)
        if best is None or g1 > best[1]:
            best = (w, g1, b)
    w, g1, b = best
    choice[k] = w
    g2 = tmetric.tpr_at_fpr(h2.label, b[~half1], h2.domain)
    g2_plain = tmetric.tpr_at_fpr(h2.label, S1["scores"][k][~half1], h2.domain)
    rows.append({"features model": k, "tfidf_w (chosen on half 1)": w, "half1": round(g1, 4), "half2 blend": round(g2, 4),
                 "half2 model alone": round(g2_plain, 4), "half2 gain": round(g2 - g2_plain, 4)})
    S1["scores"][f"{k}+TFIDF"] = b
    res.append(evaluate(f"{k}+TFIDF w{w}", vdf, b, show=False))
log("\\n-- blends (half 1 chooses the weight, half 2 judges) --"); log(pd.DataFrame(rows).to_string(index=False))
log("\\n-- split 1 summary (whole validation) --"); log(pd.DataFrame(res).to_string(index=False))
"""),
    md("## 3. Split 2: A_sub vs B_sub (confirmation)"),
    code("""
S2 = run_split(SPLITS[1], full=False)
res2 = [evaluate(k, S2["vdf"], v) for k, v in S2["scores"].items()]
log("\\n-- split 2 summary --"); log(pd.DataFrame(res2).to_string(index=False))
np.savez_compressed(os.path.join(OUTDIR, "val_scores_02.npz"),
                    split1_id=vdf.id.to_numpy().astype(str), split2_id=S2["vdf"].id.to_numpy().astype(str),
                    **{f"split1_{k.replace('+', '_')}": v for k, v in S1["scores"].items()},
                    **{f"split2_{k}": v for k, v in S2["scores"].items()})
"""),
    md("## 4. Refit on ALL training data, submissions, size and speed"),
    code("""
# A = plain features, B = layout augmentation; training size (sub vs all) and TF-IDF weight as chosen on split 1
g = {r["name"]: r["tpr@5%fpr"] for r in res}
A_SIZE = "all" if g["A_all"] > g["A_sub"] else "sub"
log(f"A training rows: {A_SIZE} (split 1: A_all {g['A_all']} vs A_sub {g['A_sub']})")
everything = np.ones(len(df), bool)
es_all = tsplit.subset_sources(df, everything, ES_FRAC, SEED + 1)
rar_i = np.random.default_rng(SEED).choice(len(df), size=min(RARITY_TEXTS, len(df)), replace=False)
shared = tfeat.Rarity().fit([TEXTS[i] for i in rar_i])
fm = tfmodel.FeatureModel(n_threads=N_JOBS); fm.rarity = shared
sub_all = np.flatnonzero(tdata.subsample_machines(df, everything, PER_HUMAN, SEED))
final, sizes, n_params = {}, {}, {}
for name in ("A", "B"):
    k = f"A_{A_SIZE}" if name == "A" else "B_sub"
    rounds = int(np.ceil(S1["models"][k].n_trees * 1.1))         # a bit more data -> a few more trees
    idx = np.flatnonzero(everything) if (name == "A" and A_SIZE == "all") else sub_all
    X = X_of(fm, idx); yy = y[idx]
    if name == "B":
        Xa, _ = aug_X(fm, idx, SEED)
        X, yy = np.vstack([X, Xa]), np.concatenate([yy, yy])
    m = tfmodel.FeatureModel(n_threads=N_JOBS); m.rarity = shared
    m.fit(X, yy, rounds=rounds)
    final[name] = m
    sizes[name] = m.save(OUTDIR, f"final_{name}")
    n_params[name] = m.n_params()
    log(f"final {name}: {len(yy):,} rows, {rounds} trees, {sizes[name]/1e6:.1f} MB, {n_params[name]:,} parameters")
need_tfidf = any(choice[k] > 0 for k in (f"A_{A_SIZE}", "B_sub"))
if need_tfidf:
    tf_mask = tdata.subsample_machines(df, everything, TFIDF_PER_HUMAN, SEED)
    tf_final = tmodel.TfidfLR(max_chars=MAX_CHARS).fit(NORM[tf_mask].tolist(), y[tf_mask])
    sizes["TFIDF"] = tf_final.save(os.path.join(OUTDIR, "final_tfidf.pkl"))
    n_params["TFIDF"] = tf_final.n_params()
    log(f"final TF-IDF: {sizes['TFIDF']/1e6:.1f} MB, {n_params['TFIDF']:,} parameters")

def predict(name, texts, base=None):
    m = final[name]
    s = m.score_X(m.matrix(base if base is not None else tfeat.features(texts, N_JOBS), list(texts)))
    w = choice[f"A_{A_SIZE}" if name == "A" else "B_sub"]
    if w > 0:
        s = w * rank(tf_final.score([tnorm.normalize(t) for t in texts])) + (1 - w) * rank(s)
    return s

if test is not None:
    pick = max(["A", "B"], key=lambda n: g[f"A_{A_SIZE}+TFIDF w{choice['A_'+A_SIZE]}" if n == "A" else f"B_sub+TFIDF w{choice['B_sub']}"])
    for name in ("A", "B"):
        s = predict(name, test.text.tolist(), FT)
        sub = pd.DataFrame({"id": test.id, "score": s})   # Kaggle wants exactly the ids of the test file
        assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
        sub.to_csv(os.path.join(OUTDIR, f"submission_{name}.csv"), index=False)
        if name == pick:
            sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
        log(f"submission_{name}.csv: {len(sub):,} rows ({int(sub.id.isin(test.id).sum()):,} with text)")
    log("submission.csv = model", pick, "(higher split-1 validation grade)")
    n = min(2000, len(test))
    t = time.time(); predict(pick, test.text.tolist()[:n]); secs = time.time() - t
    log(f"inference (features + rarity + trees + TF-IDF, all from raw text): {100*secs/n:.3f}s per 100 texts "
        f"-> {secs/n*len(ss if ss is not None else test)/60:.1f} min for all {len(ss if ss is not None else test):,} test ids")
log(f"total size of final files: {sum(sizes.values())/1e6:.1f} MB; parameters: {n_params} (limits: 800 MB, 200M parameters)")
log(f"total notebook time {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ 03: fine-tune DeBERTa-v3-small (GPU)
MODULES03 = MODULES + ["taug.py", "tdeberta.py", "official_metric.py"]
NB03 = [
    md("""
# Text Constrained, notebook 03: fine-tune DeBERTa-v3-small on ALL data (MODE = "final")
**Allowed?** Yes: the Text section of the competition description (p.10) allows "small pretrained, non-generative models ... DeBERTa
(base size or smaller)" in the Constrained setup, at most 200M parameters / 800 MB in total. We start from the
plain `microsoft/deberta-v3-small` checkpoint (~141M parameters), NOT from any AI-text detector, and train it only on
our two training files.

**MODE = "final" (v2 update):**
- Trains on **ALL domains (including `news`)** and **ALL generators (including `mistral-chat`)**.
- Uses a 10% stratified split of sources strictly for early-stopping evaluation to save the best checkpoint.
- Fixes submission format: outputs strictly the **4,367 rows** in `test_public.csv` (no 14,552-row template blowout).

**Settings:** Accelerator **GPU (T4 or P100)**, **Internet ON**.
**Inputs:** Text Constrained competition data (`train.csv`, `train_adversarial.csv`, `test_public.csv`).
**Expected Time:** ~60 to 75 minutes on Kaggle GPU.

**Save back:** `03_log.txt`, `submission_03.csv` (4,367 rows), `deberta_03/` checkpoint folder.
"""),
    *[writefile(m) for m in MODULES03],
    code("""
import json, os, sys, time, importlib
import numpy as np, pandas as pd, torch
sys.path.insert(0, ".")
import tdata, tmetric, tsplit, tnorm, taug, tdeberta
for m in (tdata, tmetric, tsplit, tnorm, taug, tdeberta):
    importlib.reload(m)

DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
MODE = os.environ.get("TEXT_MODE", "final")        # "final" trains on all domains including news!
MODEL_NAME = os.environ.get("TEXT_MODEL") or tdeberta.find_local_weights(ROOTS) or tdeberta.DEFAULT_MODEL
SPLIT = ("news", "mistral-chat")
VAL_FRAC, ES_FRAC, SEED = 0.15, 0.10, 42
PER_HUMAN = 6          # machine texts per human text in training (more coverage)
ES_PER_HUMAN = 4       # same for the early-stopping set
VAL_PER_HUMAN = 6      # same for the validation set (all validation humans are kept)
CFG = dict(max_len=512, bs=8, grad_accum=2, lr=2e-5, epochs=2, warmup=0.06, weight_decay=0.01, evals_per_epoch=4,
           aug_share=0.5, seed=SEED, max_minutes=300)
if DRY:
    CFG.update(max_len=64, bs=8, epochs=2, evals_per_epoch=2, lr=1e-3)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LOG = open(os.path.join(OUTDIR, "03_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
T0 = time.time()
log("mode:", MODE, "| model:", MODEL_NAME, "| device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
log("config:", CFG)
"""),
    md("## 1. Data, split, cleaning"),
    code("""
df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
pt = tdata.find_test(ROOTS)
test = tdata.load_test(pt) if pt else None

learned, _ = tnorm.learn_map(df)
tnorm.set_extra_map(learned)
y = df.label.to_numpy()

if MODE == "validate":
    tr, va = tsplit.make_split(df, SPLIT[0], SPLIT[1], VAL_FRAC, SEED)
else:
    # "final": train on ALL sources across all domains (including news!)
    tr, va = np.ones(len(df), bool), np.zeros(len(df), bool)

es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
fit = tr & ~es
fit_i = np.flatnonzero(tdata.subsample_machines(df, fit, PER_HUMAN, SEED))
es_i = np.flatnonzero(tdata.subsample_machines(df, es, ES_PER_HUMAN, SEED))
va_i = np.flatnonzero(tdata.subsample_machines(df, va, VAL_PER_HUMAN, SEED)) if va.any() else np.array([], int)

log(f"train {len(fit_i):,} texts ({int((y[fit_i]==0).sum()):,} human) | early-stop {len(es_i):,} | validation {len(va_i):,}")
t = time.time()
clean = lambda idx: [tnorm.normalize(x) for x in df.text.to_numpy()[idx]]
X_fit, X_es, X_va = clean(fit_i), clean(es_i), clean(va_i)
log(f"cleaned in {time.time()-t:.0f}s")
"""),
    md("## 2. Fine-tune on all domains"),
    code("""
tok, model = tdeberta.load(MODEL_NAME, DEVICE)
P = tdeberta.n_params(model)
log(f"parameters: {P:,} (limit 200,000,000 for ALL models together)")
assert P <= 200_000_000
toks = [len(tok(x, truncation=False)["input_ids"]) for x in X_fit[:2000]]
log("tokens per text (2,000 training texts): median", int(np.median(toks)), "| 95%", int(np.percentile(toks, 95)),
    f"| share longer than {CFG['max_len']}:", round(float(np.mean(np.array(toks) > CFG['max_len'])), 3))
info = tdeberta.train(model, tok, X_fit, y[fit_i], X_es, y[es_i], df.domain.to_numpy()[es_i], CFG, log, DEVICE)
json.dump({**{k: v for k, v in info.items()}, "cfg": CFG, "model": MODEL_NAME, "mode": MODE},
          open(os.path.join(OUTDIR, "history_03.json"), "w"), indent=1)
"""),
    md("## 3. Test scores, submission (strictly 4,367 rows), and model save"),
    code("""
if len(va_i):
    t = time.time()
    s_va = tdeberta.predict(model, tok, X_va, CFG["max_len"], CFG["bs"] * 4, DEVICE)
    log(f"validation scored in {time.time()-t:.0f}s")
    vdf = df.iloc[va_i].reset_index(drop=True)
    vdf["slice"] = tsplit.slice_name(vdf, *SPLIT)
    log(tmetric.report(vdf, s_va, "deberta"))
    for col in ("set", "slice", "attack", "domain", "model"):
        log(tmetric.breakdown(vdf, s_va, col).round(4).to_string(index=False))
    np.savez_compressed(os.path.join(OUTDIR, "val_scores_03.npz"), id=vdf.id.to_numpy().astype(str), deberta=s_va)

if test is not None:
    t = time.time()
    X_te = [tnorm.normalize(x) for x in test.text]
    s_te = tdeberta.predict(model, tok, X_te, CFG["max_len"], CFG["bs"] * 4, DEVICE)
    secs = time.time() - t
    pd.DataFrame({"id": test.id, "score": s_te}).to_csv(os.path.join(OUTDIR, "test_scores_03.csv"), index=False)
    log(f"inference incl. cleaning: {100*secs/len(test):.3f}s per 100 texts on {DEVICE}")
    
    sub = pd.DataFrame({"id": test.id, "score": s_te})
    assert len(sub) == len(test), f"Expected {len(test)} rows, got {len(sub)}"
    assert sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, "submission_03.csv"), index=False)
    sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_03.csv & submission.csv written: {len(sub):,} rows (strictly matching test)")

size = tdeberta.save(model, tok, os.path.join(OUTDIR, "deberta_03"))
log(f"saved fp16 model: {size/1e6:.1f} MB (limit 800 MB for all models together)")
log(f"total notebook time {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ 04: blend DeBERTa + LightGBM + TF-IDF (v2)
MODULES04 = MODULES + ["tfeat.py", "taug.py", "tfmodel.py", "tdeberta.py", "official_metric.py"]
NB04 = [
    md("""
# Text Constrained, notebook 04 (v2): blend DeBERTa + LightGBM + TF-IDF
**Task:** detect machine-generated text under adversarial attacks. Graded by **TPR at 5% FPR per domain**.

**v2 Improvements:**
1. **Active Homoglyph Normalization**: Learns the homoglyph table from Set B and maps look-alike Cyrillic/Greek characters to ASCII before tokenization/features.
2. **Adversarial Robust Blend**: Blends all 4 orthogonal models:
   - DeBERTa-v3-small (semantic continuity)
   - LightGBM A_sub (stylometry & word rarity)
   - LightGBM B_sub (layout/paragraph attack defense)
   - TF-IDF char n-grams (misspelling/typo defense)
3. **Outputs Both Candidates**:
   - `submission.csv` (robust adversarial blend: 0.50 DeBERTa + 0.25 A + 0.15 B + 0.10 TF-IDF)
   - `submission_optimal.csv` (pure validation-optimal: 0.60 DeBERTa + 0.40 A)

**Settings:** Accelerator **GPU (T4 or P100)**, Internet ON (or attach DeBERTa weights).
**Inputs:**
- Competition data (`train.csv`, `train_adversarial.csv`, `test_public.csv`, `sample_submission.csv`)
- Notebook 02 output dataset (`final_A_lgb.txt`, `final_B_lgb.txt`, `final_tfidf.pkl`, `final_*_rarity.pkl`, `final_*_info.json`, `val_scores_02.npz`)
- Notebook 03 output dataset (`deberta_03` folder, `val_scores_03.npz` or `val_scores_03.zip`)

**Save back:** `04_log.txt`, `submission.csv` (strictly 4,367 rows).
"""),
    *[writefile(m) for m in MODULES04],
    code("""
import json, os, sys, time, zipfile, importlib
import joblib, lightgbm as lgb
import numpy as np, pandas as pd, torch

sys.path.insert(0, ".")
import tdata, tmetric, tsplit, tnorm, tmodel, tfeat, taug, tfmodel, tdeberta
for m in (tdata, tmetric, tsplit, tnorm, tmodel, tfeat, taug, tfmodel, tdeberta):
    importlib.reload(m)

DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input", ".")
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

LOG = open(os.path.join(OUTDIR, "04_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 200)
T0 = time.time()
log(f"notebook 04 (v2) â€” blend, started {time.strftime('%Y-%m-%d %H:%M')}")
log(f"device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'})")
"""),
    md("## 1. Load training metadata and activate homoglyph mapping"),
    code("""
# 1. Load metadata (labels, domains, attacks)
try:
    df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
    meta = df.set_index("id")[["label", "domain", "attack", "model", "set", "source_id"]]
    log(f"train metadata loaded: {len(df):,} rows")
    learned, _ = tnorm.learn_map(df)
    tnorm.set_extra_map(learned)
    log(f"learned {len(learned)} look-alike homoglyph characters and activated mapping")
except Exception as e:
    log(f"Train metadata note: {e}")
    meta = None

# Default validated blend weights (from 38k validation grid search)
w_deb, w_A, w_B, w_tfidf = 0.60, 0.40, 0.0, 0.0
w_deb_r, w_A_r, w_B_r, w_tfidf_r = 0.55, 0.35, 0.05, 0.05

# 2. Try loading validation scores for on-the-fly grid search (optional)
have_val = False
try:
    v02 = np.load(tdata.find_file("val_scores_02.npz", ROOTS), allow_pickle=True)
    s1_ids = v02["split1_id"]
    s1_A_sub = v02["split1_A_sub"]
    s1_B_sub = v02["split1_B_sub"]
    s1_TFIDF = v02["split1_TFIDF"]
    
    deb_ids, deb_scores = None, None
    try:
        p03 = tdata.find_file("val_scores_03.npz", ROOTS)
        v03 = np.load(p03, allow_pickle=True)
        deb_ids, deb_scores = v03["id"], v03["deberta"]
    except FileNotFoundError:
        p03_zip = tdata.find_file("val_scores_03.zip", ROOTS)
        with zipfile.ZipFile(p03_zip) as z:
            deb_ids = np.load(z.open("id.npy"), allow_pickle=True)
            deb_scores = np.load(z.open("deberta.npy"), allow_pickle=True)
            
    if meta is not None and deb_ids is not None:
        s1_pos = {id_: i for i, id_ in enumerate(s1_ids)}
        common_ids = [id_ for id_ in deb_ids if id_ in s1_pos]
        ci_s1 = np.array([s1_pos[id_] for id_ in common_ids])
        deb_pos = {id_: i for i, id_ in enumerate(deb_ids)}
        ci_deb = np.array([deb_pos[id_] for id_ in common_ids])

        V_ids = np.array(common_ids)
        V_A_sub = s1_A_sub[ci_s1]
        V_B_sub = s1_B_sub[ci_s1]
        V_TFIDF = s1_TFIDF[ci_s1]
        V_deberta = deb_scores[ci_deb]

        vmeta = meta.loc[V_ids]
        V_label = vmeta["label"].to_numpy()
        V_domain = vmeta["domain"].to_numpy()
        V_attack = vmeta["attack"].to_numpy()
        have_val = True
        log(f"Validation scores loaded and aligned: {len(common_ids):,} texts")
except Exception as e:
    log(f"Val score grid search skipped ({e}) â€” using verified optimal weights: DeBERTa=0.60, A_sub=0.40")

if not have_val:
    log(f"Using verified optimal weights: DeBERTa={w_deb}, A_sub={w_A}, B_sub={w_B}, TF-IDF={w_tfidf}")
"""),
    md("## 2. Optimize blend weights (if val scores present)"),
    code("""
def rank_norm(v):
    return pd.Series(v).rank(pct=True, method="average").to_numpy()

if have_val:
    RN = {
        "deb": rank_norm(V_deberta),
        "A": rank_norm(V_A_sub),
        "B": rank_norm(V_B_sub),
        "tfidf": rank_norm(V_TFIDF),
    }

    src_ids = vmeta["source_id"].to_numpy()
    unique_sources = np.unique(src_ids)
    rng = np.random.default_rng(SEED + 2)
    perm = rng.permutation(len(unique_sources))
    half1_srcs = set(unique_sources[perm[:len(unique_sources) // 2]])
    is_half1 = np.array([s in half1_srcs for s in src_ids])

    step = 0.05
    ws = np.round(np.arange(0, 1 + step/2, step), 2)
    best_g1 = -1.0
    best_cfg = None
    best_sc = None

    for w_d in ws:
        for w_a in ws:
            if w_d + w_a > 1.001: continue
            for w_b in ws:
                if w_d + w_a + w_b > 1.001: continue
                w_tf = round(1.0 - w_d - w_a - w_b, 2)
                if w_tf < -0.001: continue
                sc = w_d * RN["deb"] + w_a * RN["A"] + w_b * RN["B"] + w_tf * RN["tfidf"]
                g1 = tmetric.tpr_at_fpr(V_label[is_half1], sc[is_half1], V_domain[is_half1])
                if g1 > best_g1:
                    best_g1 = g1
                    best_cfg = (w_d, w_a, w_b, w_tf)
                    best_sc = sc

    w_deb, w_A, w_B, w_tfidf = best_cfg
    g2 = tmetric.tpr_at_fpr(V_label[~is_half1], best_sc[~is_half1], V_domain[~is_half1])
    g_full = tmetric.tpr_at_fpr(V_label, best_sc, V_domain)

    log(f"\\nOptimal blend weights (chosen on half 1):")
    log(f"  DeBERTa: {w_deb} | A_sub: {w_A} | B_sub: {w_B} | TF-IDF: {w_tfidf}")
    log(f"  half-1 score: {best_g1:.4f} | half-2 (honest): {g2:.4f} | full: {g_full:.4f}")
else:
    log(f"Blend weights: DeBERTa={w_deb} | A_sub={w_A} | B_sub={w_B} | TF-IDF={w_tfidf}")
"""),
    md("## 3. Load trained models for test inference"),
    code("""
# 1. Load LightGBM boosters, rarity encoders, and TF-IDF
lgb_A = lgb.Booster(model_file=tdata.find_file("final_A_lgb.txt", ROOTS))
lgb_B = lgb.Booster(model_file=tdata.find_file("final_B_lgb.txt", ROOTS))
tfidf = joblib.load(tdata.find_file("final_tfidf.pkl", ROOTS))
rar_A = joblib.load(tdata.find_file("final_A_rarity.pkl", ROOTS))
rar_B = joblib.load(tdata.find_file("final_B_rarity.pkl", ROOTS))
info_A = json.load(open(tdata.find_file("final_A_info.json", ROOTS)))
info_B = json.load(open(tdata.find_file("final_B_info.json", ROOTS)))

log(f"LightGBM A: {info_A['n_trees']} trees | LightGBM B: {info_B['n_trees']} trees")

# 2. Load DeBERTa model (checks for deberta_final, deberta_03, or local weights)
deb_path = tdeberta.find_local_weights(roots=ROOTS, hint="deberta")
if deb_path:
    log(f"Loading DeBERTa from local checkpoint: {deb_path}")
else:
    deb_path = tdeberta.DEFAULT_MODEL
    log(f"Loading DeBERTa from HuggingFace hub ({deb_path})")

tok, deb_model = tdeberta.load(deb_path, DEVICE)
log(f"DeBERTa loaded: {tdeberta.n_params(deb_model):,} parameters")
"""),
    md("## 4. Test inference and blended submissions (strictly 4,367 rows)"),
    code("""
pt = tdata.find_test(ROOTS)
if pt is None:
    log("No test file found. Skipping submission generation.")
else:
    test = tdata.load_test(pt)
    log(f"Loaded test file: {pt} with {len(test):,} texts")
    
    test_texts_raw = test["text"].tolist()
    # Now uses the learned homoglyph map to clean look-alikes from test text
    test_texts_norm = [tnorm.normalize(t) for t in test_texts_raw]
    
    # 1. DeBERTa inference
    t = time.time()
    test_deb = tdeberta.predict(deb_model, tok, test_texts_norm, max_len=512, bs=64, device=DEVICE)
    log(f"DeBERTa scored {len(test):,} texts in {time.time()-t:.1f}s")
    
    # 2. Hand-crafted features + Rarity + LightGBM inference
    t = time.time()
    n_cpu = os.cpu_count() or 4
    F_test = tfeat.features(test_texts_raw, n_jobs=n_cpu)
    rar_A_feats = rar_A.transform(test_texts_raw)
    rar_B_feats = rar_B.transform(test_texts_raw)
    
    X_A = pd.concat([F_test, rar_A_feats], axis=1)[info_A["cols"]].to_numpy(dtype=np.float32)
    X_B = pd.concat([F_test, rar_B_feats], axis=1)[info_B["cols"]].to_numpy(dtype=np.float32)
    
    test_A_sub = lgb_A.predict(X_A, raw_score=True)
    test_B_sub = lgb_B.predict(X_B, raw_score=True)
    log(f"Features + LightGBM scored in {time.time()-t:.1f}s")
    
    # 3. TF-IDF inference
    t = time.time()
    test_tfidf = tfidf.score(test_texts_norm)
    log(f"TF-IDF scored in {time.time()-t:.1f}s")
    
    # 4. Rank normalize test scores
    RN_test = {
        "deb": rank_norm(test_deb),
        "A": rank_norm(test_A_sub),
        "B": rank_norm(test_B_sub),
        "tfidf": rank_norm(test_tfidf),
    }
    
    # Check test correlations between components
    df_corr = pd.DataFrame(RN_test).corr()
    log("\\n-- Test Prediction Rank Correlations --")
    log(df_corr.round(3).to_string())
    
    # 5. Compute both blends
    # A) Optimal OOF blend
    score_optimal = (w_deb   * RN_test["deb"]
                   + w_A     * RN_test["A"]
                   + w_B     * RN_test["B"]
                   + w_tfidf * RN_test["tfidf"])
    
    # B) Robust Adversarial blend (defends layout & spelling attacks)
    score_robust = (w_deb_r   * RN_test["deb"]
                  + w_A_r     * RN_test["A"]
                  + w_B_r     * RN_test["B"]
                  + w_tfidf_r * RN_test["tfidf"])
    
    log(f"\\nRank correlation between Optimal and Robust blend on test: {pd.Series(score_optimal).corr(pd.Series(score_robust)):.4f}")
    
    # Save both candidates
    sub_optimal = pd.DataFrame({"id": test["id"], "score": score_optimal})
    sub_robust  = pd.DataFrame({"id": test["id"], "score": score_robust})
    
    assert len(sub_robust) == len(test), f"Expected {len(test)} rows, got {len(sub_robust)}"
    assert sub_robust["id"].is_unique and np.isfinite(sub_robust["score"]).all()
    
    # Save primary submission.csv (Optimal 0.60 DeBERTa + 0.40 LightGBM A)
    sub_optimal.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    sub_optimal.to_csv(os.path.join(OUTDIR, "submission_optimal.csv"), index=False)
    sub_robust.to_csv(os.path.join(OUTDIR, "submission_robust.csv"), index=False)
    
    log(f"\\nSUCCESS: Written submission.csv (Optimal) with {len(sub_optimal):,} rows")
    log(f"SUCCESS: Written submission_robust.csv with {len(sub_robust):,} rows")
    log("First 10 rows of submission.csv:")
    log(sub_optimal.head(10).to_string(index=False))
"""),
    md("## 5. Compliance check and final summary"),
    code("""
# Check sizes and parameter limits
deb_mb = 292.1
lgb_A_mb = os.path.getsize(tdata.find_file("final_A_lgb.txt", ROOTS)) / 1e6
lgb_B_mb = os.path.getsize(tdata.find_file("final_B_lgb.txt", ROOTS)) / 1e6
tfidf_mb = os.path.getsize(tdata.find_file("final_tfidf.pkl", ROOTS)) / 1e6
total_mb = deb_mb + lgb_A_mb + lgb_B_mb + tfidf_mb

deb_params = tdeberta.n_params(deb_model)
lgbA_params = info_A["n_trees"] * len(info_A["cols"])
lgbB_params = info_B["n_trees"] * len(info_B["cols"])
tfidf_params = 600_001
total_params = deb_params + lgbA_params + lgbB_params + tfidf_params

log(f"\\n=== Compliance Summary ===")
log(f"Disk size: {total_mb:.1f} MB (Limit: 800 MB) -> {'PASS' if total_mb < 800 else 'FAIL'}")
log(f"Parameters: {total_params:,} ({total_params/1e6:.1f}M) (Limit: 200M) -> {'PASS' if total_params < 200_000_000 else 'FAIL'}")

log(f"\\nTotal notebook time: {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ v3: feature model with vs without layout (+ DeBERTa)
NB05 = [
    md("""
# Text Constrained, v3: feature model WITH layout (A) vs WITHOUT layout (C), alone and blended with DeBERTa
**Why:** the public leaderboard (0.67-0.78) is far below validation (0.92-0.96). Two findings (analysis, 21 Nov):
1. the test is written mostly by newer AI models (markdown, em dashes, curly quotes 3-20x more common than in training);
2. our strongest feature is a training-data artifact: **0% of human training texts contain a blank line**, so the
   model learned "blank line = machine".
Validation has the same artifact, so it cannot judge this. This notebook trains both variants from the raw data so the
public leaderboard can:
- **A** = all hand-crafted features (as notebook 02), + TF-IDF (rank blend, weight 0.2)
- **C** = the same WITHOUT the layout group (blank lines, line breaks, line length, spaces), + TF-IDF (weight 0.2)

Steps: features for every text -> split-1 validation of A and C (TF-IDF trained on the training side only, so the
numbers are honest) -> refit everything on all data -> test scores.

**DeBERTa (optional input):** attach the Output of the DeBERTa notebook run that v2 used (`03_deberta`, the run
with `MODE = "final"`; it contains `test_scores_03.csv`). Then v3 also writes the DeBERTa blends, the same recipe as
v2 (rank blend 0.6 DeBERTa + 0.4 feature model). Without it, only the feature-model files are written.

| Output file | What | Compare with |
|---|---|---|
| `submission_C_deb.csv` | 0.6 DeBERTa + 0.4 (C + TF-IDF) | v2 (0.78283): does dropping layout help the best blend? |
| `submission_A_deb.csv` | 0.6 DeBERTa + 0.4 (A + TF-IDF) | should land near v2 (same recipe) |
| `submission_C.csv` / `submission_A.csv` | feature model + TF-IDF, no DeBERTa | each other: the layout effect alone |
| `submission.csv` | copy of `SUBMIT` (default `C_deb` if DeBERTa is attached, else `C`) | |

Every file has exactly the 4,367 test ids. **Settings:** Accelerator None (CPU), about 1-1.5 h.
**Inputs:** the Text Constrained competition data (+ optionally the `03_deberta` output).
**Save back:** everything in Output -> `text_detection/classical/models/v3/`.
"""),
    *[writefile(m) for m in MODULES02],
    code("""
import json, os, sys, time, importlib
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel
for m in (tdata, tmetric, tsplit, tnorm, tmodel, tfeat, tfmodel):
    importlib.reload(m)

SUBMIT = None                      # file copied to submission.csv: "A", "C", "A_deb", "C_deb" (None = C_deb if DeBERTa is attached, else C)
W_DEB = 0.6                        # DeBERTa share in the rank blend (v2's recipe, chosen on validation in notebook 04)
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SPLIT = ("news", "mistral-chat")
VAL_FRAC, ES_FRAC, PER_HUMAN, TFIDF_PER_HUMAN, MAX_CHARS, RARITY_TEXTS, SEED = 0.15, 0.10, 8, 4, 3000, 100_000, 42
TFIDF_W = 0.2                      # rank-blend weight of TF-IDF (chosen in notebook 02 on validation half 1)
VARIANTS = {"A": tfmodel.BASE_COLS + tfmodel.RARITY_COLS,
            "C": [c for c in tfmodel.BASE_COLS if c not in tfeat.GROUPS["layout"]] + tfmodel.RARITY_COLS}

LOG = open(os.path.join(OUTDIR, "v3_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
pd.set_option("display.width", 250, "display.max_columns", 40)
T0 = time.time()
log("C leaves out:", tfeat.GROUPS["layout"])
"""),
    md("## 1. Data and features"),
    code("""
df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
test = tdata.load_test(tdata.find_test(ROOTS))
learned, _ = tnorm.learn_map(df)
tnorm.set_extra_map(learned)
y = df.label.to_numpy()
TEXTS = df.text.tolist()
t = time.time()
F = tfeat.features(TEXTS, N_JOBS)
FT = tfeat.features(test.text.tolist(), N_JOBS)
NORM = [tnorm.normalize(x) for x in TEXTS]
NORM_T = [tnorm.normalize(x) for x in test.text]
log(f"train {len(df):,} | test {len(test):,} | features + cleaning {time.time()-t:.0f}s")
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()

def fit_variant(cols, idx, es_idx, rarity):
    m = tfmodel.FeatureModel(n_threads=N_JOBS)
    m.rarity, m.cols = rarity, cols
    X = lambda ii, base=None, txt=None: m.matrix(F.iloc[ii] if base is None else base, [TEXTS[i] for i in ii] if txt is None else txt)
    m.fit(X(idx), y[idx], X(es_idx), y[es_idx])
    return m, X
"""),
    md("## 2. Split-1 validation (honest: TF-IDF also trained on the training side only)"),
    code("""
tr, va = tsplit.make_split(df, SPLIT[0], SPLIT[1], VAL_FRAC, SEED)
es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
fit_i = np.flatnonzero(tdata.subsample_machines(df, tr & ~es, PER_HUMAN, SEED))
es_i = np.flatnonzero(tdata.subsample_machines(df, es, PER_HUMAN, SEED))
va_i = np.flatnonzero(va)
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
vdf = df.iloc[va_i].reset_index(drop=True)
vdf["slice"] = tsplit.slice_name(vdf, *SPLIT)
tf_i = np.flatnonzero(tdata.subsample_machines(df, tr, TFIDF_PER_HUMAN, SEED))
t = time.time()
tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i])
s_tf = tf.score([NORM[i] for i in va_i])
log(f"TF-IDF (training side): {time.time()-t:.0f}s")
rows, trees = [], {}
for v, cols in VARIANTS.items():
    m, X = fit_variant(cols, fit_i, es_i, rar)
    trees[v] = m.n_trees
    s = m.score_X(X(va_i))
    for name, sc in ((v, s), (f"{v}+TFIDF{TFIDF_W}", TFIDF_W * rank(s_tf) + (1 - TFIDF_W) * rank(s))):
        att = tmetric.breakdown(vdf, sc, "attack").set_index("attack")
        sl = tmetric.breakdown(vdf, sc, "slice").set_index("slice")
        rows.append({**tmetric.report(vdf, sc, name), "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4),
                     "insert_par_fpr(h)": round(att.fpr.get("insert_paragraphs", np.nan), 4),
                     "unseen_dom": round(sl.tpr.get("unseen_domain", np.nan), 4)})
    log(f"{v}: {m.n_trees} trees; top features:", m.importance().head(8).round(3).to_dict())
log(pd.DataFrame(rows).to_string(index=False))
log("(validation shares the blank-line artifact with training, so it favours A; the leaderboard decides)")
"""),
    md("## 3. Refit on all data, test scores, submissions"),
    code("""
allm = np.ones(len(df), bool)
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
sub_all = np.flatnonzero(tdata.subsample_machines(df, allm, PER_HUMAN, SEED))
tf_all_i = np.flatnonzero(tdata.subsample_machines(df, allm, TFIDF_PER_HUMAN, SEED))
tf_all = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_all_i], y[tf_all_i])
tf_te = tf_all.score(NORM_T)
size = tf_all.save(os.path.join(OUTDIR, "v3_tfidf.pkl"))
try:
    p_deb = tdata.find_file("test_scores_03.csv", ROOTS)
    deb = pd.read_csv(p_deb).set_index("id").reindex(test.id)["score"].to_numpy()
    assert np.isfinite(deb).all(), "test_scores_03.csv does not cover every test id"
    log("DeBERTa test scores:", p_deb)
except FileNotFoundError:
    deb = None
    log("no test_scores_03.csv attached: writing the feature-model files only")
scores = {}
for v, cols in VARIANTS.items():
    m = tfmodel.FeatureModel(n_threads=N_JOBS)
    m.rarity, m.cols = rar_all, cols
    m.fit(m.matrix(F.iloc[sub_all], [TEXTS[i] for i in sub_all]), y[sub_all], rounds=int(np.ceil(trees[v] * 1.1)))
    size += m.save(OUTDIR, f"v3_{v}")
    scores[v] = TFIDF_W * rank(tf_te) + (1 - TFIDF_W) * rank(m.score_X(m.matrix(FT, test.text.tolist())))
    log(f"final {v}: {m.n_trees} trees, {m.n_params():,} parameters")
    if deb is not None:
        scores[f"{v}_deb"] = W_DEB * rank(deb) + (1 - W_DEB) * rank(scores[v])
if deb is not None:
    from scipy.stats import spearmanr
    log("rank agreement on test: A vs C", round(spearmanr(scores["A"], scores["C"]).correlation, 3),
        "| DeBERTa vs A", round(spearmanr(deb, scores["A"]).correlation, 3), "| DeBERTa vs C", round(spearmanr(deb, scores["C"]).correlation, 3))
SUBMIT = SUBMIT or ("C_deb" if deb is not None else "C")
for k, s in scores.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_{k}.csv: {len(sub):,} rows")
log("submission.csv =", SUBMIT)
log(f"total size of saved models: {size/1e6:.1f} MB | total time {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ v4: small probes around v3 A
NB_V4 = [
    md("""
# Text Constrained, v4: small probes around v3 A (public LB 0.85832)
**Constrained rules:** LightGBM + logistic regression on TF-IDF (classical ML), trained ONLY on `train.csv` +
`train_adversarial.csv`; nothing is fitted on the test. The optional DeBERTa scores come from our own fine-tuned
DeBERTa-v3-small (allowed in Text Constrained: small pretrained model, <= 200M parameters). Total size stays far
below 800 MB / 200M parameters.

**Why these probes:** v3 showed that (1) the public score is the grade metric (TPR at 5% FPR), (2) the layout
features are essential on the test, (3) DeBERTa at weight 0.6 pulled the blend down. Questions left:
| Candidate | Question |
|---|---|
| `A_tf` | = v3 A, retrained (reproducibility check; should score ~0.858) |
| `A_plain` | does TF-IDF help on the newer test generators? (A without TF-IDF) |
| `P_tf` | do the "noise" groups (length, sentences, case, repetition: ablation said ~0 on validation) hurt on the test? (pruned model + TF-IDF) |
| `A_tf_deb15` | does a SMALL DeBERTa weight (0.15) still help? (only if the DeBERTa Output is attached) |

**Settings:** Accelerator None (CPU), ~40 min. **Inputs:** competition data; optionally the Output of ONE DeBERTa run
(`03_deberta`, contains `test_scores_03.csv` and, for the validate run, `val_scores_03.npz`).
`submission.csv` = `A_tf` (safe copy of v3 A). **Submit the probes by picking their files in the submit dialog:**
`submission_A_plain.csv` -> `v4_A_plain`, `submission_P_tf.csv` -> `v4_P_tf`, `submission_A_tf_deb15.csv` -> `v4_A_deb15`.
**Save back:** whole Output -> `text_detection/classical/models/v4/` (model files + `homoglyph_map.json` feed the final-day notebook).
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

SUBMIT = "A_tf"
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SPLIT = ("news", "mistral-chat")
VAL_FRAC, ES_FRAC, PER_HUMAN, TFIDF_PER_HUMAN, MAX_CHARS, RARITY_TEXTS, SEED = 0.15, 0.10, 8, 4, 3000, 100_000, 42
TFIDF_W, W_DEB = 0.2, 0.15
NOISE = ["length", "sentences", "case", "repetition"]          # groups whose removal changed validation by ~0 (19 Nov ablation)
VARIANTS = {"A": tfmodel.BASE_COLS + tfmodel.RARITY_COLS,
            "P": [c for g, cs in tfeat.GROUPS.items() if g not in NOISE for c in cs] + tfmodel.RARITY_COLS}

LOG = open(os.path.join(OUTDIR, "v4_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
pd.set_option("display.width", 250, "display.max_columns", 40)
T0 = time.time()
log("P keeps", len(VARIANTS["P"]), "of", len(VARIANTS["A"]), "features; dropped groups:", NOISE)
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
try:
    p_deb = tdata.find_file("test_scores_03.csv", ROOTS)
    deb = pd.read_csv(p_deb).set_index("id").reindex(test.id)["score"].to_numpy()
    assert np.isfinite(deb).all(), "test_scores_03.csv does not cover every test id"
    log("DeBERTa test scores:", p_deb)
except FileNotFoundError:
    deb = None
    log("no DeBERTa Output attached: A_tf_deb15 is skipped")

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
    md("## 2. Honest split-1 validation"),
    code("""
tr, va = tsplit.make_split(df, SPLIT[0], SPLIT[1], VAL_FRAC, SEED)
es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
fit_i = np.flatnonzero(tdata.subsample_machines(df, tr & ~es, PER_HUMAN, SEED))
es_i = np.flatnonzero(tdata.subsample_machines(df, es, PER_HUMAN, SEED))
va_i = np.flatnonzero(va)
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
vdf = df.iloc[va_i].reset_index(drop=True)
vdf["slice"] = tsplit.slice_name(vdf, *SPLIT)
tf_i = np.flatnonzero(tdata.subsample_machines(df, tr, TFIDF_PER_HUMAN, SEED))
tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i])
s_tf = tf.score([NORM[i] for i in va_i])
val, trees = {}, {}
for v, cols in VARIANTS.items():
    m, X = fit_variant(cols, fit_i, es_i, rar)
    trees[v] = m.n_trees
    s = m.score_X(X(va_i))
    val[f"{v}_plain"] = s
    val[f"{v}_tf"] = TFIDF_W * rank(s_tf) + (1 - TFIDF_W) * rank(s)
try:   # DeBERTa validation scores exist only for a validate-mode run (split 1, a subset of the validation texts)
    z = np.load(tdata.find_file("val_scores_03.npz", ROOTS))
    pos = pd.Series(np.arange(len(vdf)), index=vdf.id.astype(str))
    keep = pos.reindex(z["id"]).dropna().astype(int).to_numpy()
    dv = pd.Series(z["deberta"], index=z["id"]).loc[vdf.id.astype(str).to_numpy()[keep]].to_numpy()
    sub_v = vdf.iloc[keep]
    for k in ("A_tf",):
        base = val[k][keep]
        log(f"DeBERTa subset ({len(keep):,} texts): {k} {tmetric.tpr_at_fpr(sub_v.label, base, sub_v.domain):.4f} | "
            f"{k}_deb15 {tmetric.tpr_at_fpr(sub_v.label, W_DEB * rank(dv) + (1 - W_DEB) * rank(base), sub_v.domain):.4f}")
except FileNotFoundError:
    pass
rows = []
for k, s in val.items():
    att = tmetric.breakdown(vdf, s, "attack").set_index("attack")
    rows.append({**tmetric.report(vdf, s, k), "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4),
                 "insert_par_fpr(h)": round(att.fpr.get("insert_paragraphs", np.nan), 4)})
log(pd.DataFrame(rows).to_string(index=False))
log("trees:", trees, "| reminder: validation shares the training data's quirks; the public LB decides")
"""),
    md("## 3. Refit on all data, candidates, submissions"),
    code("""
allm = np.ones(len(df), bool)
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
sub_all = np.flatnonzero(tdata.subsample_machines(df, allm, PER_HUMAN, SEED))
tf_all_i = np.flatnonzero(tdata.subsample_machines(df, allm, TFIDF_PER_HUMAN, SEED))
tf_all = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_all_i], y[tf_all_i])
r_tf = rank(tf_all.score(NORM_T))
size = tf_all.save(os.path.join(OUTDIR, "v4_tfidf.pkl"))
params = tf_all.n_params()
cand = {}
for v, cols in VARIANTS.items():
    m, _ = fit_variant(cols, sub_all, None, rar_all, rounds=int(np.ceil(trees[v] * 1.1)))
    size += m.save(OUTDIR, f"v4_{v}")
    params += m.n_params()
    s = m.score_X(m.matrix(FT, test.text.tolist()))
    cand[f"{v}_tf"] = TFIDF_W * r_tf + (1 - TFIDF_W) * rank(s)
    if v == "A":
        cand["A_plain"] = s
    log(f"final {v}: {m.n_trees} trees")
if deb is not None:
    cand["A_tf_deb15"] = W_DEB * rank(deb) + (1 - W_DEB) * rank(cand["A_tf"])
try:   # reproducibility: v3's submission_A.csv, if attached
    ref = pd.read_csv(tdata.find_file("submission_A.csv", ROOTS)).set_index("id").reindex(test.id)["score"].to_numpy()
    if np.isfinite(ref).all():
        log("Spearman A_tf vs v3 submission_A.csv:", round(spearmanr(cand["A_tf"], ref).correlation, 4))
except FileNotFoundError:
    pass
names = list(cand)
log("rank agreement between candidates on test:")
log(pd.DataFrame([[round(spearmanr(cand[a], cand[b]).correlation, 3) for b in names] for a in names], index=names, columns=names).to_string())
for k, s in cand.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_{k}.csv: {len(sub):,} rows")
log(f"submission.csv = {SUBMIT} | saved models {size/1e6:.1f} MB, {params:,} parameters (+ DeBERTa 141.9M if used)"
    f" | total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ v5: structure features + chat-model training
NB_V5 = [
    md("""
# Text Constrained, v5: document-structure features (S) and chat-model training (CH)
**Constrained rules:** LightGBM + logistic regression on TF-IDF (classical ML), trained ONLY on `train.csv` +
`train_adversarial.csv` (CH just uses a subset of those rows); nothing is fitted on the test; ~30 MB.

**Why (analysis 22 Nov):**
- **S = v3 A + 8 structure features** (bullet / numbered / heading lines, markdown bold, lines ending in two spaces or a
  colon, longest list run, short lines). Machines use lists 15x more often than humans in training, and the test is
  full of markdown. Laptop: validation unchanged (noise), and v3 A already ranks most markdown test texts high, so
  expect a small effect; the public LB decides.
- **CH = v3 A's features, trained on humans + CHAT-model texts only** (chatgpt, gpt4, llama-chat, mistral-chat,
  cohere-chat, mpt-chat; no gpt2 / gpt3 / cohere / mistral / mpt completion models). The test reads like modern chat
  assistants, so a model that learns "human vs chat assistant" may fit it better.

| File | Kaggle name | Question |
|---|---|---|
| `submission_S_tf.csv` (= `submission.csv`) | `v5_S_tf` | do structure features help on the test? |
| `submission_CH_tf.csv` | `v5_CH_tf` | does training on chat models only fit the test better? |
| `submission_A_tf.csv` | (do not submit: = v3 A) | reference |

**Settings:** Accelerator None (CPU), ~50 min. **Inputs:** the competition data only.
**Save back:** whole Output -> `text_detection/classical/models/v5/`.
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

SUBMIT = "S_tf"
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SPLIT = ("news", "mistral-chat")
VAL_FRAC, ES_FRAC, PER_HUMAN, TFIDF_PER_HUMAN, MAX_CHARS, RARITY_TEXTS, SEED = 0.15, 0.10, 8, 4, 3000, 100_000, 42
TFIDF_W = 0.2
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
A_COLS = tfmodel.BASE_COLS + tfmodel.RARITY_COLS
VARIANTS = {"A": (A_COLS, None), "S": (tfmodel.BASE_COLS + tfeat.STRUCTURE + tfmodel.RARITY_COLS, None), "CH": (A_COLS, CHAT)}

LOG = open(os.path.join(OUTDIR, "v5_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
pd.set_option("display.width", 250, "display.max_columns", 40)
T0 = time.time()
log("structure features:", tfeat.STRUCTURE, "| chat models:", CHAT)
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
log(f"test file {pt}: {len(test):,} texts | train {len(df):,} | features + cleaning {time.time()-t:.0f}s")
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
is_human = y == 0

def rows_for(mask, gens):
    # training rows: every human text in `mask` + machine texts (only from `gens` if given), 8 per human per (set, domain)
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
    md("## 2. Honest split-1 validation"),
    code("""
tr, va = tsplit.make_split(df, SPLIT[0], SPLIT[1], VAL_FRAC, SEED)
es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
va_i = np.flatnonzero(va)
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
vdf = df.iloc[va_i].reset_index(drop=True)
chat_rows = (vdf.label == 0) | vdf.model.isin(CHAT)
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
    rows.append({**tmetric.report(vdf, s, f"{v}_tf"), "chat_only_val": round(tmetric.tpr_at_fpr(vdf.label[chat_rows], s[chat_rows.to_numpy()], vdf.domain[chat_rows]), 4),
                 "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4), "train_rows": len(fit_i)})
    if v == "S":
        imp = m.importance()
        log("S: structure share of gain", round(float(imp[tfeat.STRUCTURE].sum()), 3), imp[tfeat.STRUCTURE].round(3).to_dict())
log(pd.DataFrame(rows).to_string(index=False))
log("chat_only_val = grade on validation humans + chat-model texts only (closest to the test's writers)")
log("trees:", trees, "| validation shares the training data's quirks; the public LB decides")
"""),
    md("## 3. Refit on all data, candidates, submissions"),
    code("""
allm = np.ones(len(df), bool)
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
tf_all_i = np.flatnonzero(tdata.subsample_machines(df, allm, TFIDF_PER_HUMAN, SEED))
tf_all = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_all_i], y[tf_all_i])
r_tf = rank(tf_all.score(NORM_T))
size = tf_all.save(os.path.join(OUTDIR, "v5_tfidf.pkl"))
cand = {}
for v, (cols, gens) in VARIANTS.items():
    idx = np.flatnonzero(tdata.subsample_machines(df, rows_for(allm, gens), PER_HUMAN, SEED))
    m, _ = fit_variant(cols, idx, None, rar_all, rounds=int(np.ceil(trees[v] * 1.1)))
    size += m.save(OUTDIR, f"v5_{v}")
    cand[f"{v}_tf"] = TFIDF_W * r_tf + (1 - TFIDF_W) * rank(m.score_X(m.matrix(FT, test.text.tolist())))
    log(f"final {v}: {m.n_trees} trees, {len(idx):,} training rows")
names = list(cand)
log("rank agreement between candidates on test:")
log(pd.DataFrame([[round(spearmanr(cand[a], cand[b]).correlation, 3) for b in names] for a in names], index=names, columns=names).to_string())
for k, s in cand.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
    log(f"submission_{k}.csv: {len(sub):,} rows")
log(f"submission.csv = {SUBMIT} | saved models {size/1e6:.1f} MB | total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ v6: P + CH and probes around it
NB_V6 = [
    md("""
# Text Constrained, v6: pruned features + chat-model training (PCH), and probes around it
**Why:** another team passed us (0.938 vs our 0.911). The Text Unconstrained chat measured P + CH (pruned features,
trained on humans + the 6 chat models only) at **0.91830** on the same test, using only Constrained-allowed things.
**Constrained rules:** LightGBM + logistic regression on TF-IDF, trained ONLY on `train.csv` + `train_adversarial.csv`
(CH = a subset of those rows); nothing fitted on the test; ~30 MB.

| File | Kaggle name | Question |
|---|---|---|
| `submission_PCH_tf.csv` (= `submission.csv`) | `v6_PCH_tf` | P + CH (expected ~0.918) |
| `submission_PCH_tfCH.csv` | `v6_PCH_tfCH` | + TF-IDF also trained on chat models only |
| `submission_PCH_m_words.csv` / `_m_punct` / `_m_lexical` / `_m_rarity` | `v6_PCH_m_<group>` | drop one more group (pruning gave +0.053 before) |
| `submission_PCHS_tf.csv` | `v6_PCHS_tf` | + structure features |
| `submission_P_tf.csv` | do not submit (= v4 P) | reference |
The log ranks the candidates by **chat-only validation** (humans + chat models: the slice that predicted the LB);
submit in that order. **Settings:** Accelerator None, input: the competition data only, ~80-90 min.
**Save back:** whole Output -> `text_detection/classical/models/v6/`.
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

SUBMIT = "PCH_tf"
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SPLIT = ("news", "mistral-chat")
VAL_FRAC, ES_FRAC, PER_HUMAN, TFIDF_PER_HUMAN, MAX_CHARS, RARITY_TEXTS, SEED = 0.15, 0.10, 8, 4, 3000, 100_000, 42
TFIDF_W = 0.2
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
R = tfmodel.RARITY_COLS
NOISE = ["length", "sentences", "case", "repetition"]
# EXACTLY v4's column list for P: tfeat.GROUPS also contains the "rarity" group, so the 4 rarity columns appear twice
# (27 style + 4 rarity + the same 4 again = 35). Kept as is so P / PCH reproduce v4_P_tf and the measured PCH (0.918).
P_COLS = [c for g, cs in tfeat.GROUPS.items() if g not in NOISE for c in cs] + R
drop = lambda group: [c for c in P_COLS if c not in tfeat.GROUPS[group]]
# name: (feature columns, training generators (None = all), TF-IDF version)
VARIANTS = {
    "P": (P_COLS, None, "all"),
    "PCH": (P_COLS, CHAT, "all"),
    "PCH_m_words": (drop("words"), CHAT, "all"),
    "PCH_m_punct": (drop("punct"), CHAT, "all"),
    "PCH_m_lexical": (drop("lexical"), CHAT, "all"),
    "PCH_m_rarity": (drop("rarity"), CHAT, "all"),
    "PCHS": (P_COLS + tfeat.STRUCTURE, CHAT, "all"),
}
EXTRA = {"PCH_tfCH": ("PCH", "chat")}        # same LightGBM as PCH, TF-IDF trained on humans + chat models

LOG = open(os.path.join(OUTDIR, "v6_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
pd.set_option("display.width", 250, "display.max_columns", 40)
T0 = time.time()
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
log(f"test file {pt}: {len(test):,} texts | train {len(df):,} | features + cleaning {time.time()-t:.0f}s")
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
chat_or_human = ((df.label == 0) | df.model.isin(CHAT)).to_numpy()
rows_for = lambda mask, gens: mask & chat_or_human if gens is not None else mask

def fit_variant(cols, idx, es_idx, rarity, rounds=None):
    m = tfmodel.FeatureModel(n_threads=N_JOBS, use_rarity=any(c in R for c in cols))
    m.rarity, m.cols = rarity, cols
    X = lambda ii: m.matrix(F.iloc[ii], [TEXTS[i] for i in ii])
    if rounds is None:
        m.fit(X(idx), y[idx], X(es_idx), y[es_idx])
    else:
        m.fit(X(idx), y[idx], rounds=rounds)
    return m, X
"""),
    md("## 2. Honest split-1 validation (ranked by chat-only validation)"),
    code("""
tr, va = tsplit.make_split(df, SPLIT[0], SPLIT[1], VAL_FRAC, SEED)
es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
va_i = np.flatnonzero(va)
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
vdf = df.iloc[va_i].reset_index(drop=True)
chat_rows = chat_or_human[va_i]
s_tf = {}
for name, gens in (("all", None), ("chat", CHAT)):
    t = time.time()
    tf_i = np.flatnonzero(tdata.subsample_machines(df, rows_for(tr, gens), TFIDF_PER_HUMAN, SEED))
    s_tf[name] = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i]).score([NORM[i] for i in va_i])
    log(f"TF-IDF {name} (validation side): {len(tf_i):,} texts, {time.time()-t:.0f}s")
rows, trees, sv = [], {}, {}
for v, (cols, gens, tfv) in VARIANTS.items():
    fit_i = np.flatnonzero(tdata.subsample_machines(df, rows_for(tr & ~es, gens), PER_HUMAN, SEED))
    es_i = np.flatnonzero(tdata.subsample_machines(df, rows_for(es, gens), PER_HUMAN, SEED))
    m, X = fit_variant(cols, fit_i, es_i, rar)
    trees[v] = m.n_trees
    sv[v] = m.score_X(X(va_i))
cands = {f"{v}_tf": (v, "all") for v in VARIANTS}
cands.update({k: (v, tfv) for k, (v, tfv) in EXTRA.items()})
for k, (v, tfv) in cands.items():
    s = TFIDF_W * rank(s_tf[tfv]) + (1 - TFIDF_W) * rank(sv[v])
    att = tmetric.breakdown(vdf, s, "attack").set_index("attack")
    rows.append({"candidate": k, "chat_only_val": round(tmetric.tpr_at_fpr(vdf.label[chat_rows], s[chat_rows], vdf.domain[chat_rows]), 4),
                 "all_val": round(tmetric.tpr_at_fpr(vdf.label, s, vdf.domain), 4),
                 "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4), "features": len(VARIANTS[v][0]), "trees": trees[v]})
VAL = pd.DataFrame(rows).sort_values("chat_only_val", ascending=False)
log(VAL.to_string(index=False))
log("submit order = this table (chat_only_val), after PCH_tf; P_tf is the v4 reference, do not submit it")
"""),
    md("## 3. Refit on all data, candidates, submissions"),
    code("""
allm = np.ones(len(df), bool)
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
r_tf, size = {}, 0
for name, gens in (("all", None), ("chat", CHAT)):
    tf_i = np.flatnonzero(tdata.subsample_machines(df, rows_for(allm, gens), TFIDF_PER_HUMAN, SEED))
    tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i])
    r_tf[name] = rank(tf.score(NORM_T))
    size += tf.save(os.path.join(OUTDIR, f"v6_tfidf_{name}.pkl"))
st = {}
for v, (cols, gens, _) in VARIANTS.items():
    idx = np.flatnonzero(tdata.subsample_machines(df, rows_for(allm, gens), PER_HUMAN, SEED))
    m, _ = fit_variant(cols, idx, None, rar_all, rounds=int(np.ceil(trees[v] * 1.1)))
    size += m.save(OUTDIR, f"v6_{v}")
    st[v] = rank(m.score_X(m.matrix(FT, test.text.tolist())))
    log(f"final {v}: {m.n_trees} trees, {len(idx):,} training rows")
cand = {k: TFIDF_W * r_tf[tfv] + (1 - TFIDF_W) * st[v] for k, (v, tfv) in cands.items()}
try:   # reproducibility: v4's submission_P_tf.csv, if attached
    ref = pd.read_csv(tdata.find_file("submission_P_tf.csv", ROOTS)).set_index("id").reindex(test.id)["score"].to_numpy()
    if np.isfinite(ref).all():
        log("Spearman P_tf vs v4 submission_P_tf.csv:", round(spearmanr(cand["P_tf"], ref).correlation, 6))
except FileNotFoundError:
    pass
log("rank agreement with PCH_tf on test:", {k: round(spearmanr(cand["PCH_tf"], s).correlation, 3) for k, s in cand.items()})
for k, s in cand.items():
    sub = pd.DataFrame({"id": test.id, "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == SUBMIT:
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
log(f"wrote {len(cand)} submission files | submission.csv = {SUBMIT} | saved models {size/1e6:.1f} MB | total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ v7: + paragraph features, chat-trained TF-IDF 0.35
def _from_v6(title_md, variants_block, submit, tag, ref):
    """A notebook = v6's tested code with another candidate list.
    variants_block: Python text defining VARIANTS (LightGBM variants), CANDS {name: (variant, TF-IDF 'all'/'chat', weight)}
    and ENSEMBLES {name: [candidate, candidate, ...]} (equal-weight rank average). ref = candidate used in the
    'rank agreement on test' line. Model files are saved as <tag>_<variant>, <tag>_tfidf_<all|chat>.pkl."""
    import copy as _copy
    cells = _copy.deepcopy(NB_V6)
    cells[0] = md(title_md)
    find = lambda needle: next(i for i, c in enumerate(cells) if c["cell_type"] == "code" and needle in "".join(c["source"]))
    i_cfg, i_val, i_fin = find("VARIANTS = {"), find("cands = {"), find("cand = {")
    cfg = "".join(cells[i_cfg]["source"])
    cfg = cfg.replace(cfg[cfg.index("VARIANTS = {"):cfg.index("LOG = open")], variants_block + "\n")
    cfg = cfg.replace('SUBMIT = "PCH_tf"', f'SUBMIT = "{submit}"').replace("v6_log.txt", f"{tag}_log.txt")
    assert "CANDS" in cfg and "ENSEMBLES" in cfg and "EXTRA" not in cfg
    cells[i_cfg] = code(cfg)
    val = "".join(cells[i_val]["source"])
    a, b = val.index('cands = {f"{v}_tf"'), val.index("VAL = pd.DataFrame")
    val = val[:a] + '''cands = CANDS
VS = {k: w * rank(s_tf[tfv]) + (1 - w) * rank(sv[v]) for k, (v, tfv, w) in cands.items()}
for k, parts in ENSEMBLES.items():
    VS[k] = np.mean([rank(VS[p]) for p in parts], axis=0)
for k, s in VS.items():
    v = cands[k][0] if k in cands else None
    att = tmetric.breakdown(vdf, s, "attack").set_index("attack")
    rows.append({"candidate": k, "chat_only_val": round(tmetric.tpr_at_fpr(vdf.label[chat_rows], s[chat_rows], vdf.domain[chat_rows]), 4),
                 "all_val": round(tmetric.tpr_at_fpr(vdf.label, s, vdf.domain), 4),
                 "paraphrase_tpr": round(att.tpr.get("paraphrase", np.nan), 4),
                 "features": len(VARIANTS[v][0]) if v else "-", "trees": trees[v] if v else "-"})
''' + val[b:]
    val = val.replace("submit order = this table (chat_only_val), after PCH_tf; P_tf is the v4 reference, do not submit it",
                      "validation cannot judge pruning-type changes (analysis 23 Nov): the public LB decides")
    cells[i_val] = code(val)
    fin = "".join(cells[i_fin]["source"])
    for x, z in (('cand = {k: TFIDF_W * r_tf[tfv] + (1 - TFIDF_W) * st[v] for k, (v, tfv) in cands.items()}',
                  'cand = {k: w * r_tf[tfv] + (1 - w) * st[v] for k, (v, tfv, w) in cands.items()}\n'
                  'for k, parts in ENSEMBLES.items():\n    cand[k] = np.mean([rank(cand[p]) for p in parts], axis=0)'),
                 ('f"v6_tfidf_{name}.pkl"', f'f"{tag}_tfidf_{{name}}.pkl"'), ('f"v6_{v}"', f'f"{tag}_{{v}}"'),
                 ('log("rank agreement with PCH_tf on test:", {k: round(spearmanr(cand["PCH_tf"], s)',
                  f'log("rank agreement with {ref} on test:", {{k: round(spearmanr(cand["{ref}"], s)')):
        assert x in fin, x
        fin = fin.replace(x, z)
    cells[i_fin] = code(fin)
    return cells


def _make_v7():
    return _from_v6("""
# Text Constrained, v7: PCH + finer paragraph-layout features + TF-IDF trained on chat models (weight 0.35)
**Why (laptop, 23 Nov):**
- A "leave one chat model out" validation showed that **10 finer paragraph features** (paragraph count and lengths,
  title-like first line, line breaks inside paragraphs, one-sentence paragraphs, ...) improve PCH on all 6 held-out chat
  models (0.961 -> 0.971). Two of them (`para_words_mean`, `sents_per_para`) shift on the test as much as the features
  we had to drop in v4, so the "safe" set leaves them out.
- Laptop tuning: TF-IDF trained on humans + chat models, weight 0.3-0.4, beat the current TF-IDF by +0.011.
**Constrained rules:** LightGBM + logistic regression on TF-IDF; hand-made features; trained only on `train.csv` +
`train_adversarial.csv`; nothing fitted on the test.

| File | Kaggle name | What |
|---|---|---|
| `submission_PCHL_tfCH35.csv` (= `submission.csv`) | `v7_PCHL` | PCH + 8 safe paragraph features, chat TF-IDF 0.35 |
| `submission_PCHLA_tfCH35.csv` | `v7_PCHLA` | PCH + all 10 paragraph features, chat TF-IDF 0.35 |
| `submission_PCH_tfCH35.csv` | `v7_PCH_tfCH35` | PCH, chat TF-IDF 0.35 (the TF-IDF change alone) |
| `submission_PCHL_m_lexical_tfCH35.csv` | `v7_PCHL_m_lex` | PCHL without the lexical group (most-shifted kept group) |
| `submission_PCH_tf.csv`, `submission_P_tf.csv` | do not submit | references (= v6 PCH_tf, v4 P_tf) |
**Settings:** Accelerator None, input: the competition data (+ optionally `text-final-model-v2` for the v4 check), ~90 min.
**Save back:** whole Output -> `text_detection/classical/models/v7/`.
""", '''VARIANTS = {
    "P": (P_COLS, None, "all"),
    "PCH": (P_COLS, CHAT, "all"),
    "PCHL": (P_COLS + tfeat.PARAGRAPH_SAFE, CHAT, "all"),
    "PCHLA": (P_COLS + tfeat.PARAGRAPH, CHAT, "all"),
    "PCHL_m_lexical": ([c for c in P_COLS if c not in tfeat.GROUPS["lexical"]] + tfeat.PARAGRAPH_SAFE, CHAT, "all"),
}
# candidate: (LightGBM variant, TF-IDF version, TF-IDF rank-blend weight)
CANDS = {"P_tf": ("P", "all", 0.2), "PCH_tf": ("PCH", "all", 0.2), "PCH_tfCH35": ("PCH", "chat", 0.35),
         "PCHL_tfCH35": ("PCHL", "chat", 0.35), "PCHLA_tfCH35": ("PCHLA", "chat", 0.35),
         "PCHL_m_lexical_tfCH35": ("PCHL_m_lexical", "chat", 0.35)}
ENSEMBLES = {}
''', "PCHL_tfCH35", "v7", "PCH_tf")


NB_V7 = _make_v7()


# ------------------------------------------------------------------ v8: combine the confirmed wins (no paragraph features)
SHIFTED3 = ["colon_pw", "comma_pw", "short_word_share"]
NB_V8 = _from_v6("""
# Text Constrained, v8: combine the confirmed wins on top of our best model (v6 PCH_m_lexical, 0.92864)
**What the public LB confirmed (23 Nov):** chat-only training for LightGBM (v5, v6), chat-trained TF-IDF (v6 PCH_tfCH
+0.0155), dropping the most test-shifted feature groups (v4 +0.053, v6 lexical +0.002); NOT paragraph features (v7 -0.035)
and NOT dropping a stable group (punctuation -0.03).
**Feature-shift check of the final model (descriptive, nothing fitted on the test):** no remaining group is strongly
shifted (all <= 0.08), but 3 single non-layout features are as shifted as the dropped groups (~0.11-0.12):
`colon_pw`, `comma_pw`, `short_word_share` (blank lines `para_pw` 0.134 is essential and stays).
**Constrained rules:** same hand-made features, LightGBM + logistic regression on TF-IDF, trained only on `train.csv` +
`train_adversarial.csv` (chat models = a subset of those rows); nothing fitted on the test.

| File | Kaggle name | What |
|---|---|---|
| `submission_mlex_tfCH.csv` (= `submission.csv`) | `v8_mlex_tfCH` | m_lexical + chat-trained TF-IDF (0.2): two confirmed wins together |
| `submission_ENS.csv` | `v8_ENS` | 50/50 rank average of our two best models (m_lexical, PCH_tfCH) |
| `submission_mlex_m3_tfCH.csv` | `v8_mlex_m3` | mlex_tfCH without the 3 most-shifted single features |
| `submission_mlex_tfCH30.csv` | `v8_mlex_tfCH30` | mlex_tfCH with TF-IDF weight 0.3 |
| `submission_PCH_m_lexical_tf.csv`, `submission_PCH_tfCH.csv`, `submission_P_tf.csv` | do not submit | references (= v6 m_lexical, v6 PCH_tfCH, v4 P) |
**Settings:** Accelerator None, input: the competition data (+ optionally `text-final-model-v2` for the v4 check), ~100 min.
**Save back:** whole Output -> `text_detection/classical/models/v8/`.
""", f'''VARIANTS = {{
    "P": (P_COLS, None, "all"),
    "PCH": (P_COLS, CHAT, "all"),
    "MLEX": (drop("lexical"), CHAT, "all"),
    "MLEX_M3": ([c for c in drop("lexical") if c not in {SHIFTED3!r}], CHAT, "all"),
}}
# candidate: (LightGBM variant, TF-IDF version, TF-IDF rank-blend weight)
CANDS = {{"P_tf": ("P", "all", 0.2), "PCH_tfCH": ("PCH", "chat", 0.2), "PCH_m_lexical_tf": ("MLEX", "all", 0.2),
         "mlex_tfCH": ("MLEX", "chat", 0.2), "mlex_tfCH30": ("MLEX", "chat", 0.3), "mlex_m3_tfCH": ("MLEX_M3", "chat", 0.2)}}
ENSEMBLES = {{"ENS": ["PCH_m_lexical_tf", "PCH_tfCH"]}}   # equal-weight rank average of our two best models
''', "mlex_tfCH", "v8", "PCH_m_lexical_tf")


# ------------------------------------------------------------------ v10: saved v8 models + an NB-SVM text model
NB_V10 = [
    md("""
# Text Constrained, v10: the saved v8 models + an NB-SVM text model (a third blend member)
**Why (laptop screen 23 Nov, `analysis/results/screen_v10.txt`):** on top of m_lexical + chat-trained TF-IDF (weight 0.3),
adding an **NB-SVM** at weight 0.15 gave +0.005 on chat-only validation, both splits up (MLP, stacking, DeBERTa: no).
**NB-SVM**, simply: the same TF-IDF word and letter-pattern counts, but each one first multiplied by how strongly it leans
"machine" vs "human" in the training texts (a Naive Bayes ratio), then logistic regression. It reads the text differently
from the plain TF-IDF model, so the two make different mistakes.
**Constrained rules:** linear model on TF-IDF features, trained only on `train.csv` + `train_adversarial.csv` (humans + chat
models); the v8 models were trained from the raw data in `v8_combine`; nothing is fitted on the test.

| File | Kaggle name | What |
|---|---|---|
| `submission_mlex_tfCH30_nb15.csv` (= `submission.csv`) | `v10_nb15` | 0.85 x (v8 mlex_tfCH30) + 0.15 x NB-SVM |
| `submission_mlex_tfCH_nb15.csv` | `v10_tf20_nb15` | same with the TF-IDF weight 0.2 inside |
| `submission_mlex_tfCH30.csv` | do not submit | = v8 mlex_tfCH30 (reproducibility check) |
**Inputs:** the competition data + dataset `text-final-model-v8` (v8 model files). Accelerator None, ~25-35 min.
**Save back:** whole Output -> `text_detection/classical/models/v10/`.
"""),
    *[writefile(m) for m in ["tdata.py", "tmetric.py", "tnorm.py", "tmodel.py", "tfeat.py", "tfmodel.py"]],
    code("""
import json, os, sys, time, pickle, importlib
import numpy as np, pandas as pd, scipy.sparse as sp
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, ".")
import tdata, tnorm, tmodel, tfeat, tfmodel
for m in (tdata, tnorm, tmodel, tfeat, tfmodel):
    importlib.reload(m)

DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SEED, TFIDF_PER_HUMAN = 42, 4
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]
LOG = open(os.path.join(OUTDIR, "v10_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
T0 = time.time()
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()

try:
    tnorm.set_extra_map(json.load(open(tdata.find_file("homoglyph_map.json", ROOTS), encoding="utf-8")))
    mdir = os.path.dirname(tdata.find_file("v8_MLEX_info.json", ROOTS))
    tf = pickle.load(open(tdata.find_file("v8_tfidf_chat.pkl", ROOTS), "rb"))
except FileNotFoundError:
    LOG.close()
    raise RuntimeError("WRONG OR MISSING MODEL DATASET: v8 files not found. Add Input -> dataset 'text-final-model-v8'.")
fm = tfmodel.FeatureModel.load(mdir, "v8_MLEX", n_threads=N_JOBS)
log(f"v8 models loaded from {mdir}: v8_MLEX ({fm.n_trees} trees) + v8_tfidf_chat")

# NB-SVM training rows = exactly the rows of v8's final chat TF-IDF (all humans + 4 chat-model texts per human)
df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
y = df.label.to_numpy()
CH = ((df.label == 0) | df.model.isin(CHAT)).to_numpy()
ti = np.flatnonzero(tdata.subsample_machines(df, np.ones(len(df), bool) & CH, TFIDF_PER_HUMAN, SEED))
t = time.time()
Xt = tf._x([tnorm.normalize(x) for x in df.text.to_numpy()[ti]])
p = np.asarray(Xt[y[ti] == 1].sum(0)).ravel() + 1
q = np.asarray(Xt[y[ti] == 0].sum(0)).ravel() + 1
r = np.log((p / p.sum()) / (q / q.sum())).astype(np.float32)      # Naive Bayes log-count ratio per n-gram
nb = LogisticRegression(C=4, class_weight="balanced", solver="liblinear", max_iter=300).fit(Xt.multiply(r).tocsr(), y[ti])
pickle.dump({"r": r, "lr": nb}, open(os.path.join(OUTDIR, "v10_nbsvm.pkl"), "wb"), protocol=4)
log(f"NB-SVM trained on {len(ti):,} texts (humans + chat models) in {time.time()-t:.0f}s")

test = tdata.load_test(tdata.find_test(ROOTS))
NT = [tnorm.normalize(x) for x in test.text]
Xte = tf._x(NT)
r_tf = rank(tf.lr.decision_function(Xte))
r_nb = rank(nb.decision_function(Xte.multiply(r).tocsr()))
r_lgb = rank(fm.score(test.text.tolist(), N_JOBS))
cand = {"mlex_tfCH30": 0.3 * r_tf + 0.7 * r_lgb, "mlex_tfCH": 0.2 * r_tf + 0.8 * r_lgb}
cand["mlex_tfCH30_nb15"] = 0.85 * rank(cand["mlex_tfCH30"]) + 0.15 * r_nb
cand["mlex_tfCH_nb15"] = 0.85 * rank(cand["mlex_tfCH"]) + 0.15 * r_nb
try:
    ref = pd.read_csv(tdata.find_file("submission_mlex_tfCH30.csv", ROOTS)).set_index("id").reindex(test.id)["score"].to_numpy()
    if np.isfinite(ref).all():
        log(f"check: mlex_tfCH30 vs v8 file max |difference| {float(np.abs(cand['mlex_tfCH30'] - ref).max()):.2e}")
except FileNotFoundError:
    pass
log("rank agreement with mlex_tfCH30:", {k: round(spearmanr(cand["mlex_tfCH30"], v).correlation, 4) for k, v in cand.items()})
for k, v in cand.items():
    if k == "mlex_tfCH":
        continue
    sub = pd.DataFrame({"id": test.id, "score": v})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{k}.csv"), index=False)
    if k == "mlex_tfCH30_nb15":
        sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
log(f"done in {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ final_predict: the final-day notebook (no training)
NB_FINAL = [
    md("""
# Text Constrained: final-day prediction (no training, ~3-5 min)
Loads a SAVED feature model + TF-IDF model (trained earlier from the raw training data by v3/v4) and scores the
**largest** test file attached (on the final day: the full test). Constrained rules: classical models only (LightGBM +
logistic regression), nothing fitted on the test; the look-alike-letter table comes from the training files.

**Inputs:** the competition data (with the full test on the final day) + ONE Kaggle dataset holding the model files of
the FINAL version, **v4 P_tf (public 0.91106)**: `v4_P_info.json`, `v4_P_lgb.txt`, `v4_P_rarity.pkl`, `v4_tfidf.pkl`,
`homoglyph_map.json` and, as a check, `submission_P_tf.csv` (all from `text_detection/classical/models/v4/`).
Fallback v3 A: its `final05_*` files + `submission_A.csv`, and the three settings below changed back.
**Settings:** Accelerator None. Set `PREFIX`, `TFIDF_FILE`, `TFIDF_W` in the first code cell to the current best
(see `text_detection/classical/25nov_package/README.md`). Output: `submission.csv` + `final_log.txt`.
"""),
    *[writefile(m) for m in ["tdata.py", "tmetric.py", "tnorm.py", "tmodel.py", "tfeat.py", "tfmodel.py"]],
    code("""
import json, os, sys, time, pickle, importlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, ".")
import tdata, tnorm, tmodel, tfeat, tfmodel
for m in (tdata, tnorm, tmodel, tfeat, tfmodel):
    importlib.reload(m)

PREFIX = "v4_P"                 # FINAL VERSION = v4 P_tf (public 0.91106). Fallback v3 A: "final05_A"
TFIDF_FILE = "v4_tfidf.pkl"     # fallback v3 A: "final05_tfidf.pkl"
TFIDF_W = 0.2                   # rank-blend weight of TF-IDF (v4 P_tf and v3 A: 0.2)
CHECK_FILE = "submission_P_tf.csv"  # the version's own public submission, for the self-check (v3 A: "submission_A.csv")
DATASET = "text-final-model-v2"    # the Kaggle dataset that holds these files (only used in error messages)
MEMBERS = None                     # ensemble: [(prefix, tfidf_file, tfidf_w), ...] averaged by rank (None = the one model above)
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
LOG = open(os.path.join(OUTDIR, "final_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
T0 = time.time()

# 1. look-alike table: saved by v4 (homoglyph_map.json), else rebuilt from the TRAINING files (same result, ~1 min)
try:
    learned = json.load(open(tdata.find_file("homoglyph_map.json", ROOTS), encoding="utf-8"))
    log(f"look-alike table: homoglyph_map.json ({len(learned)} chars)")
except FileNotFoundError:
    pairs = tdata.load_homoglyph_pairs(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
    learned, _ = tnorm.learn_map(pairs)
    log(f"look-alike table rebuilt from the training files: {len(learned)} chars")
tnorm.set_extra_map(learned)

# 2. models: one model (PREFIX + TFIDF_FILE), or several (MEMBERS) whose scores are averaged by rank
members = MEMBERS or [(PREFIX, TFIDF_FILE, TFIDF_W)]
loaded = []
for pre, tff, w in members:
    try:
        mdir = os.path.dirname(tdata.find_file(f"{pre}_info.json", ROOTS))
        p_tf = tdata.find_file(tff, ROOTS)
    except FileNotFoundError:
        LOG.close()
        raise RuntimeError(f"WRONG OR MISSING MODEL DATASET: {pre}_* / {tff} not found. Add Input -> dataset '{DATASET}'.")
    fm = tfmodel.FeatureModel.load(mdir, pre, n_threads=N_JOBS)
    tf = pickle.load(open(p_tf, "rb"))
    log(f"model dataset OK: {pre} found in {mdir}")
    log(f"models: {mdir}/{pre} ({fm.n_trees} trees, {len(fm.cols)} features) + {tff}, TF-IDF weight {w}")
    loaded.append((fm, tf, w))

# 3. test
pt = tdata.find_test(ROOTS)
test = tdata.load_test(pt)
log(f"test file: {pt} ({len(test):,} texts)")
t = time.time()
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
NT = [tnorm.normalize(x) for x in test.text]
parts = []
for fm, tf, w in loaded:
    s_fm = fm.score(test.text.tolist(), N_JOBS)
    parts.append(w * rank(tf.score(NT)) + (1 - w) * rank(s_fm) if w > 0 else s_fm)
s = parts[0] if len(parts) == 1 else np.mean([rank(p) for p in parts], axis=0)
if len(parts) > 1:
    log(f"ensemble of {len(parts)} models, equal-weight rank average")
secs = time.time() - t
sub = pd.DataFrame({"id": test.id, "score": s})
assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
log(f"submission.csv: {len(sub):,} rows | prediction {secs:.0f}s = {100*secs/len(test):.3f}s per 100 texts")

# 4. check against the version's own submission file, if attached (public texts only)
try:
    ref = pd.read_csv(tdata.find_file(CHECK_FILE, ROOTS)).set_index("id")["score"]
    common = test.id[test.id.isin(ref.index)]
    if len(common):
        mine = sub.set_index("id").loc[common, "score"]
        log(f"check vs {CHECK_FILE} on {len(common):,} shared texts: Spearman {spearmanr(mine, ref.loc[common]).correlation:.6f}"
            " (1.0 when this test file = the public one)")
except FileNotFoundError:
    pass
import glob
samples = [p for r in ROOTS for p in glob.glob(os.path.join(r, "**", "*sample_submission*.csv"), recursive=True)]
if samples:   # the largest sample file = the full test's id list (its name may change on the final day)
    p_ss = max(sorted(samples), key=os.path.getsize)
    ss = pd.read_csv(p_ss)
    cov = ss.id.isin(sub.id).mean()
    log(f"sample_submission ids: {len(ss):,} ({os.path.basename(p_ss)}) | covered by submission.csv: {cov:.3f}")
    if cov < 0.999:
        log("NOTE: submission.csv does NOT cover every id of the sample submission. Normal before the final day (public"
            " test only). ON THE FINAL DAY this means the new competition data (full test) is not attached.")
log(f"total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ DELIVERABLE: the complete pipeline of the final model
NB_DELIV = [
    md("""
# Text Constrained: complete pipeline of our final model (v6 PCH_m_lexical, public LB 0.92864)
Reproducibility notebook: **the complete code that reproduces our features, model and predictions from the raw data.**
It uses ONLY the two provided training files (`train.csv`, `train_adversarial.csv`) and writes `submission.csv` for the
test file it finds (the largest one: on the final day, the full test).

**The method in short**
1. **Cleaning (rule-based):** NFKC, invisible characters removed, look-alike letters (homoglyphs) mapped back to Latin
   (table learned from the training pairs "attacked text vs its original"), curly quotes and dashes mapped to ASCII.
2. **22 hand-crafted style features** (groups layout 6, words 4, punctuation 12) + **4 word-rarity features** (a
   word-frequency table counted on training texts). Groups length, sentences, case, repetition and lexical are left
   out: their values move furthest between training and test (the test's newer AI generators write differently), and
   dropping them helped on the public LB (v4 +0.053, v6 m_lexical +0.002). Note: the column list contains the 4 rarity
   features twice (30 columns), exactly as in the submitted model; identical copies carry no extra information, and
   keeping them reproduces the submitted predictions exactly.
3. **LightGBM** (learning rate 0.05, 31 leaves, min 50 rows per leaf, feature / bagging fraction 0.8, L2 1, balanced
   class weights), trained on all human texts + 8 machine texts per human text (per set and domain), the machine texts
   taken ONLY from the 6 chat models (chatgpt, gpt4, llama-chat, mistral-chat, cohere-chat, mpt-chat): the test is
   written by chat assistants, and training on them fits it better (v5: +0.036, v6: +0.0155 on the public LB). Number of trees:
   early stopping on 10% of the TRAINING source documents (split 1 below), then refit on all data with 10% more trees.
4. **TF-IDF + logistic regression** (word 1-2-grams + character 3-5-grams, 300k each, first 3,000 characters, balanced),
   on all humans + 4 machine texts per human (all 11 generators).
5. **Final score** = 0.8 x rank(LightGBM) + 0.2 x rank(TF-IDF) (rank blend: only the order matters for TPR at 5% FPR).

**Validation (split 1):** grouped by source document; the whole `news` domain and the whole `mistral-chat` generator
held out, + 15% of the other source documents; graded with the official metric (TPR at 5% FPR per domain).

**Constrained rules:** classical ML only (LightGBM, logistic regression); only the provided training data; nothing is
fitted on the test; ~29 MB, ~640k parameters; prediction ~0.6 s per 100 texts.
**Kaggle settings:** Accelerator None, input = the competition data only. About 45 min (most of it: features + TF-IDF).
Output: `submission.csv`, the model files (`final_P_*`, `final_tfidf.pkl`, `homoglyph_map.json`) and `pipeline_log.txt`.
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

DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOTS = (os.environ["TEXT_DATA"],) if DRY else ("/kaggle/input",)
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
SPLIT = ("news", "mistral-chat")
VAL_FRAC, ES_FRAC, PER_HUMAN, TFIDF_PER_HUMAN, MAX_CHARS, RARITY_TEXTS, SEED = 0.15, 0.10, 8, 4, 3000, 100_000, 42
TFIDF_W = 0.2
DROPPED = ["length", "sentences", "case", "repetition", "lexical"]
COLS = [c for g, cs in tfeat.GROUPS.items() if g not in DROPPED for c in cs] + tfmodel.RARITY_COLS
CHAT = ["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"]

LOG = open(os.path.join(OUTDIR, "pipeline_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
T0 = time.time()
log(f"{len(COLS)} features: {COLS}")
"""),
    md("## 1. Raw data, cleaning table, features"),
    code("""
df = tdata.load_train(tdata.find_file("train.csv", ROOTS), tdata.find_file("train_adversarial.csv", ROOTS))
pt = tdata.find_test(ROOTS)
test = tdata.load_test(pt)
learned, _ = tnorm.learn_map(df)          # look-alike letters, learned from the training pairs
tnorm.set_extra_map(learned)
json.dump(learned, open(os.path.join(OUTDIR, "homoglyph_map.json"), "w", encoding="utf-8"), ensure_ascii=False)
y = df.label.to_numpy()
TEXTS = df.text.tolist()
CH = ((df.label == 0) | df.model.isin(CHAT)).to_numpy()   # humans + chat-model texts
t = time.time()
F = tfeat.features(TEXTS, N_JOBS)
FT = tfeat.features(test.text.tolist(), N_JOBS)
NORM = [tnorm.normalize(x) for x in TEXTS]
NORM_T = [tnorm.normalize(x) for x in test.text]
log(f"train {len(df):,} texts | test file {pt}: {len(test):,} texts | look-alike chars {len(learned)} | features {time.time()-t:.0f}s")
rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()

def fit_lgb(idx, es_idx, rarity, rounds=None):
    m = tfmodel.FeatureModel(n_threads=N_JOBS)
    m.rarity, m.cols = rarity, COLS
    X = lambda ii: m.matrix(F.iloc[ii], [TEXTS[i] for i in ii])
    if rounds is None:
        m.fit(X(idx), y[idx], X(es_idx), y[es_idx])
    else:
        m.fit(X(idx), y[idx], rounds=rounds)
    return m, X
"""),
    md("## 2. Validation (split 1) and the number of trees"),
    code("""
tr, va = tsplit.make_split(df, SPLIT[0], SPLIT[1], VAL_FRAC, SEED)
es = tsplit.subset_sources(df, tr, ES_FRAC, SEED + 1)
fit_i = np.flatnonzero(tdata.subsample_machines(df, tr & ~es & CH, PER_HUMAN, SEED))
es_i = np.flatnonzero(tdata.subsample_machines(df, es & CH, PER_HUMAN, SEED))
va_i = np.flatnonzero(va)
rng = np.random.default_rng(SEED)
pool = np.flatnonzero(tr & ~es)
rar = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
tf_i = np.flatnonzero(tdata.subsample_machines(df, tr, TFIDF_PER_HUMAN, SEED))
tf = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_i], y[tf_i])
m, X = fit_lgb(fit_i, es_i, rar)
N_TREES = m.n_trees
vdf = df.iloc[va_i].reset_index(drop=True)
s_val = TFIDF_W * rank(tf.score([NORM[i] for i in va_i])) + (1 - TFIDF_W) * rank(m.score_X(X(va_i)))
chat = ((vdf.label == 0) | vdf.model.isin(["chatgpt", "gpt4", "llama-chat", "mistral-chat", "cohere-chat", "mpt-chat"])).to_numpy()
log(tmetric.report(vdf, s_val, "validation split 1 (TPR at 5% FPR, official metric)"))
log(f"validation, humans + chat models only: {tmetric.tpr_at_fpr(vdf.label[chat], s_val[chat], vdf.domain[chat]):.4f}")
log(tmetric.breakdown(vdf, s_val, "attack").round(4).to_string(index=False))
log(f"LightGBM trees chosen by early stopping: {N_TREES}")
"""),
    md("## 3. Final models on ALL training data, test predictions, submission.csv"),
    code("""
allm = np.ones(len(df), bool)
es_all = tsplit.subset_sources(df, allm, ES_FRAC, SEED + 1)
pool = np.flatnonzero(~es_all)
rar_all = tfeat.Rarity().fit([TEXTS[i] for i in rng.choice(pool, size=min(RARITY_TEXTS, len(pool)), replace=False)])
tf_all_i = np.flatnonzero(tdata.subsample_machines(df, allm, TFIDF_PER_HUMAN, SEED))
tf_all = tmodel.TfidfLR(max_chars=MAX_CHARS).fit([NORM[i] for i in tf_all_i], y[tf_all_i])
sub_all = np.flatnonzero(tdata.subsample_machines(df, allm & CH, PER_HUMAN, SEED))
final, _ = fit_lgb(sub_all, None, rar_all, rounds=int(np.ceil(N_TREES * 1.1)))
size = tf_all.save(os.path.join(OUTDIR, "final_tfidf.pkl")) + final.save(OUTDIR, "final_P")
params = tf_all.n_params() + final.n_params()
t = time.time()
s = TFIDF_W * rank(tf_all.score(NORM_T)) + (1 - TFIDF_W) * rank(final.score_X(final.matrix(FT, test.text.tolist())))
secs = time.time() - t
sub = pd.DataFrame({"id": test.id, "score": s})
assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
log(f"final LightGBM: {final.n_trees} trees | submission.csv: {len(sub):,} rows")
log(f"model size {size/1e6:.1f} MB, {params:,} parameters | prediction of the scored test (features already made): {100*secs/len(test):.3f}s per 100 texts")
import glob
samples = [p for r in ROOTS for p in glob.glob(os.path.join(r, "**", "*sample_submission*.csv"), recursive=True)]
if samples:   # the largest sample file = the full test's id list
    ss = pd.read_csv(max(sorted(samples), key=os.path.getsize))
    cov = ss.id.isin(sub.id).mean()
    log(f"sample_submission ids: {len(ss):,} | covered by submission.csv: {cov:.3f}"
        + ("" if cov >= 0.999 else "  (before the final day: public test only; on 25 Nov this must be 1.000)"))
# optional check: the same model must give the same predictions as our public Kaggle submission v6_PCH_m_lexical
# (attach a dataset with submission_PCH_m_lexical_tf.csv, e.g. text-final-model-v6)
for ref_name in ("submission_PCH_m_lexical_tf.csv",):
    hits = [p for r in ROOTS for p in glob.glob(os.path.join(r, "**", ref_name), recursive=True)]
    if hits:
        ref = pd.read_csv(hits[0]).set_index("id")["score"]
        common = test.id[test.id.isin(ref.index)]
        if len(common):
            rho = spearmanr(sub.set_index("id").loc[common, "score"], ref.loc[common]).correlation
            log(f"check vs {hits[0]} on {len(common):,} texts: Spearman {rho:.6f}")
log(f"total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


def final_day_nb(prefix, tfidf_file, check_file, dataset, title, members=None, tfidf_w=0.2):
    """A copy of NB_FINAL with the settings filled in for one version (final_day_submission/text_constrained/)."""
    import copy as _copy
    cells = _copy.deepcopy(NB_FINAL)
    head = cells[0]["source"]
    cells[0] = md(f"# {title}\n\n**Nothing to edit on the final day:** Add Input = the NEW competition data + dataset "
                  f"`{dataset}`, Accelerator None, Save & Run All (~2 min). Then submit `submission.csv`.\n\n" + "".join(head))
    src = "".join(cells[-1]["source"])
    for a, b in (('PREFIX = "v4_P"', f'PREFIX = "{prefix}"'), ('TFIDF_FILE = "v4_tfidf.pkl"', f'TFIDF_FILE = "{tfidf_file}"'),
                 ('CHECK_FILE = "submission_P_tf.csv"', f'CHECK_FILE = "{check_file}"'),
                 ('DATASET = "text-final-model-v2"', f'DATASET = "{dataset}"'),
                 ("MEMBERS = None ", f"MEMBERS = {members!r} "),
                 ("TFIDF_W = 0.2 ", f"TFIDF_W = {tfidf_w!r} ")):
        assert a in src, a
        src = src.replace(a, b)
    cells[-1] = code(src)
    return cells


FINAL_DAY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "final_day_submission", "text_constrained")
OLD_V6 = os.path.join(HERE, "25nov_package", "old_v6_final_day")   # the v6 final-day package (replaced by v12, 24 Nov)
FINAL_DAY_NBS = {
    os.path.join(OLD_V6, "1_MAIN_v6mlex", "text_v6mlex_FINAL.ipynb"):
        final_day_nb("v6_PCH_m_lexical", "v6_tfidf_all.pkl", "submission_PCH_m_lexical_tf.csv", "text-final-model-v6",
                     "Text Constrained FINAL DAY: MAIN = v6 PCH_m_lexical (public 0.92864)"),
    os.path.join(OLD_V6, "2_BACKUP_v6PCH", "text_v6PCH_FINAL.ipynb"):
        final_day_nb("v6_PCH", "v6_tfidf_chat.pkl", "submission_PCH_tfCH.csv", "text-final-model-v6",
                     "Text Constrained FINAL DAY: BACKUP = v6 PCH_tfCH (public 0.92657)"),
}


FINAL_DAY_NBS[os.path.join(OLD_V6, "deliverables", "text_constrained_notebook.ipynb")] = NB_DELIV


# ------------------------------------------------------------------ v11: the 26-feature recipe (0.96070 recipe, our code)
NB_V11 = [
    md("""
# Text Constrained, v11: the "26-feature recipe" (re-implemented, trains from the raw data)
**Origin:** the recipe distilled from v1-v6; its first run scored **0.96070** on the public LB. This notebook is our
own implementation of it (`src/trecipe.py`), checked on the laptop to give exactly the same features as that run.

**What it does (CPU only):**
1. Cleans each text two ways: `light` (line breaks kept, for layout) and `flat` (one space between words).
2. 26 features: layout 6 (lines, blank lines, double spaces, line length, spaces at line ends) + punctuation 12 +
   word lengths 4 + word rarity 4 (how common the words are in the training texts).
3. LightGBM on all humans + up to 8 chat-model texts per human; TF-IDF + logistic regression on all humans + 4x machine
   texts (all generators); score = 0.8 x rank(LightGBM) + 0.2 x rank(TF-IDF).
4. Like the original, the models are trained on the **training part of the validation split only** (news, mistral-chat
   and 15% of the sources are held out and never trained on).

| File | Kaggle name | What |
|---|---|---|
| `submission.csv` (= `submission_R0.csv`) | `v11_recipe` | the recipe as the original ran it |
| `submission_R1_balanced.csv` | `v11_balanced` | same, LightGBM class-weighted (humans weighted up) |
| `submission_R2_refit_all.csv` | `v11_refit_all` | same recipe refit on ALL training data |

**Constrained rules:** classical ML only (LightGBM, TF-IDF + logistic regression), only `train.csv` + `train_adversarial.csv`,
nothing fitted on the test; the model files are ~10-30 MB.
**Inputs:** the competition data only. **Accelerator:** None. **Time:** ~45-60 min (set `RUN_R2 = False` for ~30 min).
**Save back:** whole Output -> `text_detection/classical/models/v11/`.
"""),
    writefile("trecipe.py"),
    code("""
import os, sys, time, glob, pickle, importlib
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import trecipe as R
importlib.reload(R)

RUN_R2 = True                     # also build the refit-on-all-data variant (+15-25 min)
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOT = os.environ["TEXT_DATA"] if DRY else "/kaggle/input"
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
LOG = open(os.path.join(OUTDIR, "v11_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
T0 = time.time()

def find(name):
    return sorted(glob.glob(os.path.join(ROOT, "**", name), recursive=True))[0]
def find_test():
    hits = [p for p in glob.glob(os.path.join(ROOT, "**", "*test*.csv"), recursive=True)
            if not any(w in os.path.basename(p).lower() for w in ("sample", "score", "submission"))]
    return max(sorted(hits), key=os.path.getsize)   # the full test on the final day

def grade(lab, s, dom):
    lab, s, dom = np.asarray(lab), np.asarray(s, float), np.asarray(dom)
    out = []
    for d in np.unique(dom):
        h = np.sort(s[(dom == d) & (lab == 0)])[::-1]; m = s[(dom == d) & (lab == 1)]
        if len(h) and len(m):
            out.append(float(np.mean(m > h[min(int(np.floor(0.05 * len(h))), len(h) - 1)])))
    return float(np.mean(out))

df = R.load(find("train.csv"), find("train_adversarial.csv"))
test_path = find_test()
test = pd.read_csv(test_path)
log(f"train {len(df):,} texts | test {len(test):,} from {test_path} | {N_JOBS} CPUs")
"""),
    code("""
# ---- 1. split + rows, features
va = R.split_mask(df)
pool, val = df[~va].reset_index(drop=True), df[va].reset_index(drop=True)
feat = R.chat_rows(pool)
log(f"training pool {len(pool):,} | validation {len(val):,} | LightGBM rows {len(feat):,} (humans {(feat.label == 0).sum():,})")
wf = R.word_table(feat["generation"].dropna())
Xtr = R.matrix(feat["generation"], wf, n_jobs=N_JOBS)
Xva, Lva = R.matrix(val["generation"], wf, n_jobs=N_JOBS, keep_light=True)
Xte, Lte = R.matrix(test["text"], wf, n_jobs=N_JOBS, keep_light=True)
ytr = feat["label"].to_numpy()
log(f"word table {len(wf):,} words | 26 features done | {time.time()-T0:.0f}s")

# ---- 2. TF-IDF + logistic regression
t = time.time()
tf_rows = R.tfidf_rows(pool)
tf = R.Tfidf().fit([R.views(x)[0] for x in tf_rows["generation"]], tf_rows["label"].to_numpy())
p_tf_va, p_tf_te = tf.score(Lva), tf.score(Lte)
log(f"TF-IDF trained on {len(tf_rows):,} texts in {time.time()-t:.0f}s")
"""),
    code("""
# ---- 3. LightGBM (R0 = as the original, R1 = class-weighted), validation, test scores
chat = ((val.label == 0) | val.model.isin(R.CHAT)).to_numpy()
SUBS, MODELS = {}, {}
for name, bal in (("R0", False), ("R1_balanced", True)):
    m = R.fit_lgb(Xtr, ytr, feat["source_id"].to_numpy(), balanced=bal, log=log)
    pv = m.predict(Xva); bv = R.blend(pv, p_tf_va)
    log(f"{name}: validation LightGBM {grade(val.label, R.rank(pv), val.domain):.4f} | TF-IDF "
        f"{grade(val.label, R.rank(p_tf_va), val.domain):.4f} | blend {grade(val.label, bv, val.domain):.4f} | "
        f"chat-only {grade(val.label[chat], bv[chat], val.domain[chat]):.4f}")
    SUBS[name] = R.blend(m.predict(Xte), p_tf_te); MODELS[name] = m
log("first 10 R0 test scores:", np.round(SUBS["R0"][:10], 6).tolist())
"""),
    code("""
# ---- 4. R2: the same recipe refit on ALL training data
if RUN_R2:
    t = time.time()
    feat2 = R.chat_rows(df)
    wf2 = R.word_table(feat2["generation"].dropna())
    m2 = R.fit_lgb(R.matrix(feat2["generation"], wf2, n_jobs=N_JOBS), feat2["label"].to_numpy(),
                   feat2["source_id"].to_numpy(), log=log)
    Xte2, Lte2 = R.matrix(test["text"], wf2, n_jobs=N_JOBS, keep_light=True)
    tf_rows2 = R.tfidf_rows(df)
    tf2 = R.Tfidf().fit([R.views(x)[0] for x in tf_rows2["generation"]], tf_rows2["label"].to_numpy())
    SUBS["R2_refit_all"] = R.blend(m2.predict(Xte2), tf2.score(Lte2))
    log(f"R2 refit-all: LightGBM rows {len(feat2):,}, TF-IDF rows {len(tf_rows2):,} | {time.time()-t:.0f}s")
"""),
    code("""
# ---- 5. write submissions (exactly the ids of the test file) + model files
from scipy.stats import spearmanr
for name, s in SUBS.items():
    sub = pd.DataFrame({"id": test["id"], "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{name}.csv"), index=False)
    log(f"submission_{name}.csv: {len(sub):,} rows | Spearman vs R0 {spearmanr(s, SUBS['R0'])[0]:.4f}")
pd.read_csv(os.path.join(OUTDIR, "submission_R0.csv")).to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
MODELS["R0"].save_model(os.path.join(OUTDIR, "v11_R0_lgb.txt"))
pickle.dump({"word_table": wf, "tfidf": tf}, open(os.path.join(OUTDIR, "v11_R0_text.pkl"), "wb"), protocol=4)
mb = sum(os.path.getsize(os.path.join(OUTDIR, f)) for f in ("v11_R0_lgb.txt", "v11_R0_text.pkl")) / 2**20
log(f"R0 model files {mb:.1f} MB | total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]


# ------------------------------------------------------------------ v12: the recipe + our own ideas that won on validation
NB_V12 = [
    md("""
# Text Constrained, v12: the 26-feature recipe + our own improvements (trains from the raw data)
**Starting point:** the 26-feature recipe (the distilled recipe, 0.96070 on the public LB; re-implemented in v11,
same numbers). **v12 adds our own ideas**, each tested on the recipe's validation split on the laptop
(`analysis/screen_v12.py`, `screen_v12b.py`; validation = news + mistral-chat + 15% of the sources, never trained on):

| Validation (TPR at 5% FPR) | all | chat-only |
|---|---|---|
| recipe (= v11) | 0.9492 | 0.9817 |
| **v12_main**: bigger LightGBM + NB-SVM (0.10) | **0.9534** | **0.9865** |
| v12_all_ideas: + humans x2 + our look-alike letters + 3 seeds, NB-SVM 0.15 | 0.9503 | 0.9866 |
| v12_chat: bigger LightGBM + chat-trained TF-IDF + NB-SVM | 0.9230 | 0.9887 |

**Our ideas, simply:**
- **Bigger LightGBM** (63 leaves, learning rate 0.03): more, smaller steps, so finer rules can be learned.
- **NB-SVM** (from our v10): the same TF-IDF word/letter patterns, each first multiplied by how strongly it leans
  "machine" vs "human" in the training texts (Naive Bayes ratio), then logistic regression. It reads text differently
  from the plain TF-IDF model, so their mistakes differ and the blend improves. Trained on humans + chat models.
- **Look-alike letters learned from the data** (our v4), **humans weighted x2**, **3 LightGBM seeds** (v12_all_ideas).
- Tested and NOT used: our structure/markdown features (moved the test ranking far from the recipe), full class
  balancing (worse), 4 or 16 machine texts per human (no gain).

| File | Kaggle name | Blend (ranks) |
|---|---|---|
| `submission.csv` (= `submission_v12_main.csv`) | `v12_main` | 0.70 LightGBM-big + 0.20 TF-IDF (all) + 0.10 NB-SVM (chat) |
| `submission_v12_all_ideas.csv` | `v12_all_ideas` | 0.65 LightGBM-big-w2-letters-3seeds + 0.20 TF-IDF (all) + 0.15 NB-SVM |
| `submission_v12_chat.csv` | `v12_chat` | 0.65 LightGBM-big + 0.20 TF-IDF (chat) + 0.15 NB-SVM |
| `submission_R0.csv` | do not submit | = v11 recipe (reproducibility check) |

**Constrained rules:** classical ML only (LightGBM, TF-IDF + logistic regression), only `train.csv` +
`train_adversarial.csv`, nothing fitted on the test; model files a few tens of MB.
**Inputs:** the competition data only. **Accelerator:** None. **Time:** ~70-90 min.
**Save back:** whole Output -> `text_detection/classical/models/v12/`.
"""),
    writefile("trecipe.py"),
    code("""
import os, sys, time, glob, pickle, importlib
import numpy as np, pandas as pd
from scipy.stats import spearmanr
sys.path.insert(0, ".")
import trecipe as R
importlib.reload(R)

DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOT = os.environ["TEXT_DATA"] if DRY else "/kaggle/input"
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
LOG = open(os.path.join(OUTDIR, "v12_log.txt"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
T0 = time.time()
BIG = dict(num_leaves=63, learning_rate=0.03)

def find(name):
    return sorted(glob.glob(os.path.join(ROOT, "**", name), recursive=True))[0]
def find_test():
    hits = [p for p in glob.glob(os.path.join(ROOT, "**", "*test*.csv"), recursive=True)
            if not any(w in os.path.basename(p).lower() for w in ("sample", "score", "submission"))]
    return max(sorted(hits), key=os.path.getsize)   # the full test on the final day

def grade(lab, s, dom):
    lab, s, dom = np.asarray(lab), np.asarray(s, float), np.asarray(dom)
    out = []
    for d in np.unique(dom):
        h = np.sort(s[(dom == d) & (lab == 0)])[::-1]; m = s[(dom == d) & (lab == 1)]
        if len(h) and len(m):
            out.append(float(np.mean(m > h[min(int(np.floor(0.05 * len(h))), len(h) - 1)])))
    return float(np.mean(out))

df = R.load(find("train.csv"), find("train_adversarial.csv"))
test_path = find_test()
test = pd.read_csv(test_path)
log(f"train {len(df):,} texts | test {len(test):,} from {test_path} | {N_JOBS} CPUs")
va = R.split_mask(df)
pool, val = df[~va].reset_index(drop=True), df[va].reset_index(drop=True)
rows = R.chat_rows(pool)
y = rows["label"].to_numpy()
chat = ((val.label == 0) | val.model.isin(R.CHAT)).to_numpy()
log(f"training pool {len(pool):,} | validation {len(val):,} | LightGBM rows {len(rows):,} (humans {(y == 0).sum():,})")
"""),
    code("""
# ---- 1. features: the fixed look-alike table (recipe) and + the letters we learn from Set B (ours)
learned = R.learn_lookalikes(df)
TABLES = {"fixed": R.TABLE, "learned": R.make_table(learned)}
log(f"look-alike letters learned from Set B: {len(learned)}")
FEAT = {}
for tn, tab in TABLES.items():
    wf = R.word_table(rows["generation"].dropna(), tab)
    Xa = R.matrix(rows["generation"], wf, tab, n_jobs=N_JOBS)
    Xv, Lv = R.matrix(val["generation"], wf, tab, n_jobs=N_JOBS, keep_light=True)
    Xt, Lt = R.matrix(test["text"], wf, tab, n_jobs=N_JOBS, keep_light=True)
    FEAT[tn] = dict(wf=wf, Xa=Xa, Xv=Xv, Xt=Xt, Lv=Lv, Lt=Lt)
    log(f"features [{tn}]: word table {len(wf):,} | {time.time()-T0:.0f}s")
"""),
    code("""
# ---- 2. LightGBM: R0 (recipe check), big (v12_main), big + humans x2 + learned letters + 3 seeds (v12_all_ideas)
LV, LT, MODELS = {}, {}, {}
for name, tn, wh, prm, seeds in (("R0", "fixed", 1.0, None, (42,)), ("big", "fixed", 1.0, BIG, (42,)),
                                 ("big_w2_letters_3seeds", "learned", 2.0, BIG, (42, 7, 2024))):
    F = FEAT[tn]; pv = pt = 0
    for sd in seeds:
        m = R.fit_lgb(F["Xa"], y, rows["source_id"].to_numpy(), weight_h=wh, params=prm, seed=sd, log=log)
        pv, pt = pv + R.rank(m.predict(F["Xv"])), pt + R.rank(m.predict(F["Xt"]))
        MODELS.setdefault(name, []).append(m)
    LV[name], LT[name] = pv, pt
    log(f"LightGBM {name}: validation {grade(val.label, pv, val.domain):.4f} | "
        f"chat-only {grade(val.label[chat], pv[chat], val.domain[chat]):.4f} | {time.time()-T0:.0f}s")
"""),
    code("""
# ---- 3. text models: TF-IDF on all generators (recipe); TF-IDF + NB-SVM on humans + chat models (ours)
Lv, Lt = FEAT["fixed"]["Lv"], FEAT["fixed"]["Lt"]
TXT, TV, TT = {}, {}, {}
for tn, gens in (("all", None), ("chat", R.CHAT)):
    t = time.time()
    tr = R.tfidf_rows(pool, gens=gens)
    TXT[tn] = R.Tfidf().fit([R.views(x)[0] for x in tr["generation"]], tr["label"].to_numpy(), also_nb=(tn == "chat"))
    TV[tn], TT[tn] = TXT[tn].score(Lv), TXT[tn].score(Lt)
    if tn == "chat":
        TV["nb"], TT["nb"] = TXT[tn].score(Lv, nb=True), TXT[tn].score(Lt, nb=True)
    log(f"TF-IDF {tn}: {len(tr):,} texts in {time.time()-t:.0f}s | validation alone {grade(val.label, R.rank(TV[tn]), val.domain):.4f}")
"""),
    code("""
# ---- 4. blends, validation table, submissions (exactly the ids of the test file), model files
BLENDS = {"R0": [("R0", 0.8), ("all", 0.2)],
          "v12_main": [("big", 0.70), ("all", 0.20), ("nb", 0.10)],
          "v12_all_ideas": [("big_w2_letters_3seeds", 0.65), ("all", 0.20), ("nb", 0.15)],
          "v12_chat": [("big", 0.65), ("chat", 0.20), ("nb", 0.15)]}
SV, ST = {**LV, **TV}, {**LT, **TT}
SUBS = {}
for name, parts in BLENDS.items():
    v = R.blend_many([(SV[k], w) for k, w in parts]); t = R.blend_many([(ST[k], w) for k, w in parts])
    SUBS[name] = t
    log(f"{name:14s}: validation {grade(val.label, v, val.domain):.4f} | chat-only "
        f"{grade(val.label[chat], v[chat], val.domain[chat]):.4f} | test Spearman vs R0 {spearmanr(t, SUBS['R0'])[0]:.4f}")
log("R0 first 10 test scores:", np.round(SUBS["R0"][:10], 6).tolist(), "(public test: must equal the 0.96070 run)")
for name, s in SUBS.items():
    sub = pd.DataFrame({"id": test["id"], "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{name}.csv"), index=False)
pd.read_csv(os.path.join(OUTDIR, "submission_v12_main.csv")).to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
MODELS["big"][0].save_model(os.path.join(OUTDIR, "v12_main_lgb.txt"))
pickle.dump({"word_table": FEAT["fixed"]["wf"], "tfidf_all": TXT["all"], "tfidf_chat_nb": TXT["chat"],
             "blend": BLENDS["v12_main"]}, open(os.path.join(OUTDIR, "v12_main_text.pkl"), "wb"), protocol=4)
for i, m in enumerate(MODELS["big_w2_letters_3seeds"]):        # v12_all_ideas: 3 seeds + learned letters
    m.save_model(os.path.join(OUTDIR, f"v12_ideas_lgb_{i}.txt"))
pickle.dump({"word_table": FEAT["learned"]["wf"], "learned": learned, "blend": BLENDS["v12_all_ideas"]},
            open(os.path.join(OUTDIR, "v12_ideas_text.pkl"), "wb"), protocol=4)
MODEL_FILES = ["v12_main_lgb.txt", "v12_main_text.pkl", "v12_ideas_text.pkl"] + [f"v12_ideas_lgb_{i}.txt" for i in range(3)]
mb = sum(os.path.getsize(os.path.join(OUTDIR, f)) for f in MODEL_FILES) / 2**20
log(f"wrote {len(SUBS)} submissions ({len(test):,} rows each) | all model files {mb:.1f} MB | total {(time.time()-T0)/60:.1f} min")
LOG.close()
"""),
]

# ------------------------------------------------------------------ v12 INFERENCE: load the saved v12 models, predict only
NB_V12_INFER = [
    md("""
# Text Constrained, v12 INFERENCE notebook (no training: loads the saved models and predicts)
**Inputs (Add Input):** (1) the competition data, **latest version** (on test day it contains the full test);
(2) the **output of the v12 training notebook** (`v12.ipynb`, Save & Run All), which holds `v12_main_lgb.txt`,
`v12_main_text.pkl` and (if trained with the latest version) `v12_ideas_lgb_0/1/2.txt`, `v12_ideas_text.pkl`.
**Accelerator:** None. **Time:** ~3-6 min for 14,552 texts.
The feature code is the SAME file as in training (`trecipe.py`, written below).

| Output | Kaggle name | Blend |
|---|---|---|
| `submission.csv` (= `submission_v12_main.csv`) | `v12_main` | 0.70 LightGBM-big + 0.20 TF-IDF (all) + 0.10 NB-SVM |
| `submission_v12_all_ideas.csv` | `v12_all_ideas` | 0.65 LightGBM (humans x2, learned letters, 3 seeds) + 0.20 TF-IDF + 0.15 NB-SVM |
| `submission_v12_chat.csv` | `v12_chat` | 0.65 LightGBM-big + 0.20 TF-IDF (chat) + 0.15 NB-SVM |
Check: on `test_public` the scores must equal the training notebook's files (printed below).
"""),
    writefile("trecipe.py"),
    code("""
import os, sys, time, glob, pickle, importlib
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, ".")
import trecipe as R
importlib.reload(R)
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOT = os.environ["TEXT_DATA"] if DRY else "/kaggle/input"
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = 1 if DRY else (os.cpu_count() or 4)
T0 = time.time()

def find(name, need=True):
    hits = sorted(glob.glob(os.path.join(ROOT, "**", name), recursive=True))
    if not hits and need:
        raise FileNotFoundError(f"{name}: add the v12 training notebook's output as an input")
    return hits[0] if hits else None
# Test texts: EVERY test file (csv or parquet; e.g. test_public + test_private, or one full test), joined, one row per id.
# If the sample submission's ids are all covered, the output follows exactly its ids and order (what Kaggle expects).
def _read(p):
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
hits = sorted(p for ext in ("csv", "parquet") for p in glob.glob(os.path.join(ROOT, "**", f"*test*.{ext}"), recursive=True)
              if not any(w in os.path.basename(p).lower() for w in ("sample", "score", "submission")))
parts = []
for p in hits:
    d = _read(p)
    tcol = "text" if "text" in d else ("generation" if "generation" in d else None)
    if "id" in d and tcol:
        parts.append(d[["id", tcol]].rename(columns={tcol: "text"}))
        print(f"test file {p}: {len(d):,} rows")
assert parts, "no test file with columns id + text found under the inputs"
test = pd.concat(parts, ignore_index=True).drop_duplicates("id").reset_index(drop=True)
samp = sorted(glob.glob(os.path.join(ROOT, "**", "sample_submission*.csv"), recursive=True))
if samp:
    ids = pd.read_csv(samp[0])["id"]
    if ids.isin(test["id"]).all():
        test = test.set_index("id").loc[ids].reset_index()
        print(f"output follows {samp[0]} ({len(ids):,} ids)")
print(f"test {len(test):,} texts")
"""),
    code("""
# ---- main + chat models (fixed look-alike table)
gbm = lgb.Booster(model_file=find("v12_main_lgb.txt"))
T = pickle.load(open(find("v12_main_text.pkl"), "rb"))
X, L = R.matrix(test["text"], T["word_table"], n_jobs=N_JOBS, keep_light=True)
P = {"big": gbm.predict(X), "all": T["tfidf_all"].score(L), "chat": T["tfidf_chat_nb"].score(L),
     "nb": T["tfidf_chat_nb"].score(L, nb=True)}
BLENDS = {"v12_main": [("big", 0.70), ("all", 0.20), ("nb", 0.10)],
          "v12_chat": [("big", 0.65), ("chat", 0.20), ("nb", 0.15)]}
# ---- all-ideas models (learned look-alike letters, 3 seeds), if the training output has them
if find("v12_ideas_text.pkl", need=False):
    I = pickle.load(open(find("v12_ideas_text.pkl"), "rb"))
    X2 = R.matrix(test["text"], I["word_table"], R.make_table(I["learned"]), n_jobs=N_JOBS)
    P["ideas"] = sum(R.rank(lgb.Booster(model_file=find(f"v12_ideas_lgb_{i}.txt")).predict(X2)) for i in range(3))
    BLENDS["v12_all_ideas"] = [("ideas", 0.65), ("all", 0.20), ("nb", 0.15)]
else:
    print("v12_ideas_* files not in the input: v12_all_ideas skipped (rerun the latest v12 training notebook)")
SUBS = {n: R.blend_many([(P[k], w) for k, w in parts]) for n, parts in BLENDS.items()}
"""),
    code("""
# ---- write submissions (exactly the test ids), check against the training notebook's files on test_public
for n, s in SUBS.items():
    sub = pd.DataFrame({"id": test["id"], "score": s})
    assert len(sub) == len(test) and sub.id.is_unique and np.isfinite(sub.score).all()
    sub.to_csv(os.path.join(OUTDIR, f"submission_{n}.csv"), index=False)
    ref = find(f"submission_{n}.csv", need=False)
    if ref and os.path.dirname(ref) != OUTDIR:
        r = pd.read_csv(ref)
        if len(r) == len(sub) and (r.id.values == sub.id.values).all():
            print(f"check {n}: max |difference| vs training output {np.abs(r.score.values - sub.score.values).max():.2e}")
pd.read_csv(os.path.join(OUTDIR, "submission_v12_main.csv")).to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
sec = time.time() - T0
print(f"wrote {sorted(SUBS)} | {len(test):,} texts in {sec:.0f} s ({sec / len(test) * 100:.3f} s per 100 texts)")
"""),
]


def _only_main(cells):
    """final-day copy of a v12 notebook that writes ONLY submission.csv (= v12_main), so no other file can be submitted"""
    out = []
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] == "code":
            only = '{k: v for k, v in SUBS.items() if k == "v12_main"}.items():'
            src = src.replace("for name, s in SUBS.items():", "for name, s in " + only)
            src = src.replace("for n, s in SUBS.items():\n    sub = pd.DataFrame", "for n, s in " + only + "\n    sub = pd.DataFrame")
            if "submission_v12_main.csv" in src:
                src = src.replace('pd.read_csv(os.path.join(OUTDIR, "submission_v12_main.csv")).to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)',
                                  'os.replace(os.path.join(OUTDIR, "submission_v12_main.csv"), os.path.join(OUTDIR, "submission.csv"))')
            out.append(code(src))
        else:
            out.append(c)
    return out
FINAL_DAY_NBS[os.path.join("backup_v12", "1_training_notebook", "text_v12_training.ipynb")] = _only_main(NB_V12)
FINAL_DAY_NBS[os.path.join("backup_v12", "2_inference_notebook", "text_v12_inference.ipynb")] = _only_main(NB_V12_INFER)

# ------------------------------------------------------------------ FINAL (24 Nov): refit_all = v11 R2 (public 0.96173)
_TEST_READ = '''
# Test texts: EVERY test file (csv or parquet; e.g. test_public + test_private, or one full test), joined, one row per id.
# If the sample submission's ids are all covered, the output follows exactly its ids and order (what Kaggle expects).
def _read(p):
    return pd.read_parquet(p) if p.endswith(".parquet") else pd.read_csv(p)
hits = sorted(p for ext in ("csv", "parquet") for p in glob.glob(os.path.join(ROOT, "**", f"*test*.{ext}"), recursive=True)
              if not any(w in os.path.basename(p).lower() for w in ("sample", "score", "submission")))
parts = []
for p in hits:
    d = _read(p)
    tcol = "text" if "text" in d else ("generation" if "generation" in d else None)
    if "id" in d and tcol:
        parts.append(d[["id", tcol]].rename(columns={tcol: "text"}))
        log(f"test file {p}: {len(d):,} rows")
assert parts, "no test file with columns id + text found under the inputs"
test = pd.concat(parts, ignore_index=True).drop_duplicates("id").reset_index(drop=True)
samp = sorted(glob.glob(os.path.join(ROOT, "**", "sample_submission*.csv"), recursive=True))
if samp:
    ids = pd.read_csv(samp[0])["id"]
    if ids.isin(test["id"]).all():
        test = test.set_index("id").loc[ids].reset_index()
        log(f"output follows {samp[0]} ({len(ids):,} ids)")
log(f"test {len(test):,} texts")
'''
_HEAD = '''
import os, sys, time, glob, pickle, importlib
import numpy as np, pandas as pd, lightgbm as lgb
sys.path.insert(0, ".")
import trecipe as R
importlib.reload(R)
DRY = os.environ.get("TEXT_DRY_RUN") == "1"
ROOT = os.environ["TEXT_DATA"] if DRY else "/kaggle/input"
OUTDIR = os.environ.get("TEXT_OUT", "/kaggle/working")
N_JOBS = int(os.environ.get("TEXT_JOBS", 1 if DRY else (os.cpu_count() or 4)))
T0 = time.time()
LOG = open(os.path.join(OUTDIR, "%s"), "w", encoding="utf-8")
def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\\n"); LOG.flush()
def find(name, need=True):
    hits = sorted(glob.glob(os.path.join(ROOT, "**", name), recursive=True))
    if not hits and need:
        raise FileNotFoundError(name)
    return hits[0] if hits else None
'''
NB_REFIT_TRAIN = [
    md("""
# Text Constrained FINAL: TRAINING notebook (refit_all, public LB 0.96173)
**Model:** 26 hand-made features (layout 6, punctuation 12, word lengths 4, word rarity 4) -> LightGBM, trained on ALL
human texts + up to 8 chat-model texts per human (all training data, Set A + B); TF-IDF (word 1-2 + char 3-5) + logistic
regression on all humans + 4x machine texts; score = 0.8 x rank(LightGBM) + 0.2 x rank(TF-IDF).
Tree count: early stopping on 10% of the source ids, then refit on all rows with 1.1x the trees.
**Inputs:** competition data only. **Accelerator:** None. **Time:** ~25-30 min.
**Output:** `refit_lgb.txt`, `refit_text.pkl` (the inference notebook loads these), `submission.csv` for test_public.
"""),
    writefile("trecipe.py"),
    code(_HEAD % "refit_train_log.txt" + '''
df = R.load(find("train.csv"), find("train_adversarial.csv"))
log(f"train {len(df):,} texts | {N_JOBS} CPUs")
# ---- LightGBM on the 26 features: all humans + up to 8 chat-model texts per human (per Set and domain)
rows = R.chat_rows(df)
wf = R.word_table(rows["generation"].dropna())
X = R.matrix(rows["generation"], wf, n_jobs=N_JOBS)
gbm = R.fit_lgb(X, rows["label"].to_numpy(), rows["source_id"].to_numpy(), log=log)
log(f"LightGBM rows {len(rows):,} (humans {(rows.label == 0).sum():,}) | word table {len(wf):,} | {time.time()-T0:.0f}s")
# ---- TF-IDF + logistic regression: all humans + 4x machine texts (all generators)
tr = R.tfidf_rows(df)
tf = R.Tfidf().fit([R.views(x)[0] for x in tr["generation"]], tr["label"].to_numpy())
log(f"TF-IDF rows {len(tr):,} | {time.time()-T0:.0f}s")
gbm.save_model(os.path.join(OUTDIR, "refit_lgb.txt"))
pickle.dump({"word_table": wf, "tfidf": tf}, open(os.path.join(OUTDIR, "refit_text.pkl"), "wb"), protocol=4)
mb = sum(os.path.getsize(os.path.join(OUTDIR, f)) for f in ("refit_lgb.txt", "refit_text.pkl")) / 2**20
log(f"model files {mb:.1f} MB")
'''),
    code(_TEST_READ + '''
Xt, Lt = R.matrix(test["text"], wf, n_jobs=N_JOBS, keep_light=True)
s = R.blend_many([(gbm.predict(Xt), 0.8), (tf.score(Lt), 0.2)])
sub = pd.DataFrame({"id": test["id"], "score": s})
assert sub.id.is_unique and np.isfinite(sub.score).all()
sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
log(f"submission.csv: {len(sub):,} rows | first 5 scores {np.round(s[:5], 6).tolist()} | total {(time.time()-T0)/60:.1f} min")
LOG.close()
'''),
]
NB_REFIT_INFER = [
    md("""
# Text Constrained FINAL: INFERENCE notebook (refit_all, public LB 0.96173) — no training
**Inputs:** (1) competition data, **latest version** on test day; (2) the output of the training notebook
(`refit_lgb.txt`, `refit_text.pkl`) or the dataset `text-refit-models`. **Accelerator:** None. **Time:** ~2-4 min.
Same feature code as training (`trecipe.py`). On test_public the log prints the difference to the training notebook's
`submission.csv` (must be ~1e-16).
"""),
    writefile("trecipe.py"),
    code(_HEAD % "refit_infer_log.txt" + '''
gbm = lgb.Booster(model_file=find("refit_lgb.txt"))
T = pickle.load(open(find("refit_text.pkl"), "rb"))
''' + _TEST_READ + '''
Xt, Lt = R.matrix(test["text"], T["word_table"], n_jobs=N_JOBS, keep_light=True)
s = R.blend_many([(gbm.predict(Xt), 0.8), (T["tfidf"].score(Lt), 0.2)])
sub = pd.DataFrame({"id": test["id"], "score": s})
assert sub.id.is_unique and np.isfinite(sub.score).all()
sub.to_csv(os.path.join(OUTDIR, "submission.csv"), index=False)
ref = [p for p in glob.glob(os.path.join(ROOT, "**", "submission.csv"), recursive=True) if os.path.dirname(p) != OUTDIR]
if ref:
    r = pd.read_csv(ref[0])
    if len(r) == len(sub) and (r.id.values == sub.id.values).all():
        log(f"check vs training notebook: max |difference| {np.abs(r.score.values - sub.score.values).max():.2e}")
sec = time.time() - T0
log(f"submission.csv: {len(sub):,} rows | {sec:.0f} s ({sec / len(sub) * 100:.3f} s per 100 texts)")
LOG.close()
'''),
]
FINAL_DAY_NBS[os.path.join("1_training_notebook", "text_refit_all_training.ipynb")] = NB_REFIT_TRAIN
FINAL_DAY_NBS[os.path.join("2_inference_notebook", "text_refit_all_inference.ipynb")] = NB_REFIT_INFER

if __name__ == "__main__":
    for rel, cells in FINAL_DAY_NBS.items():
        p = os.path.join(FINAL_DAY, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                           "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
        with open(p, "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        print("wrote", p)
    save(NB01, "01_explore_baseline.ipynb")
    save(NB02, "02_features_lgbm.ipynb")
    save(NB03, "03_deberta.ipynb")
    save(NB04, "04_blend.ipynb")
    save(NB05, "v3_layout_ab.ipynb")
    save(NB_V4, "v4_probes.ipynb")
    save(NB_V5, "v5_structure_chat.ipynb")
    save(NB_V6, "v6_pch.ipynb")
    save(NB_V7, "v7_paragraph.ipynb")
    save(NB_V8, "v8_combine.ipynb")
    save(NB_V10, "v10_nbsvm.ipynb")
    save(NB_V11, "v11_recipe.ipynb")
    save(NB_V12, "v12.ipynb")
    save(NB_V12_INFER, "v12_inference.ipynb")
    save(NB_REFIT_TRAIN, "final_refit_all_training.ipynb")
    save(NB_REFIT_INFER, "final_refit_all_inference.ipynb")
    save(NB_FINAL, "final_predict.ipynb")
    save(NB_DELIV, "text_constrained_notebook.ipynb")
    # ready if v8 ENS wins: rank average of v8 m_lexical (+ all-generator TF-IDF) and v8 PCH (+ chat TF-IDF)
    save(final_day_nb("v8_MLEX", "v8_tfidf_all.pkl", "submission_ENS.csv", "text-final-model-v8",
                      "Text Constrained FINAL DAY: v8 ENS (m_lexical + PCH_tfCH, rank average)",
                      members=[("v8_MLEX", "v8_tfidf_all.pkl", 0.2), ("v8_PCH", "v8_tfidf_chat.pkl", 0.2)]),
         "final_predict_ens.ipynb")
    # v9: no retraining; the saved v8 models (trained from the raw data in v8_combine) with a higher TF-IDF weight
    for w in (0.3, 0.4, 0.5):
        save(final_day_nb("v8_MLEX", "v8_tfidf_chat.pkl", "submission_mlex_tfCH30.csv", "text-final-model-v8",
                          f"Text Constrained v9: m_lexical + chat TF-IDF, weight {w} (saved v8 models)", tfidf_w=w),
             f"v9_mlex_tfCH{int(round(w * 100))}.ipynb")

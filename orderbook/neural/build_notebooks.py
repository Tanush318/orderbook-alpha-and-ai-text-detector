"""Builds the Tabular Unconstrained Kaggle notebooks from src/ (src is the single source of truth)."""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = open(os.path.join(HERE, "src", "gru_train.py"), encoding="utf-8").read()


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n")}


def notebook(cells):
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


COMMON_MD = """
**Settings:** Accelerator **GPU** (T4 x2 or P100; we use one GPU), Internet ON. **Add Input:** only the competition data
"Bonus: IML-Project-Tabular (Unconstrained)" (train.parquet, validation.parquet). Nothing else.
Then **Save Version -> Save & Run All**. It stops by itself before Kaggle's 12-hour limit (about 10.5 hours).

**What it does:** trains our own one-directional recurrent network (GRU / LSTM, PyTorch) on all training sequences,
early stopping on validation 0-99, then writes predictions on validation 100-749 (rows 100, 102, ..., 19998) for the
blend with v13 on the laptop. Row t only sees rows 0..t; the memory restarts at zero for every sequence; seq_ix is never
an input; the test file is never read. Every setting saves its own files as soon as it finishes.

**Bring back (Output tab -> download):** the whole log (the printed lines), `all_summaries.json`, every `summary_*.json`,
`val_preds_*.npz` and `*.pt` -> `orderbook/neural/models/experiments/`.
"""


def build(fname, title, configs, why):
    cells = [
        md(f"# {title}\n{why}\n{COMMON_MD}"),
        code("%%writefile gru_train.py\n" + SRC),
        code("import json, gru_train\nCONFIGS = " + repr(configs) +   # repr = Python syntax (True, not JSON's true)
             "\nresults = gru_train.main(CONFIGS, out_dir='/kaggle/working', max_hours=10.6)"),
    ]
    path = os.path.join(HERE, "notebooks", fname)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(notebook(cells), f, indent=1)
    print("wrote", path)


BASE = {"batch": 32, "chunk": 2000, "lr": 1e-3, "wd": 1e-4, "max_epochs": 30, "patience": 3, "seed": 42}
A = [
    dict(BASE, name="A1_gru128_raw", rnn="gru", hidden=128, layers=2, ema=False, loss="mse", budget_min=150),
    dict(BASE, name="A2_gru256_ema", rnn="gru", hidden=256, layers=2, ema=True, loss="mse", budget_min=210),
    dict(BASE, name="A3_gru256_ema_pearson", rnn="gru", hidden=256, layers=2, ema=True, loss="pearson", budget_min=210),
]
B = [
    dict(BASE, name="B1_lstm256_ema", rnn="lstm", hidden=256, layers=2, ema=True, loss="mse", budget_min=210),
    dict(BASE, name="B2_gru384x3_ema", rnn="gru", hidden=384, layers=3, ema=True, loss="mse", dropout=0.1, budget_min=240),
    dict(BASE, name="B3_gru256_raw", rnn="gru", hidden=256, layers=2, ema=False, loss="mse", budget_min=150),
]
C = [
    dict(BASE, name="C1_gru256_ema_long", rnn="gru", hidden=256, layers=2, ema=True, loss="mse", chunk=4000, lr=5e-4, budget_min=210),
    dict(BASE, name="C2_gru256_ema_reg", rnn="gru", hidden=256, layers=2, ema=True, loss="mse", dropout=0.2, wd=1e-3, budget_min=180),
    dict(BASE, name="C3_gru512_ema", rnn="gru", hidden=512, layers=2, ema=True, loss="mse", batch=64, budget_min=240),
]

if __name__ == "__main__":
    build("U01a_gru.ipynb", "Tabular Unconstrained U01a: our GRU (3 settings)",
          A, "A1 = a GRU like the competition baseline's (2 x 128, raw columns); A2 = bigger memory (2 x 256) + moving averages as inputs; "
             "A3 = A2 trained directly on the metric (weighted Pearson loss).")
    build("U01b_gru.ipynb", "Tabular Unconstrained U01b: LSTM, a bigger GRU, and the moving-average check (3 settings)",
          B, "B1 = LSTM 2 x 256 + moving averages; B2 = GRU 3 x 384 + moving averages; B3 = GRU 2 x 256 on raw columns "
             "only (compared with A2, it shows what the moving averages add).")
    build("U01c_gru.ipynb", "Tabular Unconstrained U01c: how to train the GRU (3 settings, second account)",
          C, "C1 = A2 with longer chunks (4,000 rows: learning reaches further back) and a smaller step size; "
             "C2 = A2 with stronger regularisation (dropout 0.2, weight decay 1e-3) against overfitting; "
             "C3 = a much wider GRU (2 x 512, batches of 64 sequences).")


# ----------------------------------------------------------------------------- U03: the Unconstrained submission
V13_NB = os.path.join(HERE, "..", "..", "final_day_submission", "tabular_constrained", "2_BACKUP_v13", "tabular_v13_FINAL.ipynb")

GRU_SETUP = '''
# ---- Unconstrained: our GRU (B3, trained on train only) + the blend with v13 ----
import json, torch, gru_train
UNC_INFO_PATH = find_file("unc_info.json")
UNC = json.load(open(UNC_INFO_PATH))
assert UNC["version"] == "unc_v1", f"wrong GRU dataset: {UNC['version']} (attach iml-unc-v1)"
GRU_PATH = find_file(UNC["gru_file"])
torch.set_num_threads(4)
GRU = gru_train.Net(gru_train.n_inputs(UNC["ema"]), UNC["hidden"], UNC["layers"], UNC["rnn"])
GRU.load_state_dict(torch.load(GRU_PATH, map_location="cpu"))
GRU.eval()
A_UNC, S_UNC = np.array(UNC["a"]), np.array(UNC["s"])
assert gru_train.RAW_COLS == RAW_COLS, "GRU column order differs from the model's"
print(f"GRU: {GRU_PATH} | {sum(p.numel() for p in GRU.parameters()):,} weights | blend a {UNC['a']} s {[round(x, 4) for x in UNC['s']]}")

def gru_sequence(X):
    """X: (n, 112) every row of ONE sequence from its row 0, in order. The GRU is one-directional and starts from an
    empty memory, so row t only uses rows 0..t: the same numbers as feeding the rows one by one (tested in training)."""
    xin = gru_train.make_inputs(np.asarray(X, dtype=np.float32).astype(np.float16)[None], UNC["ema"])
    out, h = [], None
    with torch.no_grad():
        for c0 in range(0, xin.shape[1], 5000):           # chunks with the memory carried over = one long pass
            p, h = GRU(torch.from_numpy(xin[:, c0:c0 + 5000]), h)
            out.append(p[0].numpy())
    return np.concatenate(out).astype(np.float64)

def blend_unc(P13, X, need_mask):
    """P13: v13's predictions for the rows that need one (row order). Returns clip((1-a)*v13 + a*s*gru, -2, 2)."""
    g = gru_sequence(X)[need_mask]
    assert len(g) == len(P13)
    return np.clip((1 - A_UNC) * P13 + A_UNC * S_UNC * g, -2.0, 2.0).astype(np.float32)
'''


def make_u03():
    v = json.load(open(V13_NB, encoding="utf-8"))
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in v["cells"]]
    assert src[7].count('TEST_FILENAME = "full_test_features.parquet"') == 1
    assert src[9].count("P_ = active.predict_sequence(c[0], nd_, X_, num_threads=BATCH)") == 1
    c7 = (src[7].replace('TEST_FILENAME = "full_test_features.parquet"', 'TEST_FILENAME = "public_test_features.parquet"')
                .replace('SAMPLE_SUB_FILENAME = "sample_submission_full.csv"', 'SAMPLE_SUB_FILENAME = "sample_submission.csv"'))
    c8 = src[8] + "\n" + GRU_SETUP
    warm = 'print(f"warm-up done in {time.time() - t:.1f}s (not counted in the governor\'s timing)")'
    assert src[9].count(warm) == 1
    c9 = (src[9]
          .replace("P_ = active.predict_sequence(c[0], nd_, X_, num_threads=BATCH)",
                   "P_ = blend_unc(active.predict_sequence(c[0], nd_, X_, num_threads=BATCH), X_, nd_)")
          .replace(warm, "assert BATCH, 'the GRU blend needs batched (whole-sequence) mode'\n"
                         "gru_sequence(_fake)                              # warm-up of the GRU too\n" + warm))
    cells = [
        md("""
# Tabular UNCONSTRAINED v1: v13 + our GRU (B3)
**What:** the Constrained v13 model (LightGBM + MLP + Ridge + pattern memory, unchanged) blended per target with our
one-directional GRU (2 x 256, raw columns, trained on train only): `final = clip((1 - a) * v13 + a * s * gru, -2, 2)`,
a = 0.55 (t0) / 0.45 (t1). Validation (locked 300-749): v13 0.4474 -> 0.4602.

**Settings:** Accelerator **None** (CPU). Internet ON (for the pip cell; nothing breaks without it).
**Add Input (exactly these three):**
1. the competition data (`public_test_features.parquet` + `sample_submission.csv`; on the final day `full_test_features.parquet` + `sample_submission_full.csv`, see the file-name cell);
2. dataset **`iml-final-v13`** (8 files);
3. dataset **`iml-unc-v1`** (`B3_gru256_raw.pt`, `unc_info.json`).

Then **Save Version -> Save & Run All**. About 30 min for 75 sequences at most (v13 alone took about 5).
When it finishes: Output -> submit **`submission.csv`** (not a `.py` file).
"""),
        code(src[2]), code(src[3]), code(src[4]), code(src[5]), code(src[6]),
        code("%%writefile gru_train.py\n" + SRC),
        code(c7), code(c8), code(c9), code(src[10]),
    ]
    path = os.path.join(HERE, "notebooks", "U03_submission_v1.ipynb")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(notebook(cells), f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    make_u03()


# ----------------------------------------------------------------------------- round 2 (U02a/b/c), built 23 Nov
RAW = dict(BASE, rnn="gru", hidden=256, layers=2, ema=False, loss="mse")          # = the B3 recipe (round-1 winner)
U02A = [dict(RAW, name=f"S{sd}_b3{'w' if k % 2 == 0 else ''}", seed=sd, budget_min=70, **({"wavg": 0.999} if k % 2 == 0 else {}))
        for k, sd in enumerate([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])]
U02B = [
    dict(RAW, name="H1_hindsight", aux_lags=[50, 100, 300], aux_w=0.5, wavg=0.999, budget_min=90),
    dict(RAW, name="T1_tcn128", rnn="tcn", hidden=128, layers=0, levels=10, budget_min=90),
    dict(RAW, name="R1_b3_reg", dropout=0.1, wd=1e-3, wavg=0.999, budget_min=90),
    dict(RAW, name="W1_gru512", hidden=512, lr=5e-4, wavg=0.999, budget_min=150),
    dict(RAW, name="H2_hindsight_s2", seed=2, aux_lags=[50, 100, 300], aux_w=0.5, wavg=0.999, budget_min=90),
    dict(RAW, name="T2_tcn192", rnn="tcn", hidden=192, layers=0, levels=11, budget_min=120),
]
B3_LRS = [1e-3, 1e-3, 5e-4, 5e-4, 5e-4]       # B3's own path: halved after epoch 2, best at epoch 5
U02C = ([dict(RAW, name=f"F{sd}_b3_full", seed=sd, full=True, fixed_lrs=B3_LRS, budget_min=60) for sd in [42, 1, 2, 3, 4, 5, 6, 7, 8, 9]]
        + [dict(RAW, name=f"F{sd}_b3w_full", seed=sd, full=True, fixed_lrs=B3_LRS, wavg=0.999, budget_min=60) for sd in [11, 12, 13, 14]])

if __name__ == "__main__":
    build("U02a_seeds.ipynb", "Tabular Unconstrained U02a: 10 seeds of the winning GRU (B3)", U02A,
          "B3 = GRU 2 x 256 on the raw columns (round 1: alone 0.4530 on locked; with v13 0.4602). Ten copies with different random "
          "seeds, to average (networks vary a lot from run to run). Every second one keeps a running average of its weights "
          "(`wavg`, like the SWA MLP in Constrained), so we also learn whether that helps.")
    build("U02b_bets.ipynb", "Tabular Unconstrained U02b: the bets (hindsight outputs, causal convolution, wide, regularised)", U02B,
          "H1/H2 = B3 that also learns to output the TRUE target of 50 / 100 / 300 rows ago (a training label only, never an input; "
          "it trains the memory to track what just happened); T1/T2 = a causal convolution network (looks back about 2,000 / 4,000 "
          "rows through stacked filters, never forward); R1 = B3 with dropout and stronger weight decay; W1 = a wide GRU 2 x 512.")
    build("U02c_full.ipynb", "Tabular Unconstrained U02c: the B3 recipe retrained on train + validation (14 seeds)", U02C,
          "The final networks: the B3 recipe trained on all 5,940 sequences (train + validation) for B3's own 5 passes "
          "(step size 1e-3, 1e-3, then 5e-4 x 3), nothing chosen here. Their validation scores are IN-SAMPLE (they saw those "
          "sequences): only a sanity check. 10 plain seeds + 4 with weight averaging.")


# ---------------------------------------------------------------------------------------------------------------------
# U04: v13's TRAIN-ONLY twin -> v13_preds.npz (written 24 Nov, after the laptop cache C:/iml_data was deleted)
# Built from the Constrained training notebook 35_v13_train_all.ipynb (the exact v13 recipe), with three changes:
# (1) every part trains on train.parquet only (validation is never used for fitting), (2) no fallback trees, pattern memory,
# package check or submission, (3) a new last part writes the parts' predictions on validation 100-749, rows 100::2.
def make_u04_twin():
    src_nb = os.path.join(HERE, "..", "trees", "notebooks", "35_v13_train_all.ipynb")
    cells = json.load(open(src_nb, encoding="utf-8"))["cells"]
    S = lambda i: "".join(cells[i]["source"])

    def must(s, a, b):
        assert a in s, a[:70]
        return s.replace(a, b)

    assert S(12).startswith("SEED = 42") and "1319" in S(12) and S(16).startswith("SEED = 42") and "1337" in S(16)
    assert S(13).startswith("s_groups") and S(21).startswith("t = time.time()") and S(26).startswith("D = N_FEATURES")
    feats = S(13)
    feats = must(feats, 'X_b, Y_b, _ = load_feature_rows(VAL_PATH, seqs(n_va), row_stride=TRAIN_STRIDE, builder=builder)\n'
                        'print("validation part:", X_b.shape, f"{X_b.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")\n', "")
    feats = must(feats, "Y_all = np.vstack([Y_a, Y_b])", "Y_all = Y_a                          # TRAIN ONLY (the twin)")
    feats = must(feats, 'print(f"{n_tr} + {n_va} sequences', 'print(f"{len(seqs(n_tr))} training sequences only (twin)')
    train = S(14)
    train = must(train, "lgb.Dataset([X_a, X_b], y0", "lgb.Dataset(X_a, y0")
    train = must(train, "del X_a, X_b; gc.collect()", "del X_a; gc.collect()")
    train = must(train, "del d_all, Y_all, Y_a, Y_b; gc.collect()", "del d_all, Y_all, Y_a; gc.collect()")
    set_t1 = S(16)
    i = set_t1.index("JOBS = ["); j = set_t1.index("\n", set_t1.index("model_t0_fallback.txt"))
    set_t1 = set_t1[:i] + 'JOBS = [("t1", 2, 1337, "model_t1.txt", PARAMS_V13)]   # main t1 trees only (no fallback trees in the twin)' + set_t1[j:]
    set_t1 += "\nT1_NAMES = list(SEL_NAMES)          # kept for the prediction part\n"
    mlp_load = S(21)
    mlp_load = must(mlp_load, "X_b, Y_b, _ = load_feature_rows(VAL_PATH, seqs(n_va), row_stride=TRAIN_STRIDE)\n", "")
    mlp_load = must(mlp_load, 'print("train part", X_a.shape, "| validation part", X_b.shape,', 'print("train part (only)", X_a.shape,')
    mlp_load = must(mlp_load, "parts, Y = [X_a, X_b], np.vstack([Y_a, Y_b])", "parts, Y = [X_a], Y_a                # TRAIN ONLY (the twin)")
    mlp_chk = must(S(23), "del parts, X_a, X_b, Y, y, w, p_draw", "del parts, X_a, Y, y, w, p_draw")
    lin_fit = must(S(26), "for path in (TRAIN_PATH, VAL_PATH):", "for path in (TRAIN_PATH,):              # TRAIN ONLY (the twin)")
    predict = '''# Part P: the twin's predictions on validation sequences 100-749, rows 100, 102, ..., 19998 (none of them was used above)
import lightgbm as lgb
from features import build_features_vectorized, plan_features, build_selected
from mlp import MLPPredictor
b0, b1 = lgb.Booster(model_file="model_t0.txt"), lgb.Booster(model_file="model_t1.txt")
assert b0.feature_name() == list(FEATURE_NAMES) and b1.feature_name() == T1_NAMES
g1, i1 = plan_features(T1_NAMES)
mlp_p = MLPPredictor("mlp.npz"); lin = np.load("linear.npz")
ROWS = np.arange(100, 20000, 2)
SEQS = np.arange(100, 750) if not QUICK else np.arange(100, 100 + QUICK)
YV = np.zeros((len(SEQS), len(ROWS), 2), np.float32); LR03 = np.zeros_like(YV); MM = np.zeros_like(YV)
R = np.zeros((len(SEQS), len(ROWS)), np.float32)
t = time.time()
for k, (s_ix, step, need, X, Yt) in enumerate(iter_sequences(VAL_PATH, SEQS)):
    assert s_ix == SEQS[k] and need[ROWS].all()
    F = build_features_vectorized(X)[ROWS]
    YV[k] = Yt[ROWS]
    LR03[k, :, 0] = b0.predict(F, num_threads=os.cpu_count())
    LR03[k, :, 1] = b1.predict(build_selected(X, g1, i1)[ROWS], num_threads=os.cpu_count())
    MM[k] = mlp_p.predict(F)
    z = np.clip((F - lin["mean"]) * lin["inv_std"], -6.0, 6.0)
    R[k] = z @ lin["coef"][0, :-1] + lin["coef"][0, -1]
    if (k + 1) % 50 == 0: print(f"  {k + 1} validation sequences, {time.time()-t:.0f}s", flush=True)
np.savez("v13_preds.npz", YV=YV, lr03=LR03, MM=MM, R=R, seq_ix=SEQS, rows=ROWS)
from postproc import sums2, score_sums
P = np.empty_like(LR03)
P[..., 0] = 0.65 * LR03[..., 0] + 0.25 * MM[..., 0] + 0.10 * R
P[..., 1] = 0.80 * LR03[..., 1] + 0.20 * MM[..., 1]
S_ = sums2(YV, np.clip(P, -2, 2))
loc = slice(200, None)
print("v13 twin (no memory): 100-299 %.4f (t0 %.4f, t1 %.4f)" % score_sums(S_[:200]))
if not QUICK: print("v13 twin (no memory): LOCKED 300-749 %.4f (t0 %.4f, t1 %.4f)  [the deleted cache gave 0.4474]" % score_sums(S_[loc]))
print(f"saved v13_preds.npz ({os.path.getsize('v13_preds.npz')/1e6:.0f} MB) | ALL DONE in {(time.time() - T_START)/3600:.2f} h")
'''
    head = md('''# Tabular Unconstrained U04: v13's TRAIN-ONLY twin -> `v13_preds.npz`
**Why:** to choose and judge the mix of v13 with our networks honestly, we need v13's predictions on validation from a v13
that never saw validation. The laptop copy of these (`C:/iml_data/cache/v13_preds.npz`) was deleted on 24 Nov.
**What:** the exact v13 recipe (the Constrained training notebook `35_v13_train_all`: LightGBM lr 0.03, 1319 / 1337 trees,
SWA MLP, Ridge), trained on **train.parquet only**; then predictions of each part on validation sequences 100-749,
rows 100, 102, ..., 19998 (the same rows as our networks' `val_preds_*.npz`). No pattern memory (like the old cache).

**Settings:** Accelerator **None** (CPU), Internet ON. **Add Input:** the competition data only (train + validation).
**Save Version -> Save & Run All.** Time: about 6-8 hours. **Bring back:** `v13_preds.npz` (about 180 MB) and the log.
Nothing here reads the test file.''')
    out = [head, cells[1], md("## Our code files (the Constrained `src/` code, unchanged)")]
    out += [c for c in cells if c["cell_type"] == "code" and "".join(c["source"]).startswith("%%writefile")]
    out += [cells[10],
            md("## Part A: LightGBM t0 (600 features, every 16th row of the 5,190 TRAINING sequences)"), code(S(12)), code(feats), code(train),
            md("## Part B: LightGBM t1 (640 features), training sequences only"), code(set_t1), code(feats), code(train),
            md("## Part C: the SWA MLP, training sequences only"), code(S(20)), code(mlp_load), code(S(22)), code(mlp_chk),
            md("## Part D: Ridge (t0), training sequences only"), code(S(25)), code(lin_fit),
            md("## Part P: predictions on validation 100-749 (rows 100::2) -> `v13_preds.npz`"), code(predict)]
    for c in out:
        c.pop("outputs", None); c.pop("execution_count", None)
        if c["cell_type"] == "code":
            c["outputs"], c["execution_count"] = [], None
    with open(os.path.join(HERE, "notebooks", "U04_v13_twin.ipynb"), "w", encoding="utf-8") as f:
        json.dump(notebook(out), f, indent=1)
    print("wrote notebooks/U04_v13_twin.ipynb")


if __name__ == "__main__":
    make_u04_twin()


# ---------------------------------------------------------------------------------------------------------------------
# U05: Unconstrained v2 = v13 (CPU, unchanged) + the average of 14 GRUs trained on train + validation (U02c), run on the
# GPU in batches of 32 whole sequences after v13 has finished each sequence. One-directional nets from an empty memory,
# so every row still only uses its own and earlier rows of its own sequence.
GRU2_SETUP = '''
# ---- Unconstrained v2: 14 GRUs (B3 recipe, train + validation) on the GPU + the blend with v13 ----
import json, torch, gru_train
UNC = json.load(open(find_file("unc_info.json")))
assert UNC["version"] == "unc_v2", f"wrong GRU dataset: {UNC['version']} (attach iml-unc-v2)"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(4)
NETS = []
for f_ in UNC["files"]:
    n_ = gru_train.Net(gru_train.n_inputs(UNC["ema"]), UNC["hidden"], UNC["layers"], UNC["rnn"])
    n_.load_state_dict(torch.load(find_file(f_), map_location="cpu")); n_.eval(); n_.to(DEV); n_.rnn.flatten_parameters()
    NETS.append(n_)
W_UNC, A_UNC = np.array(UNC["w"]), np.array(UNC["a"])          # (14, 2) weights per net and target; (2,) share of the GRUs
assert len(W_UNC) == len(NETS) and gru_train.RAW_COLS == RAW_COLS
print(f"{len(NETS)} GRUs on {DEV}" + (f" ({torch.cuda.get_device_name(0)})" if DEV == "cuda" else " (NO GPU: slow!)")
      + f" | share a {UNC['a']}")
GRU_BATCH = 32 if DEV == "cuda" else 4

def gru_batch(Xs):
    """Xs: list of (T, 112) whole sequences of EQUAL length, each from its row 0. Returns (B, T, 2): sum_k w_k * net_k.
    Each sequence is its own row of the batch: nothing is shared between sequences; every net starts from an empty memory."""
    xin = torch.from_numpy(gru_train.make_inputs(np.stack(Xs).astype(np.float16), UNC["ema"])).to(DEV)
    tot = np.zeros((len(Xs), xin.shape[1], 2))
    with torch.no_grad():
        for k_, net in enumerate(NETS):
            h, outs = None, []
            for c0 in range(0, xin.shape[1], 5000):          # chunks with the memory carried over = one long pass
                p, h = net(xin[:, c0:c0 + 5000], h)
                outs.append(p.float().cpu().numpy())
            tot += W_UNC[k_] * np.concatenate(outs, axis=1)
    return tot

QUEUE = []                                     # (row_ids, v13 predictions, raw rows, need mask) per finished sequence
def run_queue():
    """Blend every queued sequence with the GRUs and append to the submission lists (same order as queued)."""
    i_ = 0
    while i_ < len(QUEUE):
        T_ = len(QUEUE[i_][2]); j_ = i_
        while j_ < len(QUEUE) and j_ - i_ < GRU_BATCH and len(QUEUE[j_][2]) == T_:
            j_ += 1
        G_ = gru_batch([q[2] for q in QUEUE[i_:j_]])
        for b_, (rid_, P13, X_, nd_) in enumerate(QUEUE[i_:j_]):
            g_ = G_[b_][nd_]
            assert len(g_) == len(P13)
            P_ = np.clip((1 - A_UNC) * P13 + A_UNC * g_, -2.0, 2.0).astype(np.float32)
            row_ids.extend(rid_.tolist()); preds_t0.extend(P_[:, 0].tolist()); preds_t1.extend(P_[:, 1].tolist())
        i_ = j_
    QUEUE.clear()
'''


def make_u05():
    v = json.load(open(V13_NB, encoding="utf-8"))
    src = ["".join(c["source"]) if isinstance(c["source"], list) else c["source"] for c in v["cells"]]
    c7 = (src[7].replace('TEST_FILENAME = "full_test_features.parquet"', 'TEST_FILENAME = "public_test_features.parquet"')
                .replace('SAMPLE_SUB_FILENAME = "sample_submission_full.csv"', 'SAMPLE_SUB_FILENAME = "sample_submission.csv"'))
    c8 = src[8] + "\n" + GRU2_SETUP
    old_flush = ("    P_ = active.predict_sequence(c[0], nd_, X_, num_threads=BATCH)\n"
                 "    row_ids.extend(rid_[nd_].tolist()); preds_t0.extend(P_[:, 0].tolist()); preds_t1.extend(P_[:, 1].tolist())")
    new_flush = ("    P_ = active.predict_sequence(c[0], nd_, X_, num_threads=BATCH).astype(np.float64)\n"
                 "    QUEUE.append((rid_[nd_], P_, X_, nd_))       # the GRUs run later, 32 sequences at a time on the GPU\n"
                 "    if len(QUEUE) >= GRU_BATCH:\n"
                 "        run_queue()")
    warm = 'print(f"warm-up done in {time.time() - t:.1f}s (not counted in the governor\'s timing)")'
    last = "if BATCH and cur is not None:\n    flush(cur)                                  # the last sequence\n"
    for s_ in (old_flush, warm, last):
        assert src[9].count(s_) == 1, s_[:60]
    c9 = (src[9].replace(old_flush, new_flush)
          .replace(warm, "assert BATCH, 'the GRU blend needs batched (whole-sequence) mode'\n"
                         "gru_batch([_fake]); torch.cuda.synchronize() if DEV == 'cuda' else None   # warm-up of the GRUs\n" + warm)
          .replace(last, last + "run_queue()                                     # the GRUs for the last queued sequences\n"))
    cells = [
        md("""
# Tabular UNCONSTRAINED v2: v13 + the average of 14 GRUs (GPU)
**What:** the Constrained v13 model (unchanged, on the CPU) blended per target with the average of 14 one-directional
GRUs (2 x 256, raw columns; the B3 recipe trained on train + validation, U02c), run on the GPU 32 sequences at a time:
`final = clip((1 - a) * v13 + a * sum_k w_k * gru_k, -2, 2)`, a = 0.75 (t0) / 0.65 (t1).
Validation (locked 300-749, train-only stand-ins: v13 twin + 10 seeds): v13 0.4465 -> 0.4638 (v1 0.4597).

**Settings:** Accelerator **GPU T4** (one GPU is used). Internet ON.
**Add Input (exactly these three):**
1. the competition data (`public_test_features.parquet` + `sample_submission.csv`; on the final day the full test, see the file-name cell);
2. dataset **`iml-final-v13`** (8 files);
3. dataset **`iml-unc-v2`** (14 `.pt` files + `unc_info.json`).

Then **Save Version -> Save & Run All**. About 5-8 min for 75 sequences; about 20-25 min for 300.
When it finishes: Output -> submit **`submission.csv`** (not a `.py` file).
"""),
        code(src[2]), code(src[3]), code(src[4]), code(src[5]), code(src[6]),
        code("%%writefile gru_train.py\n" + SRC),
        code(c7), code(c8), code(c9), code(src[10]),
    ]
    path = os.path.join(HERE, "notebooks", "U05_submission_v2.ipynb")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(notebook(cells), f, indent=1)
    print("wrote", path)


if __name__ == "__main__":
    make_u05()

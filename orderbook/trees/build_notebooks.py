"""Builds the Kaggle notebooks from the files in src/, so the code only lives in ONE place.
Run after changing anything in src/:   python orderbook/trees/build_notebooks.py
Each notebook starts with %%writefile cells that recreate src/*.py on Kaggle, then imports them."""
import json, os, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "src")
OUT = os.path.join(HERE, "notebooks")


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
    SAVED.append(name)


SAVED = []


# ---------------------------------------------------------------- TRAIN NOTEBOOK
train = [
    md("""
# Alpha Connectome: Constrained setup, training notebook (v6)
**What is new in v6:** one new feature group, aimed at `t1`, is offered on top of v4's 640 features.
Averaging different models helped `t0` but never `t1`: every model makes the same mistakes on `t1`, so `t1` needs
new information, not more models.
- `vpair`: for every pair of instrument-0 volume columns, their difference (`v_i - v_j`), raw and averaged over
  about 100 rows. In the data, the best such difference predicts `t1` better than any single volume column
  (weighted correlation 0.31 vs 0.28). A tree cannot subtract two columns by itself, so we hand it the
  differences and let the ranking keep the useful ones.

All candidates together (1,102 features) do not fit in memory with all the training data, so the notebook
works in two stages:
1. **Rank:** train a quick model per target on 800 sequences with every candidate, and measure how much
   each feature helped ("gain"). A feature is kept if **either** target ranks it highly, so features that
   only `t1` needs are not pushed out by `t0`. Keep the best 700. This is **feature selection**; it uses
   training data only (plus the early-stopping sequences to decide when to stop).
2. **Train:** build those 700 features for **all** training sequences and train the two LightGBM models
   with the same settings as v3 and v4.

Then it scores the new model against v4 **on the same sequences**, with a bootstrap range for the gain.

**Random seed:** `SEED` changes only the randomness of the final training (which rows and features each
tree sees). The ranking stage always uses seed 42, so every seed trains on the same 700 features. We run two
seeds because averaging two models' predictions cancels part of each one's random error.

**Before running:** *Add Input* → the dataset with **v4's** model files (`iml-v4-models`, for the comparison)
and the competition data. Attach no other model files. Internet ON, Accelerator None. Takes about 3 hours.

**Constrained-rules check:** LightGBM (gradient boosting) + hand-crafted causal features + feature selection,
train/validation data only. No external data.
"""),
    code("""
import os, glob, json, time, gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
print("lightgbm", lgb.__version__, "| CPUs:", os.cpu_count())

def find_file(filename):
    hits = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if hits: return hits[0]
    if os.path.exists(filename): return filename
    raise FileNotFoundError(filename)

def find_optional(filename):
    try:
        return find_file(filename)
    except FileNotFoundError:
        return None

TRAIN_PATH = find_file("train.parquet")
VAL_PATH = find_file("validation.parquet")
BASE_PATHS = [find_optional("model_t0.txt"), find_optional("model_t1.txt")]   # the model we compare against
print(TRAIN_PATH, VAL_PATH, BASE_PATHS)
"""),
    md("## 1. Our code files (written to the working directory, then imported)"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from metric import weighted_pearson
from features import FEATURE_NAMES, feature_names, group_names, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import PredictionModel, load_booster
from postproc import sums2, score_sums, report_gain

# The attached model, loaded now (before this notebook writes its own model files), for the comparison at the end.
# It can be any of our LightGBM versions: its feature list is read from the files.
base, BASE = None, "attached model"
if all(BASE_PATHS):
    base = [load_booster(p) for p in BASE_PATHS]
    base_names = [b.feature_name() for b in base]
    if all(n == list(FEATURE_NAMES) for n in base_names): BASE = "v3"
    elif all(len(n) == 640 for n in base_names): BASE = "v4"
print("model for the comparison:", f"found ({BASE}: {len(base_names[0])} / {len(base_names[1])} features)" if base
      else "NOT found (attach the dataset with the model files to get the comparison)")
"""),
    md("""
## 2. Settings
- `ADD_GROUPS`: the new feature groups offered to the model on top of v4's 640 features (`V4_NAMES`).
- `N_KEEP`: how many features survive the ranking (700 features x 5.16M rows x 4 bytes = 14.5 GB).
- `N_RANK_SEQ`: sequences used for the quick ranking model. `RANK_SEED` is fixed, see the top of the notebook.
- The rest is as in v3 and v4: all training sequences, every 20th row, the same LightGBM settings.
"""),
    code("""
RUN_NAME = "v6"                # used in the printed lines and in model_info.json
SEED = 42                      # randomness of the FINAL training only
RANK_SEED = 42                 # the ranking stage: the same for every SEED, so every seed gets the same features
ADD_GROUPS = ("vpair",)
N_KEEP = 700
V4_NAMES = ["i0_p0", "i0_p1", "i0_p3", "i0_p6", "i0_p7", "i0_p8", "i0_p9", "i0_p10", "i0_p11", "i0_p12", "i0_p13", "i0_p14", "i0_p15", "i0_p16", "i0_p17", "i0_p19", "i0_p20", "i0_p21", "i0_v0", "i0_v1", "i0_v2", "i0_v3", "i0_v4", "i0_v5", "i0_v6", "i0_v7", "i0_v8", "i0_v9", "i0_v10", "i0_v11", "i0_v12", "i0_v13", "i0_v14", "i0_v15", "i0_v16", "i0_v17", "i0_v18", "i0_v19", "i0_v20", "i0_v21", "i0_dp0", "i0_dp1", "i0_dp3", "i0_dv1", "i1_p5", "i1_v0", "i1_v1", "i1_v2", "i1_v3", "i1_v4", "i1_v5", "i1_v7", "i1_v9", "i1_v11", "i1_v12", "i1_v13", "i1_v14", "i1_v15", "i1_v16", "i1_v17", "i1_v18", "i1_v19", "i1_dv1", "a0", "a2", "a3", "a5", "a6", "a7", "i0_p1_ema10", "i0_p2_ema10", "i0_p3_ema10", "i0_p4_ema10", "i0_p5_ema10", "i0_p7_ema10", "i0_p17_ema10", "i0_p20_ema10", "i0_v0_ema10", "i0_v1_ema10", "i0_v2_ema10", "i0_v3_ema10", "i0_v4_ema10", "i0_v5_ema10", "i0_v6_ema10", "i0_v7_ema10", "i0_v8_ema10", "i0_v9_ema10", "i0_v10_ema10", "i0_v11_ema10", "i0_v12_ema10", "i0_v13_ema10", "i0_v15_ema10", "i0_v16_ema10", "i0_v17_ema10", "i0_v18_ema10", "i0_v19_ema10", "i0_v20_ema10", "i0_v21_ema10", "i0_dp0_ema10", "i0_dp2_ema10", "i0_dp3_ema10", "i0_dv1_ema10", "i0_dv2_ema10", "i1_p5_ema10", "i1_p12_ema10", "i1_p17_ema10", "i1_v0_ema10", "i1_v1_ema10", "i1_v2_ema10", "i1_v3_ema10", "i1_v4_ema10", "i1_v5_ema10", "i1_v6_ema10", "i1_v7_ema10", "i1_v8_ema10", "i1_v9_ema10", "i1_v13_ema10", "i1_v14_ema10", "i1_v15_ema10", "i1_v17_ema10", "i1_v18_ema10", "i1_v19_ema10", "i1_v20_ema10", "i1_v21_ema10", "i1_dp2_ema10", "i1_dv1_ema10", "i1_dv2_ema10", "a0_ema10", "a5_ema10", "a6_ema10", "a7_ema10", "i0_p1_ema100", "i0_p2_ema100", "i0_p3_ema100", "i0_p4_ema100", "i0_p5_ema100", "i0_p6_ema100", "i0_p7_ema100", "i0_p9_ema100", "i0_p10_ema100", "i0_p11_ema100", "i0_p12_ema100", "i0_p13_ema100", "i0_p17_ema100", "i0_p18_ema100", "i0_p19_ema100", "i0_p20_ema100", "i0_v0_ema100", "i0_v1_ema100", "i0_v2_ema100", "i0_v3_ema100", "i0_v4_ema100", "i0_v5_ema100", "i0_v6_ema100", "i0_v7_ema100", "i0_v8_ema100", "i0_v9_ema100", "i0_v10_ema100", "i0_v11_ema100", "i0_v12_ema100", "i0_v13_ema100", "i0_v14_ema100", "i0_v15_ema100", "i0_v16_ema100", "i0_v17_ema100", "i0_v18_ema100", "i0_v19_ema100", "i0_v20_ema100", "i0_v21_ema100", "i0_dp0_ema100", "i0_dp1_ema100", "i0_dp2_ema100", "i0_dp3_ema100", "i0_dv1_ema100", "i0_dv2_ema100", "i1_p5_ema100", "i1_p12_ema100", "i1_v0_ema100", "i1_v1_ema100", "i1_v2_ema100", "i1_v3_ema100", "i1_v4_ema100", "i1_v5_ema100", "i1_v7_ema100", "i1_v8_ema100", "i1_v9_ema100", "i1_v10_ema100", "i1_v11_ema100", "i1_v12_ema100", "i1_v13_ema100", "i1_v14_ema100", "i1_v15_ema100", "i1_v16_ema100", "i1_v17_ema100", "i1_v18_ema100", "i1_v19_ema100", "i1_v20_ema100", "i1_v21_ema100", "i1_dp0_ema100", "i1_dp1_ema100", "i1_dp2_ema100", "i1_dv1_ema100", "i1_dv2_ema100", "a0_ema100", "a2_ema100", "a5_ema100", "a6_ema100", "a7_ema100", "i0_p1_ema1000", "i0_p2_ema1000", "i0_p3_ema1000", "i0_p4_ema1000", "i0_p5_ema1000", "i0_p6_ema1000", "i0_p7_ema1000", "i0_p8_ema1000", "i0_p9_ema1000", "i0_p10_ema1000", "i0_p11_ema1000", "i0_p12_ema1000", "i0_p13_ema1000", "i0_p14_ema1000", "i0_p15_ema1000", "i0_p17_ema1000", "i0_p18_ema1000", "i0_p19_ema1000", "i0_p20_ema1000", "i0_p21_ema1000", "i0_v0_ema1000", "i0_v1_ema1000", "i0_v2_ema1000", "i0_v3_ema1000", "i0_v4_ema1000", "i0_v5_ema1000", "i0_v6_ema1000", "i0_v7_ema1000", "i0_v8_ema1000", "i0_v9_ema1000", "i0_v10_ema1000", "i0_v11_ema1000", "i0_v12_ema1000", "i0_v13_ema1000", "i0_v14_ema1000", "i0_v15_ema1000", "i0_v16_ema1000", "i0_v17_ema1000", "i0_v18_ema1000", "i0_v19_ema1000", "i0_v20_ema1000", "i0_v21_ema1000", "i0_dp0_ema1000", "i0_dp1_ema1000", "i0_dp2_ema1000", "i0_dp3_ema1000", "i0_dv0_ema1000", "i0_dv1_ema1000", "i0_dv2_ema1000", "i0_dv3_ema1000", "i1_p2_ema1000", "i1_p3_ema1000", "i1_p4_ema1000", "i1_p9_ema1000", "i1_p11_ema1000", "i1_p12_ema1000", "i1_p15_ema1000", "i1_p17_ema1000", "i1_p18_ema1000", "i1_v0_ema1000", "i1_v1_ema1000", "i1_v2_ema1000", "i1_v3_ema1000", "i1_v4_ema1000", "i1_v5_ema1000", "i1_v6_ema1000", "i1_v7_ema1000", "i1_v8_ema1000", "i1_v9_ema1000", "i1_v10_ema1000", "i1_v11_ema1000", "i1_v12_ema1000", "i1_v13_ema1000", "i1_v14_ema1000", "i1_v15_ema1000", "i1_v16_ema1000", "i1_v17_ema1000", "i1_v18_ema1000", "i1_v19_ema1000", "i1_v20_ema1000", "i1_v21_ema1000", "i1_dp0_ema1000", "i1_dp1_ema1000", "i1_dp2_ema1000", "i1_dp3_ema1000", "i1_dv0_ema1000", "i1_dv1_ema1000", "i1_dv2_ema1000", "i1_dv3_ema1000", "a0_ema1000", "a1_ema1000", "a2_ema1000", "a3_ema1000", "a4_ema1000", "a5_ema1000", "a6_ema1000", "a7_ema1000", "step", "i0_p5_dev10", "i0_p9_dev10", "i0_p11_dev10", "i0_p12_dev10", "i0_p17_dev10", "i0_v0_dev10", "i0_v4_dev10", "i0_v5_dev10", "i0_v6_dev10", "i0_v9_dev10", "i0_v13_dev10", "i0_v15_dev10", "i0_v19_dev10", "i0_v20_dev10", "i0_v21_dev10", "a3_dev10", "a6_dev10", "i0_p0_dev100", "i0_p11_dev100", "i0_p14_dev100", "i0_p17_dev100", "i0_v0_dev100", "i0_v2_dev100", "i0_v4_dev100", "i0_v5_dev100", "i0_v6_dev100", "i0_v9_dev100", "i0_v13_dev100", "i0_v15_dev100", "i0_v17_dev100", "i0_v18_dev100", "i0_v19_dev100", "i0_v20_dev100", "i0_v21_dev100", "a6_dev100", "i0_p3_dev1000", "i0_p4_dev1000", "i0_p8_dev1000", "i0_p9_dev1000", "i0_p11_dev1000", "i0_p12_dev1000", "i0_p13_dev1000", "i0_p14_dev1000", "i0_p17_dev1000", "i0_p18_dev1000", "i0_p20_dev1000", "i0_p21_dev1000", "i0_v0_dev1000", "i0_v1_dev1000", "i0_v2_dev1000", "i0_v3_dev1000", "i0_v4_dev1000", "i0_v5_dev1000", "i0_v6_dev1000", "i0_v7_dev1000", "i0_v8_dev1000", "i0_v9_dev1000", "i0_v11_dev1000", "i0_v12_dev1000", "i0_v13_dev1000", "i0_v15_dev1000", "i0_v17_dev1000", "i0_v18_dev1000", "i0_v19_dev1000", "i0_v20_dev1000", "i0_v21_dev1000", "i0_dp0_dev1000", "i0_dp1_dev1000", "i0_dp3_dev1000", "i0_dv0_dev1000", "i0_dv1_dev1000", "i0_dv2_dev1000", "i0_dv3_dev1000", "i1_p14_dev1000", "i1_p17_dev1000", "i1_v0_dev1000", "i1_v9_dev1000", "i1_dv1_dev1000", "a2_dev1000", "a6_dev1000", "a7_dev1000", "i0_p8_tr10_100", "i0_p17_tr10_100", "i0_v0_tr10_100", "i0_v4_tr10_100", "i0_v6_tr10_100", "i0_v9_tr10_100", "i0_v13_tr10_100", "i0_v15_tr10_100", "i0_v17_tr10_100", "i0_v19_tr10_100", "i0_v20_tr10_100", "i0_dv2_tr10_100", "i0_p4_tr100_1000", "i0_p5_tr100_1000", "i0_p8_tr100_1000", "i0_p9_tr100_1000", "i0_p17_tr100_1000", "i0_v0_tr100_1000", "i0_v1_tr100_1000", "i0_v2_tr100_1000", "i0_v3_tr100_1000", "i0_v4_tr100_1000", "i0_v5_tr100_1000", "i0_v7_tr100_1000", "i0_v8_tr100_1000", "i0_v9_tr100_1000", "i0_v11_tr100_1000", "i0_v12_tr100_1000", "i0_v13_tr100_1000", "i0_v14_tr100_1000", "i0_v15_tr100_1000", "i0_v16_tr100_1000", "i0_v17_tr100_1000", "i0_v18_tr100_1000", "i0_v19_tr100_1000", "i0_v20_tr100_1000", "i0_v21_tr100_1000", "i0_dp0_tr100_1000", "i0_dp2_tr100_1000", "i0_dv0_tr100_1000", "i0_dv1_tr100_1000", "i0_dv2_tr100_1000", "i0_dv3_tr100_1000", "i1_p13_tr100_1000", "i1_v0_tr100_1000", "i1_v3_tr100_1000", "i1_v4_tr100_1000", "i1_v8_tr100_1000", "i1_v11_tr100_1000", "i1_v12_tr100_1000", "i1_v16_tr100_1000", "i1_v17_tr100_1000", "i1_v18_tr100_1000", "i1_dp2_tr100_1000", "i1_dp3_tr100_1000", "i1_dv1_tr100_1000", "i1_dv2_tr100_1000", "a6_tr100_1000", "i0_p0_ema3", "i0_p1_ema3", "i0_p2_ema3", "i0_p3_ema3", "i0_p4_ema3", "i0_p5_ema3", "i0_p7_ema3", "i0_p9_ema3", "i0_p11_ema3", "i0_p12_ema3", "i0_p13_ema3", "i0_p16_ema3", "i0_p17_ema3", "i0_p19_ema3", "i0_p20_ema3", "i0_p21_ema3", "i0_v0_ema3", "i0_v1_ema3", "i0_v2_ema3", "i0_v3_ema3", "i0_v4_ema3", "i0_v5_ema3", "i0_v6_ema3", "i0_v7_ema3", "i0_v8_ema3", "i0_v9_ema3", "i0_v10_ema3", "i0_v11_ema3", "i0_v12_ema3", "i0_v13_ema3", "i0_v14_ema3", "i0_v15_ema3", "i0_v16_ema3", "i0_v17_ema3", "i0_v18_ema3", "i0_v19_ema3", "i0_v20_ema3", "i0_v21_ema3", "i0_dp0_ema3", "i0_dp1_ema3", "i0_dp2_ema3", "i0_dv0_ema3", "i0_dv1_ema3", "i0_dv2_ema3", "i1_p5_ema3", "i1_p7_ema3", "i1_p9_ema3", "i1_p17_ema3", "i1_v0_ema3", "i1_v2_ema3", "i1_v3_ema3", "i1_v4_ema3", "i1_v5_ema3", "i1_v6_ema3", "i1_v7_ema3", "i1_v9_ema3", "i1_v11_ema3", "i1_v13_ema3", "i1_v17_ema3", "i1_v18_ema3", "i1_v19_ema3", "i1_v21_ema3", "i1_dp2_ema3", "i1_dv1_ema3", "i1_dv2_ema3", "a0_ema3", "a2_ema3", "a3_ema3", "a5_ema3", "a6_ema3", "a7_ema3", "i0_p0_ema30", "i0_p1_ema30", "i0_p2_ema30", "i0_p3_ema30", "i0_p4_ema30", "i0_p5_ema30", "i0_p7_ema30", "i0_p9_ema30", "i0_p11_ema30", "i0_p17_ema30", "i0_p18_ema30", "i0_p20_ema30", "i0_v0_ema30", "i0_v1_ema30", "i0_v2_ema30", "i0_v3_ema30", "i0_v4_ema30", "i0_v5_ema30", "i0_v6_ema30", "i0_v7_ema30", "i0_v8_ema30", "i0_v9_ema30", "i0_v10_ema30", "i0_v11_ema30", "i0_v12_ema30", "i0_v13_ema30", "i0_v14_ema30", "i0_v15_ema30", "i0_v16_ema30", "i0_v17_ema30", "i0_v18_ema30", "i0_v19_ema30", "i0_v20_ema30", "i0_v21_ema30", "i0_dp0_ema30", "i0_dp1_ema30", "i0_dp2_ema30", "i0_dv1_ema30", "i0_dv2_ema30", "i1_p5_ema30", "i1_p12_ema30", "i1_p17_ema30", "i1_v1_ema30", "i1_v2_ema30", "i1_v3_ema30", "i1_v4_ema30", "i1_v5_ema30", "i1_v6_ema30", "i1_v7_ema30", "i1_v8_ema30", "i1_v9_ema30", "i1_v10_ema30", "i1_v11_ema30", "i1_v14_ema30", "i1_v15_ema30", "i1_v17_ema30", "i1_v19_ema30", "i1_v20_ema30", "i1_v21_ema30", "i1_dp0_ema30", "i1_dp1_ema30", "i1_dp2_ema30", "i1_dv1_ema30", "i1_dv2_ema30", "a0_ema30", "a5_ema30", "a6_ema30", "a7_ema30", "i0_p5_dev3", "i0_p8_dev3", "i0_p12_dev3", "i0_p17_dev3", "i0_v0_dev3", "i0_v3_dev3", "i0_v4_dev3", "i0_v5_dev3", "i0_v9_dev3", "i0_v13_dev3", "i0_v14_dev3", "i0_v15_dev3", "i0_v16_dev3", "i0_v19_dev3", "i0_v20_dev3", "i0_v21_dev3", "i0_dv0_dev3", "i1_p8_dev3", "i1_p12_dev3", "a3_dev3", "a6_dev3", "i0_p1_dev30", "i0_p5_dev30", "i0_p17_dev30", "i0_p18_dev30", "i0_v0_dev30", "i0_v2_dev30", "i0_v4_dev30", "i0_v5_dev30", "i0_v6_dev30", "i0_v9_dev30", "i0_v13_dev30", "i0_v15_dev30", "i0_v17_dev30", "i0_v19_dev30", "i0_v21_dev30", "i0_pbid", "i0_pask", "i0_pask_minus_pbid", "i0_vbid", "i0_vask", "i0_vbid_minus_vask", "i1_vbid", "i1_vbid_minus_vask", "i0_pask_ema100", "i0_vbid_ema100", "i0_vask_ema100", "i0_vbid_minus_vask_ema100", "i1_pask_ema100", "i1_pask_minus_pbid_ema100", "i1_vbid_ema100", "i1_vask_ema100", "i1_vbid_minus_vask_ema100", "i0_pask_dev100", "i0_pask_minus_pbid_dev100", "i1_pask_dev100"]   # v4's 640 selected features
N_RANK_SEQ, RANK_STRIDE, RANK_ES_STRIDE = 800, 20, 8
RANK_TREES, RANK_PATIENCE = 400, 40
N_TRAIN_SEQ, TRAIN_STRIDE = 5190, 20
N_ES_SEQ, ES_STRIDE = 100, 4
N_REPORT_SEQ, REPORT_STRIDE = 200, 2
N_LOCKED_SEQ = 450          # validation sequences 300-749
MAX_TREES = 550             # per model. Inference time grows with the number of trees

PARAMS = dict(
    objective="regression",     # predict a number, minimise squared error
    learning_rate=0.07,         # how big each new tree's correction is
    num_leaves=63,              # tree complexity
    min_data_in_leaf=1000,      # each leaf needs many rows -> less overfitting
    feature_fraction=0.5,       # each tree sees a random half of the features
    bagging_fraction=0.7, bagging_freq=1,  # each tree sees a random 70% of rows
    lambda_l2=10.0,             # shrink leaf values -> less overfitting
    metric="None",              # we use our own metric (weighted Pearson) below
    verbose=-1, seed=SEED, num_threads=os.cpu_count(),
)

rng = np.random.default_rng(SEED)
n_train_groups = pq.ParquetFile(TRAIN_PATH).num_row_groups
train_groups = np.sort(rng.choice(n_train_groups, min(N_TRAIN_SEQ, n_train_groups), replace=False))
rank_groups = np.sort(np.random.default_rng(RANK_SEED).choice(n_train_groups, min(N_RANK_SEQ, n_train_groups), replace=False))
es_groups = np.arange(0, N_ES_SEQ)
report_groups = np.arange(N_ES_SEQ, N_ES_SEQ + N_REPORT_SEQ)
locked_groups = np.arange(N_ES_SEQ + N_REPORT_SEQ, N_ES_SEQ + N_REPORT_SEQ + N_LOCKED_SEQ)
print("train row groups:", n_train_groups, "| using", len(train_groups), "| ranking on", len(rank_groups))

def feval_wp(preds, data):
    return "wpearson", weighted_pearson(data.get_label(), preds), True   # True = higher is better
"""),
    md("""
## 3. Stage 1: rank the candidate features on a quick model, keep the best `N_KEEP`
Gain = how much the splits on a feature improved the fit. Each target's quick model ranks the candidates by
gain (rank 0 = most useful). A feature's final rank is its **better** rank of the two, so a feature that only
one target needs still gets in.
"""),
    code("""
CAND_NAMES = list(V4_NAMES) + [n for g in ADD_GROUPS for n in group_names(g)]
c_groups, c_idx = plan_features(CAND_NAMES)
t = time.time()
X_r, Y_r, _ = load_feature_rows(TRAIN_PATH, rank_groups, row_stride=RANK_STRIDE,
                                builder=lambda X: build_selected(X, c_groups, c_idx))
X_e, Y_e, _ = load_feature_rows(VAL_PATH, es_groups, row_stride=RANK_ES_STRIDE, verbose_every=0,
                                builder=lambda X: build_selected(X, c_groups, c_idx))
print("ranking data:", X_r.shape, f"{X_r.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")

RANK_PARAMS = dict(PARAMS, learning_rate=0.1, seed=RANK_SEED)
share = np.zeros((2, len(CAND_NAMES)))            # each feature's share of the gain, per target
for k in range(2):
    y, ye = np.ascontiguousarray(np.clip(Y_r[:, k], -2, 2)), np.ascontiguousarray(np.clip(Y_e[:, k], -2, 2))
    d = lgb.Dataset(X_r, y, weight=np.abs(y), params=RANK_PARAMS)
    de = lgb.Dataset(X_e, ye, weight=np.abs(ye), reference=d, params=RANK_PARAMS)
    b = lgb.train(RANK_PARAMS, d, RANK_TREES, valid_sets=[de], valid_names=["es"], feval=feval_wp,
                  callbacks=[lgb.early_stopping(RANK_PATIENCE, verbose=False)])
    g = b.feature_importance("gain", iteration=b.best_iteration)
    share[k] = g / g.sum()
    print(f"ranking model t{k}: {b.best_iteration} trees, early-stop WP {b.best_score['es']['wpearson']:.4f}, {time.time()-t:.0f}s total")
del X_r, X_e, d, de; gc.collect()

rank = np.argsort(np.argsort(-share, axis=1, kind="stable"), axis=1, kind="stable")   # per target: 0 = most useful
best_rank = rank.min(0)                                   # the better of a feature's two ranks
gain = share.mean(0)
order = np.lexsort((-gain, best_rank))                    # by best rank; ties broken by the average gain
keep = np.sort(order[:N_KEEP])
SEL_NAMES = [CAND_NAMES[i] for i in keep]
json.dump(SEL_NAMES, open("selected_features.json", "w"))
kept = set(SEL_NAMES)
print(f"kept {len(SEL_NAMES)} of {len(CAND_NAMES)} candidates = {share[0][keep].sum():.3f} of t0's gain, {share[1][keep].sum():.3f} of t1's gain")
print(f"   from v4's 640: {sum(n in kept for n in V4_NAMES)} kept")
for g in ADD_GROUPS:
    names_g = group_names(g)
    pos_g = [CAND_NAMES.index(n) for n in names_g]
    print(f"   from {g}: {sum(n in kept for n in names_g)} of {len(names_g)} kept | share of the gain: t0 {share[0][pos_g].sum():.3f}, t1 {share[1][pos_g].sum():.3f}")
for k in range(2):
    top = np.argsort(-share[k])[:12]
    print(f"   top 12 for t{k}:", ", ".join(f"{CAND_NAMES[i]} ({share[k][i]:.3f})" for i in top))
"""),
    md("## 4. Stage 2: build the selected features for ALL training sequences"),
    code("""
s_groups, s_idx = plan_features(SEL_NAMES)
builder = lambda X: build_selected(X, s_groups, s_idx)
print("feature groups computed:", s_groups, "| features:", len(SEL_NAMES))
t = time.time()
X_tr, Y_tr, S_tr = load_feature_rows(TRAIN_PATH, train_groups, row_stride=TRAIN_STRIDE, builder=builder)
print("train:", X_tr.shape, f"{X_tr.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
X_es, Y_es, _ = load_feature_rows(VAL_PATH, es_groups, row_stride=ES_STRIDE, builder=builder)
print("early-stop:", X_es.shape, f"{time.time()-t:.0f}s total")
"""),
    md("""
## 5. Train one LightGBM per target
`weight = |target|` makes the model care most about rows the metric cares most about. Training stops when
the early-stopping score has not improved for 100 trees. The data is binned once and reused for both targets.
"""),
    code("""
y_tr = [np.ascontiguousarray(np.clip(Y_tr[:, k], -2, 2)) for k in range(2)]
y_es = [np.ascontiguousarray(np.clip(Y_es[:, k], -2, 2)) for k in range(2)]
t = time.time()
d_tr = lgb.Dataset(X_tr, y_tr[0], weight=np.abs(y_tr[0]), feature_name=SEL_NAMES, params=PARAMS).construct()
d_es = lgb.Dataset(X_es, y_es[0], weight=np.abs(y_es[0]), reference=d_tr, params=PARAMS).construct()
del X_tr, X_es; gc.collect()
print(f"binned the data in {time.time()-t:.0f}s")

boosters = []
for t_idx, name in enumerate(["t0", "t1"]):
    d_tr.set_label(y_tr[t_idx]); d_tr.set_weight(np.abs(y_tr[t_idx]))
    d_es.set_label(y_es[t_idx]); d_es.set_weight(np.abs(y_es[t_idx]))
    t = time.time()
    b = lgb.train(PARAMS, d_tr, num_boost_round=MAX_TREES, valid_sets=[d_es], valid_names=["es"],
                  feval=feval_wp,
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(50)])
    print(f"{name}: best #trees = {b.best_iteration}, {time.time()-t:.0f}s")
    boosters.append(b)
del d_tr, d_es; gc.collect()
"""),
    md("""
## 6. Honest scores, next to the attached model (v4) on the same sequences
- **REP** = validation sequences 100-299 (the score we reported for every version).
- **LOCKED** = validation sequences 300-749.

`gain` lines show this run minus the attached model with the bootstrap range; a range entirely above 0 means
the gain is real. Remember the seed probe: two runs that differ only in the seed can differ by about 0.003.
"""),
    code("""
# One feature build per sequence serves every model: this run's features first, then the ones only the
# comparison model needs.
UNION, seen = list(SEL_NAMES), set(SEL_NAMES)
for names in (base_names if base else []):
    for n in names:
        if n not in seen: UNION.append(n); seen.add(n)
u_groups, u_idx = plan_features(UNION)
u_pos = {n: i for i, n in enumerate(UNION)}
base_cols = [np.array([u_pos[n] for n in names]) for names in base_names] if base else None
n4 = len(SEL_NAMES)

def evaluate(groups, stride):
    Y, P4, P3 = [], [], []
    for s_ix, step, need, X, Yt in iter_sequences(VAL_PATH, groups):
        keep_rows = need & (step % stride == 0)
        F = build_selected(X, u_groups, u_idx)[keep_rows]
        Y.append(Yt[keep_rows])
        P4.append(np.column_stack([b.predict(F[:, :n4], num_iteration=b.best_iteration) for b in boosters]))
        if base:
            P3.append(np.column_stack([b.predict(F[:, c]) for b, c in zip(base, base_cols)]))
    Y = np.stack(Y)
    return sums2(Y, np.stack(P4)), (sums2(Y, np.stack(P3)) if base else None)

t = time.time()
S4_rep, S3_rep = evaluate(report_groups, REPORT_STRIDE)
s, r0, r1 = score_sums(S4_rep)
print(f"VALIDATION WP = {s:.4f}   (t0 = {r0:.4f}, t1 = {r1:.4f})   [sequences 100-299, {time.time()-t:.0f}s]")
print("v1 on these same sequences:  0.3739 (t0 0.3715, t1 0.3763) -> public LB 0.3668")
print("v2 on these same sequences:  0.4158 (t0 0.4075, t1 0.4240) -> public LB 0.4162")
print("v3 on these same sequences:  0.4292 (t0 0.4277, t1 0.4308) -> public LB 0.4271")
print("v4 on these same sequences:  0.4334 (t0 0.4282, t1 0.4385)   (seed 42; the same model with seed 7: 0.4295)")
print("reference GRU on public test: 0.421 (t0 0.393, t1 0.449)")
idx_rep = np.arange(len(report_groups))
if base:
    print(BASE + " recomputed here: WP %.4f (t0 %.4f, t1 %.4f)" % score_sums(S3_rep))
    report_gain(f"REP (100-299): {RUN_NAME} vs {BASE}", S4_rep, S3_rep, idx_rep)

t = time.time()
S4_lock, S3_lock = evaluate(locked_groups, REPORT_STRIDE)
ls, l0, l1 = score_sums(S4_lock)
print(f"LOCKED WP = {ls:.4f}   (t0 = {l0:.4f}, t1 = {l1:.4f})   [sequences 300-749, {time.time()-t:.0f}s]")
locked_base = None
if base:
    locked_base = score_sums(S3_lock)
    print(BASE + " on the locked sequences: WP %.4f (t0 %.4f, t1 %.4f)" % locked_base)
    report_gain(f"LOCKED (300-749): {RUN_NAME} vs {BASE}", S4_lock, S3_lock, np.arange(len(locked_groups)))
    S4_all, S3_all = np.concatenate([S4_rep, S4_lock]), np.concatenate([S3_rep, S3_lock])
    report_gain(f"ALL (100-749): {RUN_NAME} vs {BASE}", S4_all, S3_all, np.arange(len(S4_all)))
"""),
    code("""
# Which features did the models use most? (gain = how much they improved the fit)
for b, name in zip(boosters, ["t0", "t1"]):
    imp = b.feature_importance("gain")
    top = np.argsort(imp)[::-1][:15]
    print(f"--- top features for {name}:")
    for i in top:
        print(f"   {SEL_NAMES[i]:<24} {imp[i] / imp.sum():.3f}")
"""),
    md("## 7. Save models, check size (limit 800 MB)"),
    code("""
for b, name in zip(boosters, ["t0", "t1"]):
    b.save_model(f"model_{name}.txt", num_iteration=b.best_iteration)
size_mb = sum(os.path.getsize(f"model_{n}.txt") for n in ["t0", "t1"]) / 1e6
info = dict(version=RUN_NAME + f"_{len(SEL_NAMES)}f", seed=SEED, val_wp=s, val_t0=r0, val_t1=r1, locked_wp=ls, locked_t0=l0, locked_t1=l1,
            compared_with=BASE if base else None, locked_base=locked_base, size_mb=size_mb, trees=[b.best_iteration for b in boosters],
            n_train_seq=len(train_groups), train_stride=TRAIN_STRIDE, params=PARAMS, n_features=len(SEL_NAMES),
            add_groups=list(ADD_GROUPS), n_rank_seq=len(rank_groups), use_mlp=False, blend_w_lgb=[1.0, 1.0])
json.dump(info, open("model_info.json", "w"), indent=1)
print(f"model size on disk: {size_mb:.1f} MB")
"""),
    md("""
## 8. End-to-end check + speed
Runs the real `PredictionModel` **row by row** (exactly how the submission works) on 2 validation sequences:
- its predictions must equal the batch predictions (proves training features == inference features);
- the time per row tells us if 300 test sequences fit in 60 minutes (we want about 30 min).
"""),
    code("""
pm = PredictionModel("model_t0.txt", "model_t1.txt", info_path="model_info.json")
print(pm.describe())
seqs = list(iter_sequences(VAL_PATH, report_groups[:2]))
n_rows, elapsed, max_diff = 0, 0.0, 0.0
for s_ix, step, need, X, Y in seqs:
    t = time.perf_counter()
    online = [pm.predict(s_ix, bool(need[i]), X[i].astype(np.float32)) for i in range(len(X))]
    elapsed += time.perf_counter() - t; n_rows += len(X)
    online = np.array([p for p in online if p is not None])
    batch = np.clip(np.column_stack([b.predict(builder(X)[need], num_iteration=b.best_iteration)
                                     for b in boosters]), -2, 2)
    max_diff = max(max_diff, np.abs(online - batch).max())
per_row = elapsed / n_rows
proj = per_row * 6_000_000 / 60
print(f"row-by-row vs batch max diff: {max_diff:.2e}  ->  {'OK' if max_diff < 1e-4 else 'MISMATCH!'}")
print(f"{per_row*1e6:.0f} us/row | {per_row*100*1000:.1f} ms per 100 rows | projected {proj:.1f} min for 300 sequences")
if proj > 42: print("NOTE: above our 42-minute line -> we can use fewer trees at inference (trees_used in model_info.json)")
"""),
    md("""
## 9. Next
Download `model_t0.txt`, `model_t1.txt`, `model_info.json` and `selected_features.json` from the Output panel.
Nothing is submitted from here: the blend notebook decides which models go into the final combination.
"""),
]
save(train, "02_train.ipynb")

# ---------------------------------------------------------------- THE SAME RUN WITH ANOTHER SEED
# (The probe notebooks 10/11/12 of 15 Nov were generated from the v4 version of this notebook. They have been run
#  and are kept in notebooks/ as they were; they are no longer regenerated.)
def with_seed(cells, seed, run_name):
    out, done = [], 0
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and 'RUN_NAME = "v6"' in src:
            src = src.replace('RUN_NAME = "v6"', f'RUN_NAME = "{run_name}"').replace("SEED = 42   ", f"SEED = {seed}    ", 1)
            assert f"SEED = {seed} " in src
            c, done = code(src), done + 1
        out.append(c)
    assert done == 1
    return out


save(with_seed(train, 7, "v6s7"), "02_train_seed7.ipynb")

# ---------------------------------------------------------------- SUBMISSION NOTEBOOK
sub = [
    md("""
# Alpha Connectome: Constrained setup, submission notebook
This is based on the competition's **starter notebook**. The loop, the file handling and the final checks are kept exactly,
and only the GRU `PredictionModel` is replaced by ours (features + 2 LightGBM models).

**Before running:** click *Add Input* and attach the output of our training notebook (it holds
`model_t0.txt` and `model_t1.txt`). At the in-class session, set `TEST_FILENAME` / `SAMPLE_SUB_FILENAME` to the full files.
"""),
    code('''
# Kaggle environment pin: onnxruntime==1.23.2 + pyarrow==19.0.1.
# On Kaggle's current image, downgrading pyarrow to 19.0.1 crashes the kernel (Kaggle already loaded a newer
# pyarrow), so we install only onnxruntime and keep Kaggle's built-in pyarrow (our code works with both).
# Run through subprocess so a pip problem (e.g. no internet) prints a warning instead of stopping the run.
import subprocess, sys
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime==1.23.2"])
import pyarrow
print("pip exit code:", r.returncode, "| pyarrow version in use:", pyarrow.__version__)
'''),
    writefile("features.py"),
    writefile("mlp.py"),
    writefile("memory.py"),
    writefile("model.py"),
    code("""
import os, glob, time
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Set to "full_test_features.parquet" at the in-class session, once it replaces the public test set.
TEST_FILENAME = "public_test_features.parquet"
SAMPLE_SUB_FILENAME = "sample_submission.csv"  # becomes sample_submission_full.csv at the in-class session

def find_file(filename):
    candidates = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if candidates:
        return candidates[0]
    for local in (filename, f"./{filename}"):
        if os.path.exists(local):
            return local
    raise FileNotFoundError(f"could not find {filename} under /kaggle/input or locally")

def find_optional(filename):
    try:
        return find_file(filename)
    except FileNotFoundError:
        return None

MODEL_T0_PATH = find_file("model_t0.txt")
MODEL_T1_PATH = find_file("model_t1.txt")
INFO_PATH = find_optional("model_info.json")   # optional settings (fewer trees, blend with the MLP)
MLP_PATH = find_optional("mlp.npz")            # only used if model_info.json says "use_mlp": true
TEST_PATH = find_file(TEST_FILENAME)
SAMPLE_SUB_PATH = find_file(SAMPLE_SUB_FILENAME)
print("models:", MODEL_T0_PATH, MODEL_T1_PATH, "| info:", INFO_PATH, "| mlp:", MLP_PATH)
print("test features:", TEST_PATH)
print("sample submission:", SAMPLE_SUB_PATH)
"""),
    code("""
os.environ.setdefault("OMP_NUM_THREADS", "1")
from features import RAW_COLS
from model import PredictionModel
"""),
    code("""
FEATURE_COLS = None  # filled in from the first row group below

model = PredictionModel(MODEL_T0_PATH, MODEL_T1_PATH, mlp_path=MLP_PATH, info_path=INFO_PATH)
print(model.describe())
pf = pq.ParquetFile(TEST_PATH)

# ---- time governor (safety net for a slow Kaggle machine) ----
# model_info.json may hold {"governor": {"limit_min": 45, "hard_min": 50, "fallback": {...}, "emergency": {...}}}.
# fallback / emergency are cheaper model_infos (same files, fewer trees). At the start of EVERY sequence the governor
# projects the end time from the speed measured so far (Governor in model.py): full model -> fallback when the
# projection passes limit_min, fallback -> emergency when its own projection passes hard_min. Switches happen only
# between two sequences, where the model's memory is reset anyway, so every sequence is still handled row by row.
import json, tempfile
from model import Governor
GOV = (json.load(open(INFO_PATH)).get("governor") if INFO_PATH else None) or {}
tiers = [model]
for key in ("fallback", "emergency"):
    if GOV.get(key) and len(tiers) == (1 if key == "fallback" else 2):
        tier_path = os.path.join(tempfile.mkdtemp(), key + "_info.json")
        json.dump(GOV[key], open(tier_path, "w"))
        tiers.append(PredictionModel(MODEL_T0_PATH, MODEL_T1_PATH, mlp_path=MLP_PATH, info_path=tier_path))
        print(f"governor {key}:", tiers[-1].describe())
if len(tiers) > 1:
    print(f"governor: limit {GOV['limit_min']} min (full -> fallback)"
          + (f", hard {GOV.get('hard_min')} min (fallback -> emergency)" if len(tiers) > 2 else ""))
N_SEQ_TOTAL = len(np.unique(pq.read_table(TEST_PATH, columns=["seq_ix"])["seq_ix"].to_numpy()))
print("sequences in the test file:", N_SEQ_TOTAL)
gov = Governor(N_SEQ_TOTAL, GOV.get("limit_min", 1e9) * 60, (GOV.get("hard_min") or 1e9) * 60,
               decide_after=int(GOV.get("decide_after", 20)), n_tiers=len(tiers))
active, last_seq = model, None

# Warm-up (outside the timed loop): the first rows of a run are slow (the compiled feature code is built on first use,
# LightGBM and numpy warm up). That made the governor overestimate the total by 10-20% and switch when it did not need
# to. So every model tier first predicts 400 made-up rows under a sequence id no test sequence uses; the real loop
# then starts a new sequence, which resets every model's memory. No test row is touched here.
t = time.time()
_fake = np.random.default_rng(0).normal(size=(400, len(RAW_COLS))).astype(np.float32)
# v12: "batch_threads" in model_info.json switches on batched prediction per sequence (features and memory still
# updated row by row; LightGBM / MLP / linear computed once per sequence on that many CPU cores; same numbers).
BATCH = int((json.load(open(INFO_PATH)).get("batch_threads", 0) if INFO_PATH else 0) or 0)
print("prediction mode:", f"batched per sequence on {BATCH} CPU threads" if BATCH else "row by row")
for m_ in tiers:
    if BATCH:
        m_.predict_sequence(-987654321, np.arange(len(_fake)) >= 99, _fake, num_threads=BATCH)
    else:
        for i_ in range(len(_fake)):
            m_.predict(-987654321, i_ >= 99, _fake[i_])
print(f"warm-up done in {time.time() - t:.1f}s (not counted in the governor's timing)")

row_ids, preds_t0, preds_t1 = [], [], []
cur = None                                      # batched mode: (seq_ix, feature parts, need parts, row_id parts)
def flush(c):
    X_ = np.concatenate(c[1]); nd_ = np.concatenate(c[2]); rid_ = np.concatenate(c[3])
    P_ = active.predict_sequence(c[0], nd_, X_, num_threads=BATCH)
    row_ids.extend(rid_[nd_].tolist()); preds_t0.extend(P_[:, 0].tolist()); preds_t1.extend(P_[:, 1].tolist())
t0_start = time.time()
for g in range(pf.metadata.num_row_groups):
    table = pf.read_row_group(g, use_threads=False)
    if FEATURE_COLS is None:
        FEATURE_COLS = [c for c in table.schema.names if c not in ("row_id", "seq_ix", "step_in_seq", "need_prediction")]
        assert FEATURE_COLS == RAW_COLS, "test columns are not in the order our model was trained on!"
    features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLS]).astype(np.float32)
    seq_ix_col = table["seq_ix"].to_numpy()  # per row: never assume one row group == one sequence
    need = table["need_prediction"].to_numpy()
    row_id_col = table["row_id"].to_numpy()
    if BATCH:
        starts = np.r_[0, np.flatnonzero(seq_ix_col[1:] != seq_ix_col[:-1]) + 1, len(table)]
        for a_, b_ in zip(starts[:-1], starts[1:]):           # each run of rows of one sequence, in order
            s_ix = int(seq_ix_col[a_])
            if s_ix != last_seq:                                # a new sequence: finish the previous one first
                if cur is not None:
                    flush(cur)
                n_sw = len(gov.switches)
                new_active = tiers[gov.next_tier(time.time() - t0_start)]
                if len(gov.switches) > n_sw:
                    s_, tier_, proj_ = gov.switches[-1]
                    print(f"  GOVERNOR: projected {proj_/60:.1f} min after {s_} sequences -> the remaining "
                          f"{N_SEQ_TOTAL - s_} sequences use the {('fallback', 'emergency')[tier_ - 1]} model")
                active, last_seq = new_active, s_ix
                cur = (s_ix, [], [], [])
            cur[1].append(features[a_:b_]); cur[2].append(need[a_:b_]); cur[3].append(row_id_col[a_:b_])
        if (g + 1) % 25 == 0:
            elapsed = time.time() - t0_start
            print(f"  {g + 1}/{pf.metadata.num_row_groups} row groups, {elapsed:.0f}s elapsed, "
                  f"~{elapsed / (g + 1) * pf.metadata.num_row_groups:.0f}s projected total")
        continue
    for i in range(len(table)):
        s_ix = int(seq_ix_col[i])
        if s_ix != last_seq:                       # a new sequence starts here
            n_sw = len(gov.switches)
            new_active = tiers[gov.next_tier(time.time() - t0_start)]
            if len(gov.switches) > n_sw:
                s_, tier_, proj_ = gov.switches[-1]
                print(f"  GOVERNOR: projected {proj_/60:.1f} min after {s_} sequences -> the remaining "
                      f"{N_SEQ_TOTAL - s_} sequences use the {('fallback', 'emergency')[tier_ - 1]} model")
            active, last_seq = new_active, s_ix
        pred = active.predict(s_ix, bool(need[i]), features[i])
        if pred is not None:
            row_ids.append(int(row_id_col[i]))
            preds_t0.append(float(pred[0]))
            preds_t1.append(float(pred[1]))
    if (g + 1) % 25 == 0:
        elapsed = time.time() - t0_start
        print(f"  {g + 1}/{pf.metadata.num_row_groups} row groups, {elapsed:.0f}s elapsed, "
              f"~{elapsed / (g + 1) * pf.metadata.num_row_groups:.0f}s projected total")

if BATCH and cur is not None:
    flush(cur)                                  # the last sequence
print(f"done in {time.time() - t0_start:.0f}s, {len(row_ids):,} predictions | governor: {gov.summary()}")
"""),
    code("""
submission = pd.DataFrame({"row_id": row_ids, "pred_t0": preds_t0, "pred_t1": preds_t1})
sample_sub = pd.read_csv(SAMPLE_SUB_PATH)

assert list(submission.columns) == list(sample_sub.columns), "column names/order don't match sample_submission.csv"
assert set(submission["row_id"]) == set(sample_sub["row_id"]), "row_ids don't match sample_submission.csv"
assert len(submission) == len(sample_sub), "wrong number of rows"
assert np.isfinite(submission[["pred_t0", "pred_t1"]].to_numpy()).all(), "NaN or inf in predictions"

submission.to_csv("submission.csv", index=False)
print(submission.shape)
submission.head()
"""),
]
save(sub, "03_submission.ipynb")

# ---------------------------------------------------------------- FULL-SIZE REHEARSAL (timing only, never fitting anything)
_stand_in = code("""
# Build a stand-in for the 25 Nov file: the 75 public test sequences, each used 4 times with new seq_ix and
# row_id values -> 300 sequences and 5,970,300 predictions, exactly the size of full_test_features.parquet.
# This is used ONLY to measure the real time and to check the output format; nothing is fitted on it.
import glob, os, time
import numpy as np, pandas as pd, pyarrow as pa, pyarrow.parquet as pq
src = glob.glob("/kaggle/input/**/public_test_features.parquet", recursive=True)
src = src[0] if src else "public_test_features.parquet"
pf = pq.ParquetFile(src)
writer, next_id, sub_ids = None, 0, []
t = time.time()
for rep in range(4):
    for g in range(pf.num_row_groups):
        tab = pf.read_row_group(g)
        n = len(tab)
        tab = tab.set_column(tab.schema.get_field_index("seq_ix"), "seq_ix",
                             pa.array(tab["seq_ix"].to_numpy() + rep * 10_000_000))
        tab = tab.set_column(tab.schema.get_field_index("row_id"), "row_id", pa.array(np.arange(next_id, next_id + n)))
        need = tab["need_prediction"].to_numpy()
        sub_ids.append(np.arange(next_id, next_id + n)[need]); next_id += n
        if writer is None: writer = pq.ParquetWriter("standin_full_test.parquet", tab.schema)
        writer.write_table(tab)
writer.close()
ids = np.concatenate(sub_ids)
pd.DataFrame({"row_id": ids, "pred_t0": 0.0, "pred_t1": 0.0}).to_csv("standin_sample_submission.csv", index=False)
print(f"stand-in: {next_id:,} rows, {len(ids):,} predictions to make, built in {time.time()-t:.0f}s")
assert len(ids) == 5_970_300, "the stand-in does not have the size of the final test"
REHEARSAL_START = time.time()
""")
rehearsal = [md("""
# Alpha Connectome: Constrained: full-size rehearsal of the 25 Nov run
**Timing only.** The final test has 300 sequences (5,970,300 predictions); the public test has 75. This notebook
builds a stand-in of the final size from the public test (each sequence used 4 times under new ids) and runs
**exactly** the submission notebook on it. It tells us the real time on whatever machine Kaggle gives, and checks
the output format at full size. Nothing is fitted on the test data.

**Before running:** *Add Input* → the competition data and the final model dataset (the same as for
`03_submission`). Internet ON, Accelerator None. Save the log: the line `REHEARSAL TOTAL` is the number we need.
"""), _stand_in]
for c in sub[1:]:
    src_ = "".join(c["source"])
    if 'TEST_FILENAME = "public_test_features.parquet"' in src_:
        src_ = src_.replace('TEST_FILENAME = "public_test_features.parquet"', 'TEST_FILENAME = "standin_full_test.parquet"')
        src_ = src_.replace('SAMPLE_SUB_FILENAME = "sample_submission.csv"', 'SAMPLE_SUB_FILENAME = "standin_sample_submission.csv"')
        c = code(src_)
    rehearsal.append(c)
rehearsal.append(code("""
total = time.time() - REHEARSAL_START
print(f"REHEARSAL TOTAL: {total/60:.1f} min from the start of the model code to submission.csv written "
      f"({len(submission):,} rows) | the 25 Nov window is 60 min")
"""))
save(rehearsal, "15_rehearsal.ipynb")

# ---------------------------------------------------------------- EXPERIMENT NOTEBOOK (v2 feature search)
exp = [
    md("""
# Alpha Connectome: Constrained, v2 feature experiments
**Goal:** find out which new feature groups actually help, before we spend a long run training v2.

**How:**
1. Build one big feature matrix with **every candidate group** (1,460 features), loading the data only once.
2. Train quick LightGBM models (learning rate 0.1) on different **subsets of groups**.
3. Score each subset on the same held-out validation sequences, and print a table.

The groups (all hand-crafted and causal, so allowed in Constrained):
| group | what | why |
|---|---|---|
| v1 | raw + EMA 10/100/1000 + missing flags + step | our current model (public LB 0.367) |
| dev | x − EMA | "is it above or below its normal level?" (trees can't subtract on their own) |
| trend | EMA10 − EMA100, EMA100 − EMA1000 | "is it rising or falling?" |
| long | EMA3000, x − EMA3000 | longer memory (the GRU remembers the whole sequence) |
| vol | EMA of the size of each change | "how jumpy is it right now?" |

We also train v1 on **half the data**, to see how much more data would help.
Run with **CPU**, Internet on. Expect about 1–1.5 hours. Results are saved to `experiments.csv` after every row.
"""),
    code("""
import os, glob, json, time, gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
print("lightgbm", lgb.__version__, "| CPUs:", os.cpu_count())

def find_file(filename):
    c = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if c: return c[0]
    if os.path.exists(filename): return filename
    raise FileNotFoundError(filename)

TRAIN_PATH = find_file("train.parquet")
VAL_PATH = find_file("validation.parquet")
print(TRAIN_PATH, VAL_PATH, sep="\\n")
"""),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("features_exp.py"),
    writefile("data.py"),
    code("""
from metric import score, weighted_pearson
from features_exp import build_vectorized, feature_names, group_columns, ALL_GROUPS, V1_GROUPS
from data import load_feature_rows
NAMES = feature_names(ALL_GROUPS)
print("candidate features:", len(NAMES))
"""),
    md("""
## Settings
Smaller than the real training run (fewer rows, faster learning rate), because here we only need to
**compare** options fairly, not get the best possible model.
"""),
    code("""
SEED = 42
N_TRAIN_SEQ, TRAIN_STRIDE = 600, 20
N_ES_SEQ, ES_STRIDE = 100, 8
N_REPORT_SEQ, REPORT_STRIDE = 150, 8
MAX_TREES, PATIENCE = 1000, 50

PARAMS = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_data_in_leaf=1000,
              feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
              metric="None", verbose=-1, seed=SEED, num_threads=os.cpu_count())

rng = np.random.default_rng(SEED)
train_groups = np.sort(rng.choice(pq.ParquetFile(TRAIN_PATH).num_row_groups, N_TRAIN_SEQ, replace=False))
es_groups = np.arange(0, N_ES_SEQ)
report_groups = np.arange(N_ES_SEQ, N_ES_SEQ + N_REPORT_SEQ)
"""),
    md("## Build the big feature matrix (every candidate group)"),
    code("""
t = time.time()
X_tr, Y_tr, S_tr = load_feature_rows(TRAIN_PATH, train_groups, row_stride=TRAIN_STRIDE, builder=build_vectorized)
print("train:", X_tr.shape, f"{X_tr.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
X_es, Y_es, _ = load_feature_rows(VAL_PATH, es_groups, row_stride=ES_STRIDE, builder=build_vectorized)
X_rep, Y_rep, _ = load_feature_rows(VAL_PATH, report_groups, row_stride=REPORT_STRIDE, builder=build_vectorized)
print("early-stop:", X_es.shape, "| report:", X_rep.shape, f"{time.time()-t:.0f}s total")
"""),
    md("""
## Train and score one option
For each option: pick its feature columns, train one model per target (stopping when the early-stop
score stops improving), then score on the report sequences, which no model ever trained or stopped on.
"""),
    code("""
def feval_wp(preds, data):
    return "wpearson", weighted_pearson(data.get_label(), preds), True

results, kept = [], {}

def run(name, subset, rows=None):
    cols = group_columns(ALL_GROUPS, subset)
    full = len(cols) == X_tr.shape[1]
    pick = lambda X: X if full else np.ascontiguousarray(X[:, cols])
    Xtr = pick(X_tr if rows is None else X_tr[rows]); Ytr = Y_tr if rows is None else Y_tr[rows]
    Xes, Xrep = pick(X_es), pick(X_rep)
    t = time.time(); preds, trees, boosters = [], [], []
    for k in range(2):
        y, ye = np.clip(Ytr[:, k], -2, 2), np.clip(Y_es[:, k], -2, 2)
        dtr = lgb.Dataset(Xtr, y, weight=np.abs(y))
        des = lgb.Dataset(Xes, ye, weight=np.abs(ye), reference=dtr)
        b = lgb.train(PARAMS, dtr, MAX_TREES, valid_sets=[des], valid_names=["es"], feval=feval_wp,
                      callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        preds.append(b.predict(Xrep, num_iteration=b.best_iteration)); trees.append(b.best_iteration); boosters.append(b)
    s, r0, r1 = score(Y_rep, np.column_stack(preds))
    results.append(dict(option=name, n_features=len(cols), n_train_rows=len(Xtr), WP=round(s, 4),
                        t0=round(r0, 4), t1=round(r1, 4), trees=f"{trees[0]}/{trees[1]}", minutes=round((time.time()-t)/60, 1)))
    df = pd.DataFrame(results); base = df.loc[df.option == "v1", "WP"]
    if len(base): df["vs_v1"] = (df.WP - base.iloc[0]).round(4)
    df.to_csv("experiments.csv", index=False)
    print(df.to_string(index=False), "\\n")
    del Xtr, Xes, Xrep; gc.collect()
    return boosters, cols
"""),
    md("## Run the options"),
    code("""
run("v1", V1_GROUPS)
half = np.isin(S_tr, np.unique(S_tr)[: N_TRAIN_SEQ // 2])     # rows from the first half of the training sequences
run("v1, half data", V1_GROUPS, rows=half)
for g in ["dev", "trend", "long", "vol"]:
    run(f"v1+{g}", V1_GROUPS + (g,))
boosters_all, cols_all = run("all", ALL_GROUPS)
"""),
    md("""
## Which groups did the "all" model actually use?
Share of the total gain (how much each group improved the fit), per target.
"""),
    code("""
group_of = np.array([g for g in ALL_GROUPS for _ in feature_names((g,))])
for b, tname in zip(boosters_all, ["t0", "t1"]):
    gain = b.feature_importance("gain"); gain = gain / gain.sum()
    share = pd.Series(gain).groupby(group_of).sum().sort_values(ascending=False)
    print(f"--- {tname}: gain share by group"); print(share.round(3).to_string())
    top = np.argsort(gain)[::-1][:15]
    print("   top features:", ", ".join(f"{NAMES[i]} ({gain[i]:.3f})" for i in top), "\\n")
"""),
    md("""
## What to do with the table
- **vs_v1 > +0.003** for a group → it helps; keep it in v2.
- **v1, half data** much worse than **v1** → more data helps, so train v2 on many more sequences.
- Copy the printed table (or download `experiments.csv`) and send it back.
"""),
]
save(exp, "04_experiments.ipynb")


# ---------------------------------------------------------------- shared first cell of the v4 notebooks
V4_SETUP = """
import os, glob, json, time, gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
print("lightgbm", lgb.__version__, "| CPUs:", os.cpu_count())

def find_file(filename):
    hits = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if hits: return hits[0]
    if os.path.exists(filename): return filename
    raise FileNotFoundError(f"{filename}: not found. Did you attach the dataset with the model files (Add Input)?")
"""

# ---------------------------------------------------------------- POST-PROCESSING NOTEBOOK (v4, lever 1)
post = [
    md("""
# Alpha Connectome: Constrained, v4 step A: free post-processing of v3's predictions
**No training here.** We load the v3 models, predict every scored row of 300 validation sequences, and test
two cheap ideas that cost nothing at inference time:

1. **Smoothing over time.** The targets barely change from one row to the next, but our predictions jitter.
   We replace each prediction with a moving average of the last few predictions of the same sequence
   (causal: only past rows, reset on every new sequence).
2. **Cross-target mixing.** `t0` and `t1` move opposite to each other, so each prediction knows something
   about the other target: `t1' = t1 - b * t0` (and the mirror).

**No overfitting:** every setting (2 spans + 2 mixing numbers) is chosen on validation sequences 0-99 and
then judged on sequences 100-299, which had no say in the choice. Each gain comes with a bootstrap range
(whole sequences re-drawn at random 300 times): if the whole range is above 0, the gain is real.

**Before running:** *Add Input* → the dataset `iml-tabular-models` (it must hold the **v3** model files) and
the competition data. Internet ON, Accelerator None. Takes about 15-20 minutes.
"""),
    code(V4_SETUP + """
VAL_PATH = find_file("validation.parquet")
M0, M1 = find_file("model_t0.txt"), find_file("model_t1.txt")
print(VAL_PATH, M0, M1)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from features import N_FEATURES
from model import load_booster
from postproc import (collect_predictions, pick_spans, pick_mix, report_gain, sums2, score_sums, ema_smooth)

boosters = [load_booster(M0), load_booster(M1)]
assert all(b.num_feature() == N_FEATURES for b in boosters), "these model files are not v3 (600 features)"
print("trees:", [b.num_trees() for b in boosters])
"""),
    md("""
## 2. Predict every scored row of 300 validation sequences
- Sequences 0-99 (`ES`): used to **choose** the settings.
- Sequences 100-299 (`REP`): used to **judge** them (the same sequences as v1/v2/v3's validation score).

We also predict with fewer trees (`TREE_CUTS`), to see how much score we would lose by making the model faster.
"""),
    code("""
N_ES, N_REP = 100, 200
TREE_CUTS = [300, 400]                      # trees per model
SPANS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]  # 1 = no smoothing
BS = [round(-0.4 + 0.05 * i, 2) for i in range(17)]   # -0.4 ... 0.4

predictors = {"full": lambda F: np.column_stack([b.predict(F) for b in boosters])}
for c in TREE_CUTS:
    predictors[f"trees{c}"] = lambda F, c=c: np.column_stack([b.predict(F, num_iteration=c) for b in boosters])

t = time.time()
Y, P = collect_predictions(VAL_PATH, np.arange(N_ES + N_REP), predictors)
ES, REP = np.arange(N_ES), np.arange(N_ES, N_ES + N_REP)
print(f"predicted {Y.shape} in {time.time()-t:.0f}s")

S_base = sums2(Y, P["full"])
print("v3 as it is, ES  (0-99):    WP %.4f (t0 %.4f, t1 %.4f)" % score_sums(S_base[ES]))
print("v3 as it is, REP (100-299): WP %.4f (t0 %.4f, t1 %.4f)   <- v3's validation score was 0.4292 on every 2nd row" % score_sums(S_base[REP]))
"""),
    md("## 3. Smoothing over time"),
    code("""
spans, P_smooth, rows = pick_spans(Y, P["full"], ES, SPANS)
tab = pd.DataFrame(rows)
for k in range(2):   # the score on REP only, for the table
    tab[f"t{k}_rep"] = [score_sums(sums2(Y[REP], ema_smooth(P["full"][REP], s)))[1 + k] for s in SPANS]
print(tab[["span", "t0_es", "t0_rep", "t1_es", "t1_rep"]].round(4).to_string(index=False))
print("chosen on ES -> span for t0:", spans[0], "| span for t1:", spans[1])
S_smooth = sums2(Y, P_smooth)
res_smooth = report_gain("REP: + smoothing", S_smooth, S_base, REP)
"""),
    md("## 4. Cross-target mixing (on top of the smoothing)"),
    code("""
bs, P_mix, rows = pick_mix(Y, P_smooth, ES, BS)
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("chosen on ES -> b for t0:", bs[0], "| b for t1:", bs[1])
S_mix = sums2(Y, P_mix)
res_mix = report_gain("REP: + smoothing + mixing", S_mix, S_base, REP)
report_gain("REP: mixing on top of smoothing", S_mix, S_smooth, REP)
"""),
    md("## 5. How much do fewer trees cost? (with the same smoothing and mixing)"),
    code("""
cut_rows = []
for c in TREE_CUTS:
    Pc = np.stack([ema_smooth(P[f"trees{c}"][..., k], spans[k]) for k in range(2)], axis=-1)
    Pc = np.stack([Pc[..., k] - bs[k] * Pc[..., 1 - k] for k in range(2)], axis=-1)
    s, r0, r1 = report_gain(f"REP: {c} trees per model", sums2(Y, Pc), S_mix, REP)
    cut_rows.append(dict(trees_per_model=c, rep_wp=s, rep_t0=r0, rep_t1=r1))
"""),
    md("## 6. Summary (send this back)"),
    code("""
base = score_sums(S_base[REP])
out = dict(base_rep=base, smooth_spans=spans, smooth_rep=res_smooth, mix_b=bs, mix_rep=res_mix, tree_cuts=cut_rows)
json.dump(out, open("postprocess.json", "w"), indent=1)
print("=== SUMMARY (sequences 100-299, every row) ===")
print("v3 as it is            : %.4f (t0 %.4f, t1 %.4f)" % base)
print("+ smoothing %-10s : %.4f (t0 %.4f, t1 %.4f)" % ((str(spans),) + tuple(res_smooth)))
print("+ mixing    %-10s : %.4f (t0 %.4f, t1 %.4f)" % ((str(bs),) + tuple(res_mix)))
"""),
]
save(post, "05_postprocess.ipynb")

# ---------------------------------------------------------------- MLP NOTEBOOK (v4, lever 2)
mlp_nb = [
    md("""
# Alpha Connectome: Constrained, v4 step B: an MLP to blend with LightGBM
**What an MLP is:** a small neural network made of plain layers: weighted sums of the inputs, each followed by
a simple bend (ReLU). It is on the Constrained allowed list. We train it with **scikit-learn's
`MLPRegressor`** (no PyTorch or other deep-learning framework).

**Why:** a tree looks at one feature at a time; every MLP unit mixes all 600 features. Two different kinds of
model make different mistakes, so their average is usually better than either one alone (an **ensemble**).

**What this notebook does**
1. Builds the same 600 causal features as v3 for all training sequences and standardizes them.
2. Trains one MLP (600 → 256 → 128 → 2 outputs: `t0` and `t1` together), one pass over the data at a time,
   and stops when the score on held-out sequences stops improving (early stopping).
3. Saves it as `mlp.npz` and checks that our numpy forward pass gives the same numbers as scikit-learn.
4. Predicts 300 validation sequences with the MLP and with the v3 LightGBM models, then tests the blend
   `w * LightGBM + (1 - w) * MLP` and smoothing over time.

**No overfitting:** early stopping, blend weights and smoothing spans all use validation sequences 0-99 only;
the result is judged on sequences 100-299, with a bootstrap range for every gain.

**Before running:** *Add Input* → the dataset `iml-tabular-models` (v3 model files) and the competition data.
Internet ON, Accelerator None. Takes about 1.5 hours.
"""),
    code(V4_SETUP + """
import sklearn
from sklearn.neural_network import MLPRegressor
print("scikit-learn", sklearn.__version__)
TRAIN_PATH = find_file("train.parquet")
VAL_PATH = find_file("validation.parquet")
M0, M1 = find_file("model_t0.txt"), find_file("model_t1.txt")
print(TRAIN_PATH, VAL_PATH, M0, M1)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("model.py"),
    writefile("mlp.py"),
    writefile("postproc.py"),
    code("""
from metric import weighted_pearson
from features import N_FEATURES
from data import load_feature_rows, iter_sequences
from model import load_booster
from mlp import Scaler, save_mlp, MLPPredictor
from postproc import (collect_predictions, pick_spans, report_gain, sums2, score_sums, wp_sums, wp_from_sums)
print("number of features:", N_FEATURES)
"""),
    md("""
## 2. Settings
- `HIDDEN`: the sizes of the two hidden layers.
- `ALPHA`: penalty on large weights (L2). Bigger = simpler model = less overfitting.
- `ROWS_PER_EPOCH`: rows shown to the MLP in one pass. They are drawn with probability proportional to
  |target|, which is how we make the MLP care about the same rows the metric cares about
  (rows with target 0 have zero weight in the metric, so they are almost never drawn).
- `PATIENCE`: stop after this many passes without a better score on the early-stopping sequences.
"""),
    code("""
SEED = 42
N_TRAIN_SEQ, TRAIN_STRIDE = 5190, 20
N_ES, ES_STRIDE = 100, 4
N_REP = 200
HIDDEN = (256, 128)
ALPHA = 1e-4
LR, LR_DECAY = 1e-3, 0.85          # step size, multiplied by LR_DECAY after every pass
BATCH = 2048
ROWS_PER_EPOCH = 1_500_000
MAX_EPOCHS, PATIENCE = 30, 4
SPANS = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32]

rng = np.random.default_rng(SEED)
n_train_groups = pq.ParquetFile(TRAIN_PATH).num_row_groups
train_groups = np.sort(rng.choice(n_train_groups, min(N_TRAIN_SEQ, n_train_groups), replace=False))
print("train row groups:", n_train_groups, "| using", len(train_groups))
"""),
    md("## 3. Build features, then standardize them (mean 0, standard deviation 1, capped at ±6)"),
    code("""
t = time.time()
X_tr, Y_tr, _ = load_feature_rows(TRAIN_PATH, train_groups, row_stride=TRAIN_STRIDE)
print("train:", X_tr.shape, f"{X_tr.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
X_es, Y_es, _ = load_feature_rows(VAL_PATH, np.arange(N_ES), row_stride=ES_STRIDE)
print("early-stop:", X_es.shape, f"{time.time()-t:.0f}s total")

# mean and standard deviation of every feature, from the TRAINING rows only (in chunks, to save memory)
CH = 200_000
tot, tot2 = np.zeros(N_FEATURES), np.zeros(N_FEATURES)
for i in range(0, len(X_tr), CH):
    c = X_tr[i:i + CH].astype(np.float64)
    tot += c.sum(0); tot2 += (c * c).sum(0)
mean = tot / len(X_tr)
std = np.sqrt(np.maximum(tot2 / len(X_tr) - mean * mean, 0.0))
scaler = Scaler(mean, std)
for X in (X_tr, X_es):                       # standardize in place (no second copy of the big matrix)
    for i in range(0, len(X), CH):
        scaler.transform(X[i:i + CH], out=X[i:i + CH])
print(f"standardized in {time.time()-t:.0f}s total | features with no variation: {(std <= 1e-6).sum()}")
"""),
    md("""
## 4. Train the MLP, one pass at a time
After every pass we score the early-stopping sequences with the competition metric and keep the best weights.
We also print the score on a sample of **training** rows: if it runs far ahead of the early-stopping score,
the model is memorising the training data (overfitting).
"""),
    code("""
y_tr = np.clip(Y_tr, -2, 2).astype(np.float32)
y_es = np.clip(Y_es, -2, 2)
w = np.abs(y_tr).mean(1).astype(np.float64)          # one weight per row: the average of |t0| and |t1|
p_draw = w / w.sum()
chk = np.sort(rng.choice(len(X_tr), min(300_000, len(X_tr)), replace=False))   # fixed training rows for the gap check

mlp = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", solver="adam", alpha=ALPHA, batch_size=BATCH,
                   learning_rate_init=LR, shuffle=True, random_state=SEED, tol=0.0, n_iter_no_change=10_000)

def wp2(y, p):
    return [weighted_pearson(y[:, k], p[:, k]) for k in range(2)]

best_score, best_weights, bad, log = -1.0, None, 0, []
for ep in range(1, MAX_EPOCHS + 1):
    t = time.time()
    idx = np.sort(rng.choice(len(X_tr), min(ROWS_PER_EPOCH, len(X_tr)), p=p_draw))
    mlp.partial_fit(X_tr[idx], y_tr[idx])
    r_es, r_tr = wp2(y_es, mlp.predict(X_es)), wp2(y_tr[chk], mlp.predict(X_tr[chk]))
    s_es, s_tr = float(np.mean(r_es)), float(np.mean(r_tr))
    log.append(dict(epoch=ep, es=s_es, es_t0=r_es[0], es_t1=r_es[1], train=s_tr))
    star = ""
    if s_es > best_score:
        best_score, bad, star = s_es, 0, " *"
        best_weights = ([c.copy() for c in mlp.coefs_], [c.copy() for c in mlp.intercepts_])
    else:
        bad += 1
    print(f"pass {ep:2d}: early-stop WP {s_es:.4f} (t0 {r_es[0]:.4f}, t1 {r_es[1]:.4f}) | train {s_tr:.4f} "
          f"| gap {s_tr - s_es:+.4f} | {time.time()-t:.0f}s{star}")
    if bad >= PATIENCE:
        print("no improvement for", PATIENCE, "passes -> stop"); break
    try:
        mlp._optimizer.learning_rate_init *= LR_DECAY     # smaller steps as training goes on
    except AttributeError:
        pass
print(f"best early-stop WP {best_score:.4f}")
save_mlp("mlp.npz", scaler, *best_weights)
mlp.coefs_, mlp.intercepts_ = best_weights
print(f"mlp.npz: {os.path.getsize('mlp.npz')/1e6:.2f} MB")
"""),
    md("## 5. Check: our numpy forward pass == scikit-learn (on standardized early-stopping rows)"),
    code("""
mp = MLPPredictor("mlp.npz")
a = mlp.predict(X_es[:50_000])
b = mp._forward(X_es[:50_000].copy())
d = float(np.abs(a - b).max())
print(f"numpy vs scikit-learn max diff: {d:.2e} -> {'OK' if d < 1e-4 else 'MISMATCH!'}")
del X_tr, X_es; gc.collect()

# speed of one row (this is what inference pays per row for the MLP)
x = np.random.default_rng(0).normal(size=N_FEATURES).astype(np.float32)
t = time.perf_counter()
for _ in range(20_000): mp.predict_row(x)
us = (time.perf_counter() - t) / 20_000 * 1e6
print(f"MLP: {us:.0f} us/row -> adds {us * 6_000_000 / 60e6:.1f} min to the full test (300 sequences)")
"""),
    md("""
## 6. MLP vs LightGBM vs the blend, on 300 validation sequences (every scored row)
- `ES` (0-99) chooses the blend weight and the smoothing span, per target.
- `REP` (100-299) judges the result. The baseline is v3's LightGBM as it is.
"""),
    code("""
boosters = [load_booster(M0), load_booster(M1)]
assert all(b.num_feature() == N_FEATURES for b in boosters), "these model files are not v3 (600 features)"
t = time.time()
Y, P = collect_predictions(VAL_PATH, np.arange(N_ES + N_REP),
                           {"lgb": lambda F: np.column_stack([b.predict(F) for b in boosters]), "mlp": mp.predict})
ES, REP = np.arange(N_ES), np.arange(N_ES, N_ES + N_REP)
print(f"predicted {Y.shape} in {time.time()-t:.0f}s")

S_lgb, S_mlp = sums2(Y, P["lgb"]), sums2(Y, P["mlp"])
print("LightGBM v3 alone, REP: WP %.4f (t0 %.4f, t1 %.4f)" % score_sums(S_lgb[REP]))
res_mlp = report_gain("REP: MLP alone", S_mlp, S_lgb, REP)
for k in range(2):
    c = np.corrcoef(P["lgb"][REP][::, ::10, k].ravel(), P["mlp"][REP][::, ::10, k].ravel())[0, 1]
    print(f"  how alike are the two models' t{k} predictions? correlation {c:.3f} (lower = more to gain from blending)")

# blend weight per target, chosen on ES
WS = [round(0.05 * i, 2) for i in range(21)]
ws, rows = [1.0, 1.0], []
for k in range(2):
    best = -9.0
    for wgt in WS:
        r = wp_from_sums(wp_sums(Y[ES][..., k], wgt * P["lgb"][ES][..., k] + (1 - wgt) * P["mlp"][ES][..., k]).sum(0))
        rows.append(dict(target=f"t{k}", w_lgb=wgt, es=r))
        if r > best: best, ws[k] = r, wgt
print(pd.DataFrame(rows).pivot(index="w_lgb", columns="target", values="es").round(4).to_string())
print("chosen on ES -> LightGBM weight for t0:", ws[0], "| for t1:", ws[1])
P_blend = np.stack([ws[k] * P["lgb"][..., k] + (1 - ws[k]) * P["mlp"][..., k] for k in range(2)], axis=-1)
S_blend = sums2(Y, P_blend)
res_blend = report_gain("REP: blend", S_blend, S_lgb, REP)

# smoothing over time, on the blend
spans, P_final, rows = pick_spans(Y, P_blend, ES, SPANS)
print(pd.DataFrame(rows)[["span", "t0_es", "t1_es"]].round(4).to_string(index=False))
print("chosen on ES -> span for t0:", spans[0], "| span for t1:", spans[1])
S_final = sums2(Y, P_final)
res_final = report_gain("REP: blend + smoothing", S_final, S_lgb, REP)
"""),
    md("## 7. Summary (send this back, and download `mlp.npz` + `mlp_info.json`)"),
    code("""
info = dict(version="v4_mlp_256_128", hidden=list(HIDDEN), alpha=ALPHA, lr=LR, lr_decay=LR_DECAY, batch=BATCH,
            rows_per_epoch=ROWS_PER_EPOCH, epochs_run=len(log), best_es=best_score, n_train_seq=len(train_groups),
            train_stride=TRAIN_STRIDE, n_features=N_FEATURES, sklearn=sklearn.__version__, us_per_row=us,
            rep_lgb=score_sums(S_lgb[REP]), rep_mlp=res_mlp, blend_w_lgb=ws, rep_blend=res_blend,
            smooth_spans=spans, rep_final=res_final, log=log)
json.dump(info, open("mlp_info.json", "w"), indent=1)
print("=== SUMMARY (sequences 100-299, every row) ===")
print("LightGBM v3 alone      : %.4f (t0 %.4f, t1 %.4f)" % score_sums(S_lgb[REP]))
print("MLP alone              : %.4f (t0 %.4f, t1 %.4f)" % tuple(res_mlp))
print("blend %-16s : %.4f (t0 %.4f, t1 %.4f)" % ((str(ws),) + tuple(res_blend)))
print("blend + smoothing %-4s : %.4f (t0 %.4f, t1 %.4f)" % ((str(spans),) + tuple(res_final)))
"""),
]
save(mlp_nb, "07_mlp.ipynb")


# ---------------------------------------------------------------- EXPERIMENT NOTEBOOK (v4: features + tree settings)
exp4 = [
    md("""
# Alpha Connectome: Constrained, v4 experiments: new feature groups and tree settings
**Goal:** find out what else helps LightGBM before we build v4. Same idea as the experiments before v2
(an **ablation study**): start from a baseline, change ONE thing, measure.

**Baseline:** v3's 600 features and v3's tree settings, on a smaller training set so each option is quick.

**Part 1, new feature groups** (each added alone on top of the baseline):
| Group | What it is |
|---|---|
| `fast` | moving averages with spans 3 and 30, and value minus each |
| `age` | rows since each column last changed |
| `range` | value minus the highest / lowest value seen so far in the sequence |
| `agg` | per instrument: mean bid price, mean ask price, their difference, same for volumes |
| `xinst` | instrument 0 minus instrument 1, column by column |

**Part 2, tree settings** (baseline features, one setting changed): smaller/bigger trees, smaller/bigger
leaves, fewer features per tree.

**How to read the table:** `gain` is the score minus the baseline's, on 200 validation sequences that no
model trained or stopped on. `[low, high]` is the bootstrap range (whole sequences re-drawn 300 times).
**Only a range that is entirely above 0 counts as a real gain.** `pred_us` = time to predict one row with
these trees (lower = faster inference).

Run with **CPU**, Internet ON. Needs only the competition data. Expect about 1.5-2 hours.
Results are saved to `experiments_v4.csv` after every row.
"""),
    code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet")
VAL_PATH = find_file("validation.parquet")
print(TRAIN_PATH, VAL_PATH)
"""),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("postproc.py"),
    code("""
from metric import weighted_pearson
from features import GROUPS, V4_GROUPS, KEEP_IDX, FEATURE_NAMES, feature_names, group_names, build_vectorized
from data import load_feature_rows
from postproc import sums2, score_sums, bootstrap_gain

# One matrix holds the baseline's 600 columns followed by every new group's columns.
BUILD_GROUPS = GROUPS + V4_GROUPS
n_full = len(feature_names(GROUPS))                                   # 1012 columns before feature selection
n_total = len(feature_names(BUILD_GROUPS))
COLS = np.concatenate([KEEP_IDX, np.arange(n_full, n_total)])         # columns of the full matrix we keep
NAMES = list(FEATURE_NAMES) + feature_names(V4_GROUPS)
N_BASE = len(KEEP_IDX)
GROUP_COLS, pos = {}, N_BASE                                          # where each new group sits in OUR matrix
for g in V4_GROUPS:
    k = len(group_names(g)); GROUP_COLS[g] = np.arange(pos, pos + k); pos += k
assert pos == len(COLS) == len(NAMES)

def builder(X):
    return build_vectorized(X, BUILD_GROUPS)[:, COLS]
print("baseline features:", N_BASE, "| new candidates:", {g: len(c) for g, c in GROUP_COLS.items()})
"""),
    md("""
## Settings
Smaller than a real training run (fewer sequences, bigger learning rate): here we only need to **compare**
options fairly, not to get the best possible model.
"""),
    code("""
SEED = 42
N_TRAIN_SEQ, TRAIN_STRIDE = 1000, 20
N_ES_SEQ, ES_STRIDE = 100, 8
N_REPORT_SEQ, REPORT_STRIDE = 200, 8
MAX_TREES, PATIENCE = 1000, 50

PARAMS = dict(objective="regression", learning_rate=0.1, num_leaves=63, min_data_in_leaf=1000,
              feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0,
              metric="None", verbose=-1, seed=SEED, num_threads=os.cpu_count())

rng = np.random.default_rng(SEED)
n_groups = pq.ParquetFile(TRAIN_PATH).num_row_groups
train_groups = np.sort(rng.choice(n_groups, min(N_TRAIN_SEQ, n_groups), replace=False))
es_groups = np.arange(0, N_ES_SEQ)
report_groups = np.arange(N_ES_SEQ, N_ES_SEQ + N_REPORT_SEQ)
"""),
    md("## Build the feature matrix (baseline + every candidate group), loading the data once"),
    code("""
t = time.time()
X_tr, Y_tr, _ = load_feature_rows(TRAIN_PATH, train_groups, row_stride=TRAIN_STRIDE, builder=builder)
print("train:", X_tr.shape, f"{X_tr.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
X_es, Y_es, _ = load_feature_rows(VAL_PATH, es_groups, row_stride=ES_STRIDE, builder=builder)
X_rep, Y_rep, _ = load_feature_rows(VAL_PATH, report_groups, row_stride=REPORT_STRIDE, builder=builder)
print("early-stop:", X_es.shape, "| report:", X_rep.shape, f"{time.time()-t:.0f}s total")
# report rows come sequence by sequence, the same number from each -> (n_sequences, rows, 2) for the bootstrap
Y_rep3 = Y_rep.reshape(len(report_groups), -1, 2)
"""),
    md("""
## Train and score one option
For each option: pick its feature columns and its settings, train one model per target (stopping when the
early-stop score stops improving), then score on the report sequences.
"""),
    code("""
def feval_wp(preds, data):
    return "wpearson", weighted_pearson(data.get_label(), preds), True

results, sums, kept = [], {}, {}

def run(name, groups=(), **changes):
    cols = np.concatenate([np.arange(N_BASE)] + [GROUP_COLS[g] for g in groups])
    params = dict(PARAMS, **changes)
    Xtr, Xes, Xrep = ((X if len(cols) == X.shape[1] else np.ascontiguousarray(X[:, cols])) for X in (X_tr, X_es, X_rep))   # no copy when every column is used
    t = time.time(); preds, trees, boosters, us = [], [], [], 0.0
    for k in range(2):
        y, ye = np.clip(Y_tr[:, k], -2, 2), np.clip(Y_es[:, k], -2, 2)
        dtr = lgb.Dataset(Xtr, y, weight=np.abs(y))
        des = lgb.Dataset(Xes, ye, weight=np.abs(ye), reference=dtr)
        b = lgb.train(params, dtr, MAX_TREES, valid_sets=[des], valid_names=["es"], feval=feval_wp,
                      callbacks=[lgb.early_stopping(PATIENCE, verbose=False)])
        preds.append(b.predict(Xrep, num_iteration=b.best_iteration)); trees.append(b.best_iteration); boosters.append(b)
        tp = time.perf_counter()                       # speed of these trees on one thread, per row
        b.predict(Xrep[:20000], num_iteration=b.best_iteration, num_threads=1)
        us += (time.perf_counter() - tp) / 20000 * 1e6
    minutes = (time.time() - t) / 60
    S = sums2(Y_rep3, np.column_stack(preds).reshape(Y_rep3.shape)); sums[name] = S
    s, r0, r1 = score_sums(S)
    row = dict(option=name, n_features=len(cols), WP=round(s, 4), t0=round(r0, 4), t1=round(r1, 4),
               trees=f"{trees[0]}/{trees[1]}", pred_us=round(us, 1), minutes=round(minutes, 1))
    if "baseline" in sums:
        for label, target in (("gain", None), ("t0_gain", 0), ("t1_gain", 1)):
            g, lo, hi = bootstrap_gain(S, sums["baseline"], target=target)
            row[label] = round(g, 4); row[label + "_range"] = f"[{lo:+.4f}, {hi:+.4f}]"
        row["real"] = "YES" if float(row["gain_range"][1:8]) > 0 else ("worse" if float(row["gain_range"][10:17]) < 0 else "-")
    results.append(row)
    df = pd.DataFrame(results)
    df.to_csv("experiments_v4.csv", index=False)
    print(df.to_string(index=False)); print()
    del Xtr, Xes, Xrep; gc.collect()
    return boosters, cols
"""),
    md("## Part 1: new feature groups"),
    code("""
run("baseline")
for g in V4_GROUPS:
    run(f"+{g}", (g,))
boosters_all, cols_all = run("+all new", V4_GROUPS)

# In the model that sees everything: how much of the work did each group do?
group_of = np.array(["baseline"] * N_BASE + [g for g in V4_GROUPS for _ in GROUP_COLS[g]])[cols_all]
for b, tname in zip(boosters_all, ["t0", "t1"]):
    gain = b.feature_importance("gain"); gain = gain / gain.sum()
    share = pd.Series(gain).groupby(group_of).sum().sort_values(ascending=False)
    print(f"--- {tname}: gain share by group"); print(share.round(3).to_string())
    top = [i for i in np.argsort(gain)[::-1] if group_of[i] != "baseline"][:12]
    print("   top NEW features:", ", ".join(f"{NAMES[cols_all[i]]} ({gain[i]:.3f})" for i in top)); print()
"""),
    md("## Part 2: tree settings (baseline features, one setting changed)"),
    code("""
run("leaves 31", num_leaves=31)
run("leaves 127", num_leaves=127)
run("leaf size 300", min_data_in_leaf=300)
run("leaf size 3000", min_data_in_leaf=3000)
run("features per tree 0.3", feature_fraction=0.3)
"""),
    md("""
## What to do with the table
- Send back the last printed table (or download `experiments_v4.csv`) and the "gain share by group" lines.
- `real = YES` → the whole bootstrap range is above 0: worth adding to v4.
- `real = -` → could be luck: leave it out (more features also cost memory and time).
- For the tree settings, also look at `pred_us`: a setting that is as good but faster is a win too.
"""),
]
save(exp4, "06_experiments_v4.ipynb")


# ---------------------------------------------------------------- MLP TUNING NOTEBOOK (v4)
mlp_tune = [
    md("""
# Alpha Connectome: Constrained, v4: tuning the MLP so it stops overfitting
**What happened on the first try:** the MLP's score on training rows kept rising (0.46 → 0.56) while its score
on unseen sequences fell after the second pass. It was memorising training sequences (**overfitting**), and the
blend with LightGBM gained only +0.0025.

**What this notebook does:** it loads the data once and then trains the same kind of MLP (scikit-learn's
`MLPRegressor`) several times with different **brakes**:
- `alpha`: a penalty on large weights. In scikit-learn the penalty is divided by the batch size, so the first
  try's 0.0001 was close to no brake at all; here we try 10, 100 and 1000.
- a **smaller network** (fewer weights = less room to memorise),
- **smaller steps** (lower learning rate),
- **noise**: random noise added to the inputs in every pass, so the net never sees exactly the same row twice,
- **no slow features**: dropping the slowest moving averages and the row counter, which change so slowly
  inside a sequence that they almost identify which sequence a row came from.

For every setting the table shows the best score on unseen sequences, the gap to the training score (the
overfitting alarm), and the gain of the blend with v3's LightGBM on sequences 100-299 with its bootstrap range.

**No overfitting in our own choices:** when to stop, the blend weight and which setting is "best" are all
decided on validation sequences 0-99; sequences 100-299 only judge.

**Before running:** *Add Input* → the dataset `iml-tabular-models` (v3 files) and the competition data.
Internet ON, Accelerator None. Takes about 1.5-2 hours. Results are saved to `mlp_tune.csv` after every setting.
"""),
    code(V4_SETUP + """
import sklearn
from sklearn.neural_network import MLPRegressor
print("scikit-learn", sklearn.__version__)
TRAIN_PATH = find_file("train.parquet")
VAL_PATH = find_file("validation.parquet")
M0, M1 = find_file("model_t0.txt"), find_file("model_t1.txt")
print(TRAIN_PATH, VAL_PATH, M0, M1)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from metric import weighted_pearson
from features import N_FEATURES, FEATURE_NAMES
from data import load_feature_rows
from model import load_booster
from mlp import Scaler, save_mlp, MLPPredictor
from postproc import sums2, score_sums, bootstrap_gain
boosters = [load_booster(M0), load_booster(M1)]
assert boosters[0].feature_name() == list(FEATURE_NAMES), "these model files are not v3 (600 features)"
"""),
    md("""
## 2. Settings and the list of things to try
Every entry changes one or two things compared with the first try (the first entry repeats it, as a reference).
"""),
    code("""
SEED = 42
N_TRAIN_SEQ, TRAIN_STRIDE = 5190, 20
N_ES, N_REP, EVAL_STRIDE = 100, 200, 8
BATCH = 2048
ROWS_PER_EPOCH = 1_200_000
MAX_EPOCHS, PATIENCE = 20, 3
LR_DECAY = 0.85

CONFIGS = [
    dict(name="first try (reference)",      hidden=(256, 128), alpha=1e-4, lr=1e-3),
    dict(name="alpha 10",                   hidden=(256, 128), alpha=10,   lr=1e-3),
    dict(name="alpha 100",                  hidden=(256, 128), alpha=100,  lr=1e-3),
    dict(name="alpha 1000",                 hidden=(256, 128), alpha=1000, lr=1e-3),
    dict(name="small net, alpha 10",        hidden=(64, 32),   alpha=10,   lr=1e-3),
    dict(name="one small layer, alpha 100", hidden=(64,),      alpha=100,  lr=1e-3),
    dict(name="alpha 10, small steps",      hidden=(256, 128), alpha=10,   lr=2e-4),
    dict(name="alpha 10, noise 0.5",        hidden=(256, 128), alpha=10,   lr=1e-3, noise=0.5),
    dict(name="alpha 10, no slow features", hidden=(256, 128), alpha=10,   lr=1e-3, drop_slow=True),
]
# "slow" features: the 1000-row averages and everything built from them, and the row counter
SLOW = np.array([n == "step" or n.endswith("ema1000") or n.endswith("dev1000") or n.endswith("tr100_1000")
                 for n in FEATURE_NAMES])
print("features:", N_FEATURES, "| slow ones:", int(SLOW.sum()))

rng = np.random.default_rng(SEED)
n_train_groups = pq.ParquetFile(TRAIN_PATH).num_row_groups
train_groups = np.sort(rng.choice(n_train_groups, min(N_TRAIN_SEQ, n_train_groups), replace=False))
"""),
    md("""
## 3. Load the data once
Training rows, plus two validation sets (every 8th row): `ES` = sequences 0-99, `REP` = sequences 100-299.
v3's LightGBM predictions on both are computed here, before the features are standardized for the MLP.
"""),
    code("""
t = time.time()
X_tr, Y_tr, _ = load_feature_rows(TRAIN_PATH, train_groups, row_stride=TRAIN_STRIDE)
print("train:", X_tr.shape, f"{X_tr.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
X_es, Y_es, _ = load_feature_rows(VAL_PATH, np.arange(N_ES), row_stride=EVAL_STRIDE, verbose_every=0)
X_rep, Y_rep, _ = load_feature_rows(VAL_PATH, np.arange(N_ES, N_ES + N_REP), row_stride=EVAL_STRIDE, verbose_every=0)
L_es = np.column_stack([b.predict(X_es) for b in boosters])       # LightGBM v3 on the same rows
L_rep = np.column_stack([b.predict(X_rep) for b in boosters])
print("ES:", X_es.shape, "| REP:", X_rep.shape, f"{time.time()-t:.0f}s total")

CH = 200_000
tot, tot2 = np.zeros(N_FEATURES), np.zeros(N_FEATURES)
for i in range(0, len(X_tr), CH):
    c = X_tr[i:i + CH].astype(np.float64)
    tot += c.sum(0); tot2 += (c * c).sum(0)
mean = tot / len(X_tr)
std = np.sqrt(np.maximum(tot2 / len(X_tr) - mean * mean, 0.0))
for X in (X_tr, X_es, X_rep):                # standardize in place
    sc = Scaler(mean, std)
    for i in range(0, len(X), CH):
        sc.transform(X[i:i + CH], out=X[i:i + CH])

y_tr = np.clip(Y_tr, -2, 2).astype(np.float32)
y_es = np.clip(Y_es, -2, 2)
w = np.abs(y_tr).mean(1).astype(np.float64)              # rows are drawn with probability ~ |target|
p_draw = w / w.sum()
chk = np.sort(rng.choice(len(X_tr), min(200_000, len(X_tr)), replace=False))
X_chk, y_chk = X_tr[chk], y_tr[chk]                      # fixed training rows for the overfitting check

Y_rep3 = Y_rep.reshape(N_REP, -1, 2)                     # (sequences, rows, 2) for the bootstrap
S_lgb = sums2(Y_rep3, L_rep.reshape(Y_rep3.shape))
print("LightGBM v3 alone on REP: WP %.4f (t0 %.4f, t1 %.4f)" % score_sums(S_lgb), f"| {time.time()-t:.0f}s total")

def wp2(y, p):
    return [weighted_pearson(y[:, k], p[:, k]) for k in range(2)]
WS = [round(0.05 * i, 2) for i in range(21)]
"""),
    md("""
## 4. Train and judge one setting
One pass at a time; after each pass, score `ES` and keep the best weights; stop after `PATIENCE` passes
without improvement. Then: blend weight on `ES`, verdict on `REP`.
"""),
    code("""
results = []

def run(i, cfg):
    t = time.time()
    cols = np.where(~SLOW)[0] if cfg.get("drop_slow") else None
    pick = (lambda X: X) if cols is None else (lambda X: np.ascontiguousarray(X[:, cols]))
    Xe, Xr, Xc = pick(X_es), pick(X_rep), pick(X_chk)
    mlp = MLPRegressor(hidden_layer_sizes=cfg["hidden"], activation="relu", solver="adam", alpha=cfg["alpha"],
                       batch_size=BATCH, learning_rate_init=cfg["lr"], shuffle=True, random_state=SEED,
                       tol=0.0, n_iter_no_change=10_000)
    r = np.random.default_rng(SEED + i)
    best, best_w, best_ep, best_train, bad, last = -1.0, None, 0, 0.0, 0, 0
    for ep in range(1, MAX_EPOCHS + 1):
        idx = np.sort(r.choice(len(X_tr), min(ROWS_PER_EPOCH, len(X_tr)), p=p_draw))
        Xb = pick(X_tr[idx])
        if cfg.get("noise"):
            for j in range(0, len(Xb), CH):               # add noise in chunks (saves memory)
                Xb[j:j + CH] += r.standard_normal(Xb[j:j + CH].shape, dtype=np.float32) * np.float32(cfg["noise"])
        mlp.partial_fit(Xb, y_tr[idx]); del Xb
        s_es, s_tr = float(np.mean(wp2(y_es, mlp.predict(Xe)))), float(np.mean(wp2(y_chk, mlp.predict(Xc))))
        last = ep
        if s_es > best:
            best, best_ep, best_train, bad = s_es, ep, s_tr, 0
            best_w = ([c.copy() for c in mlp.coefs_], [c.copy() for c in mlp.intercepts_])
        else:
            bad += 1
        print(f"   pass {ep:2d}: unseen {s_es:.4f} | train {s_tr:.4f} | gap {s_tr - s_es:+.4f}")
        if bad >= PATIENCE: break
        try:
            mlp._optimizer.learning_rate_init *= LR_DECAY
        except AttributeError:
            pass
    mlp.coefs_, mlp.intercepts_ = best_w
    P_es, P_rep = mlp.predict(Xe), mlp.predict(Xr)
    ws = [max(WS, key=lambda wg: weighted_pearson(y_es[:, k], wg * L_es[:, k] + (1 - wg) * P_es[:, k])) for k in range(2)]
    es_blend = float(np.mean([weighted_pearson(y_es[:, k], ws[k] * L_es[:, k] + (1 - ws[k]) * P_es[:, k]) for k in range(2)]))
    S_mlp = sums2(Y_rep3, P_rep.reshape(Y_rep3.shape))
    blend = np.column_stack([ws[k] * L_rep[:, k] + (1 - ws[k]) * P_rep[:, k] for k in range(2)])
    S_blend = sums2(Y_rep3, blend.reshape(Y_rep3.shape))
    g, lo, hi = bootstrap_gain(S_blend, S_lgb)
    names = list(FEATURE_NAMES) if cols is None else [FEATURE_NAMES[c] for c in cols]
    sel = np.arange(N_FEATURES) if cols is None else cols
    save_mlp(f"mlp_{i}.npz", Scaler(mean[sel], std[sel]), *best_w, names=names)
    results.append(dict(i=i, setting=cfg["name"], passes=last, best_pass=best_ep, unseen=round(best, 4),
                        train=round(best_train, 4), gap=round(best_train - best, 4),
                        rep_alone=round(score_sums(S_mlp)[0], 4), w_lgb=f"{ws[0]}/{ws[1]}", es_blend=round(es_blend, 4),
                        rep_blend=round(score_sums(S_blend)[0], 4), gain=round(g, 4), range=f"[{lo:+.4f}, {hi:+.4f}]",
                        real="YES" if lo > 0 else "-", minutes=round((time.time() - t) / 60, 1)))
    df = pd.DataFrame(results)
    df.to_csv("mlp_tune.csv", index=False)
    print(df.drop(columns=["i"]).to_string(index=False)); print()
    del Xe, Xr, Xc; gc.collect()
"""),
    md("## 5. Run every setting"),
    code("""
for i, cfg in enumerate(CONFIGS):
    print(f"=== {i}: {cfg['name']} ===")
    run(i, cfg)
"""),
    md("""
## 6. Pick the best setting (on `ES`, not on `REP`) and save it as `mlp.npz`
`es_blend` = the blend's score on sequences 0-99. Choosing by it keeps sequences 100-299 an honest judge.
"""),
    code("""
import shutil
df = pd.DataFrame(results)
best = df.loc[df.es_blend.idxmax()]
shutil.copy(f"mlp_{int(best.i)}.npz", "mlp.npz")
mp = MLPPredictor("mlp.npz")
x = np.random.default_rng(0).normal(size=mp.n_features).astype(np.float32)
t = time.perf_counter()
for _ in range(20_000): mp.predict_row(x)
us = (time.perf_counter() - t) / 20_000 * 1e6
info = dict(version="v4_mlp_tuned", chosen=best.setting, config={k: (list(v) if isinstance(v, tuple) else v) for k, v in CONFIGS[int(best.i)].items()},
            n_features=mp.n_features, us_per_row=us, sklearn=sklearn.__version__, rep_lgb=score_sums(S_lgb),
            results=df.drop(columns=["i"]).to_dict("records"))
json.dump(info, open("mlp_info.json", "w"), indent=1)
print("=== SUMMARY ===")
print("LightGBM v3 alone on REP: WP %.4f (t0 %.4f, t1 %.4f)" % score_sums(S_lgb))
print(f"chosen on ES: '{best.setting}' -> MLP alone {best.rep_alone}, blend {best.rep_blend}, gain {best.gain:+.4f} {best['range']} real={best.real}")
print(f"MLP speed: {us:.0f} us/row -> adds {us * 6_000_000 / 60e6:.1f} min to the full test | mlp.npz {os.path.getsize('mlp.npz')/1e6:.2f} MB")
"""),
]
save(mlp_tune, "08_mlp_tune.ipynb")

# ---------------------------------------------------------------- BLEND NOTEBOOK (assemble the final model)
blend = [
    md("""
# Alpha Connectome: Constrained: assembling the final model within the time limit
**No training here.** This notebook decides how to combine the models we already trained.

What we know from the earlier runs:
- different versions are best for different targets (v4's fast averages help `t1`, not `t0`);
- two runs that differ only in the random seed differ by about 0.003, and **averaging** two models cancels
  part of that random error;
- a model gains little from its last trees (the `t0` model is almost as good with 250 trees as with 500);
- at inference, **the trees are nearly the whole cost**, and the limit is 60 minutes for the full test.

So the question is: **how do we spend a fixed budget of trees?** For each target the notebook considers
- one model, cut to its first 150, 200, ..., 550 trees, or
- the average of two models, each cut the same way,

with or without the MLP averaged in (`final = w x LightGBM + (1 - w) x MLP`), and picks the best combination
whose **measured** time fits in `TIME_LIMIT_MIN`.

This is an **ensemble of gradient boosting models and an MLP**, all on the Constrained allowed list. No
deep-learning framework: LightGBM for the trees, numpy for the MLP (trained with scikit-learn).

**How we avoid fooling ourselves:**
- every choice is made on validation sequences **0-299**;
- sequences **300-749** (locked) are scored only for the references and for the one final combination.

(In the first blend, 0-99 chose and 100-299 judged. Here there are many more options to choose from, and 100
sequences are too few to rank them reliably, so 0-299 choose and the locked set is the only judge.)

**Before running:** *Add Input* → every model we have (each in its own dataset or notebook output; the files
may all be called `model_t0.txt` / `model_t1.txt`), the dataset with the tuned `mlp.npz`, and the competition
data. v3 must be among them (it is the reference). Internet ON, Accelerator None. Takes about 1-1.5 hours.
"""),
    code(V4_SETUP + """
import shutil, itertools
VAL_PATH = find_file("validation.parquet")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
MLP_PATH = find_file("mlp.npz")
print(VAL_PATH, MLP_PATH)
for d in MODEL_DIRS: print("model folder:", d)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from features import FEATURE_NAMES, plan_features, build_selected
from data import iter_sequences
from model import PredictionModel, load_booster
from mlp import MLPPredictor
from postproc import wp_sums, wp_from_sums, report_gain, score_sums, bootstrap_gain

# Every folder with model files is one candidate. Versions are recognised by the features stored in the files.
def label_of(d, names):
    if names[0] == list(FEATURE_NAMES) and names[1] == list(FEATURE_NAMES): return "v3"
    info = os.path.join(d, "model_info.json")
    if os.path.exists(info):
        v = json.load(open(info)).get("version", "")
        if v and not v.startswith("blend"): return v.split("_")[0]          # "v4", "seed7", "v5", "v5s7", ...
    return os.path.basename(d)

cands = {}
for d in MODEL_DIRS:
    bs = [load_booster(os.path.join(d, f"model_t{k}.txt")) for k in range(2)]
    names = [b.feature_name() for b in bs]
    label = label_of(d, names)
    if label not in ("v3",) and len(names[0]) == 640 and label == os.path.basename(d): label = "v4"
    while label in cands: label += "_b"
    cands[label] = dict(dir=d, boosters=bs, names=names)
    print(f"{label:<14} t0: {len(names[0])} features, {bs[0].num_trees()} trees | t1: {len(names[1])} features, {bs[1].num_trees()} trees | {d}")
assert "v3" in cands, "the v3 model files were not found: attach the dataset with v3's model_t0.txt / model_t1.txt"
assert len(cands) >= 2, "only v3 was found: attach the other models too"
mlp = MLPPredictor(MLP_PATH)
print("MLP:", mlp.n_features, "features")
"""),
    md("""
## 2. Settings
- `CUTS`: the tree counts we try for every model (a model with fewer trees is simply used whole).
- `WS`: the weights of LightGBM we try in the blend with the MLP. 1.0 = no MLP.
- `TIME_LIMIT_MIN`: our own line for the full test. The hard limit is 60 minutes, but on 25 Nov the whole
  submission (start the notebook, Kaggle's queue, inference, upload) must fit in 1 hour, so we keep 25 minutes spare.
- `STRIDE = 2`: we score every 2nd row (neighbouring rows are nearly identical; this halves the time).
"""),
    code("""
N_CHOOSE, N_LOCKED, STRIDE = 300, 450, 2
CUTS = [150, 200, 250, 300, 350, 400, 450, 500, 550]
WS = [round(0.5 + 0.05 * i, 2) for i in range(11)]        # 0.50, 0.55, ..., 1.00
TIME_LIMIT_MIN = 35.0
FULL_TEST_ROWS = 6_000_000
n_seq = N_CHOOSE + N_LOCKED
choose, lock = np.arange(0, N_CHOOSE), np.arange(N_CHOOSE, n_seq)
"""),
    md("""
## 3. Predict the validation sequences with every model, at every tree cut
A boosted model is a **sum of trees**, so "the first 250 trees" is just a shorter sum. We predict the trees in
slices (0-150, 150-200, ...) and add them up, which gives every cut for the price of one full prediction.
"""),
    code("""
UNION, seen = [], set()
for names in [n for c in cands.values() for n in c["names"]] + [mlp.names or list(FEATURE_NAMES)]:
    for n in names:
        if n not in seen: UNION.append(n); seen.add(n)
u_groups, u_idx = plan_features(UNION)
pos = {n: i for i, n in enumerate(UNION)}
for c in cands.values():
    c["cols"] = [np.array([pos[n] for n in names]) for names in c["names"]]
    c["cuts"] = [sorted({min(cut, b.num_trees()) for cut in CUTS}) for b in c["boosters"]]   # per target
mlp_cols = np.array([pos[n] for n in (mlp.names or list(FEATURE_NAMES))])
print(len(UNION), "features in total, groups", u_groups)

def cut_predictions(b, F, cuts):
    out, done, acc = {}, 0, 0.0
    for c in cuts:
        acc = acc + b.predict(F, start_iteration=done, num_iteration=c - done)
        out[c], done = acc, c
    return out

Y, P, P_mlp = None, {}, None            # P[(model, target, trees)] = (n_seq, n_rows) predictions
t = time.time()
for i, (s_ix, step, need, X, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(n_seq))):
    rows = need & (step % STRIDE == 0)
    F = build_selected(X, u_groups, u_idx)[rows]
    if Y is None:
        Y = np.empty((n_seq, len(F), 2), dtype=np.float32)
        P_mlp = np.empty((n_seq, len(F), 2), dtype=np.float32)
        for label, c in cands.items():
            for k in range(2):
                for cut in c["cuts"][k]:
                    P[(label, k, cut)] = np.empty((n_seq, len(F)), dtype=np.float32)
    Y[i] = Yt[rows]
    for label, c in cands.items():
        for k in range(2):
            Fk = np.ascontiguousarray(F[:, c["cols"][k]])
            for cut, p in cut_predictions(c["boosters"][k], Fk, c["cuts"][k]).items():
                P[(label, k, cut)][i] = p
            if i == 0:                  # check once: the slices add up to the normal full prediction
                full = c["boosters"][k].predict(Fk)
                assert np.abs(P[(label, k, c["cuts"][k][-1])][0] - full).max() < 1e-4, "tree slices do not add up"
    P_mlp[i] = mlp.predict(np.ascontiguousarray(F[:, mlp_cols]))
    if (i + 1) % 50 == 0: print(f"  {i + 1} sequences predicted, {time.time()-t:.0f}s")
print("tree slices add up to the full predictions: OK")

def sums(p, k, idx=None):               # per-sequence totals of the metric for target k
    return wp_sums(Y[..., k] if idx is None else Y[idx][..., k], p if idx is None else p[idx])
def wp_of(p, k, idx):
    return wp_from_sums(sums(p, k, idx).sum(0))
"""),
    md("""
## 4. How long does a tree take on this machine? (measured, not assumed)
We time the real row-by-row model in three shapes on one sequence: few trees, many trees, many trees + MLP.
From these: `time per row = base + per_tree x number of trees (+ mlp)`. All three timings compute the
features of **every** candidate model (each other model is added with 1 tree), so the base is the worst case:
whatever combination is chosen, it computes at most these features.
"""),
    code("""
# the model with the most features (among those long enough to be timed at two different lengths)
big = max(cands, key=lambda m: (cands[m]["cuts"][0][-1] + cands[m]["cuts"][1][-1] >= 400, len(cands[m]["names"][0])))
cal_seq = list(iter_sequences(VAL_PATH, [0]))[0]

def time_model(spec, use_mlp, w=(1.0, 1.0), seqs=(cal_seq,)):
    json.dump(dict(ensemble=spec, use_mlp=use_mlp, blend_w_lgb=list(w)), open("tmp_info.json", "w"))
    first = spec["t0"][0]["file"], spec["t1"][0]["file"]
    pm = PredictionModel(first[0], first[1], mlp_path=MLP_PATH if use_mlp else None, info_path="tmp_info.json")
    n_rows, elapsed, out = 0, 0.0, []
    for s_ix, step, need, X, Yt in seqs:
        t = time.perf_counter()
        online = [pm.predict(s_ix, bool(need[i]), X[i].astype(np.float32)) for i in range(len(X))]
        elapsed += time.perf_counter() - t; n_rows += len(X)
        out.append(np.array([p for p, s, nd in zip(online, step, need) if nd and s % STRIDE == 0]))
    os.remove("tmp_info.json")
    return elapsed / n_rows * 1e6, pm, np.stack(out)

def spec_of(members):                   # members: per target a list of (model, trees)
    return {f"t{k}": [dict(file=os.path.join(cands[m]["dir"], f"model_t{k}.txt"), trees=int(c)) for m, c in members[k]]
            for k in range(2)}

others = [m for m in cands if m != big]                # 1 tree each: their features are computed, their trees cost ~nothing
small = [[(big, cands[big]["cuts"][k][0])] + [(m, 1) for m in others] for k in range(2)]
large = [[(big, cands[big]["cuts"][k][-1])] + [(m, 1) for m in others] for k in range(2)]
n_small, n_large = sum(c for m in small for _, c in m), sum(c for m in large for _, c in m)
us_small, _, _ = time_model(spec_of(small), False)
us_large, _, _ = time_model(spec_of(large), False)
us_mlp, _, _ = time_model(spec_of(large), True, (0.8, 0.8))
US_PER_TREE = (us_large - us_small) / (n_large - n_small)
BASE_US = us_small - US_PER_TREE * n_small
MLP_US = max(us_mlp - us_large, 0.0)
print(f"{n_small} trees: {us_small:.0f} us/row | {n_large} trees: {us_large:.0f} us/row | {n_large} trees + MLP: {us_mlp:.0f} us/row")
print(f"-> base {BASE_US:.0f} us + {US_PER_TREE:.3f} us per tree + MLP {MLP_US:.0f} us")
def minutes(trees, use_mlp):
    return (BASE_US + US_PER_TREE * trees + (MLP_US if use_mlp else 0.0)) * FULL_TEST_ROWS / 60e6
for use in (False, True):
    budget = (TIME_LIMIT_MIN * 60e6 / FULL_TEST_ROWS - BASE_US - (MLP_US if use else 0.0)) / US_PER_TREE
    print(f"{TIME_LIMIT_MIN:.0f} minutes allow about {budget:.0f} trees in total", "with the MLP" if use else "without the MLP")
"""),
    md("""
## 5. Score every option per target (on sequences 0-299)
An option = one model or the average of two models, at one tree cut. For each we also find the best MLP weight.
"""),
    code("""
t = time.time()
options = [[], []]                      # per target: dict(members, trees, s_no, w, s_mlp)
for k in range(2):
    singles = [(m, c) for m in cands for c in cands[m]["cuts"][k]]
    combos = [[s] for s in singles]
    for m1, m2 in itertools.combinations(cands, 2):
        for cut in CUTS:
            c1, c2 = min(cut, cands[m1]["boosters"][k].num_trees()), min(cut, cands[m2]["boosters"][k].num_trees())
            if [(m1, c1), (m2, c2)] not in combos: combos.append([(m1, c1), (m2, c2)])
    pm_k = P_mlp[choose][..., k]
    for members in combos:
        p = np.mean([P[(m, k, c)][choose] for m, c in members], axis=0)
        s_no = wp_from_sums(wp_sums(Y[choose][..., k], p).sum(0))
        best_w, s_mlp = 1.0, s_no
        for wk in WS[:-1]:
            r = wp_from_sums(wp_sums(Y[choose][..., k], wk * p + (1 - wk) * pm_k).sum(0))
            if r > s_mlp + 1e-9: best_w, s_mlp = wk, r
        options[k].append(dict(members=members, trees=sum(c for _, c in members), s_no=s_no, w=best_w, s_mlp=s_mlp))
    print(f"t{k}: {len(options[k])} options scored, {time.time()-t:.0f}s")

def name_of(members):
    return " + ".join(f"{m}@{c}" for m, c in members)
for k in range(2):
    print(f"\\n--- t{k}: every model alone at full length, then the 8 best options without the MLP")
    for m in cands:
        o = [o for o in options[k] if o["members"] == [(m, cands[m]["cuts"][k][-1])]][0]
        print(f"   {name_of(o['members']):<34} {o['trees']:>5} trees | no MLP {o['s_no']:.4f} | with MLP (w={o['w']}) {o['s_mlp']:.4f}")
    print("   ...")
    for o in sorted(options[k], key=lambda o: -o["s_no"])[:8]:
        print(f"   {name_of(o['members']):<34} {o['trees']:>5} trees | no MLP {o['s_no']:.4f} | with MLP (w={o['w']}) {o['s_mlp']:.4f}")
"""),
    md("""
## 6. Pick the best combination that fits the time limit
For "MLP off" and "MLP on" separately, we take the pair (option for t0, option for t1) with the highest score
on sequences 0-299 whose estimated time is within `TIME_LIMIT_MIN`. Then the better of the two wins.
"""),
    code("""
def best_pair(use_mlp):
    key = "s_mlp" if use_mlp else "s_no"
    best = None
    for o0 in options[0]:
        for o1 in options[1]:
            if minutes(o0["trees"] + o1["trees"], use_mlp) > TIME_LIMIT_MIN: continue
            sc = (o0[key] + o1[key]) / 2
            if best is None or sc > best[0] + 1e-9: best = (sc, o0, o1)
    return best

results = {}
for use in (False, True):
    b = best_pair(use)
    if b is None: print("MLP", "on" if use else "off", ": nothing fits the time limit"); continue
    sc, o0, o1 = b
    results[use] = b
    print(f"MLP {'ON ' if use else 'OFF'}: score on 0-299 = {sc:.4f} | t0: {name_of(o0['members'])} | t1: {name_of(o1['members'])}"
          + (f" | weights of LightGBM {o0['w']}, {o1['w']}" if use else "")
          + f" | {o0['trees'] + o1['trees']} trees, about {minutes(o0['trees'] + o1['trees'], use):.1f} min")
# The price of the time limit: the best combination for several limits (MLP on or off, whichever is better)
print("\\nThe price of the time limit (score on sequences 0-299; compare the differences, not the levels):")
price = []
for lim in (25, 30, 35, 40, 45, 50, 60, 999):
    best = None
    for use in (False, True):
        key = "s_mlp" if use else "s_no"
        for o0 in options[0]:
            for o1 in options[1]:
                m = minutes(o0["trees"] + o1["trees"], use)
                if m > lim: continue
                sc = (o0[key] + o1[key]) / 2
                if best is None or sc > best[0] + 1e-9: best = (sc, m, use, o0["trees"] + o1["trees"])
    if best: price.append(best[0]); print(f"   limit {'none' if lim == 999 else str(lim) + ' min':>8}: score {best[0]:.4f} | about {best[1]:.1f} min, {best[3]} trees, MLP {'on' if best[2] else 'off'}")
if price: print(f"   -> our {TIME_LIMIT_MIN:.0f}-minute line costs {price[-1] - max(r[0] for r in results.values()):.4f} against no limit")
USE_MLP = max(results, key=lambda u: results[u][0])
_, O0, O1 = results[USE_MLP]
w = [O0["w"], O1["w"]] if USE_MLP else [1.0, 1.0]
if USE_MLP and min(w) >= 1.0: USE_MLP = False
FINAL = [O0["members"], O1["members"]]
print("\\nFINAL ->  t0:", name_of(FINAL[0]), "| t1:", name_of(FINAL[1]), "| MLP", "ON, weights of LightGBM " + str(w) if USE_MLP else "OFF")
"""),
    md("""
## 7. The honest scores
The final combination against two references, with the gain and its bootstrap range:
- **v3** (public leaderboard 0.4271), and
- **blend 1** = v3 for `t0` + v4 for `t1` + MLP with weights 0.85 / 0.70 (our previous submission), if v4 is attached.

Sequences 0-299 chose the combination, so its score there is flattering. **The locked line is the honest one.**
"""),
    code("""
def full(m, k):
    return P[(m, k, cands[m]["cuts"][k][-1])]
def totals(p0, p1):                     # (n_seq, 2, 6), the shape report_gain wants
    return np.stack([sums(p0, 0), sums(p1, 1)], axis=1)

P_final = [np.mean([P[(m, k, c)] for m, c in FINAL[k]], axis=0) for k in range(2)]
if USE_MLP: P_final = [w[k] * P_final[k] + (1 - w[k]) * P_mlp[..., k] for k in range(2)]
S_final = totals(*P_final)
S_v3 = totals(full("v3", 0), full("v3", 1))
print("v3 on 0-299: WP %.4f (t0 %.4f, t1 %.4f) | on the locked 300-749: WP %.4f (t0 %.4f, t1 %.4f)"
      % (score_sums(S_v3[choose]) + score_sums(S_v3[lock])))
report_gain("CHOSEN ON 0-299: FINAL vs v3", S_final, S_v3, choose)
final_lock = report_gain("LOCKED 300-749: FINAL vs v3", S_final, S_v3, lock)
lock_gain = bootstrap_gain(S_final[lock], S_v3[lock])
lock_gain_b1 = None
v4 = next((m for m in cands if m == "v4"), None)
if v4:
    S_b1 = totals(0.85 * full("v3", 0) + 0.15 * P_mlp[..., 0], 0.70 * full(v4, 1) + 0.30 * P_mlp[..., 1])
    print("blend 1 on the locked 300-749: WP %.4f (t0 %.4f, t1 %.4f)" % score_sums(S_b1[lock]))
    report_gain("CHOSEN ON 0-299: FINAL vs blend 1", S_final, S_b1, choose)
    report_gain("LOCKED 300-749: FINAL vs blend 1", S_final, S_b1, lock)
    lock_gain_b1 = bootstrap_gain(S_final[lock], S_b1[lock])
    print("\\nlocked gain over blend 1 is", "REAL (range above 0)" if lock_gain_b1[1] > 0 else "NOT proven (range includes 0)")
"""),
    md("""
## 8. Write the final model files
One file per model in the combination (`model_t0.txt`, and `model_t0_b.txt` if `t0` averages two models; the
same for `t1`). `model_info.json` lists them with their tree cuts, and holds the MLP switch and weights.
"""),
    code("""
ens, files = {}, []
for k in range(2):
    ens[f"t{k}"] = []
    for j, (m, c) in enumerate(FINAL[k]):
        fname = f"model_t{k}.txt" if j == 0 else f"model_t{k}_{'bcdef'[j - 1]}.txt"
        src = os.path.join(cands[m]["dir"], f"model_t{k}.txt")
        if os.path.abspath(src) != os.path.abspath(fname): shutil.copy(src, fname)
        ens[f"t{k}"].append(dict(file=fname, trees=int(c), source=m)); files.append(fname)
if USE_MLP:
    if os.path.abspath(MLP_PATH) != os.path.abspath("mlp.npz"): shutil.copy(MLP_PATH, "mlp.npz")
    files.append("mlp.npz")
size_mb = sum(os.path.getsize(f) for f in files) / 1e6
total_trees = sum(c for mem in FINAL for _, c in mem)
info = dict(version="blend2", ensemble=ens, use_mlp=bool(USE_MLP), blend_w_lgb=w, total_trees=total_trees,
            chosen_on="validation sequences 0-299", locked_wp=final_lock[0], locked_t0=final_lock[1], locked_t1=final_lock[2],
            locked_gain_vs_v3=list(lock_gain), locked_gain_vs_blend1=list(lock_gain_b1) if lock_gain_b1 else None,
            size_mb=size_mb, files=files)
json.dump(info, open("model_info.json", "w"), indent=1)
print(json.dumps(info, indent=1))
"""),
    md("""
## 9. End-to-end check + real speed
The real `PredictionModel` runs **row by row** on 2 locked sequences, from the files just written (exactly how
the submission works). Its predictions must equal the batch predictions from section 3, and its measured time
per row gives the projected minutes for the full test.
"""),
    code("""
seqs = list(iter_sequences(VAL_PATH, lock[:2]))
pm = PredictionModel("model_t0.txt", "model_t1.txt", mlp_path="mlp.npz" if USE_MLP else None, info_path="model_info.json")
print(pm.describe())
n_rows, elapsed, online = 0, 0.0, []
for s_ix, step, need, X, Yt in seqs:
    t = time.perf_counter()
    o = [pm.predict(s_ix, bool(need[i]), X[i].astype(np.float32)) for i in range(len(X))]
    elapsed += time.perf_counter() - t; n_rows += len(X)
    online.append(np.array([p for p, s, nd in zip(o, step, need) if nd and s % STRIDE == 0]))
online = np.stack(online)
batch = np.clip(np.stack([P_final[k][lock[:2]] for k in range(2)], axis=-1), -2, 2)
d = np.abs(online - batch).max()
per_row = elapsed / n_rows
proj = per_row * FULL_TEST_ROWS / 60
print(f"row-by-row vs batch max diff: {d:.2e}  ->  {'OK' if d < 1e-4 else 'MISMATCH!'}")
print(f"FINAL model: {per_row*1e6:.0f} us/row | {per_row*100*1000:.1f} ms per 100 rows | projected {proj:.1f} min for 300 sequences"
      f" (estimate was {minutes(total_trees, USE_MLP):.1f}) | {size_mb:.1f} MB")
if proj > TIME_LIMIT_MIN + 2: print("NOTE: slower than estimated -> lower TIME_LIMIT_MIN and run again")
"""),
    md("""
## 10. Next
Download **every file listed under `files`** in the output above, plus `model_info.json`, and save the log.
All of them go into ONE dataset for the submission notebook.
"""),
]
save(blend, "09_blend.ipynb")

# ---------------------------------------------------------------- DEV-SET EXPORT + INSTRUMENT CENSUS (no training)
export = [
    md("""
# Alpha Connectome: a small development set for the laptop, and a census of the instruments
**No training and no model here.** Two small jobs:

1. **Development set.** Save validation sequences 0-59 as one file (`dev_val.parquet`, about 0.4 GB) to download
   once. With it, a new feature idea can be checked on the laptop in seconds against what our current model
   still gets wrong, instead of spending a 3-hour run on every idea. These rows are only *looked at*; nothing
   is trained on them there.
2. **Census.** For every validation sequence and the first 1,000 training sequences, write one line with:
   the target's step size, how many different price states the sequence has, how often the price changes,
   and an id for the instrument (taken from the price values of its most common state). This tells us how many
   instruments there are and how much each one weighs in the score.

**Before running:** attach the competition data only. Internet ON, Accelerator None. Takes about 10 minutes.
Download `dev_val.parquet` and `census.csv` from the Output panel.
"""),
    code("""
import os, glob, time, zlib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

def find_file(filename):
    hits = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if hits: return hits[0]
    if os.path.exists(filename): return filename
    raise FileNotFoundError(filename)

TRAIN_PATH, VAL_PATH = find_file("train.parquet"), find_file("validation.parquet")
N_DEV, N_TRAIN_CENSUS = 60, 1000
print(TRAIN_PATH, VAL_PATH)
"""),
    md("## 1. The development set: validation sequences 0-59, every column, as they are"),
    code("""
pf = pq.ParquetFile(VAL_PATH)
t = time.time()
writer = None
for g in range(min(N_DEV, pf.num_row_groups)):
    tab = pf.read_row_group(g)
    if writer is None:
        writer = pq.ParquetWriter("dev_val.parquet", tab.schema, compression="zstd")
    writer.write_table(tab)            # one row group per sequence, like the original file
writer.close()
print(f"dev_val.parquet: {min(N_DEV, pf.num_row_groups)} sequences, {os.path.getsize('dev_val.parquet')/1e6:.0f} MB, {time.time()-t:.0f}s")
print("columns:", len(tab.schema.names), tab.schema.names[:4], "...", tab.schema.names[-2:])
"""),
    md("""
## 2. The census: one line per sequence
- `unit`: the smallest non-zero |t0| in the sequence. Targets are whole multiples of it.
- `n_states`: how many different values the 22 price columns of instrument 0 take together.
- `change_rate`: the share of rows where those price columns differ from the previous row.
- `instrument`: a short id computed from the price values of the sequence's most common state. Sequences of the
  same instrument share it. (It is computed from feature values only, never from `seq_ix`.)
"""),
    code("""
P0 = [f"i0_p{i}" for i in range(22)]
def census(path, groups, name):
    pf = pq.ParquetFile(path); rows = []
    for g in groups:
        tab = pf.read_row_group(int(g), columns=["seq_ix", "need_prediction", "t0", "t1"] + P0)
        X = np.column_stack([tab[c].to_numpy() for c in P0]).astype(np.float32)
        y0, y1 = tab["t0"].to_numpy(), tab["t1"].to_numpy()
        need = tab["need_prediction"].to_numpy()
        states, inv, counts = np.unique(X.round(4), axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        main = states[np.argmax(counts)]
        a0 = np.abs(y0[y0 != 0])
        unit = float(a0.min()) if len(a0) else 0.0
        c0, c1 = np.clip(y0[need], -2, 2), np.clip(y1[need], -2, 2)
        rows.append(dict(file=name, row_group=int(g), seq_ix=int(tab["seq_ix"][0].as_py()),
                         instrument=zlib.crc32(main.round(2).tobytes()) % 100000, unit=round(unit, 4),
                         n_states=len(states), main_state_share=round(float(counts.max() / len(X)), 3),
                         change_rate=round(float((inv[1:] != inv[:-1]).mean()), 4),
                         t0_change_rate=round(float((y0[1:] != y0[:-1]).mean()), 4),
                         weight_t0=round(float(np.abs(c0).sum()), 1), weight_t1=round(float(np.abs(c1).sum()), 1),
                         mean_t0=round(float(c0.mean()), 3), mean_t1=round(float(c1.mean()), 3),
                         n_values_t0=len(np.unique(y0)), n_values_t1=len(np.unique(y1))))
        if len(rows) % 250 == 0: print(f"  {name}: {len(rows)} sequences")
    return rows

t = time.time()
n_val = pq.ParquetFile(VAL_PATH).num_row_groups
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups
rows = census(VAL_PATH, range(n_val), "validation")
rows += census(TRAIN_PATH, np.linspace(0, n_tr - 1, min(N_TRAIN_CENSUS, n_tr)).astype(int), "train")
C = pd.DataFrame(rows)
C.to_csv("census.csv", index=False)
print(f"census.csv: {len(C)} sequences, {time.time()-t:.0f}s")
"""),
    code("""
pd.set_option("display.width", 200)
print("step sizes (unit) and how many sequences have each:")
print(C.groupby(["file", "unit"]).size().unstack(0).fillna(0).astype(int).to_string())
s = C.groupby("instrument").agg(sequences=("unit", "size"), unit=("unit", "median"), n_states=("n_states", "median"),
                                change_rate=("change_rate", "median"), weight_t0=("weight_t0", "sum"), weight_t1=("weight_t1", "sum"))
s["share_of_weight"] = ((s.weight_t0 + s.weight_t1) / (s.weight_t0.sum() + s.weight_t1.sum())).round(3)
print("\\ninstruments (by price values), largest first:")
print(s.sort_values("sequences", ascending=False).head(25).drop(columns=["weight_t0", "weight_t1"]).to_string())
print("\\ndifferent instrument ids:", C.instrument.nunique(), "| in the dev set (validation 0-59):", C[(C.file == "validation") & (C.row_group < N_DEV)].instrument.nunique())
"""),
]
save(export, "13_export_dev.ipynb")


# ---------------------------------------------------------------- SPEED TABLE (what does each speed-up cost in accuracy?)
speed = [
    md("""
# Alpha Connectome: Constrained: the accuracy price of every speed-up
**No training here.** Our banked model (public LB 0.43321) is v3's LightGBM for `t0`, v4's LightGBM for `t1`, and
the MLP mixed in with weight 0.2. A real run says it needs about 46.5 minutes for the full test on a slow Kaggle
machine, too slow for the 1-hour window on 25 Nov. To make it faster we can:
- use only the first N trees of a LightGBM model (a boosted model is a sum of trees, so this is a shorter sum),
- change the weight of the MLP, or switch it off,
- use v4's model for `t0` too (or v3's for `t1`).

This notebook measures the **accuracy** of every such option on all 750 validation sequences. It does **not**
measure time: Kaggle gives different runs machines of different speed, so the time of each option is measured
on the laptop instead (the slow Kaggle machine is 2.2x the laptop).

It saves `speed_table.npz`: per option and per sequence, the six totals the metric is built from. With it, any
option can be scored and compared (with bootstrap ranges) on the laptop in seconds.

**Before running:** *Add Input* → `iml-tabular-models-mlpafterv3` (v3), `iml-v4-models`, `iml-mlp-tuned`, and the
competition data. Nothing else. Internet ON, Accelerator None. Takes about 20-30 minutes.
"""),
    code(V4_SETUP + """
VAL_PATH = find_file("validation.parquet")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
MLP_PATH = find_file("mlp.npz")
print(VAL_PATH, MLP_PATH)
for d in MODEL_DIRS: print("model folder:", d)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from features import FEATURE_NAMES, plan_features, build_selected
from data import iter_sequences
from model import load_booster
from mlp import MLPPredictor
from postproc import wp_sums, wp_from_sums

cands = {}
for d in MODEL_DIRS:
    bs = [load_booster(os.path.join(d, f"model_t{k}.txt")) for k in range(2)]
    names = [b.feature_name() for b in bs]
    if all(n == list(FEATURE_NAMES) for n in names): label = "v3"
    elif all(len(n) == 640 for n in names): label = "v4"
    else: print("ignored (neither v3 nor v4):", d); continue
    assert label not in cands, f"two folders look like {label}: attach only v3, v4 and the MLP"
    cands[label] = dict(boosters=bs, names=names)
    print(f"{label}: t0 {bs[0].num_trees()} trees, t1 {bs[1].num_trees()} trees")
assert set(cands) == {"v3", "v4"}, "attach both iml-tabular-models-mlpafterv3 (v3) and iml-v4-models (v4)"
mlp = MLPPredictor(MLP_PATH)
"""),
    code("""
N_SEQ, STRIDE = 750, 2
CUTS = [100, 150, 200, 250, 300, 350, 400, 450, 500, 550]
WS = [round(0.6 + 0.05 * i, 2) for i in range(9)]          # weight of LightGBM: 0.60 ... 1.00 (1.00 = MLP off)

UNION, seen = [], set()
for names in [n for c in cands.values() for n in c["names"]] + [mlp.names]:
    for n in names:
        if n not in seen: UNION.append(n); seen.add(n)
u_groups, u_idx = plan_features(UNION)
pos = {n: i for i, n in enumerate(UNION)}
for c in cands.values():
    c["cols"] = [np.array([pos[n] for n in names]) for names in c["names"]]
    c["cuts"] = [sorted({min(cut, b.num_trees()) for cut in CUTS} | {b.num_trees()}) for b in c["boosters"]]
mlp_cols = np.array([pos[n] for n in mlp.names])
OPTIONS = [(m, k, cut, w) for k in range(2) for m in cands for cut in cands[m]["cuts"][k] for w in WS]
print(len(UNION), "features |", len(OPTIONS), "options (model, target, trees, weight of LightGBM)")
"""),
    md("""
## 2. Predict every validation sequence once, then score every option
For each sequence we keep only the six totals the metric needs, per option. That is all we need to score any
option, on any set of sequences, with a bootstrap range.
"""),
    code("""
S = np.zeros((len(OPTIONS), N_SEQ, 6))
t = time.time()
for i, (s_ix, step, need, X, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(N_SEQ))):
    rows = need & (step % STRIDE == 0)
    F = build_selected(X, u_groups, u_idx)[rows]
    y = Yt[rows]
    pm = mlp.predict(np.ascontiguousarray(F[:, mlp_cols]))
    P = {}
    for m, c in cands.items():
        for k in range(2):
            Fk = np.ascontiguousarray(F[:, c["cols"][k]])
            done, acc = 0, 0.0
            for cut in c["cuts"][k]:
                acc = acc + c["boosters"][k].predict(Fk, start_iteration=done, num_iteration=cut - done)
                P[(m, k, cut)], done = acc, cut
            if i == 0:
                assert np.abs(acc - c["boosters"][k].predict(Fk)).max() < 1e-4, "tree slices do not add up"
    for j, (m, k, cut, w) in enumerate(OPTIONS):
        S[j, i] = wp_sums(y[None, :, k], (w * P[(m, k, cut)] + (1 - w) * pm[:, k])[None])[0]
    if (i + 1) % 50 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
np.savez_compressed("speed_table.npz", S=S, options=np.array([f"{m}|{k}|{cut}|{w}" for m, k, cut, w in OPTIONS]))
print("saved speed_table.npz", os.path.getsize("speed_table.npz") / 1e6, "MB")
"""),
    md("""
## 3. A first look
Per target: every model and tree count, with the MLP weight chosen on sequences 0-299, and the score on 0-299
and on 300-749. The banked model is v3 with all trees for `t0` and v4 with all trees for `t1`, both at weight 0.8.
"""),
    code("""
choose, lock = np.arange(0, 300), np.arange(300, N_SEQ)
opt_idx = {o: j for j, o in enumerate(OPTIONS)}
for k in range(2):
    print(f"--- t{k}: model@trees | best weight of LightGBM (chosen on 0-299) | score 0-299 | score 300-749 | MLP off: 0-299, 300-749")
    for m in cands:
        for cut in cands[m]["cuts"][k]:
            js = [opt_idx[(m, k, cut, w)] for w in WS]
            best = max(js, key=lambda j: wp_from_sums(S[j, choose].sum(0)))
            off = opt_idx[(m, k, cut, 1.0)]
            print(f"   {m}@{cut:<4} | w {OPTIONS[best][3]:.2f} | {wp_from_sums(S[best, choose].sum(0)):.4f} | {wp_from_sums(S[best, lock].sum(0)):.4f}"
                  f" | off {wp_from_sums(S[off, choose].sum(0)):.4f}, {wp_from_sums(S[off, lock].sum(0)):.4f}")
banked = [opt_idx[("v3", 0, cands["v3"]["cuts"][0][-1], 0.8)], opt_idx[("v4", 1, cands["v4"]["cuts"][1][-1], 0.8)]]
for name, idx in (("0-299", choose), ("300-749", lock)):
    r = [wp_from_sums(S[j, idx].sum(0)) for j in banked]
    print(f"banked model on {name}: score {(r[0] + r[1]) / 2:.4f} (t0 {r[0]:.4f}, t1 {r[1]:.4f})")
"""),
    md("Download `speed_table.npz` from the Output panel and save the log."),
]
save(speed, "14_speed_table.ipynb")


# ---------------------------------------------------------------- SLOW-INSTRUMENT SPECIALIST (one setting changed: which sequences it learns from)
_V4_NAMES = json.load(open(os.path.join(HERE, "models", "v4", "selected_features.json")))
assert len(_V4_NAMES) == 640
slow_nb = [
    md("""
# Alpha Connectome: Constrained: a specialist model for the slow instruments
**Why:** three quarters of the score comes from two "slow" instruments (target step sizes 0.657 and 0.469), where
the price changes rarely. There our model scores only about 0.24 and 0.38, against 0.51-0.54 on the busy ones.
One model for all instruments has to share its trees between very different behaviours. A **specialist**
trained only on slow-instrument sequences can spend all its trees on them.

**What this run does:**
1. Finds each training sequence's instrument kind from its own targets (the step size). This uses training
   labels, which is allowed; nothing about a sequence's kind is ever taken from `seq_ix`.
2. Trains LightGBM for `t0` and `t1` on the slow sequences only, with v4's 640 features and v4's settings.
3. Compares it with v4's general model **on the same validation rows**:
   - with **perfect routing** (true kind known): is a specialist better at all?
   - with a **causal routing rule** that works at test time: "if few different price patterns have been seen so far
     in this sequence, use the specialist". Several thresholds are tried; the threshold is chosen on sequences
     0-99 and judged on 100-749.

**Before running:** *Add Input* → `iml-v4-models` (v4's model files, for the comparison) and the competition data.
Nothing else. Internet ON, Accelerator None. Takes about 2.5 hours.

**Constrained-rules check:** LightGBM + hand-crafted causal features; training and validation data only; the
routing rule uses only rows 0..t of the same sequence and resets on every new sequence.
"""),
    code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet")
VAL_PATH = find_file("validation.parquet")
BASE_PATHS = [find_file("model_t0.txt"), find_file("model_t1.txt")]
print(TRAIN_PATH, VAL_PATH, BASE_PATHS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from metric import weighted_pearson
from features import RAW_COLS, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import PredictionModel, load_booster
from postproc import sums2, score_sums, report_gain, bootstrap_gain
base = [load_booster(p) for p in BASE_PATHS]
assert all(len(b.feature_name()) == 640 for b in base), "attach iml-v4-models (v4's files) and no other model files"
print("v4 general model for the comparison: found")
"""),
    md("""
## 2. Settings
Everything as v4 (same 640 features, same LightGBM settings, every 20th row), except **which sequences** are used.
"""),
    code("""
SEED = 42
SLOW_UNITS = (0.657, 0.469)          # target step sizes of the two slow instruments
N_ES_SEQ, ES_STRIDE = 100, 4
REPORT_STRIDE = 2
TRAIN_STRIDE = 20
MAX_TREES = 550
SEL_NAMES = """ + json.dumps(_V4_NAMES) + """
PARAMS = dict(objective="regression", learning_rate=0.07, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.5,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, metric="None", verbose=-1, seed=SEED,
              num_threads=os.cpu_count())
def feval_wp(preds, data):
    return "wpearson", weighted_pearson(data.get_label(), preds), True
"""),
    md("""
## 3. The instrument kind of every sequence (from its targets: the smallest non-zero |t0| is the step size)
"""),
    code("""
def kinds(path):
    pf = pq.ParquetFile(path); out = []
    for g in range(pf.num_row_groups):
        y = pf.read_row_group(g, columns=["t0"])["t0"].to_numpy()
        nz = np.abs(y[y != 0])
        out.append(round(float(nz.min()), 3) if len(nz) else 0.0)
    return np.array(out)
t = time.time()
K_TR, K_VA = kinds(TRAIN_PATH), kinds(VAL_PATH)
print(f"kinds found in {time.time()-t:.0f}s")
for name, K in (("train", K_TR), ("validation", K_VA)):
    u, c = np.unique(K, return_counts=True); print(name, dict(zip(u.tolist(), c.tolist())))
slow_tr = np.flatnonzero(np.isin(K_TR, SLOW_UNITS))
es_groups = np.array([g for g in range(N_ES_SEQ) if K_VA[g] in SLOW_UNITS])
print("slow training sequences:", len(slow_tr), "| slow early-stopping sequences:", len(es_groups))
"""),
    md("## 4. Train the specialist (slow sequences only)"),
    code("""
s_groups, s_idx = plan_features(SEL_NAMES)
builder = lambda X: build_selected(X, s_groups, s_idx)
t = time.time()
X_tr, Y_tr, _ = load_feature_rows(TRAIN_PATH, slow_tr, row_stride=TRAIN_STRIDE, builder=builder)
X_es, Y_es, _ = load_feature_rows(VAL_PATH, es_groups, row_stride=ES_STRIDE, builder=builder, verbose_every=0)
print("train:", X_tr.shape, f"{X_tr.nbytes/1e9:.1f} GB | early-stop:", X_es.shape, f"| {time.time()-t:.0f}s")
y_tr = [np.ascontiguousarray(np.clip(Y_tr[:, k], -2, 2)) for k in range(2)]
y_es = [np.ascontiguousarray(np.clip(Y_es[:, k], -2, 2)) for k in range(2)]
d_tr = lgb.Dataset(X_tr, y_tr[0], weight=np.abs(y_tr[0]), feature_name=SEL_NAMES, params=PARAMS).construct()
d_es = lgb.Dataset(X_es, y_es[0], weight=np.abs(y_es[0]), reference=d_tr, params=PARAMS).construct()
del X_tr, X_es; gc.collect()
boosters = []
for k, name in enumerate(["t0", "t1"]):
    d_tr.set_label(y_tr[k]); d_tr.set_weight(np.abs(y_tr[k])); d_es.set_label(y_es[k]); d_es.set_weight(np.abs(y_es[k]))
    t = time.time()
    b = lgb.train(PARAMS, d_tr, num_boost_round=MAX_TREES, valid_sets=[d_es], valid_names=["es"], feval=feval_wp,
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(50)])
    print(f"{name}: best #trees = {b.best_iteration}, {time.time()-t:.0f}s"); boosters.append(b)
del d_tr, d_es; gc.collect()
for b, name in zip(boosters, ["t0", "t1"]):
    b.save_model(f"model_slow_{name}.txt", num_iteration=b.best_iteration)
"""),
    md("""
## 5. Specialist vs the general v4 model on the same validation rows
For every validation sequence we predict with both models and record, per row, how many different price
patterns of instrument 0 have been seen so far in that sequence (causal: rows 0..t only).
"""),
    code("""
P0 = [RAW_COLS.index(f"i0_p{i}") for i in range(22)]
N_VAL = len(K_VA)
Y, PS, PG, CNT = [], [], [], []
t = time.time()
for i, (s_ix, step, need, X, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(N_VAL))):
    rows = need & (step % REPORT_STRIDE == 0)
    F = builder(X)[rows]
    Y.append(Yt[rows])
    PS.append(np.column_stack([b.predict(F, num_iteration=b.best_iteration) for b in boosters]))
    PG.append(np.column_stack([b.predict(F) for b in base]))
    keys = np.round(X[:, P0].astype(np.float64), 4)
    _, first = np.unique(keys, axis=0, return_index=True)
    new = np.zeros(len(X), dtype=np.int64); new[first] = 1
    CNT.append(np.cumsum(new)[rows])                       # distinct patterns seen up to and including row t
    if (i + 1) % 100 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
Y, PS, PG, CNT = np.stack(Y), np.stack(PS), np.stack(PG), np.stack(CNT)
SLOWSEQ = np.isin(K_VA, SLOW_UNITS)
"""),
    code("""
S_gen = sums2(Y, PG)
rep, lock, all_ = np.arange(100, 300), np.arange(300, N_VAL), np.arange(100, N_VAL)
P_oracle = np.where(SLOWSEQ[:, None, None], PS, PG)
S_oracle = sums2(Y, P_oracle)
print("=== PERFECT ROUTING (true kind known; shows whether a specialist helps at all)")
for name, idx in (("100-299", rep), ("300-749", lock), ("ALL 100-749", all_)):
    report_gain(f"{name}: oracle routing vs v4", S_oracle, S_gen, idx)
for u in SLOW_UNITS:
    idx = np.array([i for i in all_ if K_VA[i] == u])
    report_gain(f"  only step {u} sequences (100-749)", sums2(Y[idx], PS[idx]), sums2(Y[idx], PG[idx]), np.arange(len(idx)))

print("=== CAUSAL ROUTING: specialist when at most T price patterns have been seen so far")
choose = np.arange(0, 100)
best_T, best_s = None, -9
for T in (4, 6, 8, 10, 12, 16, 20, 30, 45):
    PR = np.where((CNT <= T)[..., None], PS, PG)
    S_r = sums2(Y, PR)
    s_choose = score_sums(S_r[choose])[0] - score_sums(S_gen[choose])[0]
    s_all = score_sums(S_r[all_])[0] - score_sums(S_gen[all_])[0]
    print(f"  T={T:>3}: gain on 0-99 (choose) {s_choose:+.4f} | on 100-749 (judge) {s_all:+.4f}")
    if s_choose > best_s: best_T, best_s = T, s_choose
PR = np.where((CNT <= best_T)[..., None], PS, PG); S_r = sums2(Y, PR)
print(f"chosen on 0-99: T = {best_T}")
for name, idx in (("100-299", rep), ("300-749", lock), ("ALL 100-749", all_)):
    report_gain(f"{name}: routing T={best_T} vs v4", S_r, S_gen, idx)
json.dump(dict(version="slow_specialist", seed=SEED, slow_units=list(SLOW_UNITS), trees=[b.best_iteration for b in boosters],
               route_T=best_T, n_train_seq=int(len(slow_tr))), open("model_slow_info.json", "w"), indent=1)
"""),
    md("Download `model_slow_t0.txt`, `model_slow_t1.txt`, `model_slow_info.json` and save the log."),
]
save(slow_nb, "16_train_slow.ipynb")


# ---------------------------------------------------------------- FINAL MODELS ON TRAIN + VALIDATION (more sequences)
def make_full(kind, stride=20, out_name=None):
    """kind 'v3': the main t0 model (v3's 600 features, 495 trees).
       kind 'v4': the main t1 model (v4's 640 features, 467 trees) and the fallback t0 model (v4 features, 250 trees)."""
    if kind == "v3":
        feat_code = "SEL_NAMES = list(FEATURE_NAMES)                     # v3's 600 features"
        jobs = '[("t0", 1, 495, "model_full_t0_v3.txt")]           # (target, column, trees, file)'
        base = "`iml-tabular-models-mlpafterv3` (v3's model files)"
        title = "the main t0 model (v3 configuration)"
    else:
        feat_code = "SEL_NAMES = " + json.dumps(_V4_NAMES) + "   # v4's 640 features"
        jobs = '[("t1", 2, 467, "model_full_t1_v4.txt"), ("t0", 1, 250, "model_full_t0_v4_250.txt")]'
        base = "`iml-v4-models` (v4's model files)"
        title = "the main t1 model and the fallback t0 model (v4 configuration)"
    cells = [
        md(f"""
# Alpha Connectome: Constrained: final models on train + validation ({kind})
**Why:** our experiments showed that the number of training sequences is the strongest lever we have
(half the sequences cost -0.0094; a specialist trained on fewer sequences lost -0.004). This notebook trains
{title} on **all 5,190 training sequences plus all 750 validation sequences** (+14% sequences).

**What stays the same:** exactly the features, settings and tree counts that were validated before. Nothing is
chosen here, because no validation data is left to choose with: the number of trees is fixed in advance.

**How we check it without validation data:** the new model's predictions are compared with the validated
model's on public-test rows (they should be very similar, correlation above about 0.97), and the row-by-row
code is checked against batch predictions. The final check is one public-leaderboard submission.
Nothing is fitted on test data; it is only used to compare two models' outputs.

**Before running:** *Add Input* → the competition data and {base}, nothing else.
Internet ON, Accelerator None. Takes about 2-2.5 hours.

**Constrained-rules check:** LightGBM + hand-crafted causal features; only `train.parquet` and
`validation.parquet` are used for training (the rules allow both).
"""),
        code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet")
VAL_PATH = find_file("validation.parquet")
TEST_PATH = find_file("public_test_features.parquet")
OLD_PATHS = {"t0": find_file("model_t0.txt"), "t1": find_file("model_t1.txt")}
print(TRAIN_PATH, VAL_PATH, TEST_PATH, OLD_PATHS)
"""),
        md("## 1. Our code files"),
        writefile("metric.py"),
        writefile("features.py"),
        writefile("data.py"),
        writefile("mlp.py"),
        writefile("model.py"),
        writefile("postproc.py"),
        code("""
from features import FEATURE_NAMES, RAW_COLS, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import PredictionModel, load_booster
"""),
        md("## 2. Settings (all fixed in advance from the validated runs)"),
        code(f"""
SEED = 42
TRAIN_STRIDE = {stride}
{feat_code}
JOBS = {jobs}
PARAMS = dict(objective="regression", learning_rate=0.07, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.5,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, metric="None", verbose=-1, seed=SEED,
              num_threads=os.cpu_count())
"""),
        md("""
## 3. Features for every training AND validation sequence
The two parts are kept as two arrays and handed to LightGBM as a list, so no 15 GB copy is ever made.
"""),
        code("""
s_groups, s_idx = plan_features(SEL_NAMES)
builder = lambda X: build_selected(X, s_groups, s_idx)
t = time.time()
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups; n_va = pq.ParquetFile(VAL_PATH).num_row_groups
X_a, Y_a, _ = load_feature_rows(TRAIN_PATH, np.arange(n_tr), row_stride=TRAIN_STRIDE, builder=builder)
print("train part:", X_a.shape, f"{X_a.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
X_b, Y_b, _ = load_feature_rows(VAL_PATH, np.arange(n_va), row_stride=TRAIN_STRIDE, builder=builder)
print("validation part:", X_b.shape, f"{X_b.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
Y_all = np.vstack([Y_a, Y_b])
print(f"{n_tr} + {n_va} sequences, {len(Y_all):,} rows")
"""),
        md("## 4. Train with the fixed number of trees (no early stopping: there is nothing left to stop on)"),
        code("""
y0 = np.ascontiguousarray(np.clip(Y_all[:, 0], -2, 2))
d_all = lgb.Dataset([X_a, X_b], y0, weight=np.abs(y0), feature_name=SEL_NAMES, params=PARAMS).construct()
del X_a, X_b; gc.collect()
models = {}
for target, col, trees, fname in JOBS:
    y = np.ascontiguousarray(np.clip(Y_all[:, col - 1], -2, 2))
    d_all.set_label(y); d_all.set_weight(np.abs(y))
    t = time.time()
    b = lgb.train(PARAMS, d_all, num_boost_round=trees, callbacks=[lgb.log_evaluation(0)])
    b.save_model(fname)
    models[fname] = (target, b)
    print(f"{fname}: {target}, {trees} trees, {time.time()-t:.0f}s, {os.path.getsize(fname)/1e6:.1f} MB")
del d_all; gc.collect()
"""),
        md("""
## 5. Checks
1. New vs validated model on 20 public-test sequences: correlation of predictions (should be high, about 0.97+)
   and the ratio of their spreads (should be near 1).
2. The row-by-row code gives the same numbers as batch prediction.
"""),
        code("""
old = {k: load_booster(p) for k, p in OLD_PATHS.items()}
pf = pq.ParquetFile(TEST_PATH)
cols = ["seq_ix", "step_in_seq", "need_prediction"] + RAW_COLS
rows_new, rows_old = {f: [] for f in models}, {f: [] for f in models}
for g in range(min(20, pf.num_row_groups)):
    d = pf.read_row_group(g, columns=cols).to_pandas()
    for s, q in d.groupby("seq_ix", sort=False):
        q = q.sort_values("step_in_seq"); X = q[RAW_COLS].to_numpy(np.float32)
        keep = q.need_prediction.to_numpy() & (q.step_in_seq.to_numpy() % 5 == 0)
        for fname, (target, b) in models.items():
            ob = old[target]
            gn, ix = plan_features(b.feature_name()); go, ixo = plan_features(ob.feature_name())
            rows_new[fname].append(b.predict(build_selected(X, gn, ix)[keep]))
            n_old = int(fname.split("_")[-1].split(".")[0]) if fname.endswith("_250.txt") else None
            rows_old[fname].append(ob.predict(build_selected(X, go, ixo)[keep], num_iteration=n_old))
for fname in models:
    a, o = np.concatenate(rows_new[fname]), np.concatenate(rows_old[fname])
    print(f"{fname}: correlation with the validated model {np.corrcoef(a, o)[0, 1]:.4f} | spread ratio {a.std() / o.std():.3f} | rows {len(a):,}")

# row-by-row == batch for each new file
for fname, (target, b) in models.items():
    json.dump(dict(use_mlp=False), open("chk_info.json", "w"))
    pm = PredictionModel(fname, fname, info_path="chk_info.json")
    s_ix, step, need, X, Y = next(iter_sequences(VAL_PATH, [0]))
    n = 3000
    online = np.array([p for p in (pm.predict(s_ix, bool(need[i]), X[i].astype(np.float32)) for i in range(n)) if p is not None])[:, 0]
    gn, ix = plan_features(b.feature_name())
    batch = np.clip(b.predict(build_selected(X[:n], gn, ix)[need[:n]]), -2, 2)
    print(f"{fname}: row by row vs batch max diff {np.abs(online - batch).max():.2e}")
json.dump(dict(version="full_train_plus_val_" + "KIND", files=list(models), trees={f: m[1].num_trees() for f, m in models.items()},
               n_seq=int(n_tr + n_va)), open("model_full_info_KIND.json", "w"), indent=1)
print("saved:", list(models))
""".replace("KIND", kind)),
        md("Download the `model_full_*.txt` files and `model_full_info_*.json`, and save the log."),
    ]
    if stride != 20:                                # every model file gets the stride in its name
        for c in cells:
            if c["cell_type"] == "code":
                c["source"] = [ln.replace("model_full_", f"model_full{stride}_") for ln in c["source"]]
            else:
                c["source"] = [ln.replace("every 20th row", f"every {stride}th row") for ln in c["source"]]
        cells.insert(1, md(f"**More rows:** this version keeps every {stride}th row of each sequence instead of every 20th "
                              f"(+{round(20 / stride * 100 - 100)}% rows). Every 10th would not fit in Kaggle's 30 GB of memory."))
    save(cells, out_name or f"17_train_full_{kind}.ipynb")


make_full("v3")
make_full("v4")


# ---------------------------------------------------------------- MORE ROWS: the same final models with every 16th row
make_full("v3", stride=16, out_name="19_train_full16_v3.ipynb")
make_full("v4", stride=16, out_name="19_train_full16_v4.ipynb")

# ---------------------------------------------------------------- THE MLP ON TRAIN + VALIDATION
mlp_full = [
    md("""
# Alpha Connectome: Constrained: the MLP retrained on train + validation
Same recipe as the tuned MLP that is in our package (scikit-learn `MLPRegressor`, 600 -> 256 -> 128 -> 2, ReLU,
`alpha` 10, step size 0.001 shrinking by 0.85 per pass, batch 2048, 1.2M rows per pass drawn with probability
proportional to |target|), but trained on **all 5,190 training + 750 validation sequences**, for exactly
**10 passes** (the pass the tuning run found best). No early stopping: no validation data is left.

The scaler (mean and standard deviation of every feature) is computed on the same training rows.

**Check without validation data:** its predictions are compared with the tuned MLP's on 20 public-test
sequences (correlation should be high), and numpy == scikit-learn is checked. Nothing is fitted on test data.

**Before running:** *Add Input* → the competition data and `iml-mlp-tuned` (the tuned MLP, for the comparison).
Internet ON, Accelerator None. Takes about 1.5-2 hours. No deep-learning framework is used.
"""),
    code(V4_SETUP + """
import sklearn
from sklearn.neural_network import MLPRegressor
print("scikit-learn", sklearn.__version__)
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet")
TEST_PATH = find_file("public_test_features.parquet"); OLD_MLP = find_file("mlp.npz")
print(TRAIN_PATH, VAL_PATH, TEST_PATH, OLD_MLP)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    code("""
from features import FEATURE_NAMES, N_FEATURES, RAW_COLS, build_features_vectorized
from data import load_feature_rows
from mlp import Scaler, save_mlp, MLPPredictor
SEED, TRAIN_STRIDE, BATCH, ROWS_PER_PASS, PASSES, LR_DECAY = 42, 20, 2048, 1_200_000, 10, 0.85
HIDDEN, ALPHA, LR = (256, 128), 10, 1e-3
"""),
    md("## 2. Load train + validation rows once (the same 600 features as v3), then standardize them in place"),
    code("""
t = time.time()
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups; n_va = pq.ParquetFile(VAL_PATH).num_row_groups
X_a, Y_a, _ = load_feature_rows(TRAIN_PATH, np.arange(n_tr), row_stride=TRAIN_STRIDE)
X_b, Y_b, _ = load_feature_rows(VAL_PATH, np.arange(n_va), row_stride=TRAIN_STRIDE)
print("train part", X_a.shape, "| validation part", X_b.shape, f"| {time.time()-t:.0f}s")
parts, Y = [X_a, X_b], np.vstack([Y_a, Y_b])
CH = 200_000
tot, tot2, n = np.zeros(N_FEATURES), np.zeros(N_FEATURES), 0
for X in parts:
    for i in range(0, len(X), CH):
        c = X[i:i + CH].astype(np.float64); tot += c.sum(0); tot2 += (c * c).sum(0)
    n += len(X)
mean = tot / n; std = np.sqrt(np.maximum(tot2 / n - mean * mean, 0.0))
sc = Scaler(mean, std)
for X in parts:
    for i in range(0, len(X), CH):
        sc.transform(X[i:i + CH], out=X[i:i + CH])
offsets = np.r_[0, np.cumsum([len(X) for X in parts])]
def rows(idx):                                   # gather rows from the two parts without joining them
    out = np.empty((len(idx), N_FEATURES), dtype=np.float32)
    for j, X in enumerate(parts):
        m = (idx >= offsets[j]) & (idx < offsets[j + 1])
        out[m] = X[idx[m] - offsets[j]]
    return out
y = np.clip(Y, -2, 2).astype(np.float32)
w = np.abs(y).mean(1).astype(np.float64); p_draw = w / w.sum()
print(f"{n:,} rows, standardized, {time.time()-t:.0f}s")
"""),
    md("## 3. Train: exactly 10 passes"),
    code("""
mlp = MLPRegressor(hidden_layer_sizes=HIDDEN, activation="relu", solver="adam", alpha=ALPHA, batch_size=BATCH,
                   learning_rate_init=LR, shuffle=True, random_state=SEED, tol=0.0, n_iter_no_change=10_000)
r = np.random.default_rng(SEED + 1)
t = time.time()
for ep in range(1, PASSES + 1):
    idx = np.sort(r.choice(n, ROWS_PER_PASS, p=p_draw))
    mlp.partial_fit(rows(idx), y[idx])
    print(f"   pass {ep:2d} done, {time.time()-t:.0f}s")
    try:
        mlp._optimizer.learning_rate_init *= LR_DECAY
    except AttributeError:
        pass
save_mlp("mlp_full.npz", sc, mlp.coefs_, mlp.intercepts_, names=list(FEATURE_NAMES))
print("saved mlp_full.npz", os.path.getsize("mlp_full.npz") / 1e6, "MB")
"""),
    md("## 4. Checks: numpy == scikit-learn, and similarity to the tuned MLP on public-test rows"),
    code("""
new, old = MLPPredictor("mlp_full.npz"), MLPPredictor(OLD_MLP)
chk = rows(np.arange(0, n, max(1, n // 2000))[:2000])
# numpy forward pass on standardized rows vs scikit-learn on the same rows
Z = chk; ref = mlp.predict(Z)
h = Z
for W_, b_ in zip(new.W[:-1], new.b[:-1]):
    h = np.maximum(h @ W_ + b_, 0)
mine = h @ new.W[-1] + new.b[-1]
print(f"numpy == scikit-learn: max diff {np.abs(mine - ref).max():.1e}")
pf = pq.ParquetFile(TEST_PATH); a, o = [], []
for g in range(min(20, pf.num_row_groups)):
    q = pf.read_row_group(g).to_pandas()
    for s, qq in q.groupby("seq_ix", sort=False):
        qq = qq.sort_values("step_in_seq"); X = qq[RAW_COLS].to_numpy(np.float32)
        keep = qq.need_prediction.to_numpy() & (qq.step_in_seq.to_numpy() % 5 == 0)
        F = build_features_vectorized(X)[keep]
        a.append(new.predict(F)); o.append(old.predict(F))
a, o = np.vstack(a), np.vstack(o)
for k in range(2):
    print(f"t{k}: correlation with the tuned MLP {np.corrcoef(a[:, k], o[:, k])[0, 1]:.4f} | spread ratio {a[:, k].std() / o[:, k].std():.3f}")
json.dump(dict(version="mlp_full_train_plus_val", passes=PASSES, alpha=ALPHA, hidden=list(HIDDEN), n_rows=int(n)), open("mlp_full_info.json", "w"), indent=1)
"""),
    md("Download `mlp_full.npz` and `mlp_full_info.json`, and save the log."),
]
save(mlp_full, "18_mlp_full.ipynb")


# ---------------------------------------------------------------- NEW DIRECTION 1: BIGGER TREES (train only, judged on validation)
big = [
    md("""
# Alpha Connectome: Constrained: bigger trees
**Why:** every tree setting we use (63 leaves, at least 1,000 rows per leaf, learning rate 0.07) was chosen for
v2, when we trained on about 1/8 of today's data. Our later "tree settings" tests ran on small models, where the
differences were noise. With 5 million training rows, **bigger trees** (more leaves) can learn more detailed
patterns without overfitting. This is the standard lever once a gradient-boosting model gets much more data.

**What this run does:** the same as v4 (same 640 features, all 5,190 training sequences, every 20th row, early
stopping on validation sequences 0-99), but with bigger trees:
- `leaves127`: 127 leaves, at least 1,000 rows per leaf,
- `leaves255`: 255 leaves, at least 500 rows per leaf.

Each is compared with v4 **on the same validation rows** (100-299, the locked 300-749, and all 650), with
bootstrap ranges. Bigger trees are also slower to evaluate, so the notebook measures the time per row of each
setting against v4 in the same session.

**Before running:** *Add Input* → `iml-v4-models` and the competition data, nothing else.
Internet ON, Accelerator None. Takes about 4-5 hours.

**Constrained-rules check:** LightGBM + our hand-crafted causal features, training data only (validation only
judges).
"""),
    code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet")
BASE_PATHS = [find_file("model_t0.txt"), find_file("model_t1.txt")]
print(TRAIN_PATH, VAL_PATH, BASE_PATHS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from metric import weighted_pearson
from features import plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import PredictionModel, load_booster
from postproc import sums2, score_sums, report_gain
base = [load_booster(p) for p in BASE_PATHS]
assert all(len(b.feature_name()) == 640 for b in base), "attach iml-v4-models only"
"""),
    code("""
SEED = 42
TRAIN_STRIDE, ES_STRIDE, REPORT_STRIDE, N_ES = 20, 4, 2, 100
MAX_TREES = 550
SEL_NAMES = """ + json.dumps(_V4_NAMES) + """
BASE_PARAMS = dict(objective="regression", learning_rate=0.07, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1,
                   lambda_l2=10.0, metric="None", verbose=-1, seed=SEED, num_threads=os.cpu_count(),
                   feature_pre_filter=False)   # the binned data is shared by settings with different min_data_in_leaf
CONFIGS = [dict(name="leaves127", num_leaves=127, min_data_in_leaf=1000),
           dict(name="leaves255", num_leaves=255, min_data_in_leaf=500)]
def feval_wp(preds, data):
    return "wpearson", weighted_pearson(data.get_label(), preds), True
"""),
    md("## 2. Features (built once), then train every setting"),
    code("""
s_groups, s_idx = plan_features(SEL_NAMES)
builder = lambda X: build_selected(X, s_groups, s_idx)
t = time.time()
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups
X_tr, Y_tr, _ = load_feature_rows(TRAIN_PATH, np.arange(n_tr), row_stride=TRAIN_STRIDE, builder=builder)
X_es, Y_es, _ = load_feature_rows(VAL_PATH, np.arange(N_ES), row_stride=ES_STRIDE, builder=builder, verbose_every=0)
print("train", X_tr.shape, "| early-stop", X_es.shape, f"| {time.time()-t:.0f}s")
y_tr = [np.ascontiguousarray(np.clip(Y_tr[:, k], -2, 2)) for k in range(2)]
y_es = [np.ascontiguousarray(np.clip(Y_es[:, k], -2, 2)) for k in range(2)]
p0 = dict(BASE_PARAMS, num_leaves=63, min_data_in_leaf=1000)
d_tr = lgb.Dataset(X_tr, y_tr[0], weight=np.abs(y_tr[0]), feature_name=SEL_NAMES, params=p0).construct()
d_es = lgb.Dataset(X_es, y_es[0], weight=np.abs(y_es[0]), reference=d_tr, params=p0).construct()
del X_tr, X_es; gc.collect()
MODELS = {}
for cfg in CONFIGS:
    params = dict(BASE_PARAMS, num_leaves=cfg["num_leaves"], min_data_in_leaf=cfg["min_data_in_leaf"])
    MODELS[cfg["name"]] = []
    for k in range(2):
        d_tr.set_label(y_tr[k]); d_tr.set_weight(np.abs(y_tr[k])); d_es.set_label(y_es[k]); d_es.set_weight(np.abs(y_es[k]))
        t = time.time()
        b = lgb.train(params, d_tr, num_boost_round=MAX_TREES, valid_sets=[d_es], valid_names=["es"], feval=feval_wp,
                      callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
        print(f"{cfg['name']} t{k}: {b.best_iteration} trees, {time.time()-t:.0f}s")
        b.save_model(f"model_{cfg['name']}_t{k}.txt", num_iteration=b.best_iteration)
        MODELS[cfg["name"]].append(load_booster(f"model_{cfg['name']}_t{k}.txt"))
del d_tr, d_es; gc.collect()
"""),
    md("## 3. Every setting vs v4 on the same validation rows"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups
Y, P = [], {name: [] for name in ["v4"] + list(MODELS)}
for s_ix, step, need, X, Yt in iter_sequences(VAL_PATH, np.arange(n_va)):
    rows = need & (step % REPORT_STRIDE == 0); F = builder(X)[rows]; Y.append(Yt[rows])
    P["v4"].append(np.column_stack([b.predict(F) for b in base]))
    for name, bs in MODELS.items():
        P[name].append(np.column_stack([b.predict(F) for b in bs]))
Y = np.stack(Y); S = {k: sums2(Y, np.stack(v)) for k, v in P.items()}
for name in MODELS:
    print(f"=== {name} (trees t0 {MODELS[name][0].num_trees()}, t1 {MODELS[name][1].num_trees()})")
    for label, idx in (("100-299", np.arange(100, 300)), ("LOCKED 300-749", np.arange(300, n_va)), ("ALL 100-749", np.arange(100, n_va))):
        report_gain(f"{label}: {name} vs v4", S[name], S["v4"], idx)
"""),
    md("## 4. Time per row of each setting vs v4, in this same session (the ratio is what matters)"),
    code("""
json.dump(dict(use_mlp=False), open("t_info.json", "w"))
s_ix, step, need, X, _ = next(iter_sequences(VAL_PATH, [N_ES]))
def us_per_row(f0, f1):
    pm = PredictionModel(f0, f1, info_path="t_info.json"); best = 1e9
    for _ in range(2):
        pm.current_seq_ix = None; t = time.perf_counter()
        for i in range(4000): pm.predict(0, True, X[i].astype(np.float32))
        best = min(best, (time.perf_counter() - t) / 4000 * 1e6)
    return best
ref = us_per_row(BASE_PATHS[0], BASE_PATHS[1])
print(f"v4: {ref:.0f} us/row")
for name in MODELS:
    u = us_per_row(f"model_{name}_t0.txt", f"model_{name}_t1.txt")
    print(f"{name}: {u:.0f} us/row = {u / ref:.2f} x v4")
"""),
    md("Download the `model_leaves*_t*.txt` files and save the log."),
]
save(big, "20_train_bigtrees.ipynb")

# ---------------------------------------------------------------- NEW DIRECTION 2: A LINEAR MODEL IN THE BLEND
lin = [
    md("""
# Alpha Connectome: Constrained: a linear model as a third blend member
**Why:** our blend has trees (LightGBM) and an MLP. A **linear model** (Ridge regression: one weighted sum of the
standardized features) is a third, very different kind of model, so its mistakes differ from both. It costs about
1 microsecond per row at inference, so it fits in the time we have spare.

**What this run does:**
1. Fits Ridge regression for `t0` and `t1` on all 5,190 **training** sequences (every 20th row, weight = |target|),
   with the same standardization the MLP uses (mean/std from training rows, capped at +-6). It never stores the
   big feature matrix: it adds up the small 600 x 600 "sums of products" sequence by sequence.
2. Predicts every validation sequence with the current banked parts (v3 t0, v4 t1, the tuned MLP) and with Ridge.
3. Chooses Ridge's strength and the three blend weights on validation sequences **0-299**, and judges the new blend
   against the current blend (0.8 trees + 0.2 MLP) on the **locked 300-749**, with a bootstrap range.

**Before running:** *Add Input* → `iml-tabular-models-mlpafterv3` (v3), `iml-v4-models`, `iml-mlp-tuned` and the
competition data. Internet ON, Accelerator None. Takes about 1.5-2 hours.

**Constrained-rules check:** linear models are on the allowed list; training data only (validation only chooses
and judges).
"""),
    code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet"); MLP_PATH = find_file("mlp.npz")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
print(TRAIN_PATH, VAL_PATH, MLP_PATH, MODEL_DIRS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from features import FEATURE_NAMES, N_FEATURES, plan_features, build_selected, build_features_vectorized
from data import iter_sequences
from model import load_booster
from mlp import MLPPredictor, Scaler, X_CLIP
from postproc import sums2, score_sums, report_gain, wp_sums, wp_from_sums
v3 = v4 = None
for d in MODEL_DIRS:
    b = [load_booster(os.path.join(d, f"model_t{k}.txt")) for k in range(2)]
    if b[0].feature_name() == list(FEATURE_NAMES): v3 = b
    elif len(b[0].feature_name()) == 640: v4 = b
assert v3 is not None and v4 is not None, "attach both v3 (iml-tabular-models-mlpafterv3) and v4 (iml-v4-models)"
mlp = MLPPredictor(MLP_PATH); assert mlp.names == list(FEATURE_NAMES)
sc = Scaler(mlp.mean, np.zeros(1)); sc.inv_std = mlp.inv_std          # the MLP's own standardization
g4, i4 = plan_features(v4[1].feature_name())
"""),
    md("## 2. Ridge: add up the weighted sums of products over the training sequences (memory stays small)"),
    code("""
TRAIN_STRIDE = 20
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups
D = N_FEATURES + 1                                                    # + a constant column for the intercept
G = np.zeros((2, D, D)); B = np.zeros((2, D)); t = time.time()
for i, (s_ix, step, need, X, Yt) in enumerate(iter_sequences(TRAIN_PATH, np.arange(n_tr))):
    rows = need & (step % TRAIN_STRIDE == 0)
    Z = sc.transform(build_features_vectorized(X)[rows]).astype(np.float64)
    Z = np.hstack([Z, np.ones((len(Z), 1))])
    y = np.clip(Yt[rows], -2, 2)
    for k in range(2):
        wz = Z * np.abs(y[:, k])[:, None]
        G[k] += wz.T @ Z; B[k] += wz.T @ y[:, k]
    if (i + 1) % 500 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
ALPHAS = [1e2, 1e3, 1e4, 1e5, 1e6]
COEF = {}
for a in ALPHAS:
    for k in range(2):
        R = np.eye(D) * a; R[-1, -1] = 0.0                            # the intercept is not penalised
        COEF[(a, k)] = np.linalg.solve(G[k] + R, B[k])
print("Ridge fitted for", ALPHAS, f"| {time.time()-t:.0f}s")
"""),
    md("## 3. Predict the validation sequences with every part"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups; STRIDE = 2
Y, L, M, R = [], [], [], {a: [] for a in ALPHAS}
for s_ix, step, need, X, Yt in iter_sequences(VAL_PATH, np.arange(n_va)):
    rows = need & (step % STRIDE == 0)
    F3 = build_features_vectorized(X)[rows]; F4 = build_selected(X, g4, i4)[rows]
    Y.append(Yt[rows])
    L.append(np.column_stack([v3[0].predict(F3), v4[1].predict(F4)]))
    M.append(mlp.predict(F3))
    Z = np.hstack([sc.transform(F3.copy()).astype(np.float64), np.ones((len(F3), 1))])
    for a in ALPHAS:
        R[a].append(np.column_stack([Z @ COEF[(a, 0)], Z @ COEF[(a, 1)]]))
Y, L, M = np.stack(Y), np.stack(L), np.stack(M); R = {a: np.stack(v) for a, v in R.items()}
choose, lock = np.arange(0, 300), np.arange(300, n_va)
for a in ALPHAS:
    s = score_sums(sums2(Y[choose], R[a][choose]))
    c = [np.corrcoef(R[a][..., k].ravel(), L[..., k].ravel())[0, 1] for k in range(2)]
    print(f"Ridge alpha {a:g}: alone on 0-299 WP {s[0]:.4f} (t0 {s[1]:.4f}, t1 {s[2]:.4f}) | correlation with LightGBM t0 {c[0]:.2f}, t1 {c[1]:.2f}")
"""),
    md("""
## 4. Choose Ridge's strength and the blend weights on 0-299, judge on the locked 300-749
Blend per target: `a x LightGBM + b x MLP + c x Ridge` with a + b + c = 1, in steps of 0.05.
"""),
    code("""
def wsum(k, a, b, c, ridge):
    return a * L[..., k] + b * M[..., k] + c * ridge[..., k]
grid = [(round(a, 2), round(b, 2), round(1 - a - b, 2)) for a in np.arange(0.5, 1.0001, 0.05) for b in np.arange(0, 0.5001, 0.05) if a + b <= 1.0001]
best = {}
for alpha in ALPHAS:
    for k in range(2):
        for (a, b, c) in grid:
            r = wp_from_sums(wp_sums(Y[choose][..., k], wsum(k, a, b, c, R[alpha])[choose]).sum(0))
            if (k not in best) or r > best[k][0]: best[k] = (r, alpha, (a, b, c))
for k in range(2):
    print(f"t{k}: chosen on 0-299 -> Ridge alpha {best[k][1]:g}, weights trees/MLP/Ridge {tuple(float(v) for v in best[k][2])} (score {best[k][0]:.4f})")
cur = np.stack([0.8 * L[..., k] + 0.2 * M[..., k] for k in range(2)], axis=-1)
new = np.stack([wsum(k, *best[k][2], R[best[k][1]]) for k in range(2)], axis=-1)
S_cur, S_new = sums2(Y, cur), sums2(Y, new)
report_gain("CHOSEN ON 0-299: new blend vs current", S_new, S_cur, choose)
report_gain("LOCKED 300-749: new blend vs current", S_new, S_cur, lock)
for k in range(2):
    np.savez(f"linear_t{k}.npz", coef=COEF[(best[k][1], k)], alpha=best[k][1], weights=np.array(best[k][2]))
print("saved linear_t0.npz, linear_t1.npz (coefficients on the MLP's standardized features, last one = intercept)")
"""),
    md("Download `linear_t0.npz`, `linear_t1.npz` and save the log."),
]
save(lin, "21_linear_blend.ipynb")


# ---------------------------------------------------------------- LINEAR MEMBER REFIT ON TRAIN + VALIDATION (for the package)
lin_full = [
    md("""
# Alpha Connectome: Constrained: the linear blend member, refitted on train + validation
`21_linear_blend` showed that a Ridge model as a third blend member adds **+0.0005 [+0.0001, +0.0009]** on the
locked validation sequences (t0 only: 0.65 trees + 0.25 MLP + 0.10 Ridge, Ridge strength 1e6).
Like every model in our v7 package, it is now refitted once on **all 5,190 training + 750 validation sequences**,
with the settings already chosen (no tuning here).

It uses the **same standardization as the package's MLP** (read from its `mlp.npz`: mean, 1/std, capped at +-6),
and writes `linear.npz`: that standardization, the feature names and the coefficients for t0 and t1.

**Check:** Ridge has only 601 numbers per target and millions of rows, so its score on the rows it was fitted on is
almost the same as on new rows. It should be close to the 0.389 the train-only Ridge scored on validation.

**Before running:** *Add Input* → the competition data and `iml-final-full16` (for its `mlp.npz`).
Internet ON, Accelerator None. Takes about 1-1.5 hours.
"""),
    code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet"); MLP_PATH = find_file("mlp.npz")
print(TRAIN_PATH, VAL_PATH, MLP_PATH)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("postproc.py"),
    code("""
from features import FEATURE_NAMES, N_FEATURES, build_features_vectorized
from data import iter_sequences
from mlp import Scaler, MLPPredictor
from postproc import sums2, score_sums
mlp = MLPPredictor(MLP_PATH); assert mlp.names == list(FEATURE_NAMES)
sc = Scaler(mlp.mean, np.zeros(1)); sc.inv_std = mlp.inv_std
ALPHAS = [1e6, 100.0]                 # t0, t1 (chosen in 21_linear_blend; t1 has blend weight 0)
STRIDE = 20
"""),
    md("## 2. Add up the weighted sums of products over train + validation, then solve"),
    code("""
D = N_FEATURES + 1
G = np.zeros((2, D, D)); B = np.zeros((2, D)); t = time.time()
for path in (TRAIN_PATH, VAL_PATH):
    n = pq.ParquetFile(path).num_row_groups
    for i, (s_ix, step, need, X, Yt) in enumerate(iter_sequences(path, np.arange(n))):
        rows = need & (step % STRIDE == 0)
        Z = np.hstack([sc.transform(build_features_vectorized(X)[rows]).astype(np.float64), np.ones((int(rows.sum()), 1))])
        y = np.clip(Yt[rows], -2, 2)
        for k in range(2):
            wz = Z * np.abs(y[:, k])[:, None]; G[k] += wz.T @ Z; B[k] += wz.T @ y[:, k]
        if (i + 1) % 1000 == 0: print(f"  {path.split('/')[-1]}: {i + 1} sequences, {time.time()-t:.0f}s")
coef = np.zeros((2, D))
for k in range(2):
    R = np.eye(D) * ALPHAS[k]; R[-1, -1] = 0.0
    coef[k] = np.linalg.solve(G[k] + R, B[k])
np.savez("linear.npz", mean=mlp.mean, inv_std=mlp.inv_std, names=np.array(list(FEATURE_NAMES)), coef=coef)
print(f"saved linear.npz ({os.path.getsize('linear.npz')/1e3:.0f} kB) | {time.time()-t:.0f}s")
"""),
    md("## 3. Check: its score on 100 validation sequences (rows it was fitted on; should be close to 0.389)"),
    code("""
Y, P = [], []
for s_ix, step, need, X, Yt in iter_sequences(VAL_PATH, np.arange(100, 200)):
    rows = need & (step % 2 == 0)
    Z = sc.transform(build_features_vectorized(X)[rows]).astype(np.float64)
    Y.append(Yt[rows]); P.append(Z @ coef[:, :-1].T + coef[:, -1])
print("Ridge on validation 100-199 (fitted on them too): WP %.4f (t0 %.4f, t1 %.4f)" % score_sums(sums2(np.stack(Y), np.stack(P))))
"""),
    md("Download `linear.npz` and save the log."),
]
save(lin_full, "22_linear_full.ipynb")


# ---------------------------------------------------------------- t0 AVERAGING INSIDE THE TIME BUDGET (evaluation only)
import numpy as np
_RIDGE_T0 = [float(x) for x in np.load(os.path.join(HERE, "models", "linear", "linear_t0.zip"))["coef"]]
t0avg = [
    md("""
# Alpha Connectome: Constrained: averaging two tree models for t0, without extra time
**No training here.** Our 25 Nov package (v8) predicts t0 with v3's tree model (495 trees) blended with the MLP
and Ridge. Earlier runs showed that **averaging two different tree models** helps t0 (their mistakes partly
cancel), but it cost too much time. The package already contains a second t0 model: the governor's fallback,
a v4-recipe model with 250 trees. So t0 could become "v3 cut to N trees, averaged with v4 at 250 trees"
for about the same number of trees as today.

This notebook measures that with the **train-only** models (the validated ones), so the validation data is still
an honest judge:
- choices (N, and the trees / MLP / Ridge weights) are made on validation sequences **0-299**;
- the verdict is on the locked **300-749**, against the current t0 recipe (v3@495, weights 0.65 / 0.25 / 0.10).

**Before running:** *Add Input* → `iml-tabular-models-mlpafterv3` (v3), `iml-v4-models`, `iml-mlp-tuned` and the
competition data. Internet ON, Accelerator None. Takes about 30-40 minutes.
"""),
    code(V4_SETUP + """
VAL_PATH = find_file("validation.parquet"); MLP_PATH = find_file("mlp.npz")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
print(VAL_PATH, MLP_PATH, MODEL_DIRS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from features import FEATURE_NAMES, plan_features, build_selected
from data import iter_sequences
from model import load_booster
from mlp import MLPPredictor
from postproc import wp_sums, wp_from_sums, report_gain
v3 = v4 = None
for d in MODEL_DIRS:
    b = load_booster(os.path.join(d, "model_t0.txt"))
    if b.feature_name() == list(FEATURE_NAMES): v3 = b
    elif len(b.feature_name()) == 640: v4 = b
assert v3 is not None and v4 is not None, "attach v3 (iml-tabular-models-mlpafterv3) and v4 (iml-v4-models)"
mlp = MLPPredictor(MLP_PATH)
RIDGE = np.array(""" + json.dumps(_RIDGE_T0) + """)   # the train-only Ridge for t0 from 21_linear_blend (alpha 1e6)
CUTS_V3 = [200, 250, 300, 350, 400, 450, 495]
V4_TREES = 250
UNION = list(dict.fromkeys(list(FEATURE_NAMES) + v4.feature_name()))
u_groups, u_idx = plan_features(UNION); pos = {n: i for i, n in enumerate(UNION)}
c3 = np.array([pos[n] for n in FEATURE_NAMES]); c4 = np.array([pos[n] for n in v4.feature_name()])
"""),
    md("## 2. Predict every validation sequence (every 2nd scored row) with every part, for t0"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups
Y, V3, V4, M, R = [], {c: [] for c in CUTS_V3}, [], [], []
t = time.time()
for i, (s_ix, step, need, X, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(n_va))):
    rows = need & (step % 2 == 0)
    F = build_selected(X, u_groups, u_idx)[rows]; F3 = np.ascontiguousarray(F[:, c3])
    Y.append(Yt[rows, 0])
    done, acc = 0, 0.0
    for c in CUTS_V3:
        acc = acc + v3.predict(F3, start_iteration=done, num_iteration=c - done); V3[c].append(acc); done = c
    V4.append(v4.predict(np.ascontiguousarray(F[:, c4]), num_iteration=V4_TREES))
    M.append(mlp.predict(F3)[:, 0])
    Z = np.clip((F3 - mlp.mean) * mlp.inv_std, -6, 6).astype(np.float64)
    R.append(Z @ RIDGE[:-1] + RIDGE[-1])
    if (i + 1) % 150 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
Y = np.stack(Y); V3 = {c: np.stack(v) for c, v in V3.items()}; V4, M, R = np.stack(V4), np.stack(M), np.stack(R)
choose, lock = np.arange(0, 300), np.arange(300, n_va)
def wp_seq(P, idx):
    return wp_from_sums(wp_sums(Y[idx], P[idx]).sum(0))
"""),
    md("""
## 3. Choose on 0-299, judge on the locked 300-749
Options: the current recipe (v3@495 alone) and "average of v3@N and v4@250" for every N, each with the best
trees / MLP / Ridge weights (steps of 0.05) found on 0-299.
"""),
    code("""
grid = [(float(round(a, 2)), float(round(b, 2)), float(round(1 - a - b, 2))) for a in np.arange(0.5, 1.0001, 0.05)
        for b in np.arange(0, 0.5001, 0.05) if a + b <= 1.0001]
def best_weights(T):
    return max(grid, key=lambda w: wp_seq(w[0] * T + w[1] * M + w[2] * R, choose))
rows = []
cur_T = V3[495]; cur_w = (0.65, 0.25, 0.10)
cur = cur_w[0] * cur_T + cur_w[1] * M + cur_w[2] * R
rows.append(("current: v3@495", 495, cur_w, wp_seq(cur, choose), wp_seq(cur, lock)))
for c in CUTS_V3:
    T = (V3[c] + V4) / 2
    w = best_weights(T); P = w[0] * T + w[1] * M + w[2] * R
    rows.append((f"avg v3@{c} + v4@{V4_TREES}", c + V4_TREES, w, wp_seq(P, choose), wp_seq(P, lock)))
print(f"{'option':<26} {'trees':>5}  weights (trees/MLP/Ridge)   t0 on 0-299   t0 on locked")
for name, trees, w, s1, s2 in rows:
    print(f"{name:<26} {trees:>5}  {str(w):<26}   {s1:.4f}        {s2:.4f}")
# the pick: best on 0-299 among options with at most 600 t0 trees (about +1 minute on the full test)
cands = [r for r in rows[1:] if r[1] <= 600]
pick = max(cands, key=lambda r: r[3])
print(f"\\nchosen on 0-299 (at most 600 t0 trees): {pick[0]}, weights {pick[2]}")
c = int(pick[0].split("@")[1].split()[0]); T = (V3[c] + V4) / 2
P_new = pick[2][0] * T + pick[2][1] * M + pick[2][2] * R
S_new = wp_sums(Y, P_new)[:, None, :].repeat(2, 1); S_cur = wp_sums(Y, cur)[:, None, :].repeat(2, 1)
report_gain("LOCKED 300-749: t0 new vs current", S_new, S_cur, lock)
print("(the 'score' and 't1' columns repeat t0 here: only t0 changes)")
json.dump(dict(t0_v3_trees=c, t0_v4_trees=V4_TREES, weights=list(pick[2])), open("t0_avg_choice.json", "w"), indent=1)
"""),
    md("Save the log and `t0_avg_choice.json`."),
]
save(t0avg, "23_t0_average.ipynb")


# ---------------------------------------------------------------- MLP VARIANTS: weight averaging (SWA) and all 795 features
mlpvar = [
    md("""
# Alpha Connectome: Constrained: two cheaper-than-free MLP upgrades
Our MLP changes a lot from one training run to the next (two runs agree only about 0.89). Two ideas that cost
**no or almost no inference time**:
- **A. Weight averaging (SWA):** keep the network's weights after each of the last 5 training passes and
  average them into one network. The averaged network sits in a flatter, more reliable spot, and it is still a
  single MLP of the same size.
- **B. All 795 features:** the MLP has only ever seen v3's 600 features. B also gives it v4's extra ones
  (very fast averages `fast` and side averages `agg`), which helped the trees on t1.

Everything is trained on the **5,190 training sequences only**, so validation is still an honest judge:
blend weights (trees / MLP / Ridge) are chosen on sequences 0-299 and the verdict is on the locked 300-749,
against the current v8 recipe (the tuned MLP, weights t0 0.65/0.25/0.10, t1 0.8/0.2/0).

**Before running:** *Add Input* → `iml-tabular-models-mlpafterv3` (v3), `iml-v4-models`, `iml-mlp-tuned` and the
competition data. Internet ON, Accelerator None. Takes about 2.5-3 hours. scikit-learn only, no deep-learning framework.
"""),
    code(V4_SETUP + """
import sklearn
from sklearn.neural_network import MLPRegressor
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet"); MLP_PATH = find_file("mlp.npz")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
print("scikit-learn", sklearn.__version__, "|", TRAIN_PATH, VAL_PATH, MLP_PATH, MODEL_DIRS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from features import FEATURE_NAMES, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import load_booster
from mlp import Scaler, save_mlp, MLPPredictor
from postproc import wp_sums, wp_from_sums, report_gain, sums2, score_sums
v3 = v4 = None
for d in MODEL_DIRS:
    b = [load_booster(os.path.join(d, f"model_t{k}.txt")) for k in range(2)]
    if b[0].feature_name() == list(FEATURE_NAMES): v3 = b
    elif len(b[0].feature_name()) == 640: v4 = b
assert v3 is not None and v4 is not None, "attach v3 (iml-tabular-models-mlpafterv3) and v4 (iml-v4-models)"
tuned = MLPPredictor(MLP_PATH)
RIDGE = np.array(""" + json.dumps(_RIDGE_T0) + """)   # train-only Ridge for t0 (alpha 1e6), on the tuned MLP's standardization
UNION = list(dict.fromkeys(list(FEATURE_NAMES) + v4[1].feature_name()))
u_groups, u_idx = plan_features(UNION); pos = {n: i for i, n in enumerate(UNION)}
c3 = np.array([pos[n] for n in FEATURE_NAMES]); c4 = np.array([pos[n] for n in v4[1].feature_name()])
print(len(UNION), "features in the union")
SEED, STRIDE, BATCH, ROWS_PER_PASS, PASSES, SWA_FROM, LR_DECAY = 42, 20, 2048, 1_200_000, 10, 6, 0.85
"""),
    md("## 2. Training rows (all 795 features, standardized in place once; the 600-feature variant uses a subset of columns)"),
    code("""
t = time.time()
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups
X, Y, _ = load_feature_rows(TRAIN_PATH, np.arange(n_tr), row_stride=STRIDE, builder=lambda Xr: build_selected(Xr, u_groups, u_idx))
print("train", X.shape, f"{X.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
CH = 200_000; tot = np.zeros(X.shape[1]); tot2 = np.zeros(X.shape[1])
for i in range(0, len(X), CH):
    c = X[i:i + CH].astype(np.float64); tot += c.sum(0); tot2 += (c * c).sum(0)
mean = tot / len(X); std = np.sqrt(np.maximum(tot2 / len(X) - mean * mean, 0.0))
sc = Scaler(mean, std)
for i in range(0, len(X), CH):
    sc.transform(X[i:i + CH], out=X[i:i + CH])
y = np.clip(Y, -2, 2).astype(np.float32); w = np.abs(y).mean(1).astype(np.float64); p_draw = w / w.sum()
print(f"standardized, {time.time()-t:.0f}s")
"""),
    md("## 3. Train two MLPs (600 and 795 features), keeping a copy of the weights after every pass from 6 on"),
    code("""
VARIANTS = {"v3feat": c3, "allfeat": np.arange(len(UNION))}
SAVED = {}
for name, cols in VARIANTS.items():
    mlp = MLPRegressor(hidden_layer_sizes=(256, 128), activation="relu", solver="adam", alpha=10, batch_size=BATCH,
                       learning_rate_init=1e-3, shuffle=True, random_state=SEED, tol=0.0, n_iter_no_change=10_000)
    r = np.random.default_rng(SEED + 1); snaps = []; t = time.time()
    for ep in range(1, PASSES + 1):
        idx = np.sort(r.choice(len(X), ROWS_PER_PASS, p=p_draw))
        mlp.partial_fit(X[np.ix_(idx, cols)], y[idx])
        if ep >= SWA_FROM:
            snaps.append(([c.copy() for c in mlp.coefs_], [b.copy() for b in mlp.intercepts_]))
        try:
            mlp._optimizer.learning_rate_init *= LR_DECAY
        except AttributeError:
            pass
        print(f"  {name} pass {ep:2d}, {time.time()-t:.0f}s")
    names = [UNION[c] for c in cols]
    scaler = Scaler(mean[cols], std[cols])
    last = snaps[-1]
    swa = ([np.mean([s[0][i] for s in snaps], axis=0) for i in range(len(last[0]))],
           [np.mean([s[1][i] for s in snaps], axis=0) for i in range(len(last[1]))])
    save_mlp(f"mlp_{name}_last.npz", scaler, *last, names=names)
    save_mlp(f"mlp_{name}_swa.npz", scaler, *swa, names=names)
    SAVED[f"{name}_last"] = MLPPredictor(f"mlp_{name}_last.npz"); SAVED[f"{name}_swa"] = MLPPredictor(f"mlp_{name}_swa.npz")
del X; gc.collect()
print("MLPs:", list(SAVED))
"""),
    md("## 4. Predict every validation sequence (every 2nd scored row) with every part"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups
YV, L, R, MM = [], [], [], {k: [] for k in ["tuned"] + list(SAVED)}
t = time.time()
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(n_va))):
    rows = need & (step % 2 == 0)
    F = build_selected(Xr, u_groups, u_idx)[rows]; F3 = np.ascontiguousarray(F[:, c3])
    YV.append(Yt[rows])
    L.append(np.column_stack([v3[0].predict(F3), v4[1].predict(np.ascontiguousarray(F[:, c4]))]))
    Z = np.clip((F3 - tuned.mean) * tuned.inv_std, -6, 6).astype(np.float64); R.append(Z @ RIDGE[:-1] + RIDGE[-1])
    MM["tuned"].append(tuned.predict(F3))
    for k, m in SAVED.items():
        MM[k].append(m.predict(np.ascontiguousarray(F[:, [pos[n] for n in m.names]])))
    if (i + 1) % 150 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
YV, L, R = np.stack(YV), np.stack(L), np.stack(R); MM = {k: np.stack(v) for k, v in MM.items()}
choose, lock = np.arange(0, 300), np.arange(300, n_va)
for k, P in MM.items():
    s = score_sums(sums2(YV[choose], P[choose]))
    print(f"MLP {k:<14} alone on 0-299: WP {s[0]:.4f} (t0 {s[1]:.4f}, t1 {s[2]:.4f})")
"""),
    md("""
## 5. Blend each MLP with the trees and Ridge (weights chosen on 0-299), judge on the locked 300-749 against v8's recipe
"""),
    code("""
grid = [(float(round(a, 2)), float(round(b, 2)), float(round(1 - a - b, 2))) for a in np.arange(0.5, 1.0001, 0.05)
        for b in np.arange(0, 0.5001, 0.05) if a + b <= 1.0001]
def blend(k, wts, M):
    return wts[0] * L[..., k] + wts[1] * M[..., k] + wts[2] * (R if k == 0 else 0.0)
def wp_k(P, k, idx):
    return wp_from_sums(wp_sums(YV[idx][..., k], P[idx]).sum(0))
V8W = [(0.65, 0.25, 0.10), (0.8, 0.2, 0.0)]
cur = np.stack([blend(k, V8W[k], MM["tuned"]) for k in range(2)], axis=-1); S_cur = sums2(YV, cur)
print("v8 recipe on the locked 300-749: WP %.4f (t0 %.4f, t1 %.4f)" % score_sums(S_cur[lock]))
best = None
for name in SAVED:
    ws = []
    for k in range(2):
        g = grid if k == 0 else [w for w in grid if w[2] == 0.0]
        ws.append(max(g, key=lambda wt: wp_k(blend(k, wt, MM[name]), k, choose)))
    P = np.stack([blend(k, ws[k], MM[name]) for k in range(2)], axis=-1); S = sums2(YV, P)
    s_choose = score_sums(S[choose])[0]
    print(f"--- {name}: weights t0 {ws[0]}, t1 {ws[1]} | on 0-299: {s_choose:.4f} (v8 recipe {score_sums(S_cur[choose])[0]:.4f})")
    report_gain(f"LOCKED 300-749: {name} vs v8 recipe", S, S_cur, lock)
    if best is None or s_choose > best[0]: best = (s_choose, name, ws)
print(f"\\nchosen on 0-299: {best[1]}, weights {best[2]}")
json.dump(dict(chosen=best[1], weights=[list(w) for w in best[2]]), open("mlp_variant_choice.json", "w"), indent=1)
"""),
    md("Download `mlp_variant_choice.json` (and the chosen `mlp_*.npz`) and save the log."),
]
save(mlpvar, "24_mlp_variants.ipynb")

# ---------------------------------------------------------------- MORE TREES FOR THE BIGGER DATASET (train only, judged on validation)
moretrees = [
    md("""
# Alpha Connectome: Constrained: do more rows want more trees?
Our tree counts (t0: 495, t1: 467) were chosen by early stopping when we trained on every 20th row. The package
now trains on every 16th row (+25% rows) plus the validation sequences. With more data, the best number of trees is
often higher. This run checks that, honestly:
- trains the v3-recipe t0 model and the v4-recipe t1 model on the **5,190 training sequences only, every 16th row**,
  with early stopping on validation sequences 0-99 and room for up to **900** trees;
- compares each model **cut at the old count** with the **same model at its best count**, on 100-299, the locked
  300-749 and all 650, with bootstrap ranges (the same model, so only the number of trees differs).
More trees cost inference time (about 0.1 us per tree per row on the laptop), so the extra trees are reported too.

**Before running:** *Add Input* → the competition data only. Internet ON, Accelerator None. Takes about 5 hours.
"""),
    code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet")
print(TRAIN_PATH, VAL_PATH)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("postproc.py"),
    code("""
from metric import weighted_pearson
from features import FEATURE_NAMES, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from postproc import sums2, report_gain
SEED, STRIDE, ES_STRIDE, N_ES, MAX_TREES = 42, 16, 4, 100, 900
OLD = {"t0": 495, "t1": 467}
V4_NAMES = """ + json.dumps(_V4_NAMES) + """
JOBS = [("t0", 0, list(FEATURE_NAMES)), ("t1", 1, V4_NAMES)]
PARAMS = dict(objective="regression", learning_rate=0.07, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.5,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, metric="None", verbose=-1, seed=SEED, num_threads=os.cpu_count())
def feval_wp(preds, data):
    return "wpearson", weighted_pearson(data.get_label(), preds), True
"""),
    md("## 2. Train each target with its own feature set (one at a time, to keep memory low)"),
    code("""
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups
MODELS = {}
for target, k, names in JOBS:
    g, ix = plan_features(names); builder = lambda Xr, g=g, ix=ix: build_selected(Xr, g, ix)
    t = time.time()
    X, Y, _ = load_feature_rows(TRAIN_PATH, np.arange(n_tr), row_stride=STRIDE, builder=builder)
    Xe, Ye, _ = load_feature_rows(VAL_PATH, np.arange(N_ES), row_stride=ES_STRIDE, builder=builder, verbose_every=0)
    print(f"{target}: train {X.shape} {X.nbytes/1e9:.1f} GB, {time.time()-t:.0f}s")
    y = np.ascontiguousarray(np.clip(Y[:, k], -2, 2)); ye = np.ascontiguousarray(np.clip(Ye[:, k], -2, 2))
    d = lgb.Dataset(X, y, weight=np.abs(y), feature_name=names, params=PARAMS).construct()
    de = lgb.Dataset(Xe, ye, weight=np.abs(ye), reference=d, params=PARAMS).construct()
    del X, Xe; gc.collect()
    b = lgb.train(PARAMS, d, num_boost_round=MAX_TREES, valid_sets=[de], valid_names=["es"], feval=feval_wp,
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    print(f"{target}: best number of trees {b.best_iteration} (old count {OLD[target]}), {time.time()-t:.0f}s")
    b.save_model(f"model_more_{target}.txt"); MODELS[target] = (b, g, ix)
    del d, de; gc.collect()
"""),
    md("## 3. Same model: old tree count vs best tree count, on the same validation rows"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups
for target, k, names in JOBS:
    b, g, ix = MODELS[target]
    Y, Po, Pb = [], [], []
    for s_ix, step, need, Xr, Yt in iter_sequences(VAL_PATH, np.arange(n_va)):
        rows = need & (step % 2 == 0); F = build_selected(Xr, g, ix)[rows]
        Y.append(Yt[rows, k]); Po.append(b.predict(F, num_iteration=OLD[target])); Pb.append(b.predict(F, num_iteration=b.best_iteration))
    Y = np.stack(Y)[..., None].repeat(2, -1); So = sums2(Y, np.stack(Po)[..., None].repeat(2, -1)); Sb = sums2(Y, np.stack(Pb)[..., None].repeat(2, -1))
    extra = b.best_iteration - OLD[target]
    print(f"=== {target}: {b.best_iteration} trees vs {OLD[target]} ({extra:+d} trees, about {extra * 0.1 * 2.2 * 0.1:+.1f} min on the full test)")
    for label, idx in (("100-299", np.arange(100, 300)), ("LOCKED 300-749", np.arange(300, n_va)), ("ALL 100-749", np.arange(100, n_va))):
        report_gain(f"{label}: best count vs old count", Sb, So, idx)
print("(columns: this target's score is shown three times)")
"""),
    md("Save the log (and the `model_more_*.txt` files)."),
]
save(moretrees, "25_more_trees.ipynb")


# ---------------------------------------------------------------- THE WEIGHT-AVERAGED (SWA) MLP ON TRAIN + VALIDATION
import copy
def _swa_cells():
    cells = copy.deepcopy(mlp_full)
    done = 0
    for c in cells:
        src = "".join(c["source"])
        if c["cell_type"] == "markdown" and src.startswith("\n# Alpha Connectome") or src.startswith("# Alpha Connectome"):
            src = src.replace("# Alpha Connectome: Constrained: the MLP retrained on train + validation",
                              "# Alpha Connectome: Constrained: the weight-averaged (SWA) MLP on train + validation")
            src = src.replace("**10 passes** (the pass the tuning run found best).",
                              "**10 passes** (the pass the tuning run found best), and the final network is the **average of the "
                              "weights after passes 6 to 10** (stochastic weight averaging, SWA). In `24_mlp_variants` this "
                              "averaged MLP scored +0.0047 better alone and gave the blend +0.0009 [+0.0001, +0.0017] on the locked "
                              "validation sequences, at no inference cost (it is still one network of the same size).")
            c["source"] = src.splitlines(keepends=True); done += 1
        elif "mlp.partial_fit(rows(idx), y[idx])" in src:
            src = src.replace("r = np.random.default_rng(SEED + 1)\n", "r = np.random.default_rng(SEED + 1); snaps = []\n")
            src = src.replace("    mlp.partial_fit(rows(idx), y[idx])\n",
                              "    mlp.partial_fit(rows(idx), y[idx])\n"
                              "    if ep >= 6:                                    # keep the weights after passes 6..10\n"
                              "        snaps.append(([c_.copy() for c_ in mlp.coefs_], [b_.copy() for b_ in mlp.intercepts_]))\n")
            src = src.replace('save_mlp("mlp_full.npz", sc, mlp.coefs_, mlp.intercepts_, names=list(FEATURE_NAMES))',
                              "mlp.coefs_ = [np.mean([s_[0][i] for s_ in snaps], axis=0) for i in range(len(snaps[0][0]))]\n"
                              "mlp.intercepts_ = [np.mean([s_[1][i] for s_ in snaps], axis=0) for i in range(len(snaps[0][1]))]\n"
                              "print('weights averaged over', len(snaps), 'passes')\n"
                              'save_mlp("mlp_full_swa.npz", sc, mlp.coefs_, mlp.intercepts_, names=list(FEATURE_NAMES))')
            src = src.replace('print("saved mlp_full.npz", os.path.getsize("mlp_full.npz") / 1e6, "MB")',
                              'print("saved mlp_full_swa.npz", os.path.getsize("mlp_full_swa.npz") / 1e6, "MB")')
            assert "snaps.append" in src and "mlp_full_swa.npz" in src
            c["source"] = src.splitlines(keepends=True); done += 1
        elif 'new, old = MLPPredictor("mlp_full.npz"), MLPPredictor(OLD_MLP)' in src:
            src = src.replace('MLPPredictor("mlp_full.npz")', 'MLPPredictor("mlp_full_swa.npz")')
            src = src.replace('json.dump(dict(version="mlp_full_train_plus_val"', 'json.dump(dict(version="mlp_full_swa_train_plus_val", swa_passes=[6, 7, 8, 9, 10]')
            src = src.replace('open("mlp_full_info.json", "w")', 'open("mlp_full_swa_info.json", "w")')
            c["source"] = src.splitlines(keepends=True); done += 1
        elif c["cell_type"] == "markdown" and "Download `mlp_full.npz`" in src:
            c["source"] = ["Download `mlp_full_swa.npz` and `mlp_full_swa_info.json`, and save the log."]; done += 1
    assert done == 4, done
    return cells
save(_swa_cells(), "26_mlp_full_swa.ipynb")


# ---------------------------------------------------------------- TWO MLP SEEDS AT EQUAL TIME (train only, judged on validation)
two_seed = [
    md("""
# Alpha Connectome: Constrained: two MLPs (two seeds) instead of 300 trees
Our MLP changes a lot between training runs with different random seeds. Averaging the outputs of two MLPs
(each one weight-averaged, SWA, like v9's) usually makes the MLP part steadier. But a second MLP costs about
**34 us per row on the laptop, the same as about 300 trees**. Our full model already needs about 40 minutes
for the final test, so a second MLP is only allowed if we **remove 300 trees** to pay for it.

So the fair question: **v9's recipe** (trees 495 / 467 + one SWA MLP) **against** two SWA MLPs + trees cut by 300
in total (the split between t0 and t1 chosen on sequences 0-299). The verdict is on the locked sequences 300-749.

Everything is trained on the **5,190 training sequences only**. Seed 42 is the same MLP as v9's (train-only version).

**Before running:** *Add Input* → `iml-tabular-models-mlpafterv3` (v3), `iml-v4-models`, `iml-mlp-tuned` and the
competition data. Internet ON, Accelerator None. Takes about 2-2.5 hours. scikit-learn only.
"""),
    code(V4_SETUP + """
import sklearn
from sklearn.neural_network import MLPRegressor
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet"); MLP_PATH = find_file("mlp.npz")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
print("scikit-learn", sklearn.__version__, "|", TRAIN_PATH, VAL_PATH, MLP_PATH, MODEL_DIRS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from features import FEATURE_NAMES, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import load_booster
from mlp import Scaler, save_mlp, MLPPredictor
from postproc import wp_sums, wp_from_sums, report_gain, sums2, score_sums
v3 = v4 = None
for d in MODEL_DIRS:
    b = [load_booster(os.path.join(d, f"model_t{k}.txt")) for k in range(2)]
    if b[0].feature_name() == list(FEATURE_NAMES): v3 = b
    elif len(b[0].feature_name()) == 640: v4 = b
assert v3 is not None and v4 is not None, "attach v3 (iml-tabular-models-mlpafterv3) and v4 (iml-v4-models)"
tuned = MLPPredictor(MLP_PATH)
RIDGE = np.array(""" + json.dumps(_RIDGE_T0) + """)   # train-only Ridge for t0 (alpha 1e6), on the tuned MLP's standardization
UNION = list(dict.fromkeys(list(FEATURE_NAMES) + v4[1].feature_name()))
u_groups, u_idx = plan_features(UNION); pos = {n: i for i, n in enumerate(UNION)}
c3 = np.array([pos[n] for n in FEATURE_NAMES]); c4 = np.array([pos[n] for n in v4[1].feature_name()])
SEEDS, STRIDE, BATCH, ROWS_PER_PASS, PASSES, SWA_FROM, LR_DECAY = [42, 7], 20, 2048, 1_200_000, 10, 6, 0.85
T_FULL = (495, 467)                                   # v9's tree counts
CUTS = [(345, 317), (395, 267), (295, 367)]           # 300 trees fewer in total: the price of the second MLP
print(len(UNION), "features in the union | v3 t0 trees", v3[0].num_trees(), "| v4 t1 trees", v4[1].num_trees())
"""),
    md("## 2. Training rows (v3's 600 features, standardized in place once)"),
    code("""
t = time.time()
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups
X, Y, _ = load_feature_rows(TRAIN_PATH, np.arange(n_tr), row_stride=STRIDE,
                            builder=lambda Xr: np.ascontiguousarray(build_selected(Xr, u_groups, u_idx)[:, c3]))
print("train", X.shape, f"{X.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
CH = 200_000; tot = np.zeros(X.shape[1]); tot2 = np.zeros(X.shape[1])
for i in range(0, len(X), CH):
    c = X[i:i + CH].astype(np.float64); tot += c.sum(0); tot2 += (c * c).sum(0)
mean = tot / len(X); std = np.sqrt(np.maximum(tot2 / len(X) - mean * mean, 0.0))
sc = Scaler(mean, std)
for i in range(0, len(X), CH):
    sc.transform(X[i:i + CH], out=X[i:i + CH])
y = np.clip(Y, -2, 2).astype(np.float32); w = np.abs(y).mean(1).astype(np.float64); p_draw = w / w.sum()
print(f"standardized, {time.time()-t:.0f}s")
"""),
    md("## 3. Train one SWA MLP per seed (the same recipe as v9's MLP: weights averaged over passes 6-10)"),
    code("""
SAVED = {}
for seed in SEEDS:
    mlp = MLPRegressor(hidden_layer_sizes=(256, 128), activation="relu", solver="adam", alpha=10, batch_size=BATCH,
                       learning_rate_init=1e-3, shuffle=True, random_state=seed, tol=0.0, n_iter_no_change=10_000)
    r = np.random.default_rng(seed + 1); snaps = []; t = time.time()
    for ep in range(1, PASSES + 1):
        idx = np.sort(r.choice(len(X), ROWS_PER_PASS, p=p_draw))
        mlp.partial_fit(X[idx], y[idx])
        if ep >= SWA_FROM:
            snaps.append(([c.copy() for c in mlp.coefs_], [b.copy() for b in mlp.intercepts_]))
        try:
            mlp._optimizer.learning_rate_init *= LR_DECAY
        except AttributeError:
            pass
        print(f"  seed {seed} pass {ep:2d}, {time.time()-t:.0f}s")
    swa = ([np.mean([s[0][i] for s in snaps], axis=0) for i in range(len(snaps[0][0]))],
           [np.mean([s[1][i] for s in snaps], axis=0) for i in range(len(snaps[0][1]))])
    save_mlp(f"mlp_swa_seed{seed}.npz", sc, *swa, names=list(FEATURE_NAMES))
    SAVED[seed] = MLPPredictor(f"mlp_swa_seed{seed}.npz")
del X; gc.collect()
"""),
    md("## 4. Predict every validation sequence (every 2nd scored row): trees at every cut, both MLPs, Ridge"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups
counts0 = sorted({T_FULL[0]} | {c[0] for c in CUTS}); counts1 = sorted({T_FULL[1]} | {c[1] for c in CUTS})
YV, R, L0, L1, MM = [], [], {n: [] for n in counts0}, {n: [] for n in counts1}, {s: [] for s in SEEDS}
t = time.time()
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(n_va))):
    rows = need & (step % 2 == 0)
    F = build_selected(Xr, u_groups, u_idx)[rows]; F3 = np.ascontiguousarray(F[:, c3]); F4 = np.ascontiguousarray(F[:, c4])
    YV.append(Yt[rows])
    for n in counts0: L0[n].append(v3[0].predict(F3, num_iteration=n))
    for n in counts1: L1[n].append(v4[1].predict(F4, num_iteration=n))
    Z = np.clip((F3 - tuned.mean) * tuned.inv_std, -6, 6).astype(np.float64); R.append(Z @ RIDGE[:-1] + RIDGE[-1])
    for sd, m in SAVED.items(): MM[sd].append(m.predict(F3))
    if (i + 1) % 150 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
YV, R = np.stack(YV), np.stack(R)
L0 = {n: np.stack(v) for n, v in L0.items()}; L1 = {n: np.stack(v) for n, v in L1.items()}; MM = {s: np.stack(v) for s, v in MM.items()}
M1, M2 = MM[42], 0.5 * (MM[42] + MM[7])
choose, lock = np.arange(0, 300), np.arange(300, n_va)
print("the two MLPs agree: corr t0 %.3f, t1 %.3f" % tuple(np.corrcoef(MM[42][..., k].ravel(), MM[7][..., k].ravel())[0, 1] for k in range(2)))
for name, M in (("seed 42", MM[42]), ("seed 7", MM[7]), ("average of both", M2)):
    s = score_sums(sums2(YV[choose], M[choose]))
    print(f"MLP {name:<16} alone on 0-299: WP {s[0]:.4f} (t0 {s[1]:.4f}, t1 {s[2]:.4f})")
"""),
    md("## 5. Equal-time comparison: weights and the tree split chosen on 0-299, verdict on the locked 300-749"),
    code("""
grid = [(float(round(a, 2)), float(round(b, 2)), float(round(1 - a - b, 2))) for a in np.arange(0.5, 1.0001, 0.05)
        for b in np.arange(0, 0.5001, 0.05) if a + b <= 1.0001]
def blend(k, trees, wts, M):
    Lk = L0[trees[0]] if k == 0 else L1[trees[1]]
    return wts[0] * Lk + wts[1] * M[..., k] + wts[2] * (R if k == 0 else 0.0)
def wp_k(P, k, idx):
    return wp_from_sums(wp_sums(YV[idx][..., k], P[idx]).sum(0))
def best_weights(trees, M):
    return [max(grid if k == 0 else [w for w in grid if w[2] == 0.0], key=lambda wt: wp_k(blend(k, trees, wt, M), k, choose)) for k in range(2)]
def pack(trees, ws, M):
    return sums2(YV, np.stack([blend(k, trees, ws[k], M) for k in range(2)], axis=-1))
V9W = [(0.65, 0.25, 0.10), (0.8, 0.2, 0.0)]
S_v9 = pack(T_FULL, V9W, M1)
print("v9 recipe (trees 495/467 + one SWA MLP) on 0-299: %.4f | locked: WP %.4f (t0 %.4f, t1 %.4f)" % ((score_sums(S_v9[choose])[0],) + score_sums(S_v9[lock])))
res = []
for cut in CUTS:
    ws = best_weights(cut, M2); S = pack(cut, ws, M2); res.append((score_sums(S[choose])[0], cut, ws, S))
    print(f"two MLPs + trees {cut}: weights t0 {ws[0]}, t1 {ws[1]} | on 0-299: {res[-1][0]:.4f}")
s_c, cut, ws, S_two = max(res, key=lambda r: r[0])
print(f"\\nchosen on 0-299: trees {cut}, weights {ws}")
report_gain("LOCKED 300-749: two MLPs + fewer trees (equal time) vs v9 recipe", S_two, S_v9, lock)
report_gain("(for the record) one MLP + the same fewer trees vs v9 recipe = the price of the cut", pack(cut, best_weights(cut, M1), M1), S_v9, lock)
report_gain("(for the record) two MLPs + all trees vs v9 recipe = NOT affordable in time", pack(T_FULL, best_weights(T_FULL, M2), M2), S_v9, lock)
json.dump(dict(trees=list(cut), weights=[list(w) for w in ws]), open("two_seed_choice.json", "w"), indent=1)
"""),
    md("Download `two_seed_choice.json` and `mlp_swa_seed7.npz`, and save the log. Adopt only if the locked gain's range is above 0."),
]
save(two_seed, "27_mlp_two_seed.ipynb")

# ---------------------------------------------------------------- PATTERN MEMORY (train only, judged on validation)
pattern_mem = [
    md("""
# Alpha Connectome: Constrained: "pattern memory", a look-up table learned from the training sequences
**The finding.** The 22 price columns of instrument 0 describe the *shape* of the order book, not the price level,
and the same shapes repeat across sequences: 95-100% of every sequence's rows show a pattern that also appears in
other sequences. Our trees look at one column at a time and cannot memorise thousands of exact 22-column patterns.
A table can: for every pattern we store the average target seen with it in the **training** sequences
(weighted by |target|, like the metric). On 60 laptop sequences, a table built from only 30 of them already helped
the other 30 (t1 +0.0015 on all 5 splits).

Four kinds of key: `pattern`, `pattern_trade` (+ the 4 trade prices), `transition` (previous pattern -> current
pattern) and `pattern_age` (+ how long the pattern has lasted). Two kinds of table:
- **A. Average TARGET per key**, from the 5,190 training sequences. Used as: v10 + w x (table - v10).
- **B. Average LEFTOVER ERROR (target - v10 prediction) per key.** On the laptop this was clearly the stronger one
  (t0 +0.0034, t1 +0.0028 with tables from only 30 sequences). The leftover error must come from rows the models
  never trained on, so B is built from **validation sequences 0-299** (the train-only models never saw them).
  Used as: v10 + w x table.

Everything is chosen per target on sequences 0-299 (for B by cross-fitting: table from 0-149 applied to 150-299 and
the other way round), then B's table is rebuilt on all of 0-299. The verdict is on the locked 300-749, which no table
and no choice has seen.
The v10 recipe here is its train-only version (v3@495, v4@467, the train-only SWA MLP, Ridge).

**Before running:** *Add Input* → the competition data, `iml-tabular-models-mlpafterv3` (v3), `iml-v4-models`,
`iml-mlp-tuned` (the Ridge's scaler) and `iml-mlp-swa-train` (the train-only SWA MLP, `mlp_swa_train.npz`).
Nothing else (a final package would leak validation into the judge). Accelerator None. About 1-1.5 hours.
"""),
    code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet")
MLP_PATH = find_file("mlp.npz"); SWA_PATH = find_file("mlp_swa_train.npz")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
print(TRAIN_PATH, VAL_PATH, MLP_PATH, SWA_PATH, MODEL_DIRS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    writefile("memory.py"),
    code("""
from features import FEATURE_NAMES, plan_features, build_selected
from data import iter_sequences
from model import load_booster
from mlp import MLPPredictor
from postproc import wp_sums, wp_from_sums, report_gain, sums2, score_sums
from memory import sequence_keys, MemoryTable, KEY_KINDS
v3 = v4 = None
for d in MODEL_DIRS:
    b = [load_booster(os.path.join(d, f"model_t{k}.txt")) for k in range(2)]
    if b[0].feature_name() == list(FEATURE_NAMES): v3 = b
    elif len(b[0].feature_name()) == 640: v4 = b
assert v3 is not None and v4 is not None, "attach v3 (iml-tabular-models-mlpafterv3) and v4 (iml-v4-models)"
assert len(MODEL_DIRS) == 2, f"attach ONLY the two train-only model datasets, found {MODEL_DIRS}"
tuned = MLPPredictor(MLP_PATH); swa = MLPPredictor(SWA_PATH)
RIDGE = np.array(""" + json.dumps(_RIDGE_T0) + """)   # train-only Ridge for t0 (alpha 1e6), on the tuned MLP's standardization
UNION = list(dict.fromkeys(list(FEATURE_NAMES) + v4[1].feature_name()))
u_groups, u_idx = plan_features(UNION); pos = {n: i for i, n in enumerate(UNION)}
c3 = np.array([pos[n] for n in FEATURE_NAMES]); c4 = np.array([pos[n] for n in v4[1].feature_name()])
SHRINKS = [10.0, 50.0, 500.0]          # A (target tables)
R_SHRINKS = [50.0, 500.0, 2000.0]      # B (leftover-error tables)
"""),
    md("## 2. Build the tables from the training sequences (raw columns only: no features, so this is quick)"),
    code("""
t = time.time()
tables = {kind: MemoryTable() for kind in KEY_KINDS}
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(TRAIN_PATH, np.arange(n_tr))):
    keys = sequence_keys(Xr)
    for kind in KEY_KINDS:
        tables[kind].add(keys[kind][need], Yt[need])
    if (i + 1) % 500 == 0: print(f"  {i + 1} training sequences, {time.time()-t:.0f}s")
LOOK = {(kind, m): tables[kind].finish(m) for kind in KEY_KINDS for m in SHRINKS}
for kind in KEY_KINDS:
    print(f"table {kind:<14}: {len(LOOK[(kind, SHRINKS[0])].keys):,} keys")
del tables; gc.collect()
"""),
    md("## 3. Validation: the v10 recipe (train-only parts) and every table, on every 2nd scored row"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups
YV, BASE, STEP, MEM, KV = [], [], [], {key: [] for key in LOOK}, {kind: [] for kind in KEY_KINDS}
t = time.time()
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(n_va))):
    rows = need & (step % 2 == 0)
    F = build_selected(Xr, u_groups, u_idx)[rows]; F3 = np.ascontiguousarray(F[:, c3]); F4 = np.ascontiguousarray(F[:, c4])
    lg = np.column_stack([v3[0].predict(F3), v4[1].predict(F4)])
    m = swa.predict(F3)
    Z = np.clip((F3 - tuned.mean) * tuned.inv_std, -6, 6).astype(np.float64); lin = Z @ RIDGE[:-1] + RIDGE[-1]
    BASE.append(np.column_stack([0.65 * lg[:, 0] + 0.25 * m[:, 0] + 0.10 * lin, 0.8 * lg[:, 1] + 0.2 * m[:, 1]]))
    YV.append(Yt[rows])
    d = np.abs(np.diff(Yt[need, 0])); STEP.append(d[d > 1e-6].min() if (d > 1e-6).any() else 0.0)  # report only
    keys = sequence_keys(Xr)
    for (kind, m_), lk in LOOK.items():
        MEM[(kind, m_)].append(lk.get(keys[kind][rows]))
    for kind in KEY_KINDS: KV[kind].append(keys[kind][rows])
    if (i + 1) % 150 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
YV, BASE, STEP = np.stack(YV), np.stack(BASE), np.array(STEP)
MEM = {k: np.stack(v) for k, v in MEM.items()}; KV = {k: np.stack(v) for k, v in KV.items()}
choose, lock = np.arange(0, 300), np.arange(300, n_va)
for (kind, m_), M in MEM.items():
    if m_ == SHRINKS[0]: print(f"coverage of {kind:<14}: {np.mean(~np.isnan(M[..., 0])):.1%} of validation rows have a key seen in training")
"""),
    md("## 4. A: target tables (from training). B: leftover-error tables (from validation 0-299, cross-fitted). Choose on 0-299, verdict on locked 300-749"),
    code("""
WS = [round(x, 2) for x in np.arange(0.0, 0.81, 0.05)]
RES = YV - BASE                                                   # leftover error of the v10 recipe
def wp_k(P, k, idx):
    return wp_from_sums(wp_sums(YV[idx][..., k], P[idx]).sum(0))
def apply_A(k, key, w):
    M = MEM[key][..., k]
    return np.where(np.isnan(M), BASE[..., k], BASE[..., k] + w * (M - BASE[..., k]))
def res_table(kind, seqs, shrink):
    tb = MemoryTable(); tb.add(KV[kind][seqs].ravel(), YV[seqs].reshape(-1, 2), RES[seqs].reshape(-1, 2))
    return tb.finish(shrink)
def corr_B(kind, shrink, build, use):
    out = np.zeros(YV[use].shape)
    out[:] = np.nan_to_num(res_table(kind, build, shrink).get(KV[kind][use].ravel()).reshape(out.shape))
    return out
half1, half2 = np.arange(0, 150), np.arange(150, 300)
CB = {}                                                           # cross-fitted corrections on 0-299
for kind in KEY_KINDS:
    for m_ in R_SHRINKS:
        c = np.zeros(YV[choose].shape)
        c[half2] = corr_B(kind, m_, half1, half2); c[half1] = corr_B(kind, m_, half2, half1)
        CB[(kind, m_)] = c
S_base = sums2(YV, BASE)
print("v10 recipe (train-only parts): 0-299 %.4f | locked WP %.4f (t0 %.4f, t1 %.4f)" % ((score_sums(S_base[choose])[0],) + score_sums(S_base[lock])))
best = {}
for k in range(2):
    base_c = wp_k(BASE[..., k], k, choose)
    cand = []
    for key in MEM:
        w = max(WS, key=lambda w_: wp_k(apply_A(k, key, w_), k, choose))
        cand.append((wp_k(apply_A(k, key, w), k, choose), "A", key, w))
    for key, c in CB.items():
        sc = lambda w_: wp_from_sums(wp_sums(YV[choose][..., k], BASE[choose][..., k] + w_ * c[..., k]).sum(0))
        w = max(WS, key=sc)
        cand.append((sc(w), "B", key, w))
    cand.sort(key=lambda r: -r[0])
    for s_, store, key, w in cand[:12]:
        print(f"t{k} {store} {key[0]:<14} shrink {key[1]:>6.0f}: w {w:.2f} -> on 0-299 {s_:.4f} ({s_ - base_c:+.4f})")
    best[k] = cand[0]
    best[(k, "A")] = next(r for r in cand if r[1] == "A"); best[(k, "B")] = next(r for r in cand if r[1] == "B")
def final_pred(choice, k):
    _, store, key, w = choice
    if store == "A":
        return apply_A(k, key, w)
    c = np.nan_to_num(res_table(key[0], choose, key[1]).get(KV[key[0]].reshape(-1)).reshape(YV.shape))   # table from ALL of 0-299
    return BASE[..., k] + w * c[..., k]
for label, pick in (("chosen (best of A and B)", lambda k: best[k]), ("A only (target tables)", lambda k: best[(k, "A")]),
                    ("B only (leftover-error tables)", lambda k: best[(k, "B")])):
    P_ = np.stack([final_pred(pick(k), k) for k in range(2)], axis=-1)
    S_ = sums2(YV, P_)
    print(f"\\n{label}: t0 {pick(0)[1]} {pick(0)[2]} w {pick(0)[3]} | t1 {pick(1)[1]} {pick(1)[2]} w {pick(1)[3]}")
    report_gain(f"LOCKED 300-749: {label}", S_, S_base, lock)
    if label.startswith("chosen"):
        S_new = S_
print("\\nper instrument (step size of the target), locked sequences, chosen option:")
for st in sorted(set(np.round(STEP[lock], 3))):
    idx = lock[np.round(STEP[lock], 3) == st]
    if len(idx) >= 10:
        a, b = score_sums(S_base[idx])[0], score_sums(S_new[idx])[0]
        print(f"  step {st:.3f}: {len(idx):3d} sequences | v10 {a:.4f} -> with memory {b:.4f} ({b - a:+.4f})")
json.dump({f"t{k}": {"store": best[k][1], "kind": best[k][2][0], "shrink": best[k][2][1], "w": best[k][3]} for k in range(2)},
          open("pattern_choice.json", "w"), indent=1)
"""),
    md("Save the log and download `pattern_choice.json`. Adopt only if the locked gain's range is above 0."),
]
save(pattern_mem, "28_pattern_memory.ipynb")

# ---------------------------------------------------------------- PATTERN MEMORY TABLE ON TRAIN + VALIDATION (for the package)
memfull = [
    md("""
# Alpha Connectome: Constrained: the final pattern-memory table (train + validation)
`28_pattern_memory` chose the **transition** table (previous order-book pattern -> current pattern, average target,
train-only) and showed on the locked validation sequences: **+0.0005 [+0.0001, +0.0009]** (t1 +0.0009).
As for our other final models, the final table is built once from **all provided sequences** (train + validation),
with the settings fixed in `28` (nothing is chosen here). It stores the weighted sums; the package's
`model_info.json` holds the shrinkage (t0 50, t1 10) and the weights (t0 0.10, t1 0.05).

**Before running:** *Add Input* → the competition data only. Accelerator None. About 10-15 minutes.
"""),
    code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet")
print(TRAIN_PATH, VAL_PATH)
"""),
    writefile("features.py"),
    writefile("data.py"),
    writefile("memory.py"),
    code("""
from data import iter_sequences
from memory import sequence_keys, MemoryTable
t = time.time(); tb = MemoryTable(); n_seq = 0
for path in (TRAIN_PATH, VAL_PATH):
    n_rg = pq.ParquetFile(path).num_row_groups
    for s_ix, step, need, Xr, Yt in iter_sequences(path, np.arange(n_rg)):
        tb.add(sequence_keys(Xr)["transition"][need], Yt[need]); n_seq += 1
        if n_seq % 1000 == 0: print(f"  {n_seq} sequences, {time.time()-t:.0f}s")
keys, sums = tb.sums()
np.savez("memory.npz", keys=keys, sums=sums)
print(f"{n_seq} sequences | transition table: {len(keys):,} keys | memory.npz {os.path.getsize('memory.npz')/1e6:.1f} MB | {time.time()-t:.0f}s")
"""),
    md("Download `memory.npz` and save the log."),
]
save(memfull, "29_memory_full.ipynb")

# ---------------------------------------------------------------- BET A: AN MLP THAT SEES THE RECENT HISTORY (train only, judged on validation)
histmlp = [
    md("""
# Alpha Connectome: Constrained: Bet A, an MLP that reads the recent history
Every model so far sees the past only through fixed summaries we chose (averages over 3-1000 rows, lags for trees).
The GRU baseline instead learns its own patterns from the raw history. An RNN is not allowed in Constrained, but an
**MLP is**, and an MLP can learn its own filters if it is given the history directly.

**Inputs of the history MLP** (all from rows 0..t of the same sequence):
- the 200 most useful of our 795 features (by the trees' gain), and
- for the 24 most useful raw columns: the change over the last L rows, x_t - x_(t-L), for L = 1, 2, 3, 5, 8, 13,
  21, 34, 55, 89 (row 0 is used while t < L): 240 inputs.
That is 440 inputs, fewer than the current MLP's 600, so it is not slower.

**Compared on the validation sequences** (everything trained on the 5,190 training sequences only):
- the v10 recipe: trees + the SWA MLP (600 features) + Ridge;
- trees + the **history MLP** + Ridge;
- trees + the same MLP **without** the history (only the 200 features): the control. If it is as good as the history
  MLP, the history adds nothing.
Blend weights are chosen on sequences 0-299; the verdict is on the locked 300-749.

**Before running:** *Add Input* → the competition data, `iml-tabular-models-mlpafterv3` (or `iml-v5-submission`),
`iml-v4-models`, `iml-mlp-tuned`, `iml-mlp-swa-train`. Nothing else. Accelerator None. About 2.5-3 hours.
"""),
    code(V4_SETUP + """
import sklearn
from sklearn.neural_network import MLPRegressor
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet")
MLP_PATH = find_file("mlp.npz"); SWA_PATH = find_file("mlp_swa_train.npz")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
print("scikit-learn", sklearn.__version__, "|", TRAIN_PATH, VAL_PATH, MLP_PATH, SWA_PATH, MODEL_DIRS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from features import FEATURE_NAMES, RAW_COLS, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import load_booster
from mlp import Scaler, save_mlp, MLPPredictor
from postproc import wp_sums, wp_from_sums, report_gain, sums2, score_sums
v3 = v4 = None
for d in MODEL_DIRS:
    b = [load_booster(os.path.join(d, f"model_t{k}.txt")) for k in range(2)]
    if b[0].feature_name() == list(FEATURE_NAMES): v3 = b
    elif len(b[0].feature_name()) == 640: v4 = b
assert v3 is not None and v4 is not None, "attach the train-only v3 and v4 model datasets"
assert len(MODEL_DIRS) == 2, f"attach ONLY the two train-only model datasets, found {MODEL_DIRS}"
tuned = MLPPredictor(MLP_PATH); swa = MLPPredictor(SWA_PATH)
RIDGE = np.array(""" + json.dumps(_RIDGE_T0) + """)
UNION = list(dict.fromkeys(list(FEATURE_NAMES) + v4[1].feature_name()))
u_groups, u_idx = plan_features(UNION); pos = {n: i for i, n in enumerate(UNION)}
c3 = np.array([pos[n] for n in FEATURE_NAMES]); c4 = np.array([pos[n] for n in v4[1].feature_name()])

# which features and raw columns matter most: the trees' gain, each model normalised to sum 1
gain = np.zeros(len(UNION))
for b_, names in ((v3[0], list(FEATURE_NAMES)), (v4[1], v4[1].feature_name())):
    g_ = b_.feature_importance("gain"); g_ = g_ / g_.sum()
    for n, v in zip(names, g_): gain[pos[n]] += v
TOP_F = np.sort(np.argsort(-gain)[:200])
def raw_of(name):
    for c in sorted(RAW_COLS, key=len, reverse=True):
        if name == c or name.startswith(c + "_"): return c
    return None
raw_gain = {}
for n, v in zip(UNION, gain):
    c = raw_of(n)
    if c is not None: raw_gain[c] = raw_gain.get(c, 0.0) + v
TOP_RAW = [c for c, _ in sorted(raw_gain.items(), key=lambda kv: -kv[1])[:24]]
H_IDX = np.array([RAW_COLS.index(c) for c in TOP_RAW])
LAGS = (1, 2, 3, 5, 8, 13, 21, 34, 55, 89)
print("top raw columns:", TOP_RAW)
print("top-200 features keep", f"{gain[TOP_F].sum() / gain.sum():.1%}", "of the trees' gain")

def history(Xr):
    \"\"\"x_t - x_(t-L) for the top raw columns and every lag (row 0 while t < L). Rows 0..t only.\"\"\"
    x = np.asarray(Xr, dtype=np.float64)[:, H_IDX]; rows = np.arange(len(x))
    return np.hstack([x - x[np.maximum(rows - L, 0)] for L in LAGS]).astype(np.float32)
def build_hist(Xr):
    F = build_selected(Xr, u_groups, u_idx)
    return np.hstack([F[:, TOP_F], history(Xr)])
N_IN = len(TOP_F) + len(H_IDX) * len(LAGS); print(N_IN, "inputs")
SEED, STRIDE, BATCH, ROWS_PER_PASS, PASSES, SWA_FROM, LR_DECAY = 42, 20, 2048, 1_200_000, 10, 6, 0.85
"""),
    md("## 2. Training rows (every 20th scored row, like the current MLP), standardized in place"),
    code("""
t = time.time()
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups
X, Y, _ = load_feature_rows(TRAIN_PATH, np.arange(n_tr), row_stride=STRIDE, builder=build_hist)
print("train", X.shape, f"{X.nbytes/1e9:.1f} GB", f"{time.time()-t:.0f}s")
CH = 200_000; tot = np.zeros(X.shape[1]); tot2 = np.zeros(X.shape[1])
for i in range(0, len(X), CH):
    c = X[i:i + CH].astype(np.float64); tot += c.sum(0); tot2 += (c * c).sum(0)
mean = tot / len(X); std = np.sqrt(np.maximum(tot2 / len(X) - mean * mean, 0.0))
sc = Scaler(mean, std)
for i in range(0, len(X), CH):
    sc.transform(X[i:i + CH], out=X[i:i + CH])
y = np.clip(Y, -2, 2).astype(np.float32); w = np.abs(y).mean(1).astype(np.float64); p_draw = w / w.sum()
print(f"standardized, {time.time()-t:.0f}s")
"""),
    md("## 3. Train two SWA MLPs: with the history (440 inputs) and without it (the 200 features only: the control)"),
    code("""
VARIANTS = {"hist": np.arange(N_IN), "nohist": np.arange(len(TOP_F))}
SAVED = {}
for name, cols in VARIANTS.items():
    mlp = MLPRegressor(hidden_layer_sizes=(256, 128), activation="relu", solver="adam", alpha=10, batch_size=BATCH,
                       learning_rate_init=1e-3, shuffle=True, random_state=SEED, tol=0.0, n_iter_no_change=10_000)
    r = np.random.default_rng(SEED + 1); snaps = []; t = time.time()
    for ep in range(1, PASSES + 1):
        idx = np.sort(r.choice(len(X), ROWS_PER_PASS, p=p_draw))
        mlp.partial_fit(X[np.ix_(idx, cols)] if len(cols) < X.shape[1] else X[idx], y[idx])
        if ep >= SWA_FROM:
            snaps.append(([c.copy() for c in mlp.coefs_], [b.copy() for b in mlp.intercepts_]))
        try:
            mlp._optimizer.learning_rate_init *= LR_DECAY
        except AttributeError:
            pass
        print(f"  {name} pass {ep:2d}, {time.time()-t:.0f}s")
    swa_w = ([np.mean([s[0][i] for s in snaps], axis=0) for i in range(len(snaps[0][0]))],
             [np.mean([s[1][i] for s in snaps], axis=0) for i in range(len(snaps[0][1]))])
    save_mlp(f"mlp_{name}.npz", Scaler(mean[cols], std[cols]), *swa_w, names=[f"in{i}" for i in cols])
    SAVED[name] = (MLPPredictor(f"mlp_{name}.npz"), cols)
del X; gc.collect()
json.dump({"top_features": [UNION[i] for i in TOP_F], "top_raw": TOP_RAW, "lags": list(LAGS)}, open("hist_inputs.json", "w"), indent=1)
"""),
    md("## 4. Predict every validation sequence (every 2nd scored row)"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups
YV, L, R, MM = [], [], [], {k: [] for k in ["swa"] + list(SAVED)}
t = time.time()
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(n_va))):
    rows = need & (step % 2 == 0)
    F = build_selected(Xr, u_groups, u_idx); H = np.hstack([F[:, TOP_F], history(Xr)])[rows]; F = F[rows]
    F3 = np.ascontiguousarray(F[:, c3]); F4 = np.ascontiguousarray(F[:, c4])
    YV.append(Yt[rows]); L.append(np.column_stack([v3[0].predict(F3), v4[1].predict(F4)]))
    Z = np.clip((F3 - tuned.mean) * tuned.inv_std, -6, 6).astype(np.float64); R.append(Z @ RIDGE[:-1] + RIDGE[-1])
    MM["swa"].append(swa.predict(F3))
    for k_, (m_, cols) in SAVED.items(): MM[k_].append(m_.predict(np.ascontiguousarray(H[:, cols])))
    if (i + 1) % 150 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
YV, L, R = np.stack(YV), np.stack(L), np.stack(R); MM = {k: np.stack(v) for k, v in MM.items()}
choose, lock = np.arange(0, 300), np.arange(300, n_va)
for k_, P in MM.items():
    s = score_sums(sums2(YV[choose], P[choose]))
    print(f"MLP {k_:<7} alone on 0-299: WP {s[0]:.4f} (t0 {s[1]:.4f}, t1 {s[2]:.4f})")
print("corr history MLP vs SWA MLP: t0 %.3f, t1 %.3f" % tuple(np.corrcoef(MM["hist"][..., k].ravel(), MM["swa"][..., k].ravel())[0, 1] for k in range(2)))
"""),
    md("## 5. Blends: weights chosen on 0-299, verdict on the locked 300-749 against the v10 recipe"),
    code("""
grid = [(float(round(a, 2)), float(round(b, 2)), float(round(1 - a - b, 2))) for a in np.arange(0.4, 1.0001, 0.05)
        for b in np.arange(0, 0.6001, 0.05) if a + b <= 1.0001]
def blend(k, wts, M):
    return wts[0] * L[..., k] + wts[1] * M[..., k] + wts[2] * (R if k == 0 else 0.0)
def wp_k(P, k, idx):
    return wp_from_sums(wp_sums(YV[idx][..., k], P[idx]).sum(0))
V10W = [(0.65, 0.25, 0.10), (0.8, 0.2, 0.0)]
S_v10 = sums2(YV, np.stack([blend(k, V10W[k], MM["swa"]) for k in range(2)], axis=-1))
print("v10 recipe: 0-299 %.4f | locked WP %.4f (t0 %.4f, t1 %.4f)" % ((score_sums(S_v10[choose])[0],) + score_sums(S_v10[lock])))
best = None
for name in ("hist", "nohist", "swa"):
    ws = [max(grid if k == 0 else [w for w in grid if w[2] == 0.0], key=lambda wt: wp_k(blend(k, wt, MM[name]), k, choose)) for k in range(2)]
    S = sums2(YV, np.stack([blend(k, ws[k], MM[name]) for k in range(2)], axis=-1))
    print(f"--- trees + {name} MLP + Ridge: weights t0 {ws[0]}, t1 {ws[1]} | on 0-299 {score_sums(S[choose])[0]:.4f}")
    report_gain(f"LOCKED 300-749: {name} vs v10 recipe", S, S_v10, lock)
    if name != "swa" and (best is None or score_sums(S[choose])[0] > best[0]): best = (score_sums(S[choose])[0], name, ws)
# for the record: both MLPs (would cost one extra MLP of inference time)
M2 = {"swa": MM["swa"], "hist": MM["hist"]}
g4 = [(a, b, c, round(1 - a - b - c, 2)) for a in np.arange(0.4, 0.91, 0.05) for b in np.arange(0, 0.41, 0.05)
      for c in np.arange(0, 0.41, 0.05) if a + b + c <= 1.0001]
def blend4(k, wt):
    return wt[0] * L[..., k] + wt[1] * M2["swa"][..., k] + wt[2] * M2["hist"][..., k] + wt[3] * (R if k == 0 else 0.0)
w4 = [max([w for w in g4 if k == 0 or w[3] == 0.0], key=lambda wt: wp_k(blend4(k, wt), k, choose)) for k in range(2)]
report_gain(f"(record) LOCKED: trees + both MLPs + Ridge {w4}", sums2(YV, np.stack([blend4(k, w4[k]) for k in range(2)], axis=-1)), S_v10, lock)
print(f"\\nchosen on 0-299: {best[1]}, weights {best[2]}")
json.dump(dict(chosen=best[1], weights=[list(w) for w in best[2]]), open("hist_choice.json", "w"), indent=1)
"""),
    md("Save the log; download `hist_choice.json`, `hist_inputs.json` and `mlp_hist.npz`. Adopt only if the locked range is above 0 AND the history MLP beats the control."),
]
save(histmlp, "30_history_mlp.ipynb")

# ---------------------------------------------------------------- BET B: TREES ON MORE ROWS (every 10th row; train only, judged on validation)
morerows = [
    md("""
# Alpha Connectome: Constrained: Bet B, trees trained on more rows (every 10th row)
More data has been our most reliable lever (half the rows cost -0.0017; validation data + every 16th row gave our
biggest jumps). This run trains the v3-recipe t0 model and the v4-recipe t1 model on the **5,190 training sequences,
every 10th row** (twice the rows of our train-only judges, which used every 20th; 1.6x the package's every 16th).
Same settings as always, early stopping on validation sequences 0-99 (up to 900 trees).

**Memory:** every 10th row of all 795 features is 10.3M x 795 values: 33 GB as float32, too much. We store them as
float16 (16 GB) in a file on disk (the first try, in RAM, ran out of memory) and hand LightGBM a `Sequence`
that reads small batches while it bins the data.
The binned dataset itself is about 7 GB.

**Judged on the validation sequences 100-749** in the v10 blend (+ the train-only SWA MLP + Ridge, v10 weights),
against the same blend with the old train-only trees (v3@495, v4@467, every 20th row).

**Before running:** *Add Input* → the competition data, `iml-tabular-models-mlpafterv3` (or `iml-v5-submission`),
`iml-v4-models`, `iml-mlp-tuned`, `iml-mlp-swa-train`. Nothing else. Accelerator None. About 6-8 hours.
"""),
    code(V4_SETUP + """
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet")
MLP_PATH = find_file("mlp.npz"); SWA_PATH = find_file("mlp_swa_train.npz")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
print(TRAIN_PATH, VAL_PATH, MLP_PATH, SWA_PATH, MODEL_DIRS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    code("""
from metric import weighted_pearson
from features import FEATURE_NAMES, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import load_booster
from mlp import MLPPredictor
from postproc import sums2, score_sums, report_gain
v3 = v4 = None
for d in MODEL_DIRS:
    b = [load_booster(os.path.join(d, f"model_t{k}.txt")) for k in range(2)]
    if b[0].feature_name() == list(FEATURE_NAMES): v3 = b
    elif len(b[0].feature_name()) == 640: v4 = b
assert v3 is not None and v4 is not None, "attach the train-only v3 and v4 model datasets"
assert len(MODEL_DIRS) == 2, f"attach ONLY the two train-only model datasets, found {MODEL_DIRS}"
tuned = MLPPredictor(MLP_PATH); swa = MLPPredictor(SWA_PATH)
RIDGE = np.array(""" + json.dumps(_RIDGE_T0) + """)
V4_NAMES = v4[1].feature_name()
UNION = list(dict.fromkeys(list(FEATURE_NAMES) + V4_NAMES))
u_groups, u_idx = plan_features(UNION); pos = {n: i for i, n in enumerate(UNION)}
c3 = np.array([pos[n] for n in FEATURE_NAMES]); c4 = np.array([pos[n] for n in V4_NAMES])
JOBS = [("t0", 0, list(FEATURE_NAMES), c3), ("t1", 1, V4_NAMES, c4)]
SEED, STRIDE, ES_STRIDE, N_ES, MAX_TREES = 42, 10, 4, 100, 900
PARAMS = dict(objective="regression", learning_rate=0.07, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.5,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, metric="None", verbose=-1, seed=SEED, num_threads=os.cpu_count())
def feval_wp(preds, data):
    return "wpearson", weighted_pearson(data.get_label(), preds), True
"""),
    md("## 2. Every 10th scored row of every training sequence, all 795 features, stored as float16"),
    code("""
t = time.time()
pf = pq.ParquetFile(TRAIN_PATH); n_tr = pf.num_row_groups
cap = 0
for g in range(n_tr):                                       # an upper bound on the number of rows we will keep
    cap += pf.metadata.row_group(g).num_rows // STRIDE + 64     # + a margin for several sequences per row group
import shutil
# The rows go to a FILE on disk (np.memmap), not into RAM: the first try ran out of memory (30 GB). LightGBM reads them
# in small batches, so RAM only holds its binned dataset (about 7 GB).
MM_DIR = "/tmp" if os.path.isdir("/tmp") and shutil.disk_usage("/tmp").free > cap * len(UNION) * 2 * 1.2 else "."
print(f"rows file in {MM_DIR}: free disk {shutil.disk_usage(MM_DIR).free/1e9:.0f} GB, needs about {cap * len(UNION) * 2 / 1e9:.0f} GB")
X16 = np.lib.format.open_memmap(os.path.join(MM_DIR, "rows_f16.npy"), mode="w+", dtype=np.float16, shape=(cap, len(UNION)))
Y = np.empty((cap, 2), dtype=np.float32); n = 0
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(TRAIN_PATH, np.arange(n_tr))):
    rows = need & (step % STRIDE == 0)                      # the same rule as load_feature_rows
    F = build_selected(Xr, u_groups, u_idx)[rows]
    X16[n:n + len(F)] = F; Y[n:n + len(F)] = Yt[rows]; n += len(F)
    if (i + 1) % 500 == 0: print(f"  {i + 1} sequences, {n:,} rows, {time.time()-t:.0f}s")
X16.flush(); X16, Y = X16[:n], Y[:n]
print(f"train rows {n:,} x {X16.shape[1]} (float16, {X16.nbytes/1e9:.1f} GB), {time.time()-t:.0f}s")
Xe, Ye, _ = load_feature_rows(VAL_PATH, np.arange(N_ES), row_stride=ES_STRIDE, builder=lambda Xr: build_selected(Xr, u_groups, u_idx), verbose_every=0)

class F16Rows(lgb.Sequence):
    \"\"\"Hands LightGBM the float16 rows of some columns, converted one batch at a time (LightGBM wants float64 here).\"\"\"
    def __init__(self, X, cols):
        self.X, self.cols, self.batch_size = X, cols, 50_000
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self.X[idx, self.cols].astype(np.float64)
        return self.X[idx][:, self.cols].astype(np.float64)
"""),
    md("## 3. Train each target (one at a time), early stopping on validation 0-99"),
    code("""
MODELS = {}
for target, k, names, cols in JOBS:
    t = time.time()
    y = np.ascontiguousarray(np.clip(Y[:, k], -2, 2)); ye = np.ascontiguousarray(np.clip(Ye[:, k], -2, 2))
    d = lgb.Dataset([F16Rows(X16, cols)], y, weight=np.abs(y), feature_name=names, params=PARAMS).construct()
    de = lgb.Dataset(np.ascontiguousarray(Xe[:, cols]), ye, weight=np.abs(ye), reference=d, params=PARAMS).construct()
    print(f"{target}: dataset built, {time.time()-t:.0f}s")
    b = lgb.train(PARAMS, d, num_boost_round=MAX_TREES, valid_sets=[de], valid_names=["es"], feval=feval_wp,
                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    print(f"{target}: best number of trees {b.best_iteration}, {time.time()-t:.0f}s")
    b.save_model(f"model_rows10_{target}.txt"); MODELS[target] = b
    del d, de; gc.collect()
del X16; gc.collect()
try:
    os.remove(os.path.join(MM_DIR, "rows_f16.npy"))      # do not leave 16 GB in the output
except OSError:
    pass
"""),
    md("## 4. The v10 blend with the new trees vs with the old train-only trees, on validation 100-749"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups
YV, OLD, NEW, M, R = [], [], [], [], []
t = time.time()
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(n_va))):
    rows = need & (step % 2 == 0)
    F = build_selected(Xr, u_groups, u_idx)[rows]; F3 = np.ascontiguousarray(F[:, c3]); F4 = np.ascontiguousarray(F[:, c4])
    YV.append(Yt[rows])
    OLD.append(np.column_stack([v3[0].predict(F3), v4[1].predict(F4)]))
    NEW.append(np.column_stack([MODELS["t0"].predict(F3), MODELS["t1"].predict(F4)]))
    M.append(swa.predict(F3))
    Z = np.clip((F3 - tuned.mean) * tuned.inv_std, -6, 6).astype(np.float64); R.append(Z @ RIDGE[:-1] + RIDGE[-1])
    if (i + 1) % 150 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
YV, OLD, NEW, M, R = map(np.stack, (YV, OLD, NEW, M, R))
V10W = [(0.65, 0.25, 0.10), (0.8, 0.2, 0.0)]
def blend(T):
    return np.stack([V10W[k][0] * T[..., k] + V10W[k][1] * M[..., k] + V10W[k][2] * (R if k == 0 else 0.0) for k in range(2)], axis=-1)
S_old, S_new = sums2(YV, blend(OLD), ), sums2(YV, blend(NEW))
T_old, T_new = sums2(YV, OLD), sums2(YV, NEW)
for label, idx in (("100-299", np.arange(100, 300)), ("LOCKED 300-749", np.arange(300, n_va)), ("ALL 100-749", np.arange(100, n_va))):
    report_gain(f"{label}: blend, every-10th-row trees vs old", S_new, S_old, idx)
    report_gain(f"{label}: trees alone, new vs old", T_new, T_old, idx)
print(f"tree counts: new t0 {MODELS['t0'].best_iteration}, t1 {MODELS['t1'].best_iteration} | old t0 495, t1 467")
"""),
    md("Save the log and download `model_rows10_t0.txt` / `model_rows10_t1.txt`. Adopt only if the locked range of the blend is above 0."),
]
save(morerows, "31_more_rows.ipynb")

# ---------------------------------------------------------------- PATTERN MEMORY AS TREE FEATURES (train only, judged on validation)
memfeat = [
    md("""
# Alpha Connectome: Constrained: pattern memory as an INPUT of the trees
In v11 the pattern memory is added at the very end with a small weight (+0.0005 on the locked validation).
Here the trees get it as **9 extra input features**, so they can combine it with everything else
(for example "trust the memory more on the slow instruments").

**The 9 features**, for each of three keys (`pattern`, `transition` = previous pattern -> current pattern,
`pattern_age` = pattern + how long it has lasted): the average target t0 and t1 seen with that key, and log(1 + how
much weight was seen). All keys use rows 0..t of the same sequence only.

**No leakage:** a training row must never see its own target through the table. The 5,190 training sequences are
split into 5 folds; each training row gets its values from tables of the **other 4 folds**. Validation rows get
tables of all training sequences (as the test will get tables of train + validation).

**Fair comparison:** the same recipe is trained twice per target, every 20th row, early stopping on validation 0-99,
up to 900 trees: **with** and **without** the 9 features. Both are blended with the train-only SWA MLP + Ridge
(v10 weights) and compared on validation 100-299, the locked 300-749 and all 100-749.

**Before running:** *Add Input* → the competition data, `iml-tabular-models-mlpafterv3` (or `iml-v5-submission`),
`iml-v4-models`, `iml-mlp-tuned`, `iml-mlp-swa-train`. Nothing else. Accelerator None. About 4.5-5.5 hours.
"""),
    code(V4_SETUP + """
import shutil
TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet")
MLP_PATH = find_file("mlp.npz"); SWA_PATH = find_file("mlp_swa_train.npz")
MODEL_DIRS = sorted({os.path.dirname(p) for p in glob.glob("/kaggle/input/**/model_t0.txt", recursive=True)}
                    or {os.path.dirname(p) for p in glob.glob("./*/model_t0.txt")})
print(TRAIN_PATH, VAL_PATH, MLP_PATH, SWA_PATH, MODEL_DIRS)
"""),
    md("## 1. Our code files"),
    writefile("metric.py"),
    writefile("features.py"),
    writefile("data.py"),
    writefile("mlp.py"),
    writefile("model.py"),
    writefile("postproc.py"),
    writefile("memory.py"),
    code("""
from metric import weighted_pearson
from features import FEATURE_NAMES, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import load_booster
from mlp import MLPPredictor
from postproc import sums2, report_gain
from memory import sequence_keys, MemoryTable, lookup_sums, memory_features
v3 = v4 = None
for d in MODEL_DIRS:
    b = [load_booster(os.path.join(d, f"model_t{k}.txt")) for k in range(2)]
    if b[0].feature_name() == list(FEATURE_NAMES): v3 = b
    elif len(b[0].feature_name()) == 640: v4 = b
assert v3 is not None and v4 is not None, "attach the train-only v3 and v4 model datasets"
assert len(MODEL_DIRS) == 2, f"attach ONLY the two train-only model datasets, found {MODEL_DIRS}"
tuned = MLPPredictor(MLP_PATH); swa = MLPPredictor(SWA_PATH)
RIDGE = np.array(""" + json.dumps(_RIDGE_T0) + """)
V4_NAMES = v4[1].feature_name()
UNION = list(dict.fromkeys(list(FEATURE_NAMES) + V4_NAMES))
u_groups, u_idx = plan_features(UNION); pos = {n: i for i, n in enumerate(UNION)}
KINDS = ["pattern", "transition", "pattern_age"]
MEM_NAMES = [f"mem_{k}_{x}" for k in KINDS for x in ("t0", "t1", "logw")]
c3 = np.array([pos[n] for n in FEATURE_NAMES]); c4 = np.array([pos[n] for n in V4_NAMES])
cm = np.arange(len(UNION), len(UNION) + len(MEM_NAMES))
JOBS = [("t0", 0, list(FEATURE_NAMES), c3), ("t1", 1, V4_NAMES, c4)]
SEED, STRIDE, ES_STRIDE, N_ES, MAX_TREES, K_FOLDS, SHRINK = 42, 20, 4, 100, 900, 5, 50.0
PARAMS = dict(objective="regression", learning_rate=0.07, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.5,
              bagging_fraction=0.7, bagging_freq=1, lambda_l2=10.0, metric="None", verbose=-1, seed=SEED, num_threads=os.cpu_count())
def feval_wp(preds, data):
    return "wpearson", weighted_pearson(data.get_label(), preds), True
"""),
    md("## 2. Tables: one per fold of the training sequences (raw columns only, quick)"),
    code("""
t = time.time()
n_tr = pq.ParquetFile(TRAIN_PATH).num_row_groups
fold_tables = [{k: MemoryTable() for k in KINDS} for _ in range(K_FOLDS)]
FOLD = {}
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(TRAIN_PATH, np.arange(n_tr))):
    f = i % K_FOLDS; FOLD[i] = f                             # sequence order is already random (task text)
    keys = sequence_keys(Xr)
    for k in KINDS:
        fold_tables[f][k].add(keys[k][need], Yt[need])
    if (i + 1) % 1000 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
FOLD_SUMS = [{k: fold_tables[f][k].sums() for k in KINDS} for f in range(K_FOLDS)]
del fold_tables; gc.collect()
TOTAL = {}
for k in KINDS:                                              # all training sequences together
    tb = MemoryTable()
    for f in range(K_FOLDS):
        u, s = FOLD_SUMS[f][k]; tb.parts.append((u, s))
    TOTAL[k] = tb.sums()
    print(f"table {k:<12}: {len(TOTAL[k][0]):,} keys")
def mem_feats(keys, fold=None):
    \"\"\"(n,) keys per kind -> (n, 9) features. fold = None: tables of all training sequences; else the other folds.\"\"\"
    out = []
    for k in KINDS:
        s = lookup_sums(*TOTAL[k], keys[k])
        if fold is not None:
            s = s - lookup_sums(*FOLD_SUMS[fold][k], keys[k])
        out.append(memory_features(s, SHRINK))
    return np.hstack(out).astype(np.float32)
print(f"{time.time()-t:.0f}s")
"""),
    md("## 3. Training rows: every 20th scored row, 795 features + 9 memory features (out of fold), float16 in a disk file"),
    code("""
t = time.time()
pf = pq.ParquetFile(TRAIN_PATH)
cap = sum(pf.metadata.row_group(g).num_rows // STRIDE + 64 for g in range(n_tr))
NCOL = len(UNION) + len(MEM_NAMES)
MM_DIR = "/tmp" if os.path.isdir("/tmp") and shutil.disk_usage("/tmp").free > cap * NCOL * 2 * 1.2 else "."
X16 = np.lib.format.open_memmap(os.path.join(MM_DIR, "rows_mem_f16.npy"), mode="w+", dtype=np.float16, shape=(cap, NCOL))
Y = np.empty((cap, 2), dtype=np.float32); n = 0
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(TRAIN_PATH, np.arange(n_tr))):
    rows = need & (step % STRIDE == 0)
    F = build_selected(Xr, u_groups, u_idx)[rows]
    keys = {k: v[rows] for k, v in sequence_keys(Xr).items()}
    X16[n:n + len(F), :len(UNION)] = F; X16[n:n + len(F), len(UNION):] = mem_feats(keys, FOLD[i])
    Y[n:n + len(F)] = Yt[rows]; n += len(F)
    if (i + 1) % 500 == 0: print(f"  {i + 1} sequences, {n:,} rows, {time.time()-t:.0f}s")
X16.flush(); X16, Y = X16[:n], Y[:n]
print(f"train rows {n:,} x {NCOL}, {time.time()-t:.0f}s")
# early-stopping rows: validation 0-99, tables of ALL training sequences
XE, YE = [], []
for s_ix, step, need, Xr, Yt in iter_sequences(VAL_PATH, np.arange(N_ES)):
    rows = need & (step % ES_STRIDE == 0)
    keys = {k: v[rows] for k, v in sequence_keys(Xr).items()}
    XE.append(np.hstack([build_selected(Xr, u_groups, u_idx)[rows], mem_feats(keys)])); YE.append(Yt[rows])
XE, YE = np.concatenate(XE).astype(np.float32), np.concatenate(YE)
print("memory features on training rows (out of fold) vs early-stopping rows: mean |t0 value|",
      f"{np.abs(X16[::50, len(UNION)].astype(np.float32)).mean():.3f} vs {np.abs(XE[:, len(UNION)]).mean():.3f}")

class F16Rows(lgb.Sequence):
    \"\"\"Hands LightGBM some columns of the float16 rows, one batch at a time (LightGBM wants float64 here).\"\"\"
    def __init__(self, X, cols):
        self.X, self.cols, self.batch_size = X, cols, 50_000
    def __len__(self):
        return len(self.X)
    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return self.X[idx, self.cols].astype(np.float64)
        return self.X[idx][:, self.cols].astype(np.float64)
"""),
    md("## 4. Train 4 models: each target with and without the memory features (same everything else)"),
    code("""
MODELS = {}
for target, k, names, cols in JOBS:
    y = np.ascontiguousarray(np.clip(Y[:, k], -2, 2)); ye = np.ascontiguousarray(np.clip(YE[:, k], -2, 2))
    for variant, vc, vn in (("base", cols, names), ("mem", np.r_[cols, cm], names + MEM_NAMES)):
        t = time.time()
        d = lgb.Dataset([F16Rows(X16, vc)], y, weight=np.abs(y), feature_name=vn, params=PARAMS).construct()
        de = lgb.Dataset(np.ascontiguousarray(XE[:, vc]), ye, weight=np.abs(ye), reference=d, params=PARAMS).construct()
        b = lgb.train(PARAMS, d, num_boost_round=MAX_TREES, valid_sets=[de], valid_names=["es"], feval=feval_wp,
                      callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
        print(f"{target} {variant}: best {b.best_iteration} trees, es score {b.best_score['es']['wpearson']:.4f}, {time.time()-t:.0f}s")
        if variant == "mem":
            gi = b.feature_importance("gain"); top = np.argsort(-gi)[:10]
            print("   top features by gain:", [(vn[j], round(gi[j] / gi.sum(), 3)) for j in top])
        b.save_model(f"model_{variant}_{target}.txt"); MODELS[(target, variant)] = (b, vc)
        del d, de; gc.collect()
del X16; gc.collect()
try:
    os.remove(os.path.join(MM_DIR, "rows_mem_f16.npy"))
except OSError:
    pass
"""),
    md("## 5. The v10 blend (trees + SWA MLP + Ridge) with the trees with vs without memory features"),
    code("""
n_va = pq.ParquetFile(VAL_PATH).num_row_groups
YV, PB, PM, M, R = [], [], [], [], []
t = time.time()
for i, (s_ix, step, need, Xr, Yt) in enumerate(iter_sequences(VAL_PATH, np.arange(n_va))):
    rows = need & (step % 2 == 0)
    keys = {k: v[rows] for k, v in sequence_keys(Xr).items()}
    F = np.hstack([build_selected(Xr, u_groups, u_idx)[rows], mem_feats(keys)])
    YV.append(Yt[rows])
    PB.append(np.column_stack([MODELS[(tg, "base")][0].predict(F[:, MODELS[(tg, "base")][1]]) for tg in ("t0", "t1")]))
    PM.append(np.column_stack([MODELS[(tg, "mem")][0].predict(F[:, MODELS[(tg, "mem")][1]]) for tg in ("t0", "t1")]))
    F3 = np.ascontiguousarray(F[:, c3]); M.append(swa.predict(F3))
    Z = np.clip((F3 - tuned.mean) * tuned.inv_std, -6, 6).astype(np.float64); R.append(Z @ RIDGE[:-1] + RIDGE[-1])
    if (i + 1) % 150 == 0: print(f"  {i + 1} sequences, {time.time()-t:.0f}s")
YV, PB, PM, M, R = map(np.stack, (YV, PB, PM, M, R))
V10W = [(0.65, 0.25, 0.10), (0.8, 0.2, 0.0)]
def blend(T):
    return np.stack([V10W[k][0] * T[..., k] + V10W[k][1] * M[..., k] + V10W[k][2] * (R if k == 0 else 0.0) for k in range(2)], axis=-1)
S_b, S_m = sums2(YV, blend(PB)), sums2(YV, blend(PM))
T_b, T_m = sums2(YV, PB), sums2(YV, PM)
for label, idx in (("100-299", np.arange(100, 300)), ("LOCKED 300-749", np.arange(300, n_va)), ("ALL 100-749", np.arange(100, n_va))):
    report_gain(f"{label}: blend, memory features vs none", S_m, S_b, idx)
    report_gain(f"{label}: trees alone, memory vs none", T_m, T_b, idx)
print("tree counts:", {f"{tg} {v}": MODELS[(tg, v)][0].best_iteration for tg in ("t0", "t1") for v in ("base", "mem")})
"""),
    md("Save the log and download the four `model_*.txt` files. Adopt only if the locked range of the blend is above 0."),
]
save(memfeat, "32_memory_features.ipynb")

# ---------------------------------------------------------------- v12 TREES: learning rate 0.05 + all the trees early stopping wanted (train + validation)
def make_v12(src_name, out_name, jobs_old, jobs_new, what, lr="0.05", head=None):
    """Copy of a 19_train_full16 notebook with ONLY the v12 settings changed (validated 22 Nov on the locked 300-749:
    learning rate 0.05, min 500 rows per leaf, bagging 0.8; tree counts from early stopping on train-only models).
    v13 uses the same function with learning rate 0.03 and its own heading."""
    src = json.load(open(os.path.join(OUT, src_name), encoding="utf-8"))["cells"]
    p_old = ('learning_rate=0.07, num_leaves=63, min_data_in_leaf=1000, feature_fraction=0.5,\n'
             '              bagging_fraction=0.7,')
    p_new = (f'learning_rate={lr}, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5,\n'
             '              bagging_fraction=0.8,')
    cells, n_rep = [], 0
    for c in src:
        s = "".join(c["source"])
        if jobs_old in s:
            s = s.replace(jobs_old, jobs_new); n_rep += 1
        if p_old in s:
            s = s.replace(p_old, p_new); n_rep += 1
        if c["cell_type"] == "markdown" and s.lstrip().startswith("# Alpha Connectome: Constrained: final models") and head:
            s = head.format(what=what) + s
        elif c["cell_type"] == "markdown" and s.lstrip().startswith("# Alpha Connectome: Constrained: final models"):
            s = (f"\n# v12 trees ({what}): learning rate 0.05 with all the trees early stopping wanted\n"
                 "Same notebook as `19_train_full16`, only the settings differ: learning rate 0.05 (was 0.07), min 500 rows\n"
                 "per leaf (was 1000), bagging 0.8 (was 0.7), and the tree count early stopping chose for the train-only model\n"
                 "(locked check 22 Nov: +0.0016 [-0.0002, +0.0032] in the v10 blend with all trees). These settings come from the\n"
                 "reference recipe (used as a guide) and were confirmed by 3-fold cross-validation on\n"
                 "our training sequences. Training data: train.parquet + validation.parquet only. About 3-3.5 hours.\n"
                 "The submission needs batched 4-core tree prediction (v12 package) to fit these trees in the time.\n\n" + s)
        cells.append(dict(c, source=s))
    assert n_rep == 2, (out_name, n_rep)
    save(cells, out_name)

make_v12("19_train_full16_v3.ipynb", "33_train_v12_t0.ipynb",
         'JOBS = [("t0", 1, 495, "model_full16_t0_v3.txt")]', 'JOBS = [("t0", 1, 1062, "model_v12_t0.txt")]', "t0, v3 features")
make_v12("19_train_full16_v4.ipynb", "33_train_v12_t1.ipynb",
         'JOBS = [("t1", 2, 467, "model_full16_t1_v4.txt"), ("t0", 1, 250, "model_full16_t0_v4_250.txt")]',
         'JOBS = [("t1", 2, 868, "model_v12_t1.txt")]', "t1, v4 features")

# ---------------------------------------------------------------- v13 TREES: learning rate 0.03 (everything else = v12)
V13_HEAD = ("\n# v13 trees ({what}): learning rate 0.03 with all the trees early stopping wanted\n"
            "Same notebook as `33_train_v12`, only the learning rate (0.03, was 0.05) and the tree count differ. The tree count\n"
            "is the one early stopping chose for the train-only model (validation 0-99). Locked check 22 Nov (train-only models,\n"
            "v12 blend): +0.0012 [-0.0003, +0.0026] over the v12 trees; with blend weights chosen by 5-fold CV over validation\n"
            "100-749: +0.0009. Training data: train.parquet + validation.parquet only. t0 about 1.3 h, t1 about 2.3 h.\n"
            "The submission needs batched 4-core prediction (v12/v13 package).\n\n")
make_v12("19_train_full16_v3.ipynb", "34_train_v13_t0.ipynb",
         'JOBS = [("t0", 1, 495, "model_full16_t0_v3.txt")]', 'JOBS = [("t0", 1, 1319, "model_v13_t0.txt")]', "t0, v3 features",
         lr="0.03", head=V13_HEAD)
make_v12("19_train_full16_v4.ipynb", "34_train_v13_t1.ipynb",
         'JOBS = [("t1", 2, 467, "model_full16_t1_v4.txt"), ("t0", 1, 250, "model_full16_t0_v4_250.txt")]',
         'JOBS = [("t1", 2, 1337, "model_v13_t1.txt")]', "t1, v4 features", lr="0.03", head=V13_HEAD)

# ---------------------------------------------------------------- v14 TREES: learning rate 0.02, 3000 trees (everything else = v13)
V14_HEAD = ("\n# v14 trees ({what}): learning rate 0.02, 3000 trees\n"
            "Same notebook as `34_train_v13`, only the learning rate (0.02, was 0.03) and the tree count (3000) differ.\n"
            "Laptop check 23 Nov with train-only twins (same settings, trained on train only), judged at several tree counts:\n"
            "locked 300-749 +0.0016 [+0.0000, +0.0037] over the v13 trees; 5-fold CV over validation 100-749 +0.0016\n"
            "[+0.0005, +0.0032]; 3000 trees chosen on 100-299 and by every CV fold (the score was still rising at 3000).\n"
            "Training data: train.parquet + validation.parquet only. t0 about 4-4.5 h, t1 about 5-5.5 h (Kaggle's limit is 12 h).\n"
            "Inputs: the competition data + `iml-final-v13` (only for the check against the v13 trees).\n\n")
make_v12("19_train_full16_v3.ipynb", "36_train_v14_t0.ipynb",
         'JOBS = [("t0", 1, 495, "model_full16_t0_v3.txt")]', 'JOBS = [("t0", 1, 3000, "model_v14_t0.txt")]', "t0, v3 features",
         lr="0.02", head=V14_HEAD)
make_v12("19_train_full16_v4.ipynb", "36_train_v14_t1.ipynb",
         'JOBS = [("t1", 2, 467, "model_full16_t1_v4.txt"), ("t0", 1, 250, "model_full16_t0_v4_250.txt")]',
         'JOBS = [("t1", 2, 3000, "model_v14_t1.txt")]', "t1, v4 features", lr="0.02", head=V14_HEAD)

# ---------------------------------------------------------------- v15 TREES: v14's trees + 1000 more each (continued boosting)
V15_HEAD = ("\n# v15 trees ({what}): v14's 3000 trees + 1000 more (learning rate 0.02, 4000 in total)\n"
            "Boosting adds trees one after another, each correcting the current prediction. So instead of training 4000 trees\n"
            "from scratch, this notebook takes v14's finished 3000 trees (dataset `iml-final-v14`), uses their predictions as the\n"
            "starting point (init score), trains 1000 more trees with the same settings on the same rows, and appends them to v14's\n"
            "trees in one model file. Laptop check 23 Nov (train-only twins continued the same way): 4000 vs 3000 trees +0.0007\n"
            "on the locked 300-749 [+0.0004, +0.0010], 5-fold CV over 100-749 +0.0007 [+0.0005, +0.0010].\n"
            "Training data: train.parquet + validation.parquet only. t0 about 2-2.5 h, t1 about 2.5-3 h.\n"
            "Inputs: the competition data + `iml-final-v14` (v14's trees: the starting point, and the check at the end).\n\n")
V15_TRAIN = '''EXTRA = 1000
target, col, fname = JOBS[0][:2] + (JOBS[0][3],)
old_path = OLD_PATHS[target]
old_b = load_booster(old_path)
assert old_b.num_trees() == 3000, old_b.num_trees()
assert old_b.feature_name() == SEL_NAMES, "the attached v14 trees use other features"
t = time.time()
init = np.concatenate([old_b.predict(X[i:i + 200_000], num_threads=os.cpu_count()) for X in (X_a, X_b) for i in range(0, len(X), 200_000)])
print(f"start point: v14's 3000 trees predicted on {len(init):,} rows, {time.time()-t:.0f}s")
X_chk = np.ascontiguousarray(X_b[:20_000])          # kept for the merge check below
y = np.ascontiguousarray(np.clip(Y_all[:, col - 1], -2, 2))
d_all = lgb.Dataset([X_a, X_b], y, weight=np.abs(y), init_score=init, feature_name=SEL_NAMES, params=PARAMS).construct()
del X_a, X_b, init; gc.collect()
t = time.time()
nb_ = lgb.train(PARAMS, d_all, num_boost_round=EXTRA, callbacks=[lgb.log_evaluation(0)])
assert nb_.num_trees() == EXTRA
nb_.save_model("new_trees_only.txt")
print(f"{EXTRA} new trees, {time.time()-t:.0f}s")
del d_all; gc.collect()


def merge_models(old_path, new_path, out_path):
    """Append the trees of new_path (trained with old_path's predictions as init score) to old_path's trees.
    Prediction of the result = old prediction + new prediction. tree_sizes is dropped (LightGBM then reads the trees in order)."""
    def parts(p):
        s = open(p, encoding="utf-8").read().replace("\\r\\n", "\\n")
        i, j = s.index("\\nTree=0\\n") + 1, s.index("end of trees\\n")
        return s[:i], s[i:j].rstrip("\\n"), s[j:]
    h_old, t_old, tail = parts(old_path); h_new, t_new, _ = parts(new_path)
    n_old = len(re.findall(r"^Tree=\\d+$", t_old, flags=re.M))
    t_new = re.sub(r"^Tree=(\\d+)$", lambda m: f"Tree={int(m.group(1)) + n_old}", t_new, flags=re.M)
    for key in ("max_feature_idx", "feature_names", "objective"):
        a = re.search(rf"^{key}=.*$", h_old, flags=re.M).group(0); b = re.search(rf"^{key}=.*$", h_new, flags=re.M).group(0)
        assert a == b, (key, a[:80], b[:80])
    head = re.sub(r"^tree_sizes=.*\\n", "", h_old, flags=re.M)
    with open(out_path, "w", encoding="utf-8", newline="\\n") as f:
        f.write(head + t_old + "\\n\\n\\n" + t_new + "\\n\\n\\n" + tail)


import re
merge_models(old_path, "new_trees_only.txt", fname)
b = load_booster(fname)
assert b.num_trees() == 3000 + EXTRA, b.num_trees()
diff = np.abs(b.predict(X_chk) - (old_b.predict(X_chk) + nb_.predict(X_chk))).max()
assert diff < 1e-6, diff
print(f"{fname}: {target}, {b.num_trees()} trees = v14's 3000 + {EXTRA} new, {os.path.getsize(fname)/1e6:.1f} MB | merged == v14 + new: max diff {diff:.1e}")
os.remove("new_trees_only.txt")
models = {fname: (target, b)}
'''


def make_v15(src_name, out_name, what):
    cells, n = [], 0
    for c in json.load(open(os.path.join(OUT, src_name), encoding="utf-8"))["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "markdown" and s.lstrip().startswith("# v14 trees"):
            s = V15_HEAD.format(what=what) + s; n += 1
        if c["cell_type"] == "code" and "lgb.train(PARAMS, d_all" in s:
            s = V15_TRAIN; n += 1
        if c["cell_type"] == "code" and s.startswith("SEED = 42"):
            s = s.replace("model_v14_", "model_v15_").replace(", 3000, ", ", 4000, ")
            s = s.replace("seed=SEED,", "seed=SEED + 1,"); n += 1          # other bagging draws for the new trees (as on the laptop)
        cells.append(dict(c, source=s))
    assert n == 3, (out_name, n)
    save(cells, out_name)


make_v15("36_train_v14_t0.ipynb", "38_train_v15_t0.ipynb", "t0, v3 features")
make_v15("36_train_v14_t1.ipynb", "38_train_v15_t1.ipynb", "t1, v4 features")

# ---------------------------------------------------------------- v13 TRAIN ALL: one notebook, raw data -> the 8 package files
# The reproducibility notebook "Notebook: the complete code that reproduces your features, model and predictions from the raw
# data". Joins the notebooks that made v13 (34_train_v13_t0/t1, 19_train_full16_v4 for the fallback trees,
# 26_mlp_full_swa, 22_linear_full, 29_memory_full) with the same settings and code; only their comparisons with older
# models (which needed extra inputs and the public test file) are left out. Inputs: the competition data only.
def make_train_all():
    def cells_of(name):
        return json.load(open(os.path.join(OUT, name), encoding="utf-8"))["cells"]

    def src(name, startswith):
        hits = ["".join(c["source"]) for c in cells_of(name) if "".join(c["source"]).lstrip().startswith(startswith)]
        assert len(hits) == 1, (name, startswith, len(hits))
        return hits[0]

    def must(s, a, b):
        assert a in s, a[:60]
        return s.replace(a, b)

    t1 = cells_of("34_train_v13_t1.ipynb")
    writes = [c for c in t1 if "".join(c["source"]).startswith("%%writefile")]
    writes.append([c for c in cells_of("29_memory_full.ipynb") if "".join(c["source"]).startswith("%%writefile memory.py")][0])
    set_t0 = src("34_train_v13_t0.ipynb", "SEED = 42")
    set_t1 = src("34_train_v13_t1.ipynb", "SEED = 42")
    set_t0 = must(set_t0, 'JOBS = [("t0", 1, 1319, "model_v13_t0.txt")]', 'JOBS = [("t0", 1, 1319, "model_t0.txt", PARAMS_V13)]')
    set_t1 = must(set_t1, 'JOBS = [("t1", 2, 1337, "model_v13_t1.txt")]',
                  'JOBS = [("t1", 2, 1337, "model_t1.txt", PARAMS_V13), ("t1", 2, 467, "model_t1_v11.txt", PARAMS_V11),\n'
                  '        ("t0", 1, 250, "model_t0_fallback.txt", PARAMS_V11)]')
    for k, s in (("t0", set_t0), ("t1", set_t1)):
        assert "learning_rate=0.03" in s and "min_data_in_leaf=500" in s, k
    params = '''PARAMS_V13 = dict(objective="regression", learning_rate=0.03, num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, metric="None", verbose=-1, seed=SEED,
                  num_threads=os.cpu_count())
# v11's trees, kept for the time governor's fallback / emergency tiers (the 19_train_full16_v4 settings)
PARAMS_V11 = dict(PARAMS_V13, learning_rate=0.07, min_data_in_leaf=1000, bagging_fraction=0.7)
'''
    # put PARAMS_V13/V11 before JOBS (JOBS refers to them); drop the old single PARAMS definition
    def fix_settings(s):
        i = s.index("JOBS = ")
        j = s.index("PARAMS = dict(")
        s = s[:j].rstrip() + "\n"
        return s[:i] + params + s[i:] + "PARAMS = PARAMS_V13                 # used to build the Dataset (binning)\n"
    set_t0, set_t1 = fix_settings(set_t0), fix_settings(set_t1)
    feats = src("34_train_v13_t1.ipynb", "s_groups, s_idx = plan_features(SEL_NAMES)")
    feats = must(feats, "np.arange(n_tr)", "seqs(n_tr)"); feats = must(feats, "np.arange(n_va)", "seqs(n_va)")
    train = '''y0 = np.ascontiguousarray(np.clip(Y_all[:, 0], -2, 2))
d_all = lgb.Dataset([X_a, X_b], y0, weight=np.abs(y0), feature_name=SEL_NAMES, params=PARAMS).construct()
del X_a, X_b; gc.collect()
for target, col, trees, fname, prm in JOBS:
    y = np.ascontiguousarray(np.clip(Y_all[:, col - 1], -2, 2))
    d_all.set_label(y); d_all.set_weight(np.abs(y))
    t = time.time(); n_trees = trees if not QUICK else 5
    b = lgb.train(prm, d_all, num_boost_round=n_trees, callbacks=[lgb.log_evaluation(0)])
    b.save_model(fname)
    print(f"{fname}: {target}, {n_trees} trees, learning rate {prm['learning_rate']}, {time.time()-t:.0f}s, {os.path.getsize(fname)/1e6:.1f} MB", flush=True)
del d_all, Y_all, Y_a, Y_b; gc.collect()
'''
    mlp_set = src("26_mlp_full_swa.ipynb", "from features import FEATURE_NAMES, N_FEATURES, RAW_COLS, build_features_vectorized")
    mlp_set += "\nif QUICK: ROWS_PER_PASS = 20_000           # quick local test only\n"
    mlp_load = src("26_mlp_full_swa.ipynb", "t = time.time()\nn_tr")
    mlp_load = must(mlp_load, "np.arange(n_tr)", "seqs(n_tr)"); mlp_load = must(mlp_load, "np.arange(n_va)", "seqs(n_va)")
    mlp_fit = src("26_mlp_full_swa.ipynb", "mlp = MLPRegressor(")
    mlp_fit = must(mlp_fit, 'save_mlp("mlp_full_swa.npz"', 'save_mlp("mlp.npz"')
    mlp_fit = must(mlp_fit, 'print("saved mlp_full_swa.npz", os.path.getsize("mlp_full_swa.npz") / 1e6, "MB")',
                   'print("saved mlp.npz", os.path.getsize("mlp.npz") / 1e6, "MB")')
    mlp_chk = '''new = MLPPredictor("mlp.npz")
Z = rows(np.arange(0, n, max(1, n // 2000))[:2000]); ref = mlp.predict(Z); h = Z
for W_, b_ in zip(new.W[:-1], new.b[:-1]):
    h = np.maximum(h @ W_ + b_, 0)
print(f"numpy == scikit-learn: max diff {np.abs(h @ new.W[-1] + new.b[-1] - ref).max():.1e}")
del parts, X_a, X_b, Y, y, w, p_draw; gc.collect()
'''
    lin_set = src("22_linear_full.ipynb", "from features import FEATURE_NAMES, N_FEATURES, build_features_vectorized")
    lin_set = must(lin_set, "mlp = MLPPredictor(MLP_PATH)", 'mlp = MLPPredictor("mlp.npz")       # the Ridge uses the MLP\'s standardization')
    lin_fit = src("22_linear_full.ipynb", "D = N_FEATURES + 1")
    lin_fit = must(lin_fit, "enumerate(iter_sequences(path, np.arange(n)))", "enumerate(iter_sequences(path, seqs(n)))")
    mem = src("29_memory_full.ipynb", "from data import iter_sequences")
    mem = must(mem, "np.arange(n_rg)", "seqs(n_rg)")
    info = json.load(open(os.path.join(HERE, "models", "final_v13", "model_info.json")))
    info["built_by"] = "v13_train_all.ipynb"
    info_s = json.dumps(info, indent=1)
    assert "'''" not in info_s
    final = f'''json.dump(json.loads(\'\'\'{info_s}\'\'\'), open("model_info.json", "w"), indent=1)
FILES = ["model_t0.txt", "model_t1.txt", "model_t0_fallback.txt", "model_t1_v11.txt", "mlp.npz", "linear.npz", "memory.npz", "model_info.json"]
for f in FILES:
    print(f"{{f:<24}} {{os.path.getsize(f)/1e6:7.2f}} MB")
print(f"total {{sum(os.path.getsize(f) for f in FILES)/1e6:.1f}} MB (limit 800 MB)")
# the whole package, as the submission notebook runs it: a few validation sequences (rows these models were fitted on,
# so the score is only a sanity check, not a validation score)
pm = PredictionModel("model_t0.txt", "model_t1.txt", mlp_path="mlp.npz", info_path="model_info.json")
from postproc import sums2, score_sums
YS, PS = [], []
for s_ix, step, need, X, Yt in iter_sequences(VAL_PATH, seqs(pq.ParquetFile(VAL_PATH).num_row_groups)[:5]):
    p = pm.predict_sequence(s_ix, need, X.astype(np.float32), num_threads=4)
    YS.append(Yt[need]); PS.append(p)
assert all(np.isfinite(p).all() for p in PS)
print("package runs end to end | in-sample WP on 5 validation sequences %.4f (t0 %.4f, t1 %.4f)" % score_sums(sums2(np.stack(YS), np.stack(PS))))
print(f"ALL DONE in {{(time.time() - T_START)/3600:.2f}} h")
'''
    setup = '''import os, glob, json, time, gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import lightgbm as lgb
import sklearn
from sklearn.neural_network import MLPRegressor
print("lightgbm", lgb.__version__, "| scikit-learn", sklearn.__version__, "| CPUs:", os.cpu_count())
T_START = time.time()

def find_file(filename):
    hits = glob.glob(f"/kaggle/input/**/{filename}", recursive=True)
    if hits: return hits[0]
    if os.path.exists(filename): return filename
    raise FileNotFoundError(f"{filename}: not found. Did you attach the competition data (Add Input)?")

TRAIN_PATH = find_file("train.parquet"); VAL_PATH = find_file("validation.parquet")
print(TRAIN_PATH, VAL_PATH)
# QUICK = a few sequences and 5 trees, ONLY for a local test of the notebook's plumbing. It is 0 on Kaggle.
QUICK = int(os.environ.get("TRAIN_ALL_QUICK", "0"))
def seqs(n):
    return np.arange(n)[:QUICK] if QUICK else np.arange(n)
'''
    cells = [md('''
# Tabular Constrained, v13: the complete training notebook (raw data -> every model file)
This is the reproducibility notebook, "**Notebook**: the complete code that reproduces your features, model and predictions
from the raw data", in one notebook. It rebuilds all 8 files of our final package (Kaggle dataset `iml-final-v13`,
public LB 0.44132) from `train.parquet` + `validation.parquet` alone, with the settings fixed in advance on validation.
Part G then makes `submission.csv` with the submission notebook's exact code (`03_submission`).

**Inputs (Add Input):** the competition data only (no model dataset). **Accelerator:** None. **Time:** about 7-8 hours (Kaggle's limit is 12).

| Part | Makes | Settings (how they were chosen) |
|---|---|---|
| A | `model_t0.txt` | LightGBM t0, 600 features, 1319 trees, learning rate 0.03, 63 leaves, min 500 rows per leaf, feature fraction 0.5, bagging 0.8, L2 10; every 16th row of all 5,940 train + validation sequences (tree count = early stopping of the train-only twin) |
| B | `model_t1.txt`, `model_t1_v11.txt`, `model_t0_fallback.txt` | t1: 640 features, 1337 trees, same settings; plus v11's trees with learning rate 0.07 (t1 467, t0 250) for the time governor's fallback tiers |
| C | `mlp.npz` | scikit-learn MLP 600 -> 256 -> 128 -> 2, alpha 10, 10 passes of 1.2M rows drawn by abs(target), weights averaged over passes 6-10 (SWA) |
| D | `linear.npz` | Ridge for the blend (t0 alpha 1e6), on the MLP's standardization |
| E | `memory.npz` | pattern memory: weighted target sums per order-book transition (previous -> current i0 price pattern) |
| F | `model_info.json` + checks | blend t0 0.65 trees / 0.25 MLP / 0.10 Ridge, t1 0.8 / 0.2; memory weights 0.10 / 0.05; time governor 45 / 50 min |
| G | `submission.csv` | the submission notebook's code on these files: full test if attached, else the public test (~5 min public, ~17 min full) |

A retrain is not bit-identical to the submitted files (thread order in LightGBM / the MLP), so expect predictions about
0.98-0.99 correlated with `iml-final-v13`, not equal. Download the Output's 8 files to use them as a model dataset.
'''), code(setup), md("## Our code files (the same `src/` code as every other notebook)")]
    cells += [dict(c) for c in writes]
    cells += [code('''from features import FEATURE_NAMES, RAW_COLS, plan_features, build_selected
from data import load_feature_rows, iter_sequences
from model import PredictionModel, load_booster'''),
              md("## Part A: LightGBM t0 (600 features, every 16th row of all 5,940 sequences)"),
              code(set_t0), code(feats), code(train),
              md("## Part B: LightGBM t1 (640 features) + v11's fallback trees, from one feature table"),
              code(set_t1), code(feats), code(train),
              md("## Part C: the MLP (the same 600 features, every 20th row, standardized; 10 passes, SWA over passes 6-10)"),
              code(mlp_set), code(mlp_load), code(mlp_fit), code(mlp_chk),
              md("## Part D: Ridge (weighted least squares, summed over train + validation, then solved)"),
              code(lin_set), code(lin_fit),
              md("## Part E: the pattern memory (one pass over the raw prices, no features needed)"),
              code(mem),
              md("## Part F: `model_info.json` (blend, memory, governor) and a check of the whole package"),
              code(final)]
    # Part G: the predictions, with EXACTLY the submission notebook's code (03_submission), on the files just trained
    sub = [c for c in cells_of("03_submission.ipynb") if c["cell_type"] == "code"
           and not "".join(c["source"]).startswith("%%writefile") and "onnxruntime" not in "".join(c["source"])]
    a = 'TEST_FILENAME = "public_test_features.parquet"'; b = 'SAMPLE_SUB_FILENAME = "sample_submission.csv"'
    auto = ('_FULL = bool(glob.glob("/kaggle/input/**/full_test_features.parquet", recursive=True))   # full test once released (25 Nov)\n'
            'TEST_FILENAME = "full_test_features.parquet" if _FULL else "public_test_features.parquet"\n'
            'SAMPLE_SUB_FILENAME = "sample_submission_full.csv" if _FULL else "sample_submission.csv"')
    n_rep = 0
    for c in sub:
        s = "".join(c["source"])
        if a in s and b in s:
            s = s.replace(a + "\n", "").replace(b, auto); c["source"] = s; n_rep += 1
    assert n_rep == 1, n_rep
    cells += [md('''## Part G: the predictions (`submission.csv`)
Exactly the code of our submission notebook (`03_submission`), run on the model files trained above (no model dataset is
attached, so it finds them in the working directory). It uses the full test file if the competition data contains it,
otherwise the public test file. Nothing here is fitted: the test file is only read to make predictions.''')]
    cells += [dict(c) for c in sub]
    cells += [md("Output: the 8 model files (`model_t0.txt`, `model_t1.txt`, `model_t0_fallback.txt`, `model_t1_v11.txt`, `mlp.npz`, `linear.npz`, `memory.npz`, `model_info.json`) and `submission.csv`. Save the log.")]
    save(cells, "35_v13_train_all.ipynb")


make_train_all()


def make_train_all_v14():
    """v14_train_all = v13_train_all with ONLY the main trees changed (learning rate 0.02, 3000 per target) and v14's model_info."""
    cells = json.load(open(os.path.join(OUT, "35_v13_train_all.ipynb"), encoding="utf-8"))["cells"]
    info13 = json.load(open(os.path.join(HERE, "models", "final_v13", "model_info.json"))); info13["built_by"] = "v13_train_all.ipynb"
    info14 = json.load(open(os.path.join(HERE, "models", "final_v14", "model_info.json"))); info14["built_by"] = "v14_train_all.ipynb"
    reps = [('JOBS = [("t0", 1, 1319, "model_t0.txt", PARAMS_V13)]', 'JOBS = [("t0", 1, 3000, "model_t0.txt", PARAMS_V14)]'),
            ('JOBS = [("t1", 2, 1337, "model_t1.txt", PARAMS_V13)', 'JOBS = [("t1", 2, 3000, "model_t1.txt", PARAMS_V14)'),
            ('PARAMS_V13 = dict(objective="regression", learning_rate=0.03,', 'PARAMS_V14 = dict(objective="regression", learning_rate=0.02,'),
            ("PARAMS_V11 = dict(PARAMS_V13,", "PARAMS_V11 = dict(PARAMS_V14,"),
            ("PARAMS = PARAMS_V13 ", "PARAMS = PARAMS_V14 "),
            (json.dumps(info13, indent=1), json.dumps(info14, indent=1)),
            ("# Tabular Constrained, v13: the complete training notebook", "# Tabular Constrained, v14: the complete training notebook"),
            ("(Kaggle dataset `iml-final-v13`,\npublic LB 0.44132)", "(Kaggle dataset `iml-final-v14`)"),
            ("600 features, 1319 trees, learning rate 0.03,", "600 features, 3000 trees, learning rate 0.02,"),
            ("(tree count = early stopping of the train-only twin)", "(3000 = the count chosen on validation 100-299 and by 5-fold CV for the train-only twin)"),
            ("t1: 640 features, 1337 trees, same settings", "t1: 640 features, 3000 trees, same settings"),
            ("**Time:** about 7-8 hours", "**Time:** about 10-11 hours"),
            ("0.98-0.99 correlated with `iml-final-v13`", "0.98-0.99 correlated with `iml-final-v14`")]
    count = {a: 0 for a, _ in reps}
    out = []
    for c in cells:
        s = "".join(c["source"])
        for a, b in reps:
            if a in s:
                count[a] += s.count(a); s = s.replace(a, b)
        out.append(dict(c, source=s))
    missing = [a[:50] for a, n in count.items() if n == 0]
    assert not missing, missing
    assert "learning_rate=0.03" not in json.dumps(out) and "PARAMS_V13" not in json.dumps(out)
    save(out, "37_v14_train_all.ipynb")


make_train_all_v14()

# ---------------------------------------------------------------- FINAL DAY (25 Nov): ready-to-run copies of 03_submission
# Exactly the 03_submission cells; only the two file names are set to the full test files, and one check is added
# that the attached model dataset is the intended one (so a wrong "Add Input" fails in seconds, not after 20 min).
FINAL_DIR = os.path.join(HERE, "..", "..", "final_day_submission", "tabular_constrained")


FINAL_FIND = '''def _first(names, patterns):
    for n_ in names:
        p_ = find_optional(n_)
        if p_:
            return p_
    for pat in patterns:                     # any other name of the FULL test; never the public test file
        hits = sorted(h for h in glob.glob(f"/kaggle/input/**/{pat}", recursive=True) if "public" not in os.path.basename(h).lower())
        if hits:
            return hits[0]
    return None
TEST_PATH = _first([TEST_FILENAME, "test_full.parquet", "full_test_features.parquet", "full_test.parquet", "test_full_features.parquet"],
                   ["*full*test*.parquet", "*test*full*.parquet", "*private*test*.parquet", "*test*private*.parquet"])
if TEST_PATH is None:
    raise FileNotFoundError("the FULL test file is not attached: update the competition data to its latest version (Input panel). "
                            f"parquet files seen: {sorted(glob.glob('/kaggle/input/**/*.parquet', recursive=True))}")
SAMPLE_SUB_PATH = _first([SAMPLE_SUB_FILENAME, "sample_submission_full.csv", "sample_submission.csv"], ["*sample*sub*.csv"])   # only a check'''

FINAL_SAVE = '''submission = pd.DataFrame({"row_id": row_ids, "pred_t0": preds_t0, "pred_t1": preds_t1})
assert np.isfinite(submission[["pred_t0", "pred_t1"]].to_numpy()).all(), "NaN or inf in predictions"
assert submission["row_id"].is_unique, "duplicate row_ids"
# Our rows = every row the test file marks need_prediction (what Kaggle scores). The sample file is only a check.
if SAMPLE_SUB_PATH is not None:
    sample_sub = pd.read_csv(SAMPLE_SUB_PATH)
    if len(sample_sub.columns) == 3 and list(sample_sub.columns) != list(submission.columns):
        print(f"NOTE: sample columns {list(sample_sub.columns)} -> using those names")
        submission.columns = list(sample_sub.columns)
    same = set(submission.iloc[:, 0]) == set(sample_sub.iloc[:, 0])
    print(f"sample file {os.path.basename(SAMPLE_SUB_PATH)}: {len(sample_sub):,} rows | ours: {len(submission):,} rows | same row_ids: {same}")
    if not same:
        print("WARNING: row_ids differ from the sample file (it may cover only the public part). We write every row the "
              "test file asks for; check the count: the full test has 5,970,300.")
else:
    print("no sample submission file found: writing every row the test file asks for")
submission.to_csv("submission.csv", index=False)
print(submission.shape)
submission.head()'''


def make_final_day(sub, nb_name, version, dataset, role, minutes):
    src = json.load(open(os.path.join(OUT, "03_submission.ipynb"), encoding="utf-8"))["cells"]
    a = 'TEST_FILENAME = "public_test_features.parquet"'; b = 'SAMPLE_SUB_FILENAME = "sample_submission.csv"'
    cells, n = [md(f"""
# FINAL DAY (25 Nov): Tabular Constrained, {role}: {version.replace("final_", "")}
**Inputs (Add Input):** the competition data (with `full_test_features.parquet` and `sample_submission_full.csv`) and the
dataset **`{dataset}`** (only this model dataset). **Accelerator: None.** Then Save Version -> Save & Run All. Nothing to edit.
Expected run time: about {minutes} min (the time governor keeps it under 50 min even on a slow machine).
This notebook = `orderbook/trees/notebooks/03_submission.ipynb` with the two file names set to the full test files.
When it finishes: Output -> submit **`submission.csv`** (not `features.py` or another file).
""")], 0
    for c in src:
        s = "".join(c["source"])
        if a in s and b in s:
            s = s.replace(a, 'TEST_FILENAME = "full_test_features.parquet"').replace(b, 'SAMPLE_SUB_FILENAME = "sample_submission_full.csv"')
            s += (f'\nimport json as _json\n_v = _json.load(open(INFO_PATH))["version"] if INFO_PATH else None\n'
                  f'assert _v == "{version}", f"wrong model dataset attached: model_info version {{_v}}, expected {version} (attach {dataset})"\n'
                  f'print("model dataset OK: {version}")')
            # 25 Nov: the released file is called test_full.parquet; accept any full-test name, never the public test
            fa = "TEST_PATH = find_file(TEST_FILENAME)\nSAMPLE_SUB_PATH = find_file(SAMPLE_SUB_FILENAME)"
            assert fa in s
            s = s.replace(fa, FINAL_FIND)
            n += 1
        if "sample_sub = pd.read_csv(SAMPLE_SUB_PATH)" in s:
            s = FINAL_SAVE; n += 1
        cells.append(dict(c, source=s))
    assert n == 2, n
    out = os.path.join(FINAL_DIR, sub); os.makedirs(out, exist_ok=True)
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(out, nb_name), "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1)
    print("wrote", os.path.join(out, nb_name))


make_final_day("2_inference_notebook", "tabular_v15_FINAL.ipynb", "final_v15", "iml-final-v15", "MAIN submission", "37-40")
make_final_day("2_inference_notebook", "tabular_v13_FINAL_backup.ipynb", "final_v13", "iml-final-v13", "BACKUP submission", "17-20")
_tr = os.path.join(FINAL_DIR, "1_training_notebooks"); os.makedirs(_tr, exist_ok=True)
for _src, _dst in (("37_v14_train_all.ipynb", "v14_train_all.ipynb"), ("35_v13_train_all.ipynb", "v13_train_all.ipynb"),
                   ("38_train_v15_t0.ipynb", "v15_extra_trees_t0.ipynb"), ("38_train_v15_t1.ipynb", "v15_extra_trees_t1.ipynb")):
    shutil.copyfile(os.path.join(OUT, _src), os.path.join(_tr, _dst))
    print("wrote", os.path.join(_tr, _dst))
# the 8 package files next to each notebook (exactly what the Kaggle dataset holds)
for _ver, _ds in (("final_v15", "iml-final-v15"), ("final_v13", "iml-final-v13"), ("final_v14", "iml-final-v14")):
    _d = os.path.join(FINAL_DIR, "kaggle_datasets", _ds); os.makedirs(_d, exist_ok=True)
    for _f in ("model_t0.txt", "model_t1.txt", "model_t0_fallback.txt", "model_t1_v11.txt", "mlp.npz", "linear.npz", "memory.npz", "model_info.json"):
        shutil.copyfile(os.path.join(HERE, "models", _ver, _f), os.path.join(_d, _f))
    assert json.load(open(os.path.join(_d, "model_info.json")))["version"] == _ver

# ---------------------------------------------------------------- SAFETY CHECK
# On 16 Nov the submission notebook silently stopped being rebuilt (its section was deleted by mistake), so an
# out-of-date copy with old model code was uploaded. These checks make that impossible to miss.
FROZEN = {"10_probe_seed.ipynb", "11_probe_half_rows.ipynb", "12_probe_half_seqs.ipynb"}   # kept as they were run
REQUIRED = {"02_train.ipynb", "03_submission.ipynb", "09_blend.ipynb", "14_speed_table.ipynb", "15_rehearsal.ipynb", "16_train_slow.ipynb", "17_train_full_v3.ipynb", "17_train_full_v4.ipynb", "18_mlp_full.ipynb", "19_train_full16_v3.ipynb", "19_train_full16_v4.ipynb", "20_train_bigtrees.ipynb", "21_linear_blend.ipynb", "22_linear_full.ipynb", "23_t0_average.ipynb", "24_mlp_variants.ipynb", "25_more_trees.ipynb", "26_mlp_full_swa.ipynb", "27_mlp_two_seed.ipynb", "28_pattern_memory.ipynb", "29_memory_full.ipynb", "30_history_mlp.ipynb", "31_more_rows.ipynb", "32_memory_features.ipynb", "33_train_v12_t0.ipynb", "33_train_v12_t1.ipynb", "34_train_v13_t0.ipynb", "34_train_v13_t1.ipynb", "35_v13_train_all.ipynb", "36_train_v14_t0.ipynb", "36_train_v14_t1.ipynb", "37_v14_train_all.ipynb", "38_train_v15_t0.ipynb", "38_train_v15_t1.ipynb"}
missing = REQUIRED - set(SAVED)
assert not missing, f"build_notebooks.py did not write {sorted(missing)}"
stale = sorted(set(os.listdir(OUT)) - set(SAVED) - FROZEN)
assert not stale, f"these notebooks are no longer built and are out of date: {stale}"
print(f"OK: {len(SAVED)} notebooks rebuilt from src/; frozen (not rebuilt on purpose): {sorted(FROZEN)}")

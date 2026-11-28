"""Local checks of the Text Unconstrained FINAL-DAY notebooks (final_day_submission/text_unconstrained/).
Needs torch (scratch venv):  <venv python> text_detection/neural/tests/test_final_day.py
1. Fake data + tiny random GPT-2: train v2 (dry run), then the two final-day notebooks load v2's saved files:
   - on the public test they reproduce v2's submission files (main: PCH_LM_tf, backup: PCH_tf);
   - with a stand-in "full test" (public + the sample submission's other ids) they pick the larger file and cover every id;
   - with the wrong / no model dataset they stop at once with the clear message.
2. REAL files (if text_detection/data/kaggle/test_public.csv exists): the backup with the real v2 model files on the
   real public test reproduces the real submission_PCH_tf.csv (the main needs the real GPT-2: checked on Kaggle)."""
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
UNC = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import test_lm as TL  # noqa: E402
TU, TT = TL.TU, TL.TT
PROJECT = os.path.dirname(os.path.dirname(os.path.dirname(UNC)))
FD = os.path.join(PROJECT, "final_day_submission", "text_unconstrained")
MAIN = os.path.join(FD, "1_MAIN_v2PCHLM", "textunc_v2PCHLM_FINAL.ipynb")
BACKUP = os.path.join(FD, "2_BACKUP_v1PCH", "textunc_v1PCH_FINAL.ipynb")
DATASET_FILES = ["v2_PCH_LM_info.json", "v2_PCH_LM_lgb.txt", "v2_PCH_LM_rarity.pkl", "v2_PCH_info.json", "v2_PCH_lgb.txt",
                 "v2_PCH_rarity.pkl", "v2_tfidf.pkl", "homoglyph_map.json", "submission_PCH_LM_tf.csv", "submission_PCH_tf.csv"]


def run_nb(path, folder, out):
    nb = json.load(open(path, encoding="utf-8"))
    os.environ.update(TEXT_DRY_RUN="1", TEXT_DATA=folder, TEXT_OUT=out)
    g = {"__name__": "__main__"}
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] != "code" or src.startswith("%%writefile"):
            continue
        exec(compile(src, f"<{os.path.basename(path)}>", "exec"), g)
    return g


def make_inputs(comp_dir, model_dir, dst):
    """Kaggle-like inputs: competition files in one folder, the model dataset in another."""
    shutil.copytree(comp_dir, os.path.join(dst, "competition"))
    if model_dir:
        os.makedirs(os.path.join(dst, "model"))
        for f in DATASET_FILES:
            shutil.copy2(os.path.join(model_dir, f), os.path.join(dst, "model", f))


def fake_checks(lm):
    with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as o1, tempfile.TemporaryDirectory() as o2:
        TT.fake_data(data)
        os.environ["TEXT_LM"] = lm
        TU.run_unc_notebook("v1_bank_pch.ipynb", data, o1)
        TU.run_unc_notebook("v2_pch_lm.ipynb", data, o2)
        comp = os.path.join(o1, "comp")
        os.makedirs(comp)
        for f in ("test_public.csv", "sample_submission.csv"):
            shutil.copy2(os.path.join(data, f), os.path.join(comp, f))
        for nb, ref in ((MAIN, "submission_PCH_LM_tf.csv"), (BACKUP, "submission_PCH_tf.csv")):
            # (a) public test -> reproduces v2's own file
            with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
                make_inputs(comp, o2, inp)
                run_nb(nb, inp, out)
                a, b = pd.read_csv(os.path.join(out, "submission.csv")), pd.read_csv(os.path.join(o2, ref))
                assert a.id.equals(b.id) and np.allclose(a.score, b.score, atol=1e-9), f"{nb}: does not reproduce {ref}"
            # (b) stand-in full test (public + 120 new texts) + bigger sample submission
            with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
                make_inputs(comp, o2, inp)
                t = pd.read_csv(os.path.join(comp, "test_public.csv"))
                ss = pd.read_csv(os.path.join(comp, "sample_submission.csv"))
                private = [i for i in ss.id if i not in set(t.id)]          # ids whose text comes with the full test
                extra = t.sample(len(private), random_state=0).assign(id=private)
                full = pd.concat([t, extra], ignore_index=True)
                os.makedirs(os.path.join(inp, "competition", "full"))
                full.to_csv(os.path.join(inp, "competition", "full", "test_full.csv"), index=False)
                run_nb(nb, inp, out)
                a = pd.read_csv(os.path.join(out, "submission.csv"))
                assert len(a) == len(full) and set(a.id) == set(full.id), "must score the larger (full) test file"
                log = open(os.path.join(out, "final_log.txt"), encoding="utf-8").read()
                assert "covered by submission.csv: 1.000" in log, log
                b = pd.read_csv(os.path.join(o2, ref)).set_index("id").score
                assert spearmanr(a.set_index("id").score.loc[b.index], b).correlation > 0.999
            # (c) no model dataset -> clear message
            with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
                make_inputs(comp, None, inp)
                try:
                    run_nb(nb, inp, out)
                    raise AssertionError("must fail without the model dataset")
                except RuntimeError as e:
                    assert "WRONG OR MISSING MODEL DATASET" in str(e) and "text-unc-final-v2" in str(e), e
        print("final-day notebooks OK on fake data (reproduce v2's files; full test picked + covered; missing dataset caught)")


def real_check():
    real = os.path.join(UNC, "..", "data", "kaggle", "test_public.csv")
    if not os.path.exists(real):
        print("real check skipped (no local test_public.csv)")
        return
    with tempfile.TemporaryDirectory() as inp, tempfile.TemporaryDirectory() as out:
        os.makedirs(os.path.join(inp, "competition"))
        shutil.copy2(real, os.path.join(inp, "competition", "test_public.csv"))
        make_inputs_dir = os.path.join(FD, "dataset_text-unc-final-v2")
        os.makedirs(os.path.join(inp, "model"))
        for f in DATASET_FILES:
            shutil.copy2(os.path.join(make_inputs_dir, f), os.path.join(inp, "model", f))
        os.environ.pop("TEXT_DRY_RUN", None)
        run_nb(BACKUP, inp, out)
        a = pd.read_csv(os.path.join(out, "submission.csv"))
        b = pd.read_csv(os.path.join(make_inputs_dir, "submission_PCH_tf.csv"))
        r = spearmanr(a.set_index("id").score.loc[b.id], b.score).correlation
        print(f"REAL backup on the real public test: {len(a):,} rows, Spearman vs Kaggle's submission_PCH_tf.csv {r:.6f}")
        assert len(a) == len(b) and r > 0.9999


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as lm:
        TL.tiny_lm(lm)
        fake_checks(lm)
    real_check()
    print("ALL FINAL-DAY TESTS PASSED")

"""Local checks for Text Unconstrained (no real data needed):
  python text_detection/neural/tests/test_unconstrained.py
Reuses the Constrained fake data + notebook runner (text_detection/classical/tests/test_text.py).
1. v1 notebook runs end to end on fake data and writes valid submission files (exactly the test-file ids);
2. v1's P_tf is the SAME recipe as Constrained v4 P_tf: on the same fake data both notebooks give identical scores;
3. the saved v1 models reproduce their submission files (needed for a final-day notebook later)."""
import json
import os
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
UNC = os.path.dirname(HERE)
CON = os.path.join(os.path.dirname(UNC), "classical")
sys.path.insert(0, os.path.join(CON, "tests"))
import test_text as TT  # noqa: E402  (also puts constrained/src on sys.path)
import tfmodel, tnorm  # noqa: E402


def run_unc_notebook(name, folder, out):
    nb = json.load(open(os.path.join(UNC, "notebooks", name), encoding="utf-8"))
    os.environ.update(TEXT_DRY_RUN="1", TEXT_DATA=folder, TEXT_OUT=out)
    g = {"__name__": "__main__"}
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] != "code" or src.startswith("%%writefile"):
            continue
        exec(compile(src, f"<{name}>", "exec"), g)
    return g


def dry_run_v1(folder, out_v1, out_v4):
    g = run_unc_notebook("v1_bank_pch.ipynb", folder, out_v1)
    test = pd.read_csv(os.path.join(folder, "test_public.csv"))
    for f in ("submission.csv", "submission_P_tf.csv", "submission_PCH_tf.csv"):
        TT.check_sub(os.path.join(out_v1, f))
        assert set(pd.read_csv(os.path.join(out_v1, f)).id) == set(test.id), f
    a = pd.read_csv(os.path.join(out_v1, "submission.csv"))
    b = pd.read_csv(os.path.join(out_v1, "submission_P_tf.csv"))
    assert a.equals(b), "submission.csv must be P_tf"    # 2. same recipe as Constrained v4 P_tf (run the Constrained notebook on the same fake data, read-only use)
    TT.run_notebook("v4_probes.ipynb", folder, out_v4)
    c = pd.read_csv(os.path.join(out_v4, "submission_P_tf.csv"))
    assert a.id.equals(c.id) and np.allclose(a.score, c.score, atol=1e-12), "v1 P_tf must equal Constrained v4 P_tf"
    # 3. saved models reproduce the files
    tf = pickle.load(open(os.path.join(out_v1, "v1_tfidf.pkl"), "rb"))
    tnorm.set_extra_map(json.load(open(os.path.join(out_v1, "homoglyph_map.json"), encoding="utf-8")))
    rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
    r_tf = rank(tf.score([tnorm.normalize(x) for x in test.text]))
    for v in ("P", "PCH"):
        fm = tfmodel.FeatureModel.load(out_v1, f"v1_{v}", n_threads=1)
        s = 0.2 * r_tf + 0.8 * rank(fm.score(test.text.tolist(), 1))
        ref = pd.read_csv(os.path.join(out_v1, f"submission_{v}_tf.csv")).score.to_numpy()
        assert np.allclose(s, ref, atol=1e-12), f"saved v1 {v} model does not reproduce its file"
    assert len(g["CHAT"]) == 6 and g["VARIANTS"]["PCH"][1] == g["CHAT"]
    print("v1 dry run OK (== Constrained v4 P_tf; saved models reproduce the files):",
          {r["name"]: (r["tpr@5%fpr"], r["chat_only_val"]) for r in g["rows"]})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as o1, tempfile.TemporaryDirectory() as o4:
        TT.fake_data(data)
        dry_run_v1(data, o1, o4)
    print("ALL TEXT UNCONSTRAINED TESTS PASSED")

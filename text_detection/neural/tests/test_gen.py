"""Local check of the generation notebook (torch venv):  <venv python> text_detection/neural/tests/test_gen.py
Fake data + a tiny random GPT-2 (no chat template -> plain prompts): the notebook runs end to end and writes
gen_modern.csv with the right columns, 3 families, sources/domains taken from training, and the preamble cleaner works."""
import os
import sys
import tempfile

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_lm as TL  # noqa: E402
TU, TT = TL.TU, TL.TT
import tgen  # noqa: E402


def test_clean():
    assert tgen.clean("Sure! Here's a news article about the event:\n\nThe council met on Monday.") == "The council met on Monday."
    assert tgen.clean("Certainly.\nText starts here.") == "Text starts here."
    assert tgen.clean("The council met.\nSure, it did.") == "The council met.\nSure, it did."
    print("preamble cleaner OK")


def dry_run(folder, lm, out):
    os.environ["TEXT_GEN_MODEL"] = lm
    TU.run_unc_notebook("gen_modern.ipynb", folder, out)
    g = pd.read_csv(os.path.join(out, "gen_modern.csv"))
    assert list(g.columns) == ["id", "source_id", "model", "domain", "prompt", "generation"]
    assert set(g.model) == {"gen-qwen", "gen-smollm", "gen-phi"} and g.id.is_unique
    tr = pd.read_csv(os.path.join(folder, "train.csv"))
    assert set(g.source_id) <= set(tr.source_id) and set(g.domain) <= set(tr.domain)
    srcs = [set(g[g.model == f].source_id) for f in ("gen-qwen", "gen-smollm", "gen-phi")]
    assert not (srcs[0] & srcs[1]) and not (srcs[0] & srcs[2]), "each model gets different source documents"
    print(f"gen_modern dry run OK: {len(g)} texts", g.groupby("model").size().to_dict())
    return g


def dry_run_v6(folder, out_gen, out_v2, out_v6):
    import shutil
    from scipy.stats import spearmanr
    shutil.copy2(os.path.join(out_gen, "gen_modern.csv"), os.path.join(folder, "gen_modern.csv"))
    try:
        g = TU.run_unc_notebook("v6_gen.ipynb", folder, out_v6)
    finally:
        os.remove(os.path.join(folder, "gen_modern.csv"))
    test = pd.read_csv(os.path.join(folder, "test_public.csv"))
    for k in list(g["CANDS"]) + ["submission"]:
        f = os.path.join(out_v6, (k if k == "submission" else f"submission_{k}") + ".csv")
        TT.check_sub(f)
        assert set(pd.read_csv(f).id) == set(test.id), f
    rd = lambda d, f: pd.read_csv(os.path.join(d, f))
    assert rd(out_v6, "submission.csv").equals(rd(out_v6, "submission_G_LM_tf.csv")), "submission.csv must be G_LM_tf"
    import numpy as np
    a, b = rd(out_v2, "submission_PCH_LM_tf.csv").score, rd(out_v6, "submission_LM_tf.csv").score
    assert np.allclose(a, b, atol=1e-12), f"v6 LM_tf must equal v2 (generated rows must not change the old models), Spearman {spearmanr(a, b).correlation}"
    assert len(g["g_hold"]) > 0 and g["is_hold"].sum() > 0 and not set(g["g_tr"]) & set(np.flatnonzero(g["is_hold"]))
    assert {r["name"] for r in g["rows"]} == set(g["CANDS"]) and all("NEW_GEN_phi" in r for r in g["rows"])
    print("v6 dry run OK (LM_tf == v2; Phi never in validation training):",
          {r["name"]: (r["chat_only_val"], r["NEW_GEN_phi"]) for r in g["rows"]})


if __name__ == "__main__":
    test_clean()
    with tempfile.TemporaryDirectory() as lm, tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as out:
        TL.tiny_lm(lm)
        TT.fake_data(data)
        dry_run(data, lm, out)
        os.environ["TEXT_LM"] = lm
        with tempfile.TemporaryDirectory() as o2, tempfile.TemporaryDirectory() as o6:
            TU.run_unc_notebook("v2_pch_lm.ipynb", data, o2)
            dry_run_v6(data, out, o2, o6)
    print("ALL GEN TESTS PASSED")

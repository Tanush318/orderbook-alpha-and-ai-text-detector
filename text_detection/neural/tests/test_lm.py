"""Local checks of the LM features + the v2 notebook (needs torch + transformers; the laptop uses the scratch venv
that also runs constrained/tests/test_deberta.py):
  <venv python> text_detection/neural/tests/test_lm.py
A TINY randomly initialised GPT-2 + a small word vocabulary is built locally (nothing is downloaded).
1. tlm.features: batched + sorted + padded == one text at a time; logp mean == the model's own loss; 2 "devices" == 1.
2. v2 notebook end to end on fake data: valid files with exactly the test ids; its PCH_tf == v1's PCH_tf (same recipe);
   the saved PCH_LM model + saved test LM features reproduce submission.csv.
3. v3 (two LMs): full mode runs, its PCH_LM_tf == v2's file; final mode (no validation, fewer LM texts) with the
   full run's tree counts gives the SAME submission files."""
import json
import os
import pickle
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
UNC = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(UNC, "src"))
sys.path.insert(0, HERE)
import test_unconstrained as TU  # noqa: E402  (puts constrained/src + constrained/tests on sys.path)
TT = TU.TT
import tfmodel, tnorm, tlm  # noqa: E402


def tiny_lm(folder, seed=0):
    import torch
    torch.manual_seed(seed)
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast
    words = sorted(set(w.lower() for w in TT.HUMAN_WORDS + TT.MACHINE_WORDS + TT.COMMON))
    vocab = {w: i for i, w in enumerate(dict.fromkeys(["<|endoftext|>", "[UNK]", ".", ",", "!", "?"] + words))}
    tk = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tk.normalizer = normalizers.Lowercase()
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", bos_token="<|endoftext|>",
                                  eos_token="<|endoftext|>", pad_token="<|endoftext|>")
    cfg = GPT2Config(vocab_size=len(vocab), n_positions=128, n_embd=32, n_layer=2, n_head=2)
    GPT2LMHeadModel(cfg).save_pretrained(folder)
    tok.save_pretrained(folder)


def test_tlm(folder):
    import torch
    tok, model = tlm.load(folder, "cpu")
    rng = np.random.default_rng(0)
    texts = [" ".join(rng.choice(TT.HUMAN_WORDS + TT.MACHINE_WORDS, size=n)) + "." for n in (3, 40, 7, 90, 15, 1)] + [""]
    a = tlm.features(texts, tok, [model], ["cpu"], max_tokens=64, batch_size=3)
    b = pd.concat([tlm.features([t], tok, [model], ["cpu"], max_tokens=64, batch_size=1) for t in texts], ignore_index=True)
    assert np.allclose(a.to_numpy(), b.to_numpy(), atol=1e-4, equal_nan=True), "padding / sorting changes the features"
    assert a.iloc[-1].isna().all() and not a.iloc[:-1].isna().any().any(), "only the empty text may have no features"
    ids = tlm.encode([texts[1]], tok, 64)[0]
    with torch.no_grad():
        loss = model(input_ids=torch.tensor([ids]), labels=torch.tensor([ids])).loss.item()
    assert abs(a.lm_logp_mean[1] + loss) < 1e-4, (a.lm_logp_mean[1], loss)
    assert ((a.lm_top1 <= a.lm_top10) | a.lm_top1.isna()).all()
    c = tlm.features(texts, tok, [model, tlm.load(folder, "cpu")[1]], ["cpu", "cpu"], max_tokens=64, batch_size=2)
    assert np.allclose(a.to_numpy(), c.to_numpy(), atol=1e-4, equal_nan=True), "two devices != one device"
    print("tlm features OK (batched == single, logp == model loss, 2 devices == 1)")


def dry_run_v2(folder, out_v1, out_v2):
    TU.run_unc_notebook("v1_bank_pch.ipynb", folder, out_v1)
    g = TU.run_unc_notebook("v2_pch_lm.ipynb", folder, out_v2)
    test = pd.read_csv(os.path.join(folder, "test_public.csv"))
    for f in ("submission.csv", "submission_PCH_tf.csv", "submission_PCH_LM_tf.csv"):
        TT.check_sub(os.path.join(out_v2, f))
        assert set(pd.read_csv(os.path.join(out_v2, f)).id) == set(test.id), f
    a = pd.read_csv(os.path.join(out_v2, "submission.csv"))
    assert a.equals(pd.read_csv(os.path.join(out_v2, "submission_PCH_LM_tf.csv"))), "submission.csv must be PCH_LM_tf"
    p1 = pd.read_csv(os.path.join(out_v1, "submission_PCH_tf.csv"))
    p2 = pd.read_csv(os.path.join(out_v2, "submission_PCH_tf.csv"))
    assert p1.id.equals(p2.id) and np.allclose(p1.score, p2.score, atol=1e-12), "v2 PCH_tf must equal v1 PCH_tf"
    assert not np.allclose(a.score, p2.score), "PCH_LM_tf should differ from PCH_tf"
    # the saved models + saved test LM features reproduce submission.csv
    tf = pickle.load(open(os.path.join(out_v2, "v2_tfidf.pkl"), "rb"))
    tnorm.set_extra_map(json.load(open(os.path.join(out_v2, "homoglyph_map.json"), encoding="utf-8")))
    rank = lambda v: pd.Series(v).rank(pct=True).to_numpy()
    r_tf = rank(tf.score([tnorm.normalize(x) for x in test.text]))
    lt = pd.read_csv(os.path.join(out_v2, "v2_test_lm.csv"))
    assert lt.id.equals(test.id)
    import tfeat
    fm = tfmodel.FeatureModel.load(out_v2, "v2_PCH_LM", n_threads=1)
    base = pd.concat([tfeat.features(test.text.tolist(), 1), lt[tlm.COLS]], axis=1)
    s = 0.2 * r_tf + 0.8 * rank(fm.score_X(fm.matrix(base, test.text.tolist())))
    assert np.allclose(s, a.score, atol=1e-6), "saved v2 PCH_LM model does not reproduce submission.csv"
    assert set(g["VARIANTS"]["PCH_LM"]) == set(g["P_COLS"]) | set(tlm.COLS)
    print("v2 dry run OK (PCH_tf == v1; saved model reproduces submission.csv):",
          {r["name"]: (r["tpr@5%fpr"], r["chat_only_val"]) for r in g["rows"]})


def dry_run_v5(folder, out_v2, out_v5, out_c6):
    from scipy.stats import spearmanr
    g = TU.run_unc_notebook("v5_ens_lesstf.ipynb", folder, out_v5)
    test = pd.read_csv(os.path.join(folder, "test_public.csv"))
    for k in list(g["CANDS"]) + ["submission"]:
        f = os.path.join(out_v5, (k if k == "submission" else f"submission_{k}") + ".csv")
        TT.check_sub(f)
        assert set(pd.read_csv(f).id) == set(test.id), f
    rd = lambda d, f: pd.read_csv(os.path.join(d, f))
    assert rd(out_v5, "submission.csv").equals(rd(out_v5, "submission_ENS.csv")), "submission.csv must be ENS"
    assert np.allclose(rd(out_v2, "submission_PCH_LM_tf.csv").score, rd(out_v5, "submission_LM_tf.csv").score, atol=1e-12), "LM_tf != v2"
    TT.run_notebook("v6_pch.ipynb", folder, out_c6)          # Text Constrained v6 on the same fake data (read-only use)
    c = rd(out_c6, "submission_PCH_m_lexical_tf.csv")
    assert np.allclose(c.score, rd(out_v5, "submission_Cbest_tf.csv").score, atol=1e-12), "Cbest_tf != Constrained v6 PCH_m_lexical"
    ens = rd(out_v5, "submission_ENS.csv").score
    lm, cb = rd(out_v5, "submission_LM_tf.csv").score, c.score
    want = (lm.rank(pct=True) + cb.rank(pct=True)) / 2
    assert spearmanr(ens, want).correlation > 0.9999, "ENS must be the rank average of v2 and Constrained-best"
    z = np.load(os.path.join(out_v5, "v5_components.npz"))
    assert {"val_PCH_LM", "val_PCHm", "val_tf", "test_PCH_LM", "test_PCHm", "test_tf"} <= set(z.files)
    print("v5 dry run OK (LM_tf == v2, Cbest_tf == Constrained v6 PCH_m_lexical, ENS = their rank average):",
          {r["name"]: (r["tpr@5%fpr"], r["chat_only_val"]) for r in g["rows"]})


def dry_run_v4(folder, out_v2, out_v4):
    g = TU.run_unc_notebook("v4_lm_constrained_wins.ipynb", folder, out_v4)
    test = pd.read_csv(os.path.join(folder, "test_public.csv"))
    for k in list(g["CANDS"]) + ["submission"]:
        f = k if k == "submission" else f"submission_{k}"
        TT.check_sub(os.path.join(out_v4, f + ".csv"))
        assert set(pd.read_csv(os.path.join(out_v4, f + ".csv")).id) == set(test.id), f
    a = pd.read_csv(os.path.join(out_v4, "submission.csv"))
    assert a.equals(pd.read_csv(os.path.join(out_v4, "submission_PCHm_LM_tfCH.csv"))), "submission.csv must be PCHm_LM_tfCH"
    v2 = pd.read_csv(os.path.join(out_v2, "submission_PCH_LM_tf.csv"))
    v4 = pd.read_csv(os.path.join(out_v4, "submission_PCH_LM_tf.csv"))
    assert np.allclose(v2.score, v4.score, atol=1e-12), "v4 PCH_LM_tf must equal v2's file"
    lex = set(TT.tfeat.GROUPS["lexical"]) if hasattr(TT, "tfeat") else set(__import__("tfeat").GROUPS["lexical"])
    assert not lex & set(g["VARIANTS"]["PCHm_LM"]) and lex <= set(g["VARIANTS"]["PCH_LM"])
    assert set(__import__("tfeat").PARAGRAPH_SAFE) <= set(g["VARIANTS"]["PCHLm_LM"])
    print("v4 dry run OK (PCH_LM_tf == v2):", {r["name"]: (r["tpr@5%fpr"], r["chat_only_val"]) for r in g["rows"]})


def dry_run_v3(folder, out_v2, out_full, out_final):
    g = TU.run_unc_notebook("v3_pch_lm2.ipynb", folder, out_full)
    test = pd.read_csv(os.path.join(folder, "test_public.csv"))
    files = ("submission.csv", "submission_PCH_LM_tf.csv", "submission_PCH_LM2_tf.csv", "submission_PCH_QW_tf.csv")
    for f in files:
        TT.check_sub(os.path.join(out_full, f))
        assert set(pd.read_csv(os.path.join(out_full, f)).id) == set(test.id), f
    a = pd.read_csv(os.path.join(out_full, "submission.csv"))
    assert a.equals(pd.read_csv(os.path.join(out_full, "submission_PCH_LM2_tf.csv"))), "submission.csv must be PCH_LM2_tf"
    v2 = pd.read_csv(os.path.join(out_v2, "submission_PCH_LM_tf.csv"))
    v3 = pd.read_csv(os.path.join(out_full, "submission_PCH_LM_tf.csv"))
    assert np.allclose(v2.score, v3.score, atol=1e-12), "v3 PCH_LM_tf must equal v2's file"
    lt = pd.read_csv(os.path.join(out_full, "v3_test_lm.csv"))
    assert set(tlm.cols("lm")) | set(tlm.cols("qw")) <= set(lt.columns)
    assert not np.allclose(lt.lm_logp_mean, lt.qw_logp_mean), "the two LMs must give different features"
    rounds = g["FINAL_ROUNDS"]
    os.environ.update(TEXT_MODE="final", TEXT_FINAL_ROUNDS=json.dumps(rounds))
    try:
        gf = TU.run_unc_notebook("v3_pch_lm2.ipynb", folder, out_final)
    finally:
        os.environ.pop("TEXT_MODE")
        os.environ.pop("TEXT_FINAL_ROUNDS")
    assert len(gf["need"]) < len(g["need"]) and not gf["trees"], "final mode must skip validation"
    # LM features depend very slightly on which texts share a batch (padding -> float rounding ~1e-6), and the final
    # mode batches fewer texts; such tiny differences can move a LightGBM split, so files agree closely, not bit for bit
    lf = pd.read_csv(os.path.join(out_final, "v3_test_lm.csv"))
    assert np.allclose(lt[lf.columns.drop("id")], lf.drop(columns="id"), atol=1e-3), "test LM features differ"
    from scipy.stats import spearmanr
    for f in files:
        x, z = pd.read_csv(os.path.join(out_full, f)), pd.read_csv(os.path.join(out_final, f))
        r = spearmanr(x.score, z.score).correlation
        print(f"  final vs full {f}: Spearman {r:.4f}")
        assert x.id.equals(z.id) and r > 0.95, f"final mode differs: {f}"
    print("v3 dry run OK (PCH_LM == v2; final mode ~= full mode):", rounds,
          {r["name"]: (r["tpr@5%fpr"], r["chat_only_val"]) for r in g["rows"]})


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as lm, tempfile.TemporaryDirectory() as lm2, \
            tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as o1, \
            tempfile.TemporaryDirectory() as o2, tempfile.TemporaryDirectory() as o3, \
            tempfile.TemporaryDirectory() as o4:
        tiny_lm(lm)
        tiny_lm(lm2, seed=1)
        test_tlm(lm)
        TT.fake_data(data)
        os.environ["TEXT_LM"] = lm
        os.environ["TEXT_LM2"] = lm2
        dry_run_v2(data, o1, o2)
        dry_run_v3(data, o2, o3, o4)
        with tempfile.TemporaryDirectory() as o5:
            dry_run_v4(data, o2, o5)
        with tempfile.TemporaryDirectory() as o6, tempfile.TemporaryDirectory() as o7:
            dry_run_v5(data, o2, o6, o7)
    print("ALL LM TESTS PASSED")

"""Local checks for Text Constrained (no real data needed):
  python text_detection/classical/tests/test_text.py
1. metric: thresholds keep <= 5% of humans above them per domain, and are the lowest such threshold;
2. split: no source on both sides, holdout domain/generator really unseen, Set A + B in validation;
3. normaliser: undoes zero-width, homoglyph, whitespace attacks;
4. dry run of notebook 01 end to end on small fake data."""
import json
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
sys.path.insert(0, SRC)
import taug, tdata, tfeat, tmetric, tnorm, tsplit  # noqa: E402

DOMAINS = ["abstracts", "books", "news", "poetry", "recipes", "reddit", "reviews", "wiki"]
GENS = ["gpt2", "gpt4", "chatgpt", "mistral-chat", "llama-chat"]
ATTACKS = ["homoglyph", "zero_width_space", "whitespace", "upper_lower", "synonym"]
HUMAN_WORDS = "i we really think maybe honestly lol got kinda stuff went yesterday my friend".split()
MACHINE_WORDS = "additionally furthermore overall delve crucial ensure various significant moreover however".split()
COMMON = "the a of and to in is it that for on with as this was".split()


def _text(rng, words, n=60):
    return " ".join(rng.choice(words + COMMON, size=n))


def _attack(rng, text, attack):
    if attack == "homoglyph":
        return text.replace("a", "а").replace("e", "е")         # Cyrillic а, е: same length
    if attack == "zero_width_space":
        return "​".join(text.split(" "))
    if attack == "whitespace":
        return text.replace(" ", "  ")
    if attack == "upper_lower":
        return "".join(c.upper() if rng.random() < 0.2 else c for c in text)
    return text.replace("crucial", "vital").replace("really", "truly")


def fake_data(folder, n_src=240, seed=0):
    rng = np.random.default_rng(seed)
    rows_a, rows_b = [], []
    k = 0
    for s in range(n_src):
        dom = DOMAINS[s % len(DOMAINS)]
        sid = f"src{s}"
        for model in ["human"] + GENS:
            words = HUMAN_WORDS if model == "human" else MACHINE_WORDS
            mix = HUMAN_WORDS + MACHINE_WORDS if rng.random() < 0.3 else words
            t = _text(rng, mix)
            tid = f"a{k}"; k += 1
            rows_a.append(dict(id=tid, source_id=sid, adv_source_id=tid, model=model, decoding="greedy",
                               repetition_penalty="no", attack="none", domain=dom, title="x", prompt="y", generation=t))
            if s % 4 == 0:
                for att in ATTACKS:
                    rows_b.append(dict(id=f"b{k}_{att}", source_id=sid, adv_source_id=tid, model=model, decoding="greedy",
                                       repetition_penalty="no", attack=att, domain=dom, title="x", prompt="y",
                                       generation=_attack(rng, t, att)))
    pd.DataFrame(rows_a).to_csv(os.path.join(folder, "train.csv"), index=False)
    pd.DataFrame(rows_b).to_csv(os.path.join(folder, "train_adversarial.csv"), index=False)
    test = [dict(id=f"t{i}", text=_attack(rng, _text(rng, HUMAN_WORDS if i % 2 else MACHINE_WORDS), ATTACKS[i % 5]))
            for i in range(300)]
    pd.DataFrame(test).to_csv(os.path.join(folder, "test_public.csv"), index=False)
    # like the real one: every test id, also those whose text is not released yet
    ids = [r["id"] for r in test] + [f"private{i}" for i in range(100)]
    pd.DataFrame({"id": ids, "score": 0.5}).to_csv(os.path.join(folder, "sample_submission.csv"), index=False)


def test_metric():
    rng = np.random.default_rng(1)
    n = 5000
    y = (rng.random(n) < 0.7).astype(int)
    dom = rng.choice(["a", "b", "c"], size=n)
    s = rng.normal(size=n) + y * 1.5
    s[:50] = s[50:100]                               # some ties
    thr = tmetric.domain_thresholds(y, s, dom)
    for d, t in thr.items():
        h = s[(dom == d) & (y == 0)]
        assert (h > t).sum() <= np.floor(0.05 * len(h)), d
        lower = np.sort(h)[np.sort(h) < t]
        if len(lower):                               # the next lower human score would let too many through
            assert (h > lower[-1]).sum() > np.floor(0.05 * len(h)), d
    assert tmetric.tpr_at_fpr(y, y.astype(float) + rng.random(n) * 0.1, dom) == 1.0
    assert tmetric.tpr_at_fpr(y, -y.astype(float), dom) == 0.0
    import official_metric                           # the competition's metric.py (copied into src/)
    for seed in range(5):
        r = np.random.default_rng(seed)
        yy, dd = (r.random(3000) < 0.8).astype(int), r.choice(list("abcde"), 3000)
        yy[dd == "e"] = 1                            # a domain with no humans: both must skip it
        ss = np.round(r.normal(size=3000) + yy, 1)   # rounded -> many ties
        sol = pd.DataFrame({"id": np.arange(3000), "label": yy, "domain": dd})
        off = official_metric.score(sol, pd.DataFrame({"id": np.arange(3000), "score": ss}), "id")
        assert abs(off - tmetric.tpr_at_fpr(yy, ss, dd)) < 1e-12, (off, tmetric.tpr_at_fpr(yy, ss, dd))
    print("metric OK (== official metric.py)")


def test_split_and_norm(folder):
    df = tdata.load_train(os.path.join(folder, "train.csv"), os.path.join(folder, "train_adversarial.csv"))
    tr, va = tsplit.make_split(df, "news", "mistral-chat", 0.15, 0)
    tsplit.describe(df, tr, va)                      # asserts no shared source
    assert not (df.domain[tr] == "news").any() and not (df.model[tr] == "mistral-chat").any()
    assert set(df.set[va]) == {"A", "B"} and set(df.domain[va]) == set(DOMAINS)
    assert not (tr & va).any()
    m = tdata.subsample_machines(df, tr, 2, 0)
    assert not (m & ~tr).any() and (df.label[m] == 0).sum() == (df.label[tr] == 0).sum()
    learned, _ = tnorm.learn_map(df)
    assert learned.get("а") == "a" and learned.get("е") == "e", learned
    s = "the crucial  idea​is   here"
    assert tnorm.normalize(_attack(np.random.default_rng(0), s, "homoglyph")) == "the crucial idea is here".replace("idea is", "ideais")
    assert tnorm.normalize("a​b\n\n c﻿") == "ab c"
    assert tnorm.normalize("ａｂｃ") == "abc"            # full-width letters
    print("split + normaliser OK")


def run_notebook(name, folder, out):
    nb = json.load(open(os.path.join(os.path.dirname(HERE), "notebooks", name), encoding="utf-8"))
    os.environ.update(TEXT_DRY_RUN="1", TEXT_DATA=folder, TEXT_OUT=out)
    g = {"__name__": "__main__"}
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] != "code" or src.startswith("%%writefile"):
            continue
        exec(compile(src, f"<{name}>", "exec"), g)
    return g


def check_sub(path):
    sub = pd.read_csv(path)
    assert list(sub.columns) == ["id", "score"] and len(sub) == 300 and sub.id.is_unique and np.isfinite(sub.score).all()


def dry_run_notebook(folder, out):
    g = run_notebook("01_explore_baseline.ipynb", folder, out)
    has_test = os.path.exists(os.path.join(folder, "test_public.csv"))
    assert os.path.exists(os.path.join(out, "submission.csv")) == has_test
    if has_test:
        check_sub(os.path.join(out, "submission.csv"))
    assert g["results"][0]["tpr@5%fpr"] > 0.5, g["results"]
    print("notebook 01 dry run OK:", g["results"])


def dry_run_notebook02(folder, out):
    g = run_notebook("02_features_lgbm.ipynb", folder, out)
    for f in ("submission.csv", "submission_A.csv", "submission_B.csv"):
        check_sub(os.path.join(out, f))
    for f in ("final_A_lgb.txt", "final_B_lgb.txt", "02_log.txt", "val_scores_02.npz"):
        assert os.path.exists(os.path.join(out, f)), f
    print("notebook 02 dry run OK:", {r["name"]: r["tpr@5%fpr"] for r in g["res"]})


def dry_run_v3(folder, out):
    # without DeBERTa scores: feature files only, submission.csv = C
    g = run_notebook("v3_layout_ab.ipynb", folder, out)
    for f in ("submission.csv", "submission_A.csv", "submission_C.csv"):
        check_sub(os.path.join(out, f))
    for f in ("v3_A_lgb.txt", "v3_C_lgb.txt", "v3_tfidf.pkl", "v3_log.txt"):
        assert os.path.exists(os.path.join(out, f)), f
    assert not os.path.exists(os.path.join(out, "submission_C_deb.csv")) and g["SUBMIT"] == "C"
    assert not set(g["VARIANTS"]["C"]) & set(tfeat.GROUPS["layout"])
    # with a (fake) DeBERTa output attached: also the blends, submission.csv = C_deb
    t = pd.read_csv(os.path.join(folder, "test_public.csv"))
    deb_dir = os.path.join(folder, "03-deberta")
    os.makedirs(deb_dir)
    pd.DataFrame({"id": t.id, "score": np.random.default_rng(0).normal(size=len(t))}).to_csv(os.path.join(deb_dir, "test_scores_03.csv"), index=False)
    g = run_notebook("v3_layout_ab.ipynb", folder, out)
    for f in ("submission_A_deb.csv", "submission_C_deb.csv"):
        check_sub(os.path.join(out, f))
    assert g["SUBMIT"] == "C_deb"
    assert pd.read_csv(os.path.join(out, "submission.csv")).equals(pd.read_csv(os.path.join(out, "submission_C_deb.csv")))
    print("v3 dry run OK (with and without DeBERTa):", {r["name"]: r["tpr@5%fpr"] for r in g["rows"]})


def dry_run_v4_and_final(folder, out):
    """v4 (with the fake DeBERTa scores left by dry_run_v3), then final_predict on v4's saved files: the final-day
    notebook must reproduce v4's A_tf submission exactly."""
    import shutil
    g = run_notebook("v4_probes.ipynb", folder, out)
    for f in ("submission.csv", "submission_A_tf.csv", "submission_A_plain.csv", "submission_P_tf.csv", "submission_A_tf_deb15.csv"):
        check_sub(os.path.join(out, f))
    assert not set(g["VARIANTS"]["P"]) & {c for grp in ("length", "sentences", "case", "repetition") for c in tfeat.GROUPS[grp]}
    pkg = os.path.join(folder, "text-model-pkg")          # what gets uploaded as a Kaggle dataset
    os.makedirs(pkg)
    for name in ("v4_P_info.json", "v4_P_lgb.txt", "v4_P_rarity.pkl", "v4_tfidf.pkl", "homoglyph_map.json", "submission_P_tf.csv"):
        shutil.copy(os.path.join(out, name), os.path.join(pkg, name))   # the final version's files, as uploaded to Kaggle
    with open(os.path.join(pkg, "v4_P_lgb.txt"), "rb") as f:   # simulate a Windows download (CRLF)
        txt = f.read().replace(b"\n", b"\r\n")
    with open(os.path.join(pkg, "v4_P_lgb.txt"), "wb") as f:
        f.write(txt)
    out2 = os.path.join(out, "final")
    os.makedirs(out2)
    gf = run_notebook("final_predict.ipynb", folder, out2)
    a = pd.read_csv(os.path.join(out2, "submission.csv"))
    b = pd.read_csv(os.path.join(out, "submission_P_tf.csv"))
    assert gf["PREFIX"] == "v4_P" and a.id.equals(b.id) and np.allclose(a.score, b.score, atol=1e-12), \
        "final_predict must reproduce the final version v4 P_tf"
    print("v4 + final_predict dry run OK (final_predict == v4 P_tf):", {r["name"]: r["tpr@5%fpr"] for r in g["rows"]})


def dry_run_v5(folder, out):
    import pickle
    import tfmodel
    import tnorm as tn
    g = run_notebook("v5_structure_chat.ipynb", folder, out)
    for f in ("submission.csv", "submission_S_tf.csv", "submission_CH_tf.csv", "submission_A_tf.csv"):
        check_sub(os.path.join(out, f))
    assert set(tfeat.STRUCTURE) <= set(g["VARIANTS"]["S"][0]) and not set(tfeat.STRUCTURE) & set(g["VARIANTS"]["A"][0])
    # the saved S model + TF-IDF reload and reproduce submission_S_tf (what final_predict would do)
    fm = tfmodel.FeatureModel.load(out, "v5_S")
    tf = pickle.load(open(os.path.join(out, "v5_tfidf.pkl"), "rb"))
    t = pd.read_csv(os.path.join(folder, "test_public.csv"))
    rk = lambda v: pd.Series(v).rank(pct=True).to_numpy()
    s = 0.2 * rk(tf.score([tn.normalize(x) for x in t.text])) + 0.8 * rk(fm.score(t.text.tolist()))
    ref = pd.read_csv(os.path.join(out, "submission_S_tf.csv")).score.to_numpy()
    assert np.allclose(s, ref, atol=1e-12), "saved v5 S model does not reproduce its submission"
    print("v5 dry run OK (saved S model reproduces its file):", {r["name"]: r["tpr@5%fpr"] for r in g["rows"]})


def run_final_day(rel, folder, out_dir):
    """Run an old v6 final-day notebook (archived in 25nov_package/old_v6_final_day/, dry-run mode)."""
    nbp = os.path.join(os.path.dirname(HERE), "25nov_package", "old_v6_final_day", rel)
    nb = json.load(open(nbp, encoding="utf-8"))
    os.environ.update(TEXT_DRY_RUN="1", TEXT_DATA=folder, TEXT_OUT=out_dir)
    g = {"__name__": "__main__"}
    for c in nb["cells"]:
        src = "".join(c["source"])
        if c["cell_type"] == "code" and not src.startswith("%%writefile"):
            exec(compile(src, f"<{rel}>", "exec"), g)
    return g


def dry_run_v6(folder, out):
    import pickle
    import tfmodel
    import tnorm as tn
    v4_p = pd.read_csv(os.path.join(out, "submission_P_tf.csv"))          # left by dry_run_v4_and_final
    out6 = os.path.join(out, "v6")
    os.makedirs(out6)
    g = run_notebook("v6_pch.ipynb", folder, out6)
    names = ["PCH_tf", "PCH_tfCH", "PCH_m_words_tf", "PCH_m_punct_tf", "PCH_m_lexical_tf", "PCH_m_rarity_tf", "PCHS_tf", "P_tf"]
    for n in names + [None]:
        check_sub(os.path.join(out6, f"submission_{n}.csv" if n else "submission.csv"))
    p6 = pd.read_csv(os.path.join(out6, "submission_P_tf.csv"))
    assert np.allclose(p6.score, v4_p.score, atol=1e-12), "v6 P_tf must equal v4 P_tf"
    assert not set(tfmodel.RARITY_COLS) & set(g["VARIANTS"]["PCH_m_rarity"][0])
    # a model without rarity features saves and loads (final_predict path)
    fm = tfmodel.FeatureModel.load(out6, "v6_PCH_m_rarity")
    t = pd.read_csv(os.path.join(folder, "test_public.csv"))
    assert not fm.use_rarity and np.isfinite(fm.score(t.text.tolist())).all()
    # final-day notebooks: ONE dataset (text-final-model-v6) holds both models
    import shutil
    pkg = os.path.join(folder, "text-final-model-v6")
    os.makedirs(pkg)
    for name in ("v6_PCH_m_lexical_info.json", "v6_PCH_m_lexical_lgb.txt", "v6_PCH_m_lexical_rarity.pkl", "v6_tfidf_all.pkl",
                 "submission_PCH_m_lexical_tf.csv", "v6_PCH_info.json", "v6_PCH_lgb.txt", "v6_PCH_rarity.pkl",
                 "v6_tfidf_chat.pkl", "submission_PCH_tfCH.csv", "homoglyph_map.json"):
        shutil.copy(os.path.join(out6, name), os.path.join(pkg, name))
    b = pd.read_csv(os.path.join(out6, "submission_PCH_m_lexical_tf.csv"))
    out_m = os.path.join(out, "final_main")
    os.makedirs(out_m)
    gm = run_final_day(os.path.join("1_MAIN_v6mlex", "text_v6mlex_FINAL.ipynb"), folder, out_m)
    a = pd.read_csv(os.path.join(out_m, "submission.csv"))
    assert gm["PREFIX"] == "v6_PCH_m_lexical" and np.allclose(a.score, b.score, atol=1e-12), "MAIN must reproduce v6 PCH_m_lexical"
    out_b = os.path.join(out, "final_backup")
    os.makedirs(out_b)
    gb = run_final_day(os.path.join("2_BACKUP_v6PCH", "text_v6PCH_FINAL.ipynb"), folder, out_b)
    assert gb["PREFIX"] == "v6_PCH" and np.allclose(pd.read_csv(os.path.join(out_b, "submission.csv")).score,
                                                    pd.read_csv(os.path.join(out6, "submission_PCH_tfCH.csv")).score, atol=1e-12)
    # the reproducibility notebook (complete pipeline from raw data) must reproduce the final model exactly
    out_d = os.path.join(out, "deliverable")
    os.makedirs(out_d)
    gd = run_notebook("text_constrained_notebook.ipynb", folder, out_d)
    c = pd.read_csv(os.path.join(out_d, "submission.csv"))
    assert np.allclose(c.score, b.score, atol=1e-12), "reproducibility notebook must reproduce v6 PCH_m_lexical"
    assert gd["COLS"] == g["VARIANTS"]["PCH_m_lexical"][0] and gd["N_TREES"] == g["trees"]["PCH_m_lexical"]
    print("v6 dry run OK (P_tf == v4; MAIN == PCH_m_lexical; BACKUP == PCH_tfCH; deliverable == PCH_m_lexical):",
          g["VAL"][["candidate", "chat_only_val"]].values.tolist())


def dry_run_v7(folder, out):
    out7 = os.path.join(out, "v7")
    os.makedirs(out7)
    g = run_notebook("v7_paragraph.ipynb", folder, out7)
    for n in ("PCHL_tfCH35", "PCHLA_tfCH35", "PCH_tfCH35", "PCHL_m_lexical_tfCH35", "PCH_tf", "P_tf"):
        check_sub(os.path.join(out7, f"submission_{n}.csv"))
    check_sub(os.path.join(out7, "submission.csv"))
    same = lambda a, b: np.allclose(pd.read_csv(a).score, pd.read_csv(b).score, atol=1e-12)
    assert same(os.path.join(out7, "submission_P_tf.csv"), os.path.join(out, "submission_P_tf.csv")), "v7 P_tf must equal v4"
    assert same(os.path.join(out7, "submission_PCH_tf.csv"), os.path.join(out, "v6", "submission_PCH_tf.csv")), "v7 PCH_tf must equal v6"
    assert same(os.path.join(out7, "submission.csv"), os.path.join(out7, "submission_PCHL_tfCH35.csv"))
    assert set(tfeat.PARAGRAPH_SAFE) <= set(g["VARIANTS"]["PCHL"][0]) and "para_words_mean" not in g["VARIANTS"]["PCHL"][0]
    print("v7 dry run OK (P_tf == v4, PCH_tf == v6):", g["VAL"][["candidate", "chat_only_val"]].values.tolist())


def dry_run_v8(folder, out):
    out8 = os.path.join(out, "v8")
    os.makedirs(out8)
    g = run_notebook("v8_combine.ipynb", folder, out8)
    for n in ("mlex_tfCH", "ENS", "mlex_m3_tfCH", "mlex_tfCH30", "PCH_m_lexical_tf", "PCH_tfCH", "P_tf"):
        check_sub(os.path.join(out8, f"submission_{n}.csv"))
    check_sub(os.path.join(out8, "submission.csv"))
    same = lambda a, b: np.allclose(pd.read_csv(a).score, pd.read_csv(b).score, atol=1e-12)
    j8, j6 = lambda n: os.path.join(out8, f"submission_{n}.csv"), lambda n: os.path.join(out, "v6", f"submission_{n}.csv")
    assert same(j8("P_tf"), os.path.join(out, "submission_P_tf.csv")), "v8 P_tf must equal v4"
    assert same(j8("PCH_m_lexical_tf"), j6("PCH_m_lexical_tf")), "v8 must reproduce v6 PCH_m_lexical"
    assert same(j8("PCH_tfCH"), j6("PCH_tfCH")), "v8 must reproduce v6 PCH_tfCH"
    assert same(os.path.join(out8, "submission.csv"), j8("mlex_tfCH"))
    ens = (pd.read_csv(j8("PCH_m_lexical_tf")).score.rank(pct=True) + pd.read_csv(j8("PCH_tfCH")).score.rank(pct=True)) / 2
    e8 = pd.read_csv(j8("ENS")).score   # recomputed here from CSV-rounded inputs: ties may differ by a fraction of a rank step
    from scipy.stats import spearmanr
    assert spearmanr(e8, ens).correlation > 0.9999 and float(np.abs(e8 - ens).max()) < 2 / len(e8), "ENS must be the rank average"
    assert not set(g["SHIFTED3"] if "SHIFTED3" in g else ["colon_pw", "comma_pw", "short_word_share"]) & set(g["VARIANTS"]["MLEX_M3"][0])
    # the 2-model final-day notebook (final_predict_ens) must reproduce v8's ENS from the saved v8 files
    import shutil
    pkg = os.path.join(folder, "text-final-model-v8")
    os.makedirs(pkg)
    for name in ("v8_MLEX_info.json", "v8_MLEX_lgb.txt", "v8_MLEX_rarity.pkl", "v8_PCH_info.json", "v8_PCH_lgb.txt",
                 "v8_PCH_rarity.pkl", "v8_tfidf_all.pkl", "v8_tfidf_chat.pkl", "submission_ENS.csv"):
        shutil.copy(os.path.join(out8, name), os.path.join(pkg, name))
    oe = os.path.join(out, "final_ens")
    os.makedirs(oe)
    # v9 = saved v8 models with another TF-IDF weight: the 0.3 notebook must reproduce v8's mlex_tfCH30 exactly,
    # and the 0.4 / 0.5 notebooks must write valid files with the right weight
    shutil.copy(os.path.join(out8, "submission_mlex_tfCH30.csv"), os.path.join(pkg, "submission_mlex_tfCH30.csv"))
    for w in (30, 40, 50):
        o9 = os.path.join(out, f"v9_{w}")
        os.makedirs(o9)
        g9 = run_notebook(f"v9_mlex_tfCH{w}.ipynb", folder, o9)
        check_sub(os.path.join(o9, "submission.csv"))
        assert g9["TFIDF_W"] == w / 100 and g9["PREFIX"] == "v8_MLEX"
        if w == 30:
            assert np.allclose(pd.read_csv(os.path.join(o9, "submission.csv")).score, pd.read_csv(j8("mlex_tfCH30")).score, atol=1e-12), \
                "v9 weight-0.3 notebook must reproduce v8 mlex_tfCH30"
    ge = run_notebook("final_predict_ens.ipynb", folder, oe)
    assert len(ge["parts"]) == 2
    assert np.allclose(pd.read_csv(os.path.join(oe, "submission.csv")).score, pd.read_csv(j8("ENS")).score, atol=1e-12), \
        "final_predict_ens must reproduce v8 ENS"
    # v10: saved v8 models + NB-SVM; must reproduce v8 mlex_tfCH30 exactly and write valid NB-SVM blends
    shutil.copy(os.path.join(out8, "homoglyph_map.json"), os.path.join(pkg, "homoglyph_map.json"))
    o10 = os.path.join(out, "v10")
    os.makedirs(o10)
    g10 = run_notebook("v10_nbsvm.ipynb", folder, o10)
    assert np.allclose(g10["cand"]["mlex_tfCH30"], pd.read_csv(j8("mlex_tfCH30")).score, atol=1e-12), "v10 must reproduce v8 mlex_tfCH30"
    for n in ("mlex_tfCH30_nb15", "mlex_tfCH_nb15", "mlex_tfCH30"):
        check_sub(os.path.join(o10, f"submission_{n}.csv"))
    assert os.path.exists(os.path.join(o10, "v10_nbsvm.pkl"))
    shutil.rmtree(pkg)   # keep later notebooks from seeing two homoglyph / model datasets
    print("v8 dry run OK (reproduces v4 P, v6 m_lexical, v6 PCH_tfCH; ENS = rank average; final_predict_ens == ENS):",
          g["VAL"][["candidate", "chat_only_val"]].values.tolist())


def dry_run_v11(folder, out):
    """v11 = our implementation of the 26-feature recipe: features must equal the original definitions on hand-made
    texts, and the notebook must write the three submissions + model files."""
    import trecipe as R
    li, fl = R.views("Hi  there,​ wоrld!\n\n  Line two: “ok” — 2 apples. ")
    assert "​" not in li and "world" in li and '"ok"' in li and " - " in li and fl == 'Hi there, world! Line two: "ok" - 2 apples.'
    f = dict(zip(R.NAMES, R.features(li, fl, {"hi": -1.0, "there": -3.0})))
    # words: hi there world line two ok 2 apples (8)
    words = R.WORD.findall(fl.lower())
    assert len(words) == 8 and f["blank_lines_pw"] == 1 / 8 and f["lines_pw"] == 2 / 8 and f["leading_space"] == 1.0
    assert f["trailing_space"] == 1.0 and f["comma_pw"] == 1 / 8 and f["rarity_oov"] == 6 / 8 and f["rarity_mean"] == -2.0
    assert len(R.NAMES) == 26
    o = os.path.join(out, "v11")
    os.makedirs(o)
    g = run_notebook("v11_recipe.ipynb", folder, o)
    for n in ("R0", "R1_balanced", "R2_refit_all"):
        check_sub(os.path.join(o, f"submission_{n}.csv"))
    assert np.allclose(pd.read_csv(os.path.join(o, "submission.csv")).score, pd.read_csv(os.path.join(o, "submission_R0.csv")).score)
    assert os.path.exists(os.path.join(o, "v11_R0_lgb.txt")) and os.path.exists(os.path.join(o, "v11_R0_text.pkl"))
    print("v11 dry run OK:", {k: round(float(np.std(v)), 3) for k, v in g["SUBS"].items()})


def dry_run_v12(folder, out):
    """v12 = recipe + our ideas: must write the 4 submissions, submission.csv = v12_main, R0 = the v11 recipe exactly,
    and the NB-SVM option must change the text score."""
    o = os.path.join(out, "v12")
    os.makedirs(o)
    g = run_notebook("v12.ipynb", folder, o)
    for n in ("R0", "v12_main", "v12_all_ideas", "v12_chat"):
        check_sub(os.path.join(o, f"submission_{n}.csv"))
    rd = lambda p: pd.read_csv(p).score.to_numpy()
    assert np.allclose(rd(os.path.join(o, "submission.csv")), rd(os.path.join(o, "submission_v12_main.csv")))
    assert np.allclose(rd(os.path.join(o, "submission_R0.csv")), rd(os.path.join(out, "v11", "submission_R0.csv"))),         "v12 R0 must equal the v11 recipe"
    assert not np.allclose(g["TT"]["nb"], g["TT"]["chat"])
    assert os.path.exists(os.path.join(o, "v12_main_lgb.txt")) and os.path.exists(os.path.join(o, "v12_main_text.pkl"))
    # inference notebook: loads the saved models (training output as an input) and must reproduce all 3 files
    import shutil
    pkg = os.path.join(folder, "v12-training-output")
    shutil.copytree(o, pkg)
    oi = os.path.join(out, "v12_inf")
    os.makedirs(oi)
    gi = run_notebook("v12_inference.ipynb", folder, oi)
    for n in ("v12_main", "v12_all_ideas", "v12_chat"):
        assert np.allclose(rd(os.path.join(oi, f"submission_{n}.csv")), rd(os.path.join(o, f"submission_{n}.csv")), atol=1e-12), n
    # test day: the test comes as TWO files (public + private) and sample_submission lists both -> output = all ids,
    # in the sample's order, and the public texts get the same scores as before
    day = os.path.join(folder, "testday")
    os.makedirs(day)
    pub = pd.read_csv(os.path.join(folder, "test_public.csv"))
    priv = pub.assign(id=["p" + str(i) for i in pub.id])
    priv.to_csv(os.path.join(day, "test_private.csv"), index=False)
    samp_p = os.path.join(folder, "sample_submission.csv")
    old_samp = pd.read_csv(samp_p)
    ids = pd.concat([priv.id, pub.id]).sample(frac=1, random_state=0)
    pd.DataFrame({"id": ids, "score": 0.5}).to_csv(samp_p, index=False)
    od = os.path.join(out, "v12_day")
    os.makedirs(od)
    run_notebook("v12_inference.ipynb", folder, od)
    sd = pd.read_csv(os.path.join(od, "submission.csv"))
    assert list(sd.id) == list(ids), "test day: output must follow the sample submission's ids"
    main = pd.read_csv(os.path.join(o, "submission_v12_main.csv")).set_index("id").score
    assert sd.set_index("id").loc[pub.id].score.rank().corr(main.loc[pub.id].rank(), method="spearman") > 0.95
    old_samp.to_csv(samp_p, index=False)
    shutil.rmtree(day)
    shutil.rmtree(pkg)
    print("v12 dry run OK (R0 == v11 recipe; inference reproduces all 3; two-file test day OK):", sorted(g["SUBS"]))


def test_find_test():
    import tempfile as tf
    with tf.TemporaryDirectory() as d:
        for name, n in (("test_public.csv", 10), ("full/test_full.csv", 40), ("x/test_scores_03.csv", 99), ("sample_submission.csv", 99)):
            p = os.path.join(d, name)
            os.makedirs(os.path.dirname(p), exist_ok=True)
            pd.DataFrame({"id": range(n), "text": ["abc"] * n}).to_csv(p, index=False)
        assert tdata.find_test((d,)).endswith("test_full.csv"), tdata.find_test((d,))
    print("find_test picks the largest real test file OK")


def test_features():
    a = tfeat.one("Hello world. This is a test!\n\nSecond paragraph here.")
    b = tfeat.one("Hеllo world. This is a test!\n\nSecond​ paragraph here.")   # homoglyph + zero-width
    assert a == b, "cleaning must make attacked copies identical"
    assert set(a) == ({c for g in tfeat.GROUPS.values() for c in g} - set(tfeat.GROUPS["rarity"])) | set(tfeat.STRUCTURE) | set(tfeat.PARAGRAPH)
    p = tfeat.paragraph("My Title\n\nFirst para. Two sentences.\nwith a break\n\nLast one.")
    assert p["first_line_words"] == 2 and p["first_line_no_end_punct"] == 1.0 and p["n_paras"] == np.log1p(3)
    assert p["inner_breaks_per_para"] == 1 / 3 and p["one_sentence_paras"] == 2 / 3
    s = tfeat.structure("## Ingredients:\n- 1 cup flour  \n- 2 eggs\n1. Mix **well**\n\nDone.")
    assert s["heading_line_share"] == 1 / 5 and s["bullet_line_share"] == 2 / 5 and s["numbered_line_share"] == 1 / 5
    assert s["list_run_max"] == np.log1p(3) and s["colon_eol_share"] == 1 / 5 and s["twospace_eol_share"] == 1 / 5
    rng = np.random.default_rng(0)
    t = "One sentence. Two sentence. Three sentence.\nFour."
    assert "\n" not in taug.strip_newlines(t)
    assert taug.insert_paragraphs(t, rng, p=1.0).count("\n\n") == 2
    assert taug.extra_spaces(t, rng, p=1.0).replace("  ", " ") == t
    print("features + augmentation OK")


if __name__ == "__main__":
    test_metric()
    test_features()
    test_find_test()
    with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as out:
        fake_data(data)
        test_split_and_norm(data)
        dry_run_notebook(data, out)
        dry_run_notebook02(data, out)
        dry_run_v3(data, out)
        dry_run_v4_and_final(data, out)
        dry_run_v5(data, out)
        dry_run_v6(data, out)
        dry_run_v7(data, out)
        dry_run_v8(data, out)
        dry_run_v11(data, out)
        dry_run_v12(data, out)
    with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as out:
        fake_data(data)
        os.remove(os.path.join(data, "test_public.csv"))   # test file not released yet
        dry_run_notebook(data, out)
    print("ALL TEXT TESTS PASSED")

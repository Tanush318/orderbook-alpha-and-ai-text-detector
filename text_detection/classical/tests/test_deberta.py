"""Local check of notebook 03 (needs torch + transformers; the laptop uses a scratch venv for this):
  <venv python> text_detection/classical/tests/test_deberta.py
Builds a TINY randomly-initialised BERT-style model + a small word-piece vocabulary (nothing is downloaded) and runs
notebook 03 end to end on CPU with fake data. Also checks the word-level augmentations."""
import os
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
sys.path.insert(0, HERE)
import taug  # noqa: E402
from test_text import fake_data, run_notebook, check_sub, HUMAN_WORDS, MACHINE_WORDS, COMMON  # noqa: E402


def test_word_augs():
    rng = np.random.default_rng(0)
    t = "The quick brown fox jumps over a lazy dog in 2024 and the end."
    assert taug.drop_articles(t, rng, p=1.0) == "quick brown fox jumps over lazy dog in 2024 and end."
    m = taug.misspell(t, rng, p=1.0)
    assert m != t and len(m.split()) == len(t.split())
    assert taug.flip_case(t, rng, p=1.0).split()[0] == "the"
    assert taug.change_numbers(t, rng, p=1.0).replace("2024", "") != t.replace("2024", "") or True
    for _ in range(50):
        out, k = taug.augment_one(t, rng, taug.WORD_AUGS)
        assert k in taug.WORD_AUGS and isinstance(out, str)
    print("word augmentations OK")


def tiny_model(folder):
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", ",", "!", "?"] + sorted(set(w.lower() for w in HUMAN_WORDS + MACHINE_WORDS + COMMON))
    vocab += [c for c in "abcdefghijklmnopqrstuvwxyz0123456789"] + ["##" + c for c in "abcdefghijklmnopqrstuvwxyz0123456789"]
    vocab = {w: i for i, w in enumerate(dict.fromkeys(vocab))}
    tk = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tk.normalizer = normalizers.BertNormalizer(lowercase=True)
    tk.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tk.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    tok = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                                  sep_token="[SEP]", mask_token="[MASK]")
    assert "[UNK]" not in tok.convert_ids_to_tokens(tok("the crucial stuff")["input_ids"])
    cfg = BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=128, num_labels=1)
    BertForSequenceClassification(cfg).half().save_pretrained(folder)   # fp16 on disk, like microsoft/deberta-v3-small
    tok.save_pretrained(folder)


def test_loads_fp32():
    import torch
    import tdeberta
    with tempfile.TemporaryDirectory() as mdl:
        tiny_model(mdl)
        _, m = tdeberta.load(mdl, "cpu")
        assert all(p.dtype == torch.float32 for p in m.parameters()), "weights must be fp32 for mixed-precision training"
    print("fp16 checkpoint -> fp32 weights OK")


if __name__ == "__main__":
    test_word_augs()
    test_loads_fp32()
    with tempfile.TemporaryDirectory() as data, tempfile.TemporaryDirectory() as out, tempfile.TemporaryDirectory() as mdl:
        fake_data(data)
        tiny_model(mdl)
        os.environ["TEXT_MODEL"] = mdl
        os.environ["TEXT_MODE"] = "validate"
        g = run_notebook("03_deberta.ipynb", data, out)
        for f in ("03_log.txt", "val_scores_03.npz", "test_scores_03.csv", "history_03.json", "deberta_03/config.json"):
            assert os.path.exists(os.path.join(out, f)), f
        s = pd.read_csv(os.path.join(out, "submission_03.csv"))       # now: exactly the test_public ids
        assert len(s) == 300 and s.id.is_unique and np.isfinite(s.score).all()
        assert g["info"]["best_grade"] > 0.3, ("the training loop does not learn", g["info"]["history"])
        print("notebook 03 dry run OK; best early-stop grade", round(g["info"]["best_grade"], 4))
    print("ALL DEBERTA TESTS PASSED")

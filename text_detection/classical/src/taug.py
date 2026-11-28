"""Rule-based augmentation (allowed in Constrained: our own scripts, no language model).
Copies of training texts with the layout changed the way RAID's attacks change it, applied to human AND
machine texts alike, so the model cannot treat paragraph breaks alone as proof of 'machine'."""
import re

import numpy as np

_SENT_END = re.compile(r"(?<=[.!?])[ \t]+(?=[A-Z\"'])")


def insert_paragraphs(text, rng, p=0.35):
    """Like the insert_paragraphs attack: a blank line after some sentence ends."""
    return _SENT_END.sub(lambda m: "\n\n" if rng.random() < p else m.group(0), text)


def strip_newlines(text, rng=None):
    """Like the paraphrase attack's output: no line breaks at all."""
    return re.sub(r"\s*\n\s*", " ", text)


def extra_spaces(text, rng, p=0.15):
    """Like the whitespace attack: some single spaces become double."""
    return re.sub(" ", lambda m: "  " if rng.random() < p else " ", text)


AUGS = {"insert_paragraphs": insert_paragraphs, "strip_newlines": strip_newlines, "extra_spaces": extra_spaces}


# ---- word-level attacks that cleaning can NOT undo (used for the transformer in notebook 03) ----
_WORDTOK = re.compile(r"[A-Za-z]{4,}")
_ARTICLE = re.compile(r"\b(a|an|the|A|An|The) ")
_DIGIT = re.compile(r"\d")


def misspell(text, rng, p=0.06):
    """Like perplexity_misspelling: in some longer words swap, drop or double one letter."""
    def f(m):
        w = m.group(0)
        if rng.random() >= p:
            return w
        i = int(rng.integers(1, len(w) - 1))
        k = rng.integers(3)
        if k == 0:
            return w[:i] + w[i + 1] + w[i] + w[i + 2:]
        if k == 1:
            return w[:i] + w[i + 1:]
        return w[:i] + w[i] + w[i:]
    return _WORDTOK.sub(f, text)


def drop_articles(text, rng, p=0.5):
    """Like article_deletion: remove some 'a', 'an', 'the'."""
    return _ARTICLE.sub(lambda m: "" if rng.random() < p else m.group(0), text)


def flip_case(text, rng, p=0.08):
    """Like upper_lower: flip the case of the first letter of some words."""
    return re.sub(r"\b[A-Za-z]", lambda m: m.group(0).swapcase() if rng.random() < p else m.group(0), text)


def change_numbers(text, rng, p=0.5):
    """Like the number attack: replace some digits with other digits."""
    return _DIGIT.sub(lambda m: str(int(rng.integers(10))) if rng.random() < p else m.group(0), text)


WORD_AUGS = {"misspell": misspell, "drop_articles": drop_articles, "flip_case": flip_case, "change_numbers": change_numbers}


def augment_one(text, rng, augs):
    k = list(augs)[int(rng.integers(len(augs)))]
    return augs[k](text, rng), k


def augment(texts, seed=0, share=0.5, augs=None):
    """Returns (new texts, name of the augmentation used or 'none'). `share` of texts get one random augmentation.
    augs = which set (default: the layout set AUGS used by notebook 02)."""
    rng = np.random.default_rng(seed)
    AUGS_ = augs if augs is not None else AUGS
    names = list(AUGS_)
    out, used = [], []
    for t in texts:
        if rng.random() < share:
            k = names[rng.integers(len(names))]
            out.append(AUGS_[k](t, rng))
            used.append(k)
        else:
            out.append(t)
            used.append("none")
    return out, used

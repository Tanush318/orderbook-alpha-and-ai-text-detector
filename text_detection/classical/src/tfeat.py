"""Hand-crafted style features (we compute them ourselves; no language model involved).

Every feature is computed AFTER rule-based cleaning (invisible characters removed, homoglyphs and typographic
punctuation mapped to ASCII), so attack tricks themselves are not features. Two views of the text:
  light = cleaned, whitespace kept (for layout features: lines, paragraphs, double spaces)
  flat  = cleaned, every whitespace run squashed to one space (for everything else)
Groups (used for ablation): length, words, lexical, sentences, punct, case, layout, repetition, rarity."""
import math
import re
import unicodedata
import zlib

import numpy as np
import pandas as pd

import tnorm

STOP = set("""a about above after again against all am an and any are as at be because been before being below between both
but by can could did do does doing down during each few for from further had has have having he her here hers herself him
himself his how i if in into is it its itself just me more most my myself no nor not now of off on once only or other our
ours ourselves out over own same she should so some such than that the their theirs them themselves then there these they
this those through to too under until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves""".split())
_WORD = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
_SENT = re.compile(r"(?<=[.!?])\s+")
_TOKEN = re.compile(r"\S+")

GROUPS = {
    "length": ["n_chars", "log_words"],
    "words": ["word_len_mean", "word_len_std", "long_word_share", "short_word_share"],
    "lexical": ["ttr200", "hapax200", "stop_share", "pronoun_i_share", "pronoun_you_share"],
    "sentences": ["log_sents", "sent_len_mean", "sent_len_std", "sent_len_cv", "sent_len_max"],
    "punct": ["comma_pw", "period_pw", "excl_pw", "quest_pw", "semi_pw", "colon_pw", "apos_pw", "quote_pw",
              "paren_pw", "dash_pw", "digit_share", "other_punct_pw"],
    "case": ["upper_char_share", "cap_word_share", "allcaps_word_share", "lower_sent_start"],
    "layout": ["lines_pw", "para_pw", "dblspace_pw", "line_len_mean", "trail_space", "starts_space"],
    "repetition": ["zlib_ratio", "rep_bigram", "rep_trigram", "uniq_sent_share", "rep_word_max"],
}
# Added on 20 Nov by another assistant, NOT validated and NOT used by any saved model. Kept out of GROUPS (so the
# models in models/02_features_lgbm still get exactly the columns they were trained on):
#  - "attacks" counts invisible + ALL non-ASCII characters in the raw text, i.e. it undoes our cleaning and includes
#    curly quotes, which are 3-6x more common in the test than in training (a shortcut that breaks on the test);
#  - "markers" uses hand-picked word lists partly copied from this data set (names such as kael/ava/julia/ben).
#  - "sent_lag_diff_mean" is harmless but was never tested.
USE_EXPERIMENTAL = False      # True -> also output the EXPERIMENTAL columns (for analysis only)
EXPERIMENTAL = {"markers": ["ai_marker_pw", "human_marker_pw", "marker_diff"],
                "attacks": ["zw_count_pw", "homo_count_pw"], "sentences_extra": ["sent_lag_diff_mean"]}
# v5 (22 Nov): document STRUCTURE (lists, headings, markdown). Kept OUT of GROUPS so v3/v4 keep their exact columns;
# models that want them list them in their own `cols`. Computed on the light-cleaned text (line breaks kept).
STRUCTURE = ["bullet_line_share", "numbered_line_share", "heading_line_share", "bold_pw", "twospace_eol_share",
             "colon_eol_share", "list_run_max", "short_line_share"]
_BULLET = re.compile(r"^\s*[-*•+]\s+\S")
_NUMBERED = re.compile(r"^\s*\d{1,3}[.)]\s+\S")
_HEADING = re.compile(r"^\s*#{1,6}\s+\S")


def structure(light):
    """Shares of non-empty lines that are bullets / numbered items / markdown headings / end in two spaces (markdown
    line break) / end in a colon (list intro), markdown bold per word, longest run of list lines, share of short lines."""
    raw_lines = light.split("\n")
    lines = [ln for ln in raw_lines if ln.strip()]
    n = max(len(lines), 1)
    is_list = [bool(_BULLET.match(ln) or _NUMBERED.match(ln)) for ln in lines]
    run = best = 0
    for v in is_list:
        run = run + 1 if v else 0
        best = max(best, run)
    nw = max(len(_WORD.findall(light)), 1)
    return {
        "bullet_line_share": sum(bool(_BULLET.match(ln)) for ln in lines) / n,
        "numbered_line_share": sum(bool(_NUMBERED.match(ln)) for ln in lines) / n,
        "heading_line_share": sum(bool(_HEADING.match(ln)) for ln in lines) / n,
        "bold_pw": light.count("**") / 2 / nw,
        "twospace_eol_share": sum(ln.endswith("  ") for ln in raw_lines[:-1] if ln.strip()) / n,
        "colon_eol_share": sum(ln.rstrip().endswith(":") for ln in lines) / n,
        "list_run_max": math.log1p(best),
        "short_line_share": sum(len(ln.strip()) < 40 for ln in lines) / n if len(lines) > 1 else 0.0,
    }


# v7 (23 Nov): finer PARAGRAPH layout features, kept OUT of GROUPS (earlier versions keep their exact columns).
# PARAGRAPH_SAFE = the 8 whose test distribution stays close to training (KS shift <= 0.112); the other 2 shift as much
# as the groups dropped in v4 (para_words_mean 0.170, sents_per_para 0.146). See analysis/logo_chat.py step 2.
PARAGRAPH = ["n_paras", "para_words_mean", "para_words_cv", "para_words_max_share", "sents_per_para", "first_line_words",
             "first_line_no_end_punct", "inner_breaks_per_para", "last_para_words_share", "one_sentence_paras"]
PARAGRAPH_SAFE = [c for c in PARAGRAPH if c not in ("para_words_mean", "sents_per_para")]
_PARA = re.compile(r"\n\s*\n")


def paragraph(light):
    """Paragraph layout on the light-cleaned text (blank line = paragraph break)."""
    paras = [p.strip() for p in _PARA.split(light) if p.strip()]
    pw = np.array([len(_WORD.findall(p)) for p in paras] or [0], dtype=float)
    ps = np.array([len([s for s in _SENT.split(p) if s]) for p in paras] or [0], dtype=float)
    lines = [ln for ln in light.split("\n") if ln.strip()]
    first = lines[0].strip() if lines else ""
    inner = sum(p.count("\n") for p in paras)
    return {"n_paras": math.log1p(len(paras)), "para_words_mean": pw.mean(), "para_words_cv": pw.std() / (pw.mean() + 1e-9),
            "para_words_max_share": pw.max() / max(pw.sum(), 1), "sents_per_para": ps.mean(),
            "first_line_words": len(_WORD.findall(first)),
            "first_line_no_end_punct": float(bool(first) and first[-1] not in ".!?\"'"),
            "inner_breaks_per_para": inner / max(len(paras), 1), "last_para_words_share": pw[-1] / max(pw.sum(), 1),
            "one_sentence_paras": float(np.mean(ps <= 1)) if paras else 0.0}


I_WORDS = {"i", "i'm", "i've", "i'd", "i'll", "me", "my", "mine"}
YOU_WORDS = {"you", "your", "you're", "yours", "you've"}

AI_WORDS = {
    'delves', 'delve', 'delving', 'tapestry', 'testament', 'navigates', 'navigate', 'navigating',
    'nestled', 'vibrant', 'intricate', 'intricacies', 'fostering', 'foster', 'underscores',
    'underscore', 'moreover', 'furthermore', 'pivotal', 'crucial', 'beacon', 'unwavering',
    'multifaceted', 'paramount', 'exemplifies', 'resonate', 'resonates', 'invaluable',
    'meticulous', 'meticulously', 'seamlessly', 'seamless', 'harnessing', 'harness',
    'grapples', 'grapple', 'highlighting', 'highlight', 'interplay', 'transcends', 'transcend',
    'uncovering', 'adversity', 'gripping', 'thrilling', 'summary', 'arxiv', 'kael', 'ava'
}

HUMAN_WORDS = {
    'nearly', 'kills', 'hotel', 'chief', 'manages', 'sends', 'visits', 'gold', 'expedition',
    'julia', 'monk', 'rescue', 'marries', 'ship', 'explains', 'suspects', 'asks', 'ben',
    'accidentally', 'bridge', 'stuff', 'yeah', 'lol', 'kinda', 'guy', 'pretty', 'cool'
}


def clean_light(text):
    t = unicodedata.normalize("NFKC", text if isinstance(text, str) else "")
    t = tnorm._INVISIBLE.sub("", t)
    return t.translate(tnorm._TABLE)


def one(text):
    raw_str = text if isinstance(text, str) else ""
    zw_count = len(tnorm._INVISIBLE.findall(raw_str))
    homo_count = sum(ord(c) >= 128 for c in raw_str)
    light = clean_light(text)
    flat = tnorm._WS.sub(" ", light).strip()
    words = _WORD.findall(flat)
    lw = [w.lower() for w in words]
    nw = max(len(words), 1)
    toks = _TOKEN.findall(flat)
    sents = [s for s in _SENT.split(flat) if s]
    slen = np.array([len(_WORD.findall(s)) for s in sents] or [0], dtype=float)
    wl = np.array([len(w) for w in words] or [0], dtype=float)
    first = lw[:200]
    cnt = {}
    for w in first:
        cnt[w] = cnt.get(w, 0) + 1
    bi = list(zip(lw, lw[1:]))
    tri = list(zip(lw, lw[1:], lw[2:]))
    wc = {}
    for w in lw:
        if w not in STOP:
            wc[w] = wc.get(w, 0) + 1
    lines = light.split("\n")
    nonempty = [ln for ln in lines if ln.strip()]
    letters = sum(c.isalpha() for c in flat) or 1
    raw = flat.encode("utf-8")
    
    lag_diff_mean = float(np.mean(np.abs(np.diff(slen)))) if len(slen) > 1 else 0.0
    ai_cnt = sum(w in AI_WORDS for w in lw)
    human_cnt = sum(w in HUMAN_WORDS for w in lw)

    f = {
        "n_chars": math.log1p(len(flat)),
        "log_words": math.log1p(len(words)),
        "word_len_mean": wl.mean(), "word_len_std": wl.std(),
        "long_word_share": float((wl >= 8).mean()), "short_word_share": float((wl <= 3).mean()),
        "ttr200": len(cnt) / max(len(first), 1),
        "hapax200": sum(v == 1 for v in cnt.values()) / max(len(first), 1),
        "stop_share": sum(w in STOP for w in lw) / nw,
        "pronoun_i_share": sum(w in I_WORDS for w in lw) / nw,
        "pronoun_you_share": sum(w in YOU_WORDS for w in lw) / nw,
        "log_sents": math.log1p(len(sents)),
        "sent_len_mean": slen.mean(), "sent_len_std": slen.std(),
        "sent_len_cv": slen.std() / (slen.mean() + 1e-9), "sent_len_max": slen.max(),
        "sent_lag_diff_mean": lag_diff_mean,
        "comma_pw": flat.count(",") / nw, "period_pw": flat.count(".") / nw, "excl_pw": flat.count("!") / nw,
        "quest_pw": flat.count("?") / nw, "semi_pw": flat.count(";") / nw, "colon_pw": flat.count(":") / nw,
        "apos_pw": flat.count("'") / nw, "quote_pw": flat.count('"') / nw,
        "paren_pw": (flat.count("(") + flat.count(")")) / nw, "dash_pw": flat.count("-") / nw,
        "digit_share": sum(c.isdigit() for c in flat) / max(len(flat), 1),
        "other_punct_pw": sum(c in "*#/&%$@_~<>[]{}|=+" for c in flat) / nw,
        "upper_char_share": sum(c.isupper() for c in flat) / letters,
        "cap_word_share": sum(w[0].isupper() for w in words) / nw,
        "allcaps_word_share": sum(len(w) > 1 and w.isupper() for w in words) / nw,
        "lower_sent_start": float(np.mean([s[0].islower() for s in sents])) if sents else 0.0,
        "lines_pw": len(nonempty) / nw, "para_pw": light.count("\n\n") / nw,
        "dblspace_pw": light.count("  ") / nw,
        "line_len_mean": float(np.mean([len(ln) for ln in nonempty])) if nonempty else 0.0,
        "trail_space": float(light != light.rstrip()), "starts_space": float(light != light.lstrip()),
        "zlib_ratio": len(zlib.compress(raw, 6)) / max(len(raw), 1),
        "rep_bigram": 1 - len(set(bi)) / max(len(bi), 1),
        "rep_trigram": 1 - len(set(tri)) / max(len(tri), 1),
        "uniq_sent_share": len(set(sents)) / max(len(sents), 1),
        "rep_word_max": max(wc.values()) / nw if wc else 0.0,
        "ai_marker_pw": ai_cnt / nw,
        "human_marker_pw": human_cnt / nw,
        "marker_diff": (ai_cnt - human_cnt) / nw,
        "zw_count_pw": zw_count / nw,
        "homo_count_pw": homo_count / nw,
    }
    if not USE_EXPERIMENTAL:
        for cols in EXPERIMENTAL.values():
            for c in cols:
                f.pop(c, None)
    f.update(structure(light))
    f.update(paragraph(light))
    return f


def _chunk(texts):
    return [one(t) for t in texts]


def features(texts, n_jobs=1, chunk=5000):
    """Feature table, one row per text. n_jobs > 1 splits the work over CPU cores (same numbers, just faster)."""
    texts = list(texts)
    if n_jobs <= 1 or len(texts) < 2 * chunk:
        rows = _chunk(texts)
    else:
        from multiprocessing import Pool
        parts = [texts[i:i + chunk] for i in range(0, len(texts), chunk)]
        with Pool(n_jobs) as p:
            rows = [r for part in p.map(_chunk, parts) for r in part]
    return pd.DataFrame(rows, dtype=np.float32)


class Rarity:
    """'How common are this text's words?' A word-frequency table counted on TRAINING texts only (human and
    machine pooled), then per text: mean and spread of log-frequency, and share of words never seen.
    A cheap stand-in for perplexity: machine text tends to use more common, 'safer' words."""
    def fit(self, texts, min_count=2):
        c = {}
        for t in texts:
            for w in _WORD.findall(tnorm._WS.sub(" ", clean_light(t)).lower()):
                c[w] = c.get(w, 0) + 1
        tot = sum(c.values())
        self.logf = {w: math.log(n / tot) for w, n in c.items() if n >= min_count}
        self.floor = math.log(1 / tot)
        return self

    def transform(self, texts):
        rows = []
        for t in texts:
            lw = [w.lower() for w in _WORD.findall(tnorm._WS.sub(" ", clean_light(t)))]
            v = np.array([self.logf.get(w, self.floor) for w in lw] or [self.floor])
            rows.append({"rarity_mean": v.mean(), "rarity_std": v.std(), "rarity_p10": np.percentile(v, 10),
                         "oov_share": float(np.mean([w not in self.logf for w in lw])) if lw else 0.0})
        return pd.DataFrame(rows, dtype=np.float32)


GROUPS["rarity"] = ["rarity_mean", "rarity_std", "rarity_p10", "oov_share"]

"""Rule-based text normalisation: undo the attacks that can be undone by simple rules.

Attacks in RAID that rules CAN undo:  zero-width characters, homoglyphs (look-alike letters from other
alphabets), extra whitespace / inserted paragraph breaks, random upper/lower case (the TF-IDF lowercases).
Attacks rules can NOT undo: synonyms, misspellings, paraphrasing, article deletion, number changes;
for those the model must learn robustness from Set B (and later from augmentation).

The homoglyph table below is written by hand (Cyrillic/Greek letters that look Latin). Notebook 01 also
LEARNS a table from the training data (attacked text vs its original) and passes it in as `extra_map`."""
import re
import unicodedata

# Cyrillic and Greek letters that look like Latin letters
_HOMO = {
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X",
    "У": "Y", "Ѕ": "S", "І": "I", "Ј": "J", "Ԛ": "Q", "Ԝ": "W",
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "ѕ": "s", "і": "i", "ј": "j", "ԛ": "q",
    "ԝ": "w", "һ": "h", "ӏ": "l", "ɡ": "g", "ɑ": "a", "ο": "o", "α": "a", "ν": "v", "ρ": "p", "τ": "t", "ι": "i",
    "κ": "k", "Α": "A", "Β": "B", "Ε": "E", "Ζ": "Z", "Η": "H", "Ι": "I", "Κ": "K", "Μ": "M", "Ν": "N", "Ο": "O",
    "Ρ": "P", "Τ": "T", "Υ": "Y", "Χ": "X",
}
# typographic punctuation -> plain ASCII. Why: the public test uses curly quotes far more often than training
# (’ in 35% of test texts vs 11% of human / 6% of machine training texts), so a model must not learn "’ = human".
_PUNCT = {"‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'", "´": "'", "`": "'",
          "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"', "«": '"', "»": '"',
          "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-"}
_HOMO.update(_PUNCT)
_WS = re.compile(r"\s+")
# invisible "format" characters (Unicode category Cf) used by zero-width attacks: soft hyphen, zero-width
# space/joiners, direction marks, word joiner, invisible operators, byte-order mark, ...
_INVISIBLE = re.compile("[­؜᠎​-‏‪-‮⁠-⁤⁦-⁯﻿]")
_NON_ASCII = re.compile(r"[^\x00-\x7f]")


def build_table(extra_map=None):
    m = dict(_HOMO)
    if extra_map:
        m.update({k: v for k, v in extra_map.items() if len(k) == 1})
    return str.maketrans(m)


_TABLE = build_table()


def set_extra_map(extra_map):
    """Add a learned homoglyph table (character -> replacement) for all later calls."""
    global _TABLE
    _TABLE = build_table(extra_map)


def normalize(text):
    if not isinstance(text, str):
        return ""
    t = unicodedata.normalize("NFKC", text)           # full-width letters, ligatures -> plain letters
    t = _INVISIBLE.sub("", t)                          # zero-width + other invisible format chars
    t = t.translate(_TABLE)                            # homoglyphs -> Latin
    t = _WS.sub(" ", t).strip()                        # any run of spaces/newlines/tabs -> one space
    return t


def learn_map(df, attack="homoglyph", min_count=20):
    """Learn look-alike characters from the TRAINING data: for each attacked text whose original
    (`adv_source_id` = id of the Set A text) has the same length, compare them letter by letter.
    Returns {attack character: original ASCII character} for pairs seen at least `min_count` times."""
    orig = df.loc[df["set"] == "A"].set_index("id")["text"]
    att = df.loc[(df["set"] == "B") & (df["attack"] == attack), ["adv_source_id", "text"]]
    counts = {}
    for src, t in zip(att["adv_source_id"], att["text"]):
        o = orig.get(src)
        if not isinstance(o, str) or len(o) != len(t):
            continue
        for a, b in zip(t, o):
            if a != b and ord(b) < 128 and ord(a) >= 128:
                counts[(a, b)] = counts.get((a, b), 0) + 1
    best = {}
    for (a, b), n in sorted(counts.items(), key=lambda kv: -kv[1]):
        if n >= min_count and a not in best:
            best[a] = b
    return best, counts


def non_ascii_share(text):
    return len(_NON_ASCII.findall(text)) / max(1, len(text))

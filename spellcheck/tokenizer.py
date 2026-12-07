"""Offset-preserving tokenizer.

Two word patterns exist on purpose:

* BASIC  - the Task A tokenizer.  A word is a run of Python ``\\w`` letters.
  This is adequate for English but splits Devanagari words at every vowel
  sign / virama, because combining marks are not ``\\w`` characters.
* UNICODE - the Task B enhancement.  Devanagari letters *and* their combining
  marks are kept together, and the danda (।) ends a sentence.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_URL = r"(?:https?://|www\.)\S+"
_EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
_ALNUM = r"\w*\d\w*(?:[.,:/-]\d+)*"                    # 3.5, v2, 2026-12-05, B2B
_WORD_BASIC = r"[^\W\d_]+(?:['’][^\W\d_]+)*"       # letters with inner apostrophes
_DEVANAGARI = r"[ऀ-ॣ०-ॿ]+"          # letters + matras, not danda
_OTHER = r"\S"

_BASIC_RE = re.compile("|".join(
    f"(?P<{n}>{p})" for n, p in
    (("url", _URL), ("email", _EMAIL), ("alnum", _ALNUM), ("word", _WORD_BASIC), ("other", _OTHER))))
_UNICODE_RE = re.compile("|".join(
    f"(?P<{n}>{p})" for n, p in
    (("url", _URL), ("email", _EMAIL), ("deva", _DEVANAGARI), ("alnum", _ALNUM),
     ("word", _WORD_BASIC), ("other", _OTHER))))

SENTENCE_END = {".", "!", "?"}
SENTENCE_END_UNICODE = SENTENCE_END | {"।", "॥"}


@dataclass
class Token:
    text: str
    start: int
    end: int
    kind: str          # word | deva | alnum | url | email | other
    sent_start: bool   # first word-like token of its sentence
    index: int = 0     # position in the token list

    @property
    def is_word(self) -> bool:
        return self.kind in ("word", "deva")


def tokenize(text: str, unicode_aware: bool = False) -> list[Token]:
    """Split ``text`` into tokens, keeping character offsets."""
    pattern = _UNICODE_RE if unicode_aware else _BASIC_RE
    enders = SENTENCE_END_UNICODE if unicode_aware else SENTENCE_END
    tokens: list[Token] = []
    at_start = True
    for m in pattern.finditer(text):
        kind = m.lastgroup
        tok = Token(m.group().replace("’", "'") if kind == "word" else m.group(),
                    m.start(), m.end(), kind, False, len(tokens))
        if kind != "other":
            tok.sent_start = at_start
            at_start = False
        elif tok.text in enders:
            at_start = True
        tokens.append(tok)
    return tokens

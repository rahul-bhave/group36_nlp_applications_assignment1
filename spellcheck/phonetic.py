"""Phonetic keys: classic Soundex plus a consonant-skeleton key.

Two words "sound alike" when either key matches.  The skeleton key applies a
few English grapheme-to-phoneme rewrites (ph->f, ck->k, soft c->s ...) and then
drops non-initial vowels, so "fone"/"phone" and "nite"/"night" collide.
"""
from __future__ import annotations

import re
from functools import lru_cache

_SOUNDEX = {c: d for d, cs in {"1": "bfpv", "2": "cgjkqsxz", "3": "dt", "4": "l", "5": "mn", "6": "r"}.items() for c in cs}

_REWRITES = [
    (r"[^a-z]", ""), (r"^kn", "n"), (r"^wr", "r"), (r"^ps", "s"), (r"^wh", "w"),
    (r"tion", "xn"), (r"sion", "xn"), (r"cian", "xn"), (r"ough", "o"),
    (r"igh", "i"), (r"gh", ""), (r"ph", "f"), (r"ck", "k"), (r"sch", "sk"), (r"sh", "x"),
    (r"ch", "x"), (r"dg", "j"), (r"c(?=[eiy])", "s"), (r"c", "k"), (r"q", "k"),
    (r"x", "ks"), (r"z", "s"), (r"y", "i"), (r"mb$", "m"), (r"e$", ""),
]
_REWRITES = [(re.compile(p), r) for p, r in _REWRITES]


@lru_cache(maxsize=200_000)
def soundex(word: str) -> str:
    word = re.sub(r"[^a-z]", "", word.lower())
    if not word:
        return ""
    out, last = word[0].upper(), _SOUNDEX.get(word[0], "")
    for ch in word[1:]:
        code = _SOUNDEX.get(ch, "")
        if code and code != last:
            out += code
        if ch not in "hw":
            last = code
    return (out + "000")[:4]


@lru_cache(maxsize=200_000)
def skeleton(word: str) -> str:
    w = word.lower()
    for pattern, repl in _REWRITES:
        w = pattern.sub(repl, w)
    if not w:
        return ""
    body = re.sub(r"[aeiou]", "", w[1:])
    body = re.sub(r"(.)\1+", r"\1", body)
    return (w[0] + body).upper()


def sounds_like(a: str, b: str) -> bool:
    return bool(a and b) and (soundex(a) == soundex(b) or skeleton(a) == skeleton(b))

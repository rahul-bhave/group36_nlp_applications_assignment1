"""Task B - lightweight Hindi / code-mixed enhancement.

Three small components, none of which needs training data or a neural model:

1. Script-aware tokenisation (see tokenizer.py, ``unicode_aware=True``): a
   Devanagari word and its vowel signs stay in one token.
2. Word-level language identification for Latin-script tokens:
     * the Unicode script decides for Devanagari tokens;
     * a romanised-Hindi lexicon (matched through a spelling-variant key) and
       the English dictionary decide for unambiguous words;
     * words valid in BOTH languages ("main", "to", "the", "bus", "door") and
       words unknown to both are resolved by a distance-weighted vote of the
       unambiguous neighbours within two tokens, plus a few romanised-Hindi
       verb endings.
   Tokens identified as Hindi are protected from English correction.
3. Devanagari checking against a small Hindi word list after normalising
   nukta / chandrabindu / anusvara variants.  Because the list is small, a
   Devanagari correction is only ever *suggested*, never applied automatically.
"""
from __future__ import annotations

import os
import re
import unicodedata

from .distance import levenshtein
from .lexicon import DATA_DIR, Lexicon, _read_wordlist
from .tokenizer import Token

_HINDI_ENDINGS = ("unga", "ungi", "enge", "engi", "ega", "egi", "iye", "iyega", "wala", "wali", "wale")
_NUKTA_MAP = str.maketrans({"क़": "क", "ख़": "ख", "ग़": "ग", "ज़": "ज",
                            "ड़": "ड", "ढ़": "ढ", "फ़": "फ", "य़": "य"})


def roman_key(word: str) -> str:
    """Collapse common romanisation variants: aa->a, ee/ii->i, oo/uu->u, w->v, final nasal n."""
    w = word.lower()
    w = re.sub(r"a{2,}", "a", w)
    w = re.sub(r"(ee|ii)+", "i", w)
    w = re.sub(r"(oo|uu)+", "u", w)
    w = w.replace("w", "v").replace("chh", "ch")
    w = re.sub(r"(?<=[aeiou])h$", "", w)          # toh -> to, yah -> ya
    if len(w) > 3 and re.search(r"[aeiou]n$", w):  # nahin -> nahi, kahan -> kaha, hain -> hai
        w = w[:-1]
    return w


def deva_key(word: str) -> str:
    """Normalise Devanagari spelling variants that are all considered correct."""
    w = unicodedata.normalize("NFC", word).translate(_NUKTA_MAP)
    w = w.replace("़", "")                    # nukta sign: ज़ -> ज
    w = w.replace("ँ", "ं")              # chandrabindu -> anusvara
    w = w.replace("‌", "").replace("‍", "")
    return w


class HindiSupport:
    def __init__(self, lexicon: Lexicon, data_dir: str = DATA_DIR):
        self.lex = lexicon
        roman = _read_wordlist(os.path.join(data_dir, "hinglish_lexicon.txt"))
        self.roman_keys = {roman_key(w) for w in roman} | roman
        self.deva: dict[str, int] = {}
        self.deva_surface: dict[str, str] = {}
        with open(os.path.join(data_dir, "hindi_lexicon.tsv"), encoding="utf-8") as f:
            for line in f:
                if line.startswith("#") or "\t" not in line:
                    continue
                w, c = line.rstrip("\n").split("\t")
                k = deva_key(w)
                if int(c) > self.deva.get(k, 0):
                    self.deva[k] = int(c)
                    self.deva_surface[k] = w

    # ------------------------------------------------------------------
    def _is_roman_hindi(self, low: str) -> bool:
        return low in self.roman_keys or roman_key(low) in self.roman_keys

    def tag(self, tokens: list[Token]) -> list[str | None]:
        """Return 'hi', 'en' or None (not a word) for every token."""
        words = [i for i, t in enumerate(tokens) if t.kind in ("word", "deva")]
        prelim: dict[int, str] = {}
        for i in words:
            t = tokens[i]
            if t.kind == "deva":
                prelim[i] = "hi"
                continue
            low = t.text.lower()
            hi, en = self._is_roman_hindi(low), self.lex.is_known(low)
            prelim[i] = "hi" if hi and not en else "en" if en and not hi else "both" if hi else "none"

        out: list[str | None] = [None] * len(tokens)
        for n, i in enumerate(words):
            state = prelim[i]
            if state in ("hi", "en"):
                out[i] = state
                continue
            # Distance-weighted vote of unambiguous neighbours (weight 2 adjacent, 1 at distance 2).
            hi_votes = en_votes = 0
            for off, weight in ((-1, 2), (1, 2), (-2, 1), (2, 1)):
                if 0 <= n + off < len(words):
                    other = prelim[words[n + off]]
                    hi_votes += weight * (other == "hi")
                    en_votes += weight * (other == "en")
            low = tokens[i].text.lower()
            if state == "both":
                out[i] = "hi" if hi_votes > en_votes else "en"
            else:  # unknown to both dictionaries: English typo or unlisted Hindi word?
                looks_hindi = low.endswith(_HINDI_ENDINGS) or "aa" in low
                out[i] = "hi" if looks_hindi and hi_votes >= en_votes and hi_votes > 0 else "en"
        return out

    # ------------------------------------------------------------------
    def check_devanagari(self, tok: Token) -> dict | None:
        key = deva_key(tok.text)
        if key in self.deva or len(key) < 4:
            return None
        cands = sorted(((levenshtein(key, k), -c, k) for k, c in self.deva.items()
                        if abs(len(k) - len(key)) <= 1 and levenshtein(key, k) <= 1))
        if not cands:
            return None          # unknown to a small lexicon: assume it is a valid word
        out = [{"word": self.deva_surface[k], "score": -d, "confidence": round(1 / len(cands), 4),
                "edit_cost": d, "edits": [f"{d} character edit(s) after normalising spelling variants"],
                "edit_types": [], "sounds_alike": False, "source": "Hindi word list", "lexical_score": -d,
                "context_logp": 0.0, "frequency": -negc,
                "evidence": {"left": 0, "right": 0, "support": 0, "left_text": "", "right_text": ""}}
               for d, negc, k in cands[:5]]
        return {"start": tok.start, "end": tok.end, "word": tok.text, "type": "non-word",
                "context": {"prev": None, "next": None}, "decision": "suggest",
                "suggestion": out[0]["word"], "candidates": out,
                "explanation": (f"'{tok.text}' is not in the Hindi word list, and '{out[0]['word']}' is one "
                                f"character edit away. The Hindi list is small and there is no Hindi context "
                                f"model, so this is only a suggestion and is never applied automatically.")}

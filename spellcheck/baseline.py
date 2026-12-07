"""Conventional baseline: dictionary lookup + minimum Levenshtein distance.

A word is an error iff it is not in the dictionary.  The correction is the
dictionary word with the smallest unit-cost edit distance (<= 2); ties are
broken by corpus frequency.  There is no context, no phonetic matching, no
real-word detection, no casing heuristics and no confidence threshold - the
nearest word is always applied.  The baseline shares the proposed system's
word lists so that the comparison isolates the algorithm, not the dictionary.
"""
from __future__ import annotations

from .candidates import edits1
from .distance import levenshtein
from .engine import match_case
from .lexicon import Lexicon
from .tokenizer import tokenize


class BaselineChecker:
    mode = "baseline"

    def __init__(self, lexicon: Lexicon | None = None):
        self.lex = lexicon or Lexicon()
        self._cache: dict[str, list] = {}

    def _candidates(self, word: str) -> list[tuple[int, int, str]]:
        if word not in self._cache:
            pool = self.lex.suggestable
            e1 = edits1(word)
            found = {c for c in e1 if c in pool}
            if not found:
                found = {c for mid in e1 for c in edits1(mid) if c in pool and c != word}
            ranked = sorted(((levenshtein(word, c), -self.lex.count(c), c) for c in found))
            self._cache[word] = [(d, -negc, c) for d, negc, c in ranked if d <= 2][:6]
        return self._cache[word]

    def check(self, text: str) -> dict:
        issues = []
        for tok in tokenize(text):
            if tok.kind != "word" or len(tok.text) == 1:
                continue
            low = tok.text.lower()
            if self.lex.is_known(low):
                continue
            cands = self._candidates(low)
            issue = {"id": len(issues), "start": tok.start, "end": tok.end, "word": tok.text,
                     "type": "non-word", "decision": "auto" if cands else "keep",
                     "suggestion": match_case(tok.text, cands[0][2]) if cands else None,
                     "candidates": [{"word": match_case(tok.text, c), "edit_cost": d, "frequency": f}
                                    for d, f, c in cands],
                     "explanation": (f"'{tok.text}' is not in the dictionary; nearest dictionary word by "
                                     f"edit distance is '{cands[0][2]}'." if cands else
                                     f"'{tok.text}' is not in the dictionary; no word within 2 edits.")}
            issues.append(issue)
        out, pos = [], 0
        for i in issues:
            if i["suggestion"]:
                out.append(text[pos:i["start"]]); out.append(i["suggestion"]); pos = i["end"]
        out.append(text[pos:])
        return {"original": text, "corrected": "".join(out), "issues": issues, "protected": [],
                "mode": "baseline", "multilingual": False, "warning": None}

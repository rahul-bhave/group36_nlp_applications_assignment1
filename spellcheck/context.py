"""Context scorer: an interpolated bigram language model built offline from
NLTK corpora.  It needs no downloads and answers in microseconds.

The engine only uses two methods, ``score_candidates`` and ``evidence``, so a
different context model can be substituted by providing the same interface.
"""
from __future__ import annotations

import math

from .lexicon import Lexicon


def _label(word: str) -> str:
    return {"<s>": "(start)", "</s>": "(end)", "<unk>": "(unknown word)"}.get(word, word)


class NGramScorer:
    name = "ngram"
    description = "Interpolated bigram language model (Brown + Reuters + Gutenberg)"

    def __init__(self, lexicon: Lexicon, lam: float = 0.8):
        self.lex = lexicon
        self.lam = lam

    def _p(self, a: str, b: str) -> float:
        lex = self.lex
        # The end-of-sentence marker is as frequent as the start marker.
        cb = lex.count("<s>") if b == "</s>" else lex.count(b)
        uni = (cb + 0.5) / (lex.total + 0.5 * lex.vocab_size)
        ca = lex.count(a)
        if ca == 0:
            return uni
        return self.lam * lex.bigram(a, b) / ca + (1 - self.lam) * uni

    def score_candidates(self, words: list[str], idx: int, candidates: list[str]) -> dict[str, float]:
        """log P(cand | left word) + log P(right word | cand) for each candidate."""
        prev = words[idx - 1] if idx > 0 else "<s>"
        nxt = words[idx + 1] if idx + 1 < len(words) else "</s>"
        return {c: math.log(self._p(prev, c)) + math.log(self._p(c, nxt)) for c in candidates}

    def evidence(self, words: list[str], idx: int, cand: str) -> dict:
        prev = words[idx - 1] if idx > 0 else "<s>"
        nxt = words[idx + 1] if idx + 1 < len(words) else "</s>"
        left, right = self.lex.bigram(prev, cand), self.lex.bigram(cand, nxt)
        return {"left": left, "right": right, "support": max(left, right),
                "left_text": f"{_label(prev)} {cand}", "right_text": f"{cand} {_label(nxt)}"}

"""Candidate generation: edit-distance neighbourhood + phonetic neighbours."""
from __future__ import annotations

from .distance import edit_types, levenshtein, weighted_damerau
from .lexicon import Lexicon
from .phonetic import skeleton, sounds_like, soundex

ALPHABET = "abcdefghijklmnopqrstuvwxyz'"


def edits1(word: str) -> set:
    """Strings one insertion, deletion, substitution or transposition away."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [a + b[1:] for a, b in splits if b]
    transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
    replaces = [a + c + b[1:] for a, b in splits if b for c in ALPHABET]
    inserts = [a + c + b for a, b in splits for c in ALPHABET]
    return set(deletes + transposes + replaces + inserts) - {word}


class CandidateGenerator:
    def __init__(self, lexicon: Lexicon, max_edit: int = 2, max_phonetic: int = 3):
        self.lex = lexicon
        self.max_edit = max_edit
        self.max_phonetic = max_phonetic
        self._cache: dict[str, dict] = {}

    def generate(self, word: str) -> dict[str, dict]:
        """Return {candidate: {cost, edits, edit_types, sounds_alike, source}}."""
        if word in self._cache:
            return self._cache[word]
        pool = self.lex.suggestable
        found: dict[str, str] = {}
        e1 = edits1(word)
        for c in e1:
            if c in pool:
                found[c] = "edit distance 1"
        if self.max_edit >= 2 and 2 < len(word) <= 16:
            for mid in e1:
                for c in edits1(mid):
                    if c in pool and c not in found and c != word:
                        found[c] = "edit distance 2"
        # Phonetic neighbours may be further away in spelling (fone -> phone).
        for c in set(self.lex.by_skeleton.get(skeleton(word), [])) | set(self.lex.by_soundex.get(soundex(word), [])):
            if c not in found and c != word and levenshtein(word, c) <= self.max_phonetic \
                    and abs(len(c) - len(word)) <= 2:
                found[c] = "phonetic match"
        out = {}
        for cand, source in found.items():
            cost, ops = weighted_damerau(word, cand)
            out[cand] = {"cost": cost, "edits": list(ops), "edit_types": edit_types(ops),
                         "sounds_alike": sounds_like(word, cand), "source": source}
        self._cache[word] = out
        return out

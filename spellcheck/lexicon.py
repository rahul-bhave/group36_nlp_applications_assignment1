"""Lexical resources: vocabulary, n-gram counts, protected word lists."""
from __future__ import annotations

import gzip
import os
import re
from collections import defaultdict

from .phonetic import skeleton, soundex

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
PSEUDO_COUNT_MODERN = 5   # modern/domain words absent from the 1960s-80s corpora
PSEUDO_COUNT_DOMAIN = 3
# Letters of any script (with their combining marks), inner apostrophes/hyphens.
USER_WORD_RE = re.compile(r"^(?=.{2,40}$)[^\W\d_][\w\u0900-\u097F'\-]*$")


def _read_wordlist(path: str) -> set:
    words = set()
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0]
            words.update(w.lower() for w in line.split())
    return words


class Lexicon:
    """Loads everything under data/ once and answers count / membership queries."""

    def __init__(self, data_dir: str = DATA_DIR, load_user_dictionary: bool = False):
        lm = os.path.join(data_dir, "lm")
        # Personal dictionary: words the user added in the web interface.  It is
        # loaded only by the app, never by the evaluation scripts, so reported
        # figures cannot depend on what a user happened to add.
        self.user_path = os.path.join(data_dir, "user_dictionary.txt")
        self.user: set = set()
        if load_user_dictionary and os.path.exists(self.user_path):
            self.user = _read_wordlist(self.user_path)
        self.unigrams: dict[str, int] = {}
        with gzip.open(os.path.join(lm, "unigrams.tsv.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                w, c = line.rstrip("\n").split("\t")
                self.unigrams[w] = int(c)
        self.fwd: dict[str, dict[str, int]] = defaultdict(dict)
        with gzip.open(os.path.join(lm, "bigrams.tsv.gz"), "rt", encoding="utf-8") as f:
            for line in f:
                a, b, c = line.rstrip("\n").split("\t")
                self.fwd[a][b] = int(c)
        self.extra = _read_wordlist(os.path.join(lm, "dictionary_extra.txt.gz"))
        self.proper = _read_wordlist(os.path.join(lm, "proper_nouns.txt.gz"))
        self.domain = _read_wordlist(os.path.join(data_dir, "domain_terms.txt"))
        self.modern = _read_wordlist(os.path.join(data_dir, "modern_words.txt"))
        self.pseudo = {w for w in self.modern | self.domain if w not in self.unigrams}
        for w in self.modern:
            self.unigrams.setdefault(w, PSEUDO_COUNT_MODERN)
        for w in self.domain:
            self.unigrams.setdefault(w, PSEUDO_COUNT_DOMAIN)

        self.total = sum(c for w, c in self.unigrams.items() if w != "<s>")
        self.vocab_size = len(self.unigrams)
        # Words that may be offered as corrections (zero-count dictionary
        # head-words are valid input but are never suggested).
        self.suggestable = {w for w in self.unigrams if w != "<s>"}

        self.confusion: dict[str, set] = defaultdict(set)
        with open(os.path.join(data_dir, "confusion_sets.txt"), encoding="utf-8") as f:
            for line in f:
                members = line.split("#", 1)[0].split()
                for m in members:
                    self.confusion[m] |= set(members) - {m}

        self.by_skeleton: dict[str, list] = defaultdict(list)
        self.by_soundex: dict[str, list] = defaultdict(list)
        for w in self.suggestable:
            self.by_skeleton[skeleton(w)].append(w)
            self.by_soundex[soundex(w)].append(w)

    # ------------------------------------------------------------------
    def add_user_word(self, word: str) -> str:
        """Add one word to the personal dictionary and save it. Returns the stored form."""
        w = word.strip().lower().replace("\u2019", "'")
        if not USER_WORD_RE.match(w):
            raise ValueError("Enter a single word of 2 to 40 letters (apostrophes and hyphens allowed).")
        self.user.add(w)
        self._save_user()
        return w

    def remove_user_word(self, word: str) -> None:
        self.user.discard(word.strip().lower())
        self._save_user()

    def _save_user(self) -> None:
        with open(self.user_path, "w", encoding="utf-8") as f:
            f.write("# Personal dictionary - words added in the web interface, one per line.\n")
            f.write("".join(w + "\n" for w in sorted(self.user)))

    def count(self, w: str) -> int:
        return self.unigrams.get(w, 0)

    def bigram(self, a: str, b: str) -> int:
        return self.fwd.get(a, {}).get(b, 0)

    def is_domain(self, w: str) -> bool:
        return w in self.domain

    def is_known(self, w: str) -> bool:
        """Dictionary membership (case-folded), including simple possessives."""
        if w in self.unigrams or w in self.extra or w in self.proper:
            return True
        if w.endswith("'s") and len(w) > 2:
            return self.is_known(w[:-2])
        return False

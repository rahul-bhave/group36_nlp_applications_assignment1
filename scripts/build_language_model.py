"""Build the offline n-gram language model used for contextual ranking.

Reads three NLTK corpora (Brown, Reuters, a modern-prose subset of Gutenberg),
counts lower-cased unigrams and bigrams, records how often each word is written
with an initial capital in mid-sentence position (used for proper-noun
protection), and writes compact gzip files into data/lm/.

The generated files are shipped with the project, so this script only needs to
be re-run if you want to rebuild the model from a different corpus.

Usage:  python scripts/build_language_model.py
"""
from __future__ import annotations

import gzip
import os
import re
import sys
from collections import Counter

import nltk
from nltk.corpus import brown, gutenberg, names, reuters, words

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "lm")
WORD_RE = re.compile(r"^[A-Za-z]+(?:'[A-Za-z]+)?$")
GUTENBERG_FILES = [
    "austen-emma.txt", "austen-persuasion.txt", "austen-sense.txt",
    "carroll-alice.txt", "chesterton-ball.txt", "chesterton-brown.txt",
    "chesterton-thursday.txt", "edgeworth-parents.txt", "melville-moby_dick.txt",
    "bryant-stories.txt", "burgess-busterbrown.txt",
]
MIN_BIGRAM_COUNT = 1          # keep every observed bigram: the corpus is small
MIN_VOCAB_COUNT_UNLISTED = 3  # corpus-only words must be seen this often


LETTERS = "abcdefghijklmnopqrstuvwxyz"
MANUAL_BLOCKLIST = {"untill", "wich", "tho", "thru", "alot"}


def edits1(word: str) -> set:
    """All strings one Damerau-Levenshtein edit away from `word`."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [a + b[1:] for a, b in splits if b]
    transposes = [a + b[1] + b[0] + b[2:] for a, b in splits if len(b) > 1]
    replaces = [a + c + b[1:] for a, b in splits if b for c in LETTERS]
    inserts = [a + c + b for a, b in splits for c in LETTERS]
    return set(deletes + transposes + replaces + inserts) - {word}


def sentences():
    for corpus, kwargs in ((brown, {}), (reuters, {}), (gutenberg, {"fileids": GUTENBERG_FILES})):
        for sent in corpus.sents(**kwargs):
            yield sent


def main() -> None:
    for pkg in ("brown", "reuters", "gutenberg", "words", "names", "punkt_tab"):
        nltk.download(pkg, quiet=True)

    unigrams: Counter = Counter()
    bigrams: Counter = Counter()
    cap_mid: Counter = Counter()    # capitalised, not sentence-initial
    lower_any: Counter = Counter()  # written in lower case anywhere

    for sent in sentences():
        prev = "<s>"
        unigrams["<s>"] += 1
        seen_word = False
        for tok in sent:
            if not WORD_RE.match(tok):
                if tok in ".!?;:":
                    prev = "<s>"
                continue
            low = tok.lower()
            # Reuters headlines are ALL CAPS - they say nothing about casing.
            if not tok.isupper() or len(tok) == 1:
                if tok[0].isupper() and seen_word:
                    cap_mid[low] += 1
                elif tok[0].islower():
                    lower_any[low] += 1
            seen_word = True
            unigrams[low] += 1
            bigrams[(prev, low)] += 1
            prev = low
        bigrams[(prev, "</s>")] += 1

    dictionary = {w.lower() for w in words.words() if w.isalpha()}
    vocab = {}
    for w, c in unigrams.items():
        if w in ("<s>",):
            continue
        if c >= MIN_VOCAB_COUNT_UNLISTED or w in dictionary:
            vocab[w] = c

    # Corpus cleaning: newswire text contains its own typos ("recieve",
    # "goverment").  A rare word that is one edit away from a far more frequent
    # dictionary word is treated as a typo and removed from the vocabulary.
    removed = []
    for w, c in list(vocab.items()):
        if w in dictionary or c > 10:
            continue
        ratio = 8 if c <= 5 else 30
        best = max((vocab.get(n, 0) for n in edits1(w) if n in dictionary), default=0)
        if best >= ratio * c and best >= 20:
            removed.append(w)
    # Obsolete dictionary head-words that are today only seen as misspellings.
    removed += [w for w in MANUAL_BLOCKLIST if w in vocab]
    for w in removed:
        del vocab[w]
    dictionary -= set(removed)

    proper = set()
    for w, c in cap_mid.items():
        if c >= 2 and c >= 4 * lower_any.get(w, 0) and w not in dictionary:
            proper.add(w)
    for n in names.words():
        low = n.lower()
        if lower_any.get(low, 0) == 0:
            proper.add(low)

    os.makedirs(OUT, exist_ok=True)
    with gzip.open(os.path.join(OUT, "unigrams.tsv.gz"), "wt", encoding="utf-8") as f:
        f.write(f"<s>\t{unigrams['<s>']}\n")
        for w, c in sorted(vocab.items(), key=lambda kv: -kv[1]):
            f.write(f"{w}\t{c}\n")
    kept = 0
    with gzip.open(os.path.join(OUT, "bigrams.tsv.gz"), "wt", encoding="utf-8") as f:
        for (a, b), c in bigrams.items():
            if c >= MIN_BIGRAM_COUNT and (a in vocab or a == "<s>") and (b in vocab or b == "</s>"):
                f.write(f"{a}\t{b}\t{c}\n")
                kept += 1
    with gzip.open(os.path.join(OUT, "dictionary_extra.txt.gz"), "wt", encoding="utf-8") as f:
        # Dictionary head-words that never occur in the corpus (count 0).
        for w in sorted(dictionary - set(vocab)):
            f.write(w + "\n")
    with gzip.open(os.path.join(OUT, "proper_nouns.txt.gz"), "wt", encoding="utf-8") as f:
        for w in sorted(proper):
            f.write(w + "\n")

    print(f"removed {len(removed)} probable corpus typos, e.g. {sorted(removed)[:12]}")
    print(f"tokens={sum(unigrams.values()):,} vocab={len(vocab):,} "
          f"bigrams={kept:,} dictionary_extra={len(dictionary - set(vocab)):,} proper={len(proper):,}")


if __name__ == "__main__":
    sys.exit(main())

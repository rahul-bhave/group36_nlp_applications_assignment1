"""All tunable parameters of the ranking and decision model, in one place.

The default values were selected by grid search on data/english_dev.csv
(scripts/tune_weights.py); the held-out test set was never used for tuning.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict


@dataclass
class Config:
    # ---- candidate generation -------------------------------------------
    max_edit_distance: int = 2        # Damerau-Levenshtein radius searched
    max_phonetic_distance: int = 3    # extra radius for same-sounding words
    max_candidates: int = 6           # candidates returned to the UI

    # ---- ranking: score = channel + w_context * context -----------------
    w_edit: float = 5.0               # cost per unit of weighted edit distance
    w_phonetic: float = 3.0           # bonus when candidate sounds like the typo
    w_first_letter: float = 1.0       # penalty when the first letter differs
    w_context: float = 1.5            # weight of the context log-probability
    bigram_lambda: float = 0.8        # interpolation weight bigram vs unigram

    # ---- decision thresholds (non-word errors) ---------------------------
    auto_confidence: float = 0.60     # posterior of top candidate to auto-apply
    min_confidence: float = 0.25      # below this the original word is retained
    sentence_start_confidence: float = 0.90  # capitalised first word may be a name

    # ---- decision thresholds (real-word errors) --------------------------
    rw_prior_confusion: float = 2.0   # log-odds that a typed confusion-set word is intended
    rw_prior_edit: float = 5.0        # same, for any other 1-edit neighbour
    rw_prior_rare: float = 1.0        # same, when the typed word never occurs in the corpus
    rw_flag_margin: float = 1.0       # margin (after prior) needed to flag
    rw_auto_margin: float = 3.0       # margin needed to auto-apply
    rw_min_evidence: int = 2          # bigram count supporting the candidate
    rw_min_candidate_count: int = 20  # unigram count of a 1-edit neighbour

    def to_dict(self) -> dict:
        return asdict(self)

"""The proposed context-aware spell checker.

Pipeline for every sentence
---------------------------
1. Tokenise (offsets preserved) and split into sentences.
2. Protect tokens that must not be touched: numbers, URLs, e-mails,
   abbreviations, mixed-case identifiers, proper nouns, domain terms.
3. NON-WORD pass: every remaining out-of-vocabulary word gets candidates from
   the edit-distance + phonetic generator; candidates are ranked by
        score = channel(typo -> cand) + w_context * context(cand)
   and compete against a "null hypothesis" that the word is simply new.
4. REAL-WORD pass: every in-vocabulary word is compared with its confusion-set
   partners and frequent 1-edit neighbours; it is only flagged when the context
   prefers an alternative by more than a prior that favours what was typed.
5. Decision: auto-apply / suggest only / retain original, by confidence.
"""
from __future__ import annotations

import math

from .candidates import CandidateGenerator, edits1
from .config import Config
from .context import NGramScorer
from .lexicon import Lexicon
from .tokenizer import Token, tokenize

UNK = "<unk>"


def match_case(original: str, replacement: str) -> str:
    if original.isupper() and len(original) > 1:
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


class SpellChecker:
    def __init__(self, config: Config | None = None, lexicon: Lexicon | None = None,
                 multilingual: bool = False):
        self.cfg = config or Config()
        self.lex = lexicon or Lexicon()
        self.gen = CandidateGenerator(self.lex, self.cfg.max_edit_distance, self.cfg.max_phonetic_distance)
        self.scorer = NGramScorer(self.lex, self.cfg.bigram_lambda)
        self.mode = self.scorer.name      # "ngram"; used to label result files
        self.warning = None
        self.multilingual = multilingual
        self.ml = None
        if multilingual:
            from .multilingual import HindiSupport
            self.ml = HindiSupport(self.lex)

    # ------------------------------------------------------------------ #
    # Step 2: protection rules
    # ------------------------------------------------------------------ #
    def _protection(self, tok: Token, caps_sentence: bool) -> str | None:
        """Return a reason if this out-of-vocabulary token must be left alone."""
        text = tok.text
        if len(text) == 1:
            return "single letter"
        if text.isupper() and len(text) <= 6 and not caps_sentence:
            return "abbreviation (all capitals)"
        if any(ch.isupper() for ch in text[1:]) and not text.isupper():
            return "mixed-case identifier or brand name"
        if text[0].isupper() and not tok.sent_start and not caps_sentence:
            return "proper noun (capitalised inside a sentence)"
        return None

    # ------------------------------------------------------------------ #
    def check(self, text: str) -> dict:
        tokens = tokenize(text, unicode_aware=self.multilingual)
        langs = self.ml.tag(tokens) if self.ml else [None] * len(tokens)

        issues: list[dict] = []
        protected: list[dict] = []
        # Sentences are lists of indices of word tokens.
        sentences: list[list[int]] = []
        for i, t in enumerate(tokens):
            if t.kind == "other":
                continue
            if t.sent_start or not sentences:
                sentences.append([])
            sentences[-1].append(i)

        for sent in sentences:
            self._check_sentence(tokens, langs, sent, issues, protected)

        issues.sort(key=lambda d: d["start"])
        for n, issue in enumerate(issues):
            issue["id"] = n
        corrected = self.apply(text, issues)
        return {"original": text, "corrected": corrected, "issues": issues,
                "protected": protected, "mode": self.mode,
                "multilingual": self.multilingual, "warning": self.warning}

    @staticmethod
    def apply(text: str, issues: list[dict], only_auto: bool = True) -> str:
        """Apply the recommended corrections (auto decisions) to ``text``."""
        out, pos = [], 0
        for issue in sorted(issues, key=lambda d: d["start"]):
            if issue["suggestion"] is None or (only_auto and issue["decision"] != "auto"):
                continue
            out.append(text[pos:issue["start"]])
            out.append(issue["suggestion"])
            pos = issue["end"]
        out.append(text[pos:])
        return "".join(out)

    # ------------------------------------------------------------------ #
    def _check_sentence(self, tokens, langs, sent, issues, protected) -> None:
        lex, cfg = self.lex, self.cfg
        word_toks = [tokens[i] for i in sent]
        alpha = [t for t in word_toks if t.kind == "word"]
        caps_sentence = len(alpha) >= 3 and all(t.text.isupper() for t in alpha)

        # status per position: ok | skip | nonword
        status, working = [], []
        for pos, i in enumerate(sent):
            t = tokens[i]
            low = t.text.lower()
            if low in lex.user or any(part in lex.user for part in (low.removesuffix("'s"),)):
                protected.append({"start": t.start, "end": t.end, "word": t.text,
                                  "reason": "in your personal dictionary"})
                status.append("skip"); working.append(low if t.kind == "word" else UNK)
                continue
            if t.kind != "word":
                if t.kind == "deva" and self.ml:
                    issue = self.ml.check_devanagari(t)
                    if issue:
                        issues.append(issue)
                status.append("skip"); working.append(UNK)
                continue
            if langs[i] == "hi":
                protected.append({"start": t.start, "end": t.end, "word": t.text,
                                  "reason": "identified as romanised Hindi (word-level language ID)"})
                status.append("skip"); working.append(UNK)
                continue
            if lex.is_domain(low):
                protected.append({"start": t.start, "end": t.end, "word": t.text,
                                  "reason": "domain-specific term"})
                status.append("skip"); working.append(low)
                continue
            if lex.is_known(low):
                status.append("ok"); working.append(low)
                continue
            reason = self._protection(t, caps_sentence)
            if reason:
                protected.append({"start": t.start, "end": t.end, "word": t.text, "reason": reason})
                status.append("skip"); working.append(UNK)
                continue
            status.append("nonword")
            # Context-free first guess, so neighbours have something to condition on.
            cands = self.gen.generate(low)
            guess = max(cands, key=lambda c: -cfg.w_edit * cands[c]["cost"] + math.log(lex.count(c) + 1),
                        default=UNK)
            working.append(guess)

        # ---- non-word pass (left to right, context updated as we go) -----
        for pos, i in enumerate(sent):
            if status[pos] != "nonword":
                continue
            issue = self._nonword_issue(tokens[i], working, pos)
            issues.append(issue)
            working[pos] = issue["suggestion"].lower() if issue["decision"] == "auto" else working[pos]

        # ---- real-word pass ------------------------------------------------
        for pos, i in enumerate(sent):
            t = tokens[i]
            if status[pos] != "ok" or len(t.text) < 2:
                continue
            if t.text[0].isupper() and not t.sent_start and not caps_sentence:
                continue                       # capitalised mid-sentence: a name
            if t.text.isupper() and not caps_sentence:
                continue
            issue = self._realword_issue(t, working, pos)
            if issue:
                issues.append(issue)
                if issue["decision"] == "auto":
                    working[pos] = issue["suggestion"].lower()

    # ------------------------------------------------------------------ #
    def _nonword_issue(self, tok: Token, working: list[str], pos: int) -> dict:
        cfg, lex = self.cfg, self.lex
        low = tok.text.lower()
        cands = self.gen.generate(low)
        base = {"start": tok.start, "end": tok.end, "word": tok.text, "type": "non-word",
                "context": self._window(working, pos)}
        if not cands:
            return {**base, "decision": "keep", "suggestion": None, "candidates": [],
                    "explanation": f"'{tok.text}' is not in the dictionary, but no known word lies within "
                                   f"{cfg.max_edit_distance} edits or sounds like it. With no evidence for any "
                                   f"correction, the original word is retained."}

        ctx = self.scorer.score_candidates(working, pos, list(cands) + [UNK])
        scored = []
        for c, info in cands.items():
            channel = -cfg.w_edit * info["cost"] + (cfg.w_phonetic if info["sounds_alike"] else 0.0) \
                      - (cfg.w_first_letter if c[0] != low[0] else 0.0)
            scored.append((channel + cfg.w_context * ctx[c], c, channel))
        # Null hypothesis: the writer meant exactly this (unknown) word.
        null_score = -cfg.w_edit * 1.5 + cfg.w_context * ctx[UNK]
        scored.sort(reverse=True)
        top = scored[: cfg.max_candidates]
        z = max(s for s, _, _ in top + [(null_score, "", 0)])
        norm = sum(math.exp(s - z) for s, _, _ in top) + math.exp(null_score - z)

        out = []
        for s, c, channel in top:
            info = cands[c]
            out.append({"word": match_case(tok.text, c), "score": round(s, 3),
                        "confidence": round(math.exp(s - z) / norm, 4),
                        "edit_cost": info["cost"], "edits": info["edits"],
                        "edit_types": info["edit_types"], "sounds_alike": info["sounds_alike"],
                        "source": info["source"], "lexical_score": round(channel, 3),
                        "context_logp": round(ctx[c], 3), "frequency": lex.count(c),
                        "evidence": self.scorer.evidence(working, pos, c)})
        best = out[0]
        conf = best["confidence"]
        if conf >= cfg.auto_confidence:
            decision = "auto"
            # A capitalised sentence-initial unknown word may be a name: be careful.
            if tok.text[0].isupper() and tok.sent_start and conf < cfg.sentence_start_confidence:
                decision = "suggest"
        elif conf >= cfg.min_confidence:
            decision = "suggest"
        else:
            decision = "keep"
        return {**base, "decision": decision, "suggestion": best["word"], "candidates": out,
                "explanation": self._explain_nonword(tok.text, out, decision)}

    # ------------------------------------------------------------------ #
    def _realword_issue(self, tok: Token, working: list[str], pos: int) -> dict | None:
        cfg, lex = self.cfg, self.lex
        low = tok.text.lower()
        confusion = set(lex.confusion.get(low, ()))
        neighbours = set()
        # 1-edit neighbours are only tried for words whose corpus statistics are
        # real (not pseudo-counts given to modern/domain vocabulary).
        # A dictionary head-word never seen in 3.5M tokens of text ("dor", "nife")
        # is far more likely to be a typo, so it gets a weaker prior.
        rare = lex.count(low) == 0
        if (len(low) >= 4 or (rare and len(low) >= 3)) and low not in lex.pseudo:
            neighbours = {n for n in edits1(low)
                          if lex.count(n) >= cfg.rw_min_candidate_count and n not in confusion}
        cand_list = [c for c in confusion | neighbours if c in lex.unigrams]
        if not cand_list:
            return None
        ctx = self.scorer.score_candidates(working, pos, cand_list + [low])
        own_ev = self.scorer.evidence(working, pos, low)
        scored = []
        for c in cand_list:
            prior = cfg.rw_prior_confusion if c in confusion else \
                (cfg.rw_prior_rare if rare else cfg.rw_prior_edit)
            margin = cfg.w_context * (ctx[c] - ctx[low]) - prior
            ev = self.scorer.evidence(working, pos, c)
            if margin >= cfg.rw_flag_margin and ev["support"] >= cfg.rw_min_evidence \
                    and ev["support"] > own_ev["support"]:
                scored.append((margin, c, ev))
        if not scored:
            return None
        scored.sort(key=lambda x: -x[0])
        z = sum(math.exp(min(m, 30)) for m, _, _ in scored) + 1.0   # "+1" = keep original
        out = []
        for margin, c, ev in scored[: cfg.max_candidates]:
            info = self.gen.generate(low).get(c)
            if info is None:
                from .distance import edit_types, weighted_damerau
                from .phonetic import sounds_like
                cost, ops = weighted_damerau(low, c)
                info = {"cost": cost, "edits": list(ops), "edit_types": edit_types(ops),
                        "sounds_alike": sounds_like(low, c), "source": "confusion set"}
            out.append({"word": match_case(tok.text, c), "score": round(margin, 3),
                        "confidence": round(math.exp(min(margin, 30)) / z, 4),
                        "edit_cost": info["cost"], "edits": info["edits"],
                        "edit_types": info["edit_types"], "sounds_alike": info["sounds_alike"],
                        "source": "confusion set" if c in confusion else "edit distance 1",
                        "lexical_score": 0.0, "context_logp": round(ctx[c], 3),
                        "frequency": lex.count(c), "evidence": ev})
        best = out[0]
        decision = "auto" if best["score"] >= cfg.rw_auto_margin else "suggest"
        return {"start": tok.start, "end": tok.end, "word": tok.text, "type": "real-word",
                "context": self._window(working, pos), "decision": decision,
                "suggestion": best["word"], "candidates": out,
                "explanation": self._explain_realword(tok.text, best, own_ev, ctx[low], decision)}

    # ------------------------------------------------------------------ #
    @staticmethod
    def _window(working: list[str], pos: int) -> dict:
        return {"prev": working[pos - 1] if pos > 0 else None,
                "next": working[pos + 1] if pos + 1 < len(working) else None}

    def _evidence_text(self, ev: dict) -> str:
        parts = []
        if ev["left"]:
            parts.append(f"“{ev['left_text']}” occurs {ev['left']}×")
        if ev["right"]:
            parts.append(f"“{ev['right_text']}” occurs {ev['right']}×")
        if not parts:
            return "neither neighbouring word pair was seen in the reference corpus, so only word frequency supports it"
        return " and ".join(parts) + " in the reference corpus"

    def _explain_nonword(self, word: str, cands: list[dict], decision: str) -> str:
        best = cands[0]
        edits = "; ".join(best["edits"]) or "same letters"
        kinds = ", ".join(dict.fromkeys(best["edit_types"]))
        text = (f"'{word}' is not in the dictionary. '{best['word']}' is the top-ranked candidate: "
                f"it is {len(best['edits'])} edit(s) away ({edits} – {kinds})"
                f"{', sounds the same' if best['sounds_alike'] else ''}, and {self._evidence_text(best['evidence'])}. "
                f"Confidence {best['confidence']:.0%}")
        if len(cands) > 1:
            text += f" (next: '{cands[1]['word']}' {cands[1]['confidence']:.0%})"
        text += ". "
        if decision == "auto":
            text += "Applied automatically; reject to keep your word."
        elif decision == "suggest":
            text += "Confidence is below the auto-correct threshold, so your word is kept until you choose."
        else:
            text += "Evidence is too weak, so the original word is retained."
        return text

    def _explain_realword(self, word: str, best: dict, own_ev: dict, own_logp: float, decision: str) -> str:
        own = (f"“{own_ev['left_text']}” occurs {own_ev['left']}× and "
               f"“{own_ev['right_text']}” {own_ev['right']}×")
        text = (f"'{word}' is a valid word, but it is unusual in this context: {own}. "
                f"'{best['word']}' ({best['source']}) fits better: {self._evidence_text(best['evidence'])}. "
                f"After allowing for the prior that a typed word is usually intended, the context still "
                f"favours '{best['word']}' by {best['score']:.1f} log-units. ")
        text += ("Applied automatically; reject to keep your word." if decision == "auto"
                 else "Shown as a suggestion only; your word is kept until you choose.")
        return text

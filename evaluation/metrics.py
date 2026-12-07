"""Token-level evaluation metrics shared by all evaluation scripts.

Every sentence is tokenised; the input and the expected text must contain the
same number of word tokens, so each input token i has a gold token i.

Definitions (counted over all word tokens of the dataset)
---------------------------------------------------------
gold error      : input token != expected token
detected        : the checker flagged the token (any decision: auto, suggest, keep)
TP / FP / FN    : flagged & gold error / flagged & not a gold error / gold error & not flagged
precision       : TP / (TP + FP)
recall          : TP / (TP + FN)
F1              : 2 * precision * recall / (precision + recall)
correction accuracy     : gold errors whose token in the FINAL OUTPUT TEXT equals the
                          expected token / all gold errors  (end-to-end, auto-applied)
top-1 suggestion acc.   : gold errors whose top-ranked suggestion equals the expected
                          token (even if only suggested) / all gold errors
false correction rate   : originally-correct tokens that the checker CHANGED in the
                          output text / all originally-correct tokens
sentence accuracy       : sentences whose output text equals the expected text exactly
"""
from __future__ import annotations

import csv
from collections import Counter, defaultdict

from spellcheck.tokenizer import tokenize


def load_dataset(path: str) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def word_tokens(text: str, unicode_aware: bool = False):
    return [t for t in tokenize(text, unicode_aware) if t.kind != "other"]


def evaluate_sentence(row: dict, result: dict, unicode_aware: bool = False) -> dict:
    src = word_tokens(row["input"], unicode_aware)
    gold = word_tokens(row["expected"], unicode_aware)
    if len(src) != len(gold):
        raise ValueError(f"{row['id']}: input and expected differ in token count")
    by_start = {i["start"]: i for i in result["issues"]}
    c = Counter()
    details = []
    for s, g in zip(src, gold):
        # A checker working with a different tokenizer may flag a fragment
        # inside this token; any issue overlapping the token counts.
        hits = [i for i in result["issues"] if i["start"] < s.end and i["end"] > s.start]
        issue = by_start.get(s.start) or (hits[0] if hits else None)
        flagged = issue is not None
        clean = bool(issue) and issue["start"] == s.start and issue["end"] == s.end
        top = issue["suggestion"] if clean else None
        # Token as it appears in the output text: apply every auto-applied
        # correction that falls inside this token's span (a checker with a
        # weaker tokenizer may rewrite only a fragment of the word).
        final, pos = "", s.start
        for i in sorted(hits, key=lambda d: d["start"]):
            if i["decision"] == "auto" and i["suggestion"]:
                final += row["input"][pos:i["start"]] + i["suggestion"]
                pos = i["end"]
        final += row["input"][pos:s.end]
        is_error = s.text != g.text
        c["tokens"] += 1
        if is_error:
            c["gold_errors"] += 1
            c["tp" if flagged else "fn"] += 1
            c["corrected"] += final == g.text
            c["top1"] += top == g.text
        else:
            c["correct_tokens"] += 1
            c["fp"] += flagged
            c["false_corrections"] += final != s.text
        if is_error or flagged:
            details.append({"token": s.text, "expected": g.text, "flagged": flagged,
                            "decision": issue["decision"] if issue else "",
                            "top_suggestion": (issue["suggestion"] or "") if issue else "",
                            "final": final, "type": issue["type"] if issue else "",
                            "outcome": _outcome(is_error, flagged, final, g.text, s.text, top)})
    c["sentences"] += 1
    c["exact"] += result["corrected"] == row["expected"]
    return {"counts": c, "details": details}


def _outcome(is_error, flagged, final, gold, src, top) -> str:
    if is_error:
        if final == gold:
            return "corrected"
        if not flagged:
            return "missed"
        if top == gold:
            return "detected, right suggestion not auto-applied"
        return "wrong correction" if final != src else "detected, wrong suggestion"
    return "false correction" if final != src else "false flag (text unchanged)"


def summarise(c: Counter) -> dict:
    tp, fp, fn = c["tp"], c["fp"], c["fn"]
    p = tp / (tp + fp) if tp + fp else (1.0 if not c["gold_errors"] else 0.0)
    r = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    ge, ct = c["gold_errors"], c["correct_tokens"]
    return {"sentences": c["sentences"], "tokens": c["tokens"], "gold_errors": ge,
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "correction_accuracy": round(c["corrected"] / ge, 4) if ge else None,
            "top1_suggestion_accuracy": round(c["top1"] / ge, 4) if ge else None,
            "false_corrections": c["false_corrections"],
            "false_correction_rate": round(c["false_corrections"] / ct, 4) if ct else 0.0,
            "sentence_accuracy": round(c["exact"] / c["sentences"], 4) if c["sentences"] else 0.0}


def run(checker, rows: list[dict], unicode_aware: bool = False) -> dict:
    total, per_cat, per_sentence = Counter(), defaultdict(Counter), []
    for row in rows:
        result = checker.check(row["input"])
        ev = evaluate_sentence(row, result, unicode_aware)
        total += ev["counts"]
        per_cat[row["category"]] += ev["counts"]
        per_sentence.append({"id": row["id"], "category": row["category"], "input": row["input"],
                             "expected": row["expected"], "output": result["corrected"],
                             "exact": result["corrected"] == row["expected"], "details": ev["details"]})
    return {"overall": summarise(total),
            "by_category": {k: summarise(v) for k, v in per_cat.items()},
            "sentences": per_sentence}

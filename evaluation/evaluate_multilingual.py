"""Task B.1 - run the Hindi / code-mixed dataset before and after the enhancement.

"Before" is the unmodified Task A checker.  "After" switches on the lightweight
multilingual enhancement (spellcheck/multilingual.py).  Gold tokens are always
defined by the script-aware tokenizer, so both runs are scored on the same
tokens.  The script also re-runs the English test set with the enhancement on,
to check that English behaviour is not harmed.

Usage:  python -m evaluation.evaluate_multilingual
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re

from evaluation.metrics import load_dataset, run
from spellcheck import Config, SpellChecker
from spellcheck.multilingual import HindiSupport

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["precision", "recall", "f1", "correction_accuracy", "top1_suggestion_accuracy",
           "false_correction_rate", "sentence_accuracy"]
DEVA = re.compile(r"[ऀ-ॿ]")


def cause(detail: dict, ml: HindiSupport, lex) -> str:
    """Rule-based first guess at the pipeline stage responsible for a failure."""
    tok, outcome = detail["token"], detail["outcome"]
    if outcome == "corrected":
        return ""
    if DEVA.search(tok):
        if detail["expected"] != tok:
            return "vocabulary limitation (no Hindi dictionary) / candidate generation (Latin alphabet only)"
        return "tokenization (word split at combining marks) + vocabulary limitation"
    low = tok.lower()
    if detail["expected"] == tok:                       # a correct word was flagged or changed
        hindi = ml._is_roman_hindi(low)
        if hindi and lex.is_known(low):
            return "language identification (word valid in both languages) + contextual representation"
        if hindi or outcome.startswith("false"):
            base = "language identification + vocabulary limitation (romanised Hindi not in dictionary)"
            if outcome == "false correction":
                base += " + candidate ranking (an English neighbour outranked 'keep')"
            return base
    if outcome == "missed":
        return "language identification (English typo treated as Hindi) or detection"
    return "contextual representation (Hindi neighbours give no n-gram evidence) / candidate ranking"


def show(title, before, after):
    print(title)
    print(f"{'metric':<28}{'before':>10}{'after':>10}")
    for m in METRICS:
        b, a = before[m], after[m]
        print(f"{m:<28}{'-' if b is None else format(b, '.3f'):>10}{'-' if a is None else format(a, '.3f'):>10}")
    print(f"{'TP / FP / FN':<28}{'%d/%d/%d' % (before['tp'], before['fp'], before['fn']):>10}"
          f"{'%d/%d/%d' % (after['tp'], after['fp'], after['fn']):>10}")
    print(f"{'false corrections':<28}{before['false_corrections']:>10}{after['false_corrections']:>10}\n")


def main() -> None:
    argparse.ArgumentParser(description="Task B.1 before/after evaluation").parse_args()

    rows = load_dataset(os.path.join(ROOT, "data", "multilingual_test.csv"))
    before = SpellChecker(Config())
    after = SpellChecker(Config(), lexicon=before.lex, multilingual=True)
    res_b = run(before, rows, unicode_aware=True)
    res_a = run(after, rows, unicode_aware=True)
    show(f"MULTILINGUAL DATASET ({len(rows)} sentences, context model: {before.mode})",
         res_b["overall"], res_a["overall"])
    for cat in res_b["by_category"]:
        show(f"category: {cat}", res_b["by_category"][cat], res_a["by_category"][cat])

    eng = load_dataset(os.path.join(ROOT, "data", "english_test.csv"))
    eng_b = run(before, eng)
    eng_a = run(after, eng, unicode_aware=True)
    show("ENGLISH TEST SET - regression check (enhancement off vs on)", eng_b["overall"], eng_a["overall"])
    changed = [(x["id"], x["output"], y["output"]) for x, y in zip(eng_b["sentences"], eng_a["sentences"])
               if x["output"] != y["output"] or len(x["details"]) != len(y["details"])]
    print("English sentences whose result changed with the enhancement on:", changed or "none")

    # Probe: English-only sentences whose typo happens to be a valid romanised
    # Hindi word ("kar" for "car").  Measures the cost of protecting Hindi words.
    probe = load_dataset(os.path.join(ROOT, "data", "english_collision_probe.csv"))
    probe_b = run(before, probe)
    probe_a = run(after, probe, unicode_aware=True)
    show("COLLISION PROBE - English typos that are valid romanised Hindi words (enhancement off vs on)",
         probe_b["overall"], probe_a["overall"])
    for x, y in zip(probe_b["sentences"], probe_a["sentences"]):
        print(f"  {x['id']} {x['input']}\n      off: {x['output']}\n      on : {y['output']}")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    tag = before.mode
    with open(os.path.join(ROOT, "results", f"multilingual_{tag}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"context_model": tag,
                   "multilingual": {"before": {"overall": res_b["overall"], "by_category": res_b["by_category"]},
                                    "after": {"overall": res_a["overall"], "by_category": res_a["by_category"]}},
                   "english_regression": {"enhancement_off": eng_b["overall"], "enhancement_on": eng_a["overall"],
                                          "changed_sentences": changed},
                   "collision_probe": {"enhancement_off": probe_b["overall"], "enhancement_on": probe_a["overall"],
                                       "sentences": [{"id": x["id"], "input": x["input"], "expected": x["expected"],
                                                      "off": x["output"], "on": y["output"]}
                                                     for x, y in zip(probe_b["sentences"], probe_a["sentences"])]}}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(ROOT, "results", f"multilingual_{tag}_predictions.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "input", "expected", "before_output", "before_exact", "after_output", "after_exact"])
        for b, a in zip(res_b["sentences"], res_a["sentences"]):
            w.writerow([b["id"], b["category"], b["input"], b["expected"], b["output"], b["exact"], a["output"], a["exact"]])
    with open(os.path.join(ROOT, "results", f"multilingual_{tag}_failures.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run", "id", "category", "token", "expected", "decision", "top_suggestion", "final", "outcome", "likely_cause"])
        for name, res in (("before", res_b), ("after", res_a)):
            for s in res["sentences"]:
                for d in s["details"]:
                    if d["outcome"] != "corrected":
                        w.writerow([name, s["id"], s["category"], d["token"], d["expected"], d["decision"],
                                    d["top_suggestion"], d["final"], d["outcome"], cause(d, after.ml, before.lex)])
    for name, res in (("BEFORE", res_b), ("AFTER", res_a)):
        print(f"\n{name}: token-level failures")
        for s in res["sentences"]:
            for d in s["details"]:
                if d["outcome"] != "corrected":
                    print(f"  {s['id']} {d['token']!r} -> final {d['final']!r} (top {d['top_suggestion']!r}, "
                          f"{d['decision'] or '-'}) : {d['outcome']}")


if __name__ == "__main__":
    main()

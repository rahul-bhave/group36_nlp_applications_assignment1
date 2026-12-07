"""Task A.4 - compare the proposed checker with the dictionary/edit-distance baseline.

Usage:
    python -m evaluation.evaluate_english
    python -m evaluation.evaluate_english --data data/english_dev.csv

Writes results/english_ngram_metrics.json, results/english_ngram_predictions.csv
and prints a summary table.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

from evaluation.metrics import load_dataset, run
from spellcheck import BaselineChecker, Config, SpellChecker

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS = ["precision", "recall", "f1", "correction_accuracy", "top1_suggestion_accuracy",
           "false_correction_rate", "sentence_accuracy"]


def table(title: str, base: dict, prop: dict) -> str:
    lines = [title, f"{'metric':<28}{'baseline':>12}{'proposed':>12}"]
    for m in METRICS:
        b, p = base.get(m), prop.get(m)
        lines.append(f"{m:<28}{'-' if b is None else format(b, '.3f'):>12}{'-' if p is None else format(p, '.3f'):>12}")
    lines.append(f"{'TP / FP / FN':<28}{'%d / %d / %d' % (base['tp'], base['fp'], base['fn']):>12}"
                 f"{'%d / %d / %d' % (prop['tp'], prop['fp'], prop['fn']):>12}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data", "english_test.csv"))
    ap.add_argument("--tag", default=None, help="suffix for the result files")
    ap.add_argument("--multilingual", action="store_true",
                    help="run the proposed checker with the Task B enhancement switched on")
    args = ap.parse_args()

    rows = load_dataset(args.data)
    proposed = SpellChecker(Config(), multilingual=args.multilingual)
    baseline = BaselineChecker(proposed.lex)
    res_b = run(baseline, rows)
    res_p = run(proposed, rows, unicode_aware=args.multilingual)

    tag = args.tag or (proposed.mode + ("_multilingual" if args.multilingual else ""))
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", f"english_{tag}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"dataset": os.path.basename(args.data), "context_model": proposed.mode,
                   "config": proposed.cfg.to_dict(),
                   "baseline": {"overall": res_b["overall"], "by_category": res_b["by_category"]},
                   "proposed": {"overall": res_p["overall"], "by_category": res_p["by_category"]}}, f, indent=2)
    with open(os.path.join(ROOT, "results", f"english_{tag}_predictions.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "input", "expected", "baseline_output", "baseline_exact",
                    "proposed_output", "proposed_exact", "proposed_token_outcomes"])
        for sb, sp in zip(res_b["sentences"], res_p["sentences"]):
            notes = "; ".join(f"{d['token']}->{d['final']} [{d['outcome']}]" for d in sp["details"])
            w.writerow([sp["id"], sp["category"], sp["input"], sp["expected"], sb["output"], sb["exact"],
                        sp["output"], sp["exact"], notes])

    print(table(f"OVERALL ({len(rows)} sentences, context model: {proposed.mode})",
                res_b["overall"], res_p["overall"]))
    for cat in res_p["by_category"]:
        print()
        print(table(f"category: {cat}", res_b["by_category"][cat], res_p["by_category"][cat]))
    print("\nSentences the proposed checker did not get exactly right:")
    for s in res_p["sentences"]:
        if not s["exact"]:
            print(f"  {s['id']} [{s['category']}] {s['input']}\n      -> {s['output']}")
            for d in s["details"]:
                print(f"         {d['token']!r}: expected {d['expected']!r}, top suggestion "
                      f"{d['top_suggestion']!r}, decision {d['decision'] or '-'} => {d['outcome']}")


if __name__ == "__main__":
    main()

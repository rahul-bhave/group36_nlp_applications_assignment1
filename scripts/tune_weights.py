"""Select ranking weights and decision thresholds on the DEVELOPMENT set.

A staged grid search (lexical weights -> real-word priors -> decision
thresholds) maximises

    objective = F1 + correction_accuracy - 5 * false_correction_rate

on data/english_dev.csv.  The false-correction term is weighted heavily because
changing a correct word is worse than missing an error.  The held-out test set
(data/english_test.csv) is never read here.

Usage:  python scripts/tune_weights.py
"""
from __future__ import annotations

import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from evaluation.metrics import load_dataset, run  # noqa: E402
from spellcheck import Config, SpellChecker        # noqa: E402

STAGES = [
    ("ranking weights", {"w_edit": [2.0, 3.0, 4.0, 5.0], "w_phonetic": [0.0, 1.5, 3.0],
                         "w_context": [0.5, 1.0, 1.5]}),
    ("real-word priors", {"rw_prior_confusion": [1.0, 2.0, 3.0], "rw_prior_edit": [5.0, 7.0, 9.0],
                          "rw_prior_rare": [0.0, 1.0, 3.0]}),
    ("decision thresholds", {"auto_confidence": [0.5, 0.6, 0.75, 0.9], "rw_auto_margin": [1.0, 2.0, 3.0],
                             "rw_flag_margin": [0.5, 1.0, 2.0]}),
]


def objective(m: dict) -> float:
    return m["f1"] + m["correction_accuracy"] - 5 * m["false_correction_rate"]


def main() -> None:
    rows = load_dataset(os.path.join(ROOT, "data", "english_dev.csv"))
    checker = SpellChecker(Config())
    best = Config().to_dict()
    log = []
    for name, grid in STAGES:
        keys = list(grid)
        results = []
        for values in itertools.product(*grid.values()):
            trial = dict(best, **dict(zip(keys, values)))
            checker.cfg = Config(**trial)
            m = run(checker, rows)["overall"]
            results.append((objective(m), trial, m))
        # Ties are broken in favour of the current (default) setting.
        results.sort(key=lambda r: (-r[0], sum(r[1][k] != best[k] for k in keys)))
        score, best, m = results[0]
        print(f"[{name}] best objective={score:.4f}  " + ", ".join(f"{k}={best[k]}" for k in keys))
        print(f"    F1={m['f1']} correction_acc={m['correction_accuracy']} FCR={m['false_correction_rate']}")
        log.append({"stage": name, "grid": grid, "chosen": {k: best[k] for k in keys},
                    "objective": round(score, 4), "dev_metrics": m,
                    "trials": [{"params": {k: t[k] for k in keys}, "objective": round(s, 4),
                                "f1": mm["f1"], "correction_accuracy": mm["correction_accuracy"],
                                "false_correction_rate": mm["false_correction_rate"]}
                               for s, t, mm in results]})
    out = os.path.join(ROOT, "results", f"tuning_log_{checker.mode}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"final_config": best, "stages": log}, f, indent=2)
    print("final config:", json.dumps(best))
    print("written:", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()

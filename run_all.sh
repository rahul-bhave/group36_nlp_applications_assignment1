#!/usr/bin/env bash
# Reproduce every number in the report.  Usage: bash run_all.sh
set -euo pipefail
python -m unittest discover -s tests
python scripts/tune_weights.py                                          | tee results/tuning_ngram.txt
python -m evaluation.evaluate_english --data data/english_dev.csv --tag dev_ngram | tee results/english_dev_ngram.txt
python -m evaluation.evaluate_english                                   | tee results/english_test_ngram.txt
python -m evaluation.evaluate_multilingual                              | tee results/multilingual_ngram.txt

# Context-Aware Spell Checker

NLP Applications – Assignment 1. A Flask web application that detects non-word and
real-word spelling errors, generates correction candidates (edit distance + phonetic
similarity), ranks them with a combined lexical + contextual score, and explains each
recommendation. Task B adds a lightweight Hindi / code-mixed enhancement.

## 1. Run it in the virtual lab

Requires Python 3.9 or newer. The application needs **no internet and no model download**:
the language model is shipped in `data/lm/`.

```bash
cd group36_nlp_applications_assignment1
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py                         # http://127.0.0.1:5000
```

Use `python -m pip` (not bare `pip`) so packages go into the interpreter that runs the app.
If port 5000 is busy: `PORT=5050 python app.py` (Windows PowerShell: `$env:PORT=5050; python app.py`).

The terminal prints the original and corrected text for every check, and again when
**Confirm final text** is pressed in the browser.

**Personal dictionary.** Type a word in the *Personal dictionary* box (or press *Add "word" to
dictionary* on a flagged word) and it is never flagged or changed again. Words are saved in
`data/user_dictionary.txt`; delete that file to reset. The evaluation scripts ignore this file,
so the reported figures do not depend on it.

## 2. Reproduce the evaluation

```bash
bash run_all.sh            # writes everything to results/
```

Individual steps:

| Command | What it does |
|---|---|
| `python -m unittest discover -s tests -v` | smoke tests |
| `python scripts/tune_weights.py` | grid search of ranking weights on the dev set |
| `python -m evaluation.evaluate_english` | baseline vs proposed on the 37-sentence test set |
| `python -m evaluation.evaluate_multilingual` | Hindi dataset before/after enhancement + English regression + collision probe |
| `python scripts/build_language_model.py` | rebuild `data/lm/` from NLTK corpora (needs internet once) |

## 3. Layout

```
app.py                     Flask backend (/, /api/check, /api/final, /api/dictionary, /api/status)
templates/index.html       front end (HTML)
static/app.js, style.css   front end (JavaScript, CSS)
spellcheck/
  tokenizer.py             offset-preserving tokenizer (basic and script-aware)
  lexicon.py               vocabulary, n-gram counts, protected word lists
  distance.py              Levenshtein and weighted Damerau-Levenshtein with edit script
  phonetic.py              Soundex + consonant-skeleton key
  candidates.py            candidate generation
  context.py               n-gram context scorer
  engine.py                proposed checker: protection, ranking, decisions, explanations
  baseline.py              conventional dictionary + edit-distance checker
  multilingual.py          Task B enhancement (word-level language ID, Devanagari check)
  config.py                all weights and thresholds
data/
  english_dev.csv          28 sentences used only for tuning
  english_test.csv         37 held-out sentences, 6 categories (Task A.4)
  multilingual_test.csv    25 Hindi / code-mixed sentences, 5 categories (Task B.1)
  english_collision_probe.csv  6 English typos that are valid romanised Hindi words
  domain_terms.txt, modern_words.txt, confusion_sets.txt
  hinglish_lexicon.txt, hindi_lexicon.tsv
  lm/                      unigram and bigram counts, dictionary, proper nouns
evaluation/                metrics and evaluation scripts
results/                   metrics (JSON), predictions and failures (CSV), console logs
```

## 4. Screenshots to capture for the submission

1. Terminal: `python app.py` starting in the virtual lab.
2. Browser: text entered, before pressing **Check spelling**.
3. Review panel with highlights; a non-word selected, showing candidates and explanation.
4. A real-word error selected (for example *then → than*).
5. After **Reject** on one word and **Use** on an alternative candidate.
6. Original and corrected text panels, then the terminal after **Confirm final text**.
7. A failure case (for example `He forgot his pasword.` → *sword*).
8. Hindi text with the Task B checkbox off, then on.
9. Terminal output of `bash run_all.sh`.

## 5. Resources used

- NLTK corpora: Brown, Reuters-21578, Project Gutenberg selection, `words`, `names`, `indian` (Hindi).
- Flask. No pretrained model is used.

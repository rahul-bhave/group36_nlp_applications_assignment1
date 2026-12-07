"""Flask backend for the context-aware spell checker.

Run:   python app.py            (then open http://127.0.0.1:5000)
Env:   PORT   port to listen on (default 5000)
"""
from __future__ import annotations

import os

from flask import Flask, jsonify, render_template, request

from spellcheck import BaselineChecker, Config, SpellChecker
from spellcheck.lexicon import Lexicon

app = Flask(__name__)
app.json.ensure_ascii = False

print("Loading dictionary and language model ...", flush=True)
LEXICON = Lexicon(load_user_dictionary=True)
print(f"  vocabulary: {LEXICON.vocab_size:,} words, {sum(len(v) for v in LEXICON.fwd.values()):,} bigrams", flush=True)
_CHECKERS: dict = {}
BASELINE = BaselineChecker(LEXICON)
MAX_CHARS = 5000


def get_checker(multilingual: bool) -> SpellChecker:
    if multilingual not in _CHECKERS:
        _CHECKERS[multilingual] = SpellChecker(Config(), lexicon=LEXICON, multilingual=multilingual)
    return _CHECKERS[multilingual]


def log_block(title: str, original: str, corrected: str, extra: list[str] | None = None) -> None:
    """Print the original and corrected text on the terminal (requirement A.2)."""
    line = "=" * 72
    print(f"\n{line}\n{title}\n{line}", flush=True)
    print(f"ORIGINAL : {original}", flush=True)
    print(f"CORRECTED: {corrected}", flush=True)
    for e in extra or []:
        print(e, flush=True)
    print(line, flush=True)


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/check")
def api_check():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", ""))[:MAX_CHARS]
    multilingual = bool(data.get("multilingual"))
    if not text.strip():
        return jsonify({"error": "Please enter some text."}), 400
    checker = get_checker(multilingual)
    result = checker.check(text)
    result["baseline_corrected"] = BASELINE.check(text)["corrected"]
    lines = []
    for i in result["issues"]:
        lines.append(f"  - {i['word']!r:<16} {i['type']:<10} decision={i['decision']:<8} "
                     f"suggestion={i['suggestion']!r}  candidates="
                     f"{[(c['word'], c['confidence']) for c in i['candidates'][:3]]}")
    for p in result["protected"]:
        lines.append(f"  - {p['word']!r:<16} left unchanged: {p['reason']}")
    log_block(f"SPELL CHECK  (context model: {result['mode']}, multilingual: {multilingual})",
              text, result["corrected"], lines)
    return jsonify(result)


@app.post("/api/final")
def api_final():
    """The browser reports the text after the user accepted / rejected suggestions."""
    data = request.get_json(silent=True) or {}
    original = str(data.get("original", ""))[:MAX_CHARS]
    final = str(data.get("final", ""))[:MAX_CHARS]
    lines = [f"  - {d.get('word')!r}: {d.get('action')}" + (f" -> {d.get('chosen')!r}" if d.get("chosen") else "")
             for d in data.get("decisions", [])[:200]]
    log_block("FINAL TEXT CONFIRMED BY USER", original, final, lines)
    return jsonify({"ok": True})


@app.get("/api/dictionary")
def api_dictionary_list():
    return jsonify({"words": sorted(LEXICON.user)})


@app.post("/api/dictionary")
def api_dictionary_add():
    """Add a word to the personal dictionary; it is then never flagged or changed."""
    word = str((request.get_json(silent=True) or {}).get("word", ""))
    try:
        stored = LEXICON.add_user_word(word)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    print(f"PERSONAL DICTIONARY: added {stored!r} ({len(LEXICON.user)} word(s))", flush=True)
    return jsonify({"added": stored, "words": sorted(LEXICON.user)})


@app.delete("/api/dictionary")
def api_dictionary_remove():
    word = str((request.get_json(silent=True) or {}).get("word", ""))
    LEXICON.remove_user_word(word)
    print(f"PERSONAL DICTIONARY: removed {word.strip().lower()!r}", flush=True)
    return jsonify({"words": sorted(LEXICON.user)})


@app.get("/api/status")
def api_status():
    return jsonify({"context_model": "ngram", "config": Config().to_dict(),
                    "vocabulary": LEXICON.vocab_size})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)

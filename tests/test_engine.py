"""Smoke tests.  Run:  python -m unittest discover -s tests -v"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from spellcheck import BaselineChecker, SpellChecker          # noqa: E402
from spellcheck.distance import edit_types, levenshtein, weighted_damerau  # noqa: E402
from spellcheck.phonetic import sounds_like                    # noqa: E402
from spellcheck.tokenizer import tokenize                      # noqa: E402


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sc = SpellChecker()
        cls.ml = SpellChecker(lexicon=cls.sc.lex, multilingual=True)
        cls.base = BaselineChecker(cls.sc.lex)

    def test_four_edit_types(self):
        cases = {"recieve": "transposition", "tomorow": "deletion", "untill": "insertion", "goverment": "deletion",
                 "wprk": "substitution"}
        targets = {"recieve": "receive", "tomorow": "tomorrow", "untill": "until", "goverment": "government",
                   "wprk": "work"}
        for typo, kind in cases.items():
            cost, ops = weighted_damerau(typo, targets[typo])
            self.assertEqual(len(ops), 1, typo)
            self.assertLessEqual(cost, 1.0)
            self.assertEqual(edit_types(ops), [f"{kind} error"], typo)

    def test_distances_and_phonetics(self):
        self.assertEqual(levenshtein("kitten", "sitting"), 3)
        self.assertTrue(sounds_like("fone", "phone"))

    def test_nonword_correction(self):
        r = self.sc.check("I will recieve the package tomorow.")
        self.assertEqual(r["corrected"], "I will receive the package tomorrow.")

    def test_realword_correction(self):
        r = self.sc.check("He is taller then his brother.")
        self.assertEqual(r["corrected"], "He is taller than his brother.")

    def test_protection(self):
        text = "Rahul Bhave deployed the microservice on Kubernetes for IBM."
        self.assertEqual(self.sc.check(text)["corrected"], text)

    def test_retain_without_evidence(self):
        r = self.sc.check("We ordered from xqzvtrk yesterday.")
        issue = r["issues"][0]
        self.assertEqual(issue["decision"], "keep")
        self.assertIn("xqzvtrk", r["corrected"])

    def test_offsets(self):
        text = "Teh cat."
        for t in tokenize(text):
            self.assertEqual(text[t.start:t.end].replace("’", "'"), t.text)

    def test_devanagari_tokenisation(self):
        self.assertGreater(len([t for t in tokenize("नहीं") if t.kind != "other"]), 0)
        self.assertEqual([t.text for t in tokenize("नहीं", unicode_aware=True)], ["नहीं"])

    def test_hindi_words_protected_when_enhanced(self):
        text = "Mera order abhi tak nahi aaya hai."
        self.assertEqual(self.ml.check(text)["corrected"], text)

    def test_personal_dictionary_protects_word(self):
        from spellcheck.lexicon import Lexicon
        lex = Lexicon()                      # separate copy; nothing is saved to disk
        sc = SpellChecker(lexicon=lex)
        text = "Our vendor zyntrix shipped the order."
        self.assertEqual(len(sc.check(text)["issues"]), 1)
        lex.user.add("zyntrix")
        result = sc.check(text)
        self.assertEqual(result["issues"], [])
        self.assertEqual(result["corrected"], text)
        with self.assertRaises(ValueError):
            lex.add_user_word("two words")

    def test_baseline_has_no_context(self):
        text = "He is taller then his brother."
        self.assertEqual(self.base.check(text)["corrected"], text)


if __name__ == "__main__":
    unittest.main()

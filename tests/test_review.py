from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from src.label_missing import article_excerpt
from src.review import validate_reviews, validate_split


class ReviewTest(unittest.TestCase):
    def test_long_article_samples_beginning_middle_and_end(self):
        body = "A" * 5000 + "MIDDLE_FACT" + "B" * 5000 + "FINAL_FACT"
        excerpt, length = article_excerpt(body)
        self.assertEqual(length, len(body))
        self.assertIn("MIDDLE_FACT", excerpt)
        self.assertIn("FINAL_FACT", excerpt)
        self.assertLessEqual(len(excerpt), 7050)

    def test_review_requires_source_quote_and_complete_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            article = root / "article.md"
            article.write_text("---\ntitle: Test\n---\n\nThe article supports education access.", encoding="utf-8")
            suggestions = root / "suggestions.jsonl"
            reviews = root / "reviews.jsonl"
            vocab = root / "vocab.json"
            suggestions.write_text(json.dumps({"article_id": "a", "relpath": "article.md",
                                               "status": "needs_review", "tags": [{"code": "SDG4.3"}]}), encoding="utf-8")
            vocab.write_text(json.dumps({"targets": [{"code": "4.3"}]}), encoding="utf-8")
            row = {"article_id": "a", "reviewer": "R1", "reviewed_at": "2026-11-29",
                   "reason": "Verified against source", "decision": "accept",
                   "tags": [{"code": "SDG4.3", "evidence_quote": "education access"}]}
            reviews.write_text(json.dumps(row), encoding="utf-8")
            self.assertTrue(validate_reviews(suggestions, reviews, root, vocab)["valid"])
            row["tags"][0]["evidence_quote"] = "invented evidence"
            reviews.write_text(json.dumps(row), encoding="utf-8")
            self.assertFalse(validate_reviews(suggestions, reviews, root, vocab)["valid"])

    def test_split_rejects_reused_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dev = root / "dev.jsonl"
            test = root / "test.jsonl"
            row = {"qid": "q1", "type": "factual", "question": "When?",
                   "reference_answer": "Today", "evidence_article_ids": ["a"]}
            dev.write_text(json.dumps(row), encoding="utf-8")
            test.write_text(json.dumps({**row, "qid": "q2"}), encoding="utf-8")
            self.assertFalse(validate_split(dev, test)["valid"])

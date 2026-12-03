from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.evaluation import evaluate_answers
from src.qa import answer


def hit(article_id: str, text: str) -> dict:
    return {"chunk_id": f"{article_id}:0", "article_id": article_id,
            "title": article_id, "date": "2026-03-01",
            "url": f"https://example.org/{article_id}", "text": text}


def response(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}],
            "usage": {"total_tokens": 10}}


class AnswerTest(unittest.TestCase):
    def test_agent_keeps_new_evidence_and_can_cite_it(self):
        initial = [hit("first", "First article."), hit("second", "Second article.")]
        extra = [hit("third", "The event starts on 14 March."),
                 hit("fourth", "The event ends on 15 March.")]
        replies = [response('{"action":"search","query":"event schedule"}'),
                   response('{"action":"answer"}'),
                   response("The event starts on 14 March [3]."),
                   response('{"supported":true,"unsupported_claims":[],"reason":"The date is in [3]."}')]
        with patch("src.qa.search", side_effect=[initial, extra]) as search_mock, \
             patch("src.qa.deepseek", side_effect=replies) as model_mock:
            result = answer(None, "When does it start?", "lexical", top_k=2)
        self.assertEqual(search_mock.call_count, 2)
        self.assertEqual(model_mock.call_count, 4)
        self.assertEqual([item["article_id"] for item in result["evidence"]],
                         ["first", "second", "third", "fourth"])
        self.assertEqual(result["citations"][0]["article_id"], "third")
        self.assertIn("The event starts on 14 March", model_mock.call_args_list[2].args[0][1]["content"])
        check_input = json.loads(model_mock.call_args_list[3].args[0][1]["content"])
        self.assertEqual(check_input["evidence"][2]["date"], "2026-03-01")
        self.assertEqual(check_input["evidence"][2]["title"], "third")
        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["citation_check"]["status"], "model_supported")
        self.assertEqual(result["usage"]["total_tokens"], 40)

    def test_unsupported_citation_needs_review(self):
        with patch("src.qa.search", return_value=[hit("first", "The event is on 14 March.")]), \
             patch("src.qa.deepseek", side_effect=[
                 response("The event is on 15 March [1]."),
                 response('{"supported":false,"unsupported_claims":["15 March"],"reason":"Date differs."}')]):
            result = answer(None, "When?", "lexical", agent=False)
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["action"], "answered")
        self.assertEqual(result["citation_check"]["status"], "model_unsupported")

    def test_invalid_citation_is_not_accepted(self):
        with patch("src.qa.search", return_value=[hit("first", "The event is on 14 March.")]), \
             patch("src.qa.deepseek", return_value=response("The event is on 14 March [0].")) as model_mock:
            result = answer(None, "When?", "lexical", agent=False)
        self.assertEqual(model_mock.call_count, 1)
        self.assertEqual(result["invalid_citations"], [0])
        self.assertEqual(result["status"], "needs_review")

    def test_verifier_failure_preserves_answer_for_review(self):
        with patch("src.qa.search", return_value=[hit("first", "The event is on 14 March.")]), \
             patch("src.qa.deepseek", side_effect=[
                 response("The event is on 14 March [1]."), RuntimeError("verification unavailable")]):
            result = answer(None, "When?", "lexical", agent=False)
        self.assertIn("14 March", result["answer"])
        self.assertEqual(result["status"], "needs_review")
        self.assertEqual(result["citation_check"]["status"], "unverified")

    def test_answer_evaluation_separates_action_from_citation_check(self):
        with tempfile.TemporaryDirectory() as temp:
            questions = Path(temp) / "questions.jsonl"
            questions.write_text(json.dumps({"qid": "q1", "type": "factual", "question": "When?",
                                             "expected_action": "answered"}) + "\n", encoding="utf-8")
            with patch("src.evaluation.answer", return_value={
                "answer": "14 March [1]", "status": "needs_review", "action": "answered",
                "decisions": ["answer"], "citation_check": {"status": "model_unsupported"},
                "citations": [], "evidence": [], "usage": {}}):
                result = evaluate_answers(None, questions, "lexical", agent=False)
        self.assertEqual(result["action_accuracy_heuristic"], 1)
        self.assertEqual(result["rows"][0]["status"], "needs_review")
        self.assertEqual(result["rows"][0]["citation_check"]["status"], "model_unsupported")


if __name__ == "__main__":
    unittest.main()

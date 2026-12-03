import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.eval_retrieval import (  # noqa: E402
    ndcg_at, passage_metrics, per_type, recall_at, reciprocal_rank, summarize,
)


class MetricTests(unittest.TestCase):
    def test_recall_partial(self):
        self.assertEqual(recall_at(["a", "b", "c"], {"b", "d"}, 2), 0.5)
        self.assertEqual(recall_at(["a", "b"], {"b"}, 5), 1.0)
        self.assertEqual(recall_at(["a"], {"b"}, 5), 0.0)

    def test_recall_without_gold_is_none(self):
        self.assertIsNone(recall_at(["a"], set(), 5))

    def test_reciprocal_rank(self):
        self.assertEqual(reciprocal_rank(["x", "y", "a"], {"a"}, 5), 1 / 3)
        self.assertEqual(reciprocal_rank(["a"], {"a"}, 5), 1.0)
        self.assertEqual(reciprocal_rank(["x"], {"a"}, 5), 0.0)
        self.assertEqual(reciprocal_rank(["a"], {"a"}, 0), 0.0)

    def test_ndcg_single_gold_at_rank_two(self):
        self.assertAlmostEqual(ndcg_at(["x", "a"], {"a"}, 2), 1 / 1.5849625007211563, places=6)

    def test_ndcg_two_gold(self):
        expected = 1.0 / (1.0 + 1 / 1.5849625007211563)
        self.assertAlmostEqual(ndcg_at(["a", "x"], {"a", "b"}, 2), expected, places=6)

    def test_passage_metrics(self):
        self.assertEqual(passage_metrics(["c1", "c2"], {"c2"}, 2), (0.5, 1.0))
        self.assertEqual(passage_metrics(["c1"], {"c2"}, 2), (0.0, 0.0))
        self.assertEqual(passage_metrics([], {"c2"}, 2), (0.0, 0.0))
        self.assertEqual(passage_metrics(["c1"], set(), 2), (None, None))

    def test_summary_ignores_non_answerable(self):
        rows = [
            {"type": "factual", "answerable": True, "recall_at_k": 1.0, "mrr": 1.0,
             "ndcg_at_k": 1.0, "passage_p_at_k": None, "passage_r_at_k": None,
             "latency_ms": 10.0, "error": None},
            {"type": "paraphrase", "answerable": True, "recall_at_k": 0.5, "mrr": 0.5,
             "ndcg_at_k": 0.5, "passage_p_at_k": None, "passage_r_at_k": None,
             "latency_ms": 20.0, "error": None},
            {"type": "unanswerable", "answerable": False, "recall_at_k": None, "mrr": None,
             "ndcg_at_k": None, "passage_p_at_k": None, "passage_r_at_k": None,
             "latency_ms": 30.0, "error": None},
        ]
        summary = summarize(rows, 5)
        self.assertEqual(summary["answerable"], 2)
        self.assertEqual(summary["recall_at_k"], 0.75)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(per_type(rows)["factual"]["recall_at_k"], 1.0)
        self.assertNotIn("unanswerable", [k for k, v in per_type(rows).items() if v["questions"]])

    def test_summary_counts_errors(self):
        rows = [{"type": "factual", "answerable": True, "recall_at_k": None, "mrr": None,
                 "ndcg_at_k": None, "passage_p_at_k": None, "passage_r_at_k": None,
                 "latency_ms": 5.0, "error": "ValueError: boom"}]
        summary = summarize(rows, 5)
        self.assertEqual(summary["errors"], 1)
        self.assertIsNone(summary["recall_at_k"])


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import sqlite3
import unittest
from unittest.mock import patch

import numpy as np

from src.corpus import initialize
from src.retrieval import DenseIndex, search


class StaticEmbedding:
    def query_embed(self, query):
        yield np.array([1.0, 0.0], dtype=np.float32)


class EmptyDense:
    def search(self, query, limit, allowed):
        return []


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        self.con = sqlite3.connect(":memory:")
        self.con.row_factory = sqlite3.Row
        initialize(self.con)

    def tearDown(self):
        self.con.close()

    def add_article(self, article_id: str, chunks: int, label: str | None = None):
        self.con.execute("INSERT INTO articles (id,relpath,title,account,date,url,summary,sdg_state,ocr_state,body_chars,source_sha256) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (article_id, article_id, "校园开放日", "西浦", "2026-01-01",
                          "https://example.org/" + article_id, "", "empty", "", 100, ""))
        if label:
            self.con.execute("INSERT INTO labels VALUES (?,?,?,?)",
                             (article_id, label, "target", ""))
        for ordinal in range(chunks):
            chunk_id = f"{article_id}:{ordinal:03d}"
            self.con.execute("INSERT INTO chunks VALUES (?,?,?,?)",
                             (chunk_id, article_id, ordinal, "校园开放日安排"))
            self.con.execute("INSERT INTO chunk_fts VALUES (?,?,?,?)",
                             ("校园开放日", "校园开放日安排", article_id, chunk_id))
        self.con.commit()

    def test_many_chunks_from_one_article_do_not_hide_other_articles(self):
        self.add_article("a", 100)
        self.add_article("b", 1)
        self.add_article("c", 1)
        hits = search(self.con, "校园开放日", top_k=3)
        self.assertEqual([hit["article_id"] for hit in hits], ["a", "b", "c"])
        hybrid = search(self.con, "校园开放日", mode="hybrid", top_k=3,
                        dense=EmptyDense())
        self.assertEqual([hit["article_id"] for hit in hybrid], ["a", "b", "c"])

    def test_dense_filter_scores_only_allowed_ids(self):
        dense = DenseIndex.__new__(DenseIndex)
        dense.ids = ["a", "b", "c"]
        dense.id_to_index = {item: i for i, item in enumerate(dense.ids)}
        dense.vectors = np.array([[1.0, 0.0], [0.2, 0.98], [0.8, 0.6]], dtype=np.float32)
        dense.model = StaticEmbedding()
        hits = dense.search("query", limit=2, allowed={"b", "c"})
        self.assertEqual([item[0] for item in hits], ["c", "b"])
        self.assertEqual(dense.search("query", allowed={"unknown"}), [])

    def test_dense_rare_filter_uses_same_exact_ranking(self):
        dense = DenseIndex.__new__(DenseIndex)
        dense.ids = [str(i) for i in range(8)]
        dense.id_to_index = {item: i for i, item in enumerate(dense.ids)}
        dense.vectors = np.array([[i / 8, 1 - i / 8] for i in range(8)],
                                 dtype=np.float32)
        dense.model = StaticEmbedding()
        self.assertEqual(dense.search("query", limit=2, allowed={"2"}), [("2", 0.25)])

    def test_post_filter_reports_when_candidate_cap_hides_match(self):
        self.add_article("a", 1)
        self.add_article("b", 1)
        self.add_article("c", 1, "SDG4.7")
        diagnostics = {}
        with patch("src.retrieval.POST_FILTER_MAX_CANDIDATES", 2):
            hits = search(self.con, "校园开放日", top_k=1, label="SDG4.7",
                          filter_strategy="post", diagnostics=diagnostics)
        self.assertEqual(hits, [])
        self.assertTrue(diagnostics["capped"])
        self.assertEqual(diagnostics["candidate_count"], 2)
        self.assertEqual([hit["article_id"] for hit in search(
            self.con, "校园开放日", top_k=1, label="SDG4.7",
            filter_strategy="pre")], ["c"])


if __name__ == "__main__":
    unittest.main()

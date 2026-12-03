from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.corpus import connect, ingest, repair_metadata
from src.evaluation import evaluate
from src.retrieval import search
from src.corpus import read_markdown


class PipelineTest(unittest.TestCase):
    def test_ingest_search_and_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw" / "account"
            derived = root / "derived" / "account"
            raw.mkdir(parents=True)
            derived.mkdir(parents=True)
            filename = "20260301_test.md"
            (raw / filename).write_text(
                "---\ntitle: 校园开放日\ndate: 2026-03-01 10:00\n"
                "url: https://example.org/article\naccount: 西浦\n---\n"
                "# 校园开放日\n\n开放日于2026年3月14日举行。学生可在官网报名。",
                encoding="utf-8")
            (derived / filename).write_text(
                "---\nsummary: 开放日安排\nsdg_tags: []\n---\n# 校园开放日",
                encoding="utf-8")
            db = root / "corpus.db"
            counts = ingest(root / "raw", root / "derived", db)
            self.assertEqual(counts["articles"], 1)
            self.assertEqual(counts["sdg_empty"], 1)
            con = connect(db)
            article_id = con.execute("SELECT id FROM articles").fetchone()[0]
            hits = search(con, "校园开放日何时举行", top_k=1)
            self.assertEqual(hits[0]["article_id"], article_id)
            self.assertIn("2026年3月14日", hits[0]["text"])
            question_file = root / "questions.jsonl"
            question_file.write_text(json.dumps({"qid": "q1", "type": "factual",
                "question": "校园开放日何时举行", "evidence_article_ids": [article_id],
                "should_abstain": False}, ensure_ascii=False), encoding="utf-8")
            result = evaluate(con, question_file, "lexical", top_k=1)
            self.assertEqual(result["recall_at_k"], 1)
            con.close()

    def test_unavailable_is_distinct_from_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "article.md").write_text(
                "---\ntitle: Notice\ndate: 2026-03-01\nurl: https://example.org\n---\n"
                "This article has sufficient body text for chunking and inspection.", encoding="utf-8")
            counts = ingest(raw, root / "missing", root / "db.sqlite")
            self.assertEqual(counts["sdg_unavailable"], 1)
            self.assertEqual(counts["sdg_empty"], 0)

    def test_plain_markdown_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "20260902_notice.md"
            path.write_text("# 新生通知\n\n原创 · 西浦 · 2026-09-02 12:00\n\n"
                            "> 原文地址: [https://mp.weixin.qq.com/s/example](https://mp.weixin.qq.com/s/example)\n\n"
                            "通知正文。", encoding="utf-8")
            meta, _ = read_markdown(path)
            self.assertEqual(meta["title"], "新生通知")
            self.assertEqual(meta["date"], "2026-09-02")
            self.assertEqual(meta["url"], "https://mp.weixin.qq.com/s/example")

    def test_reingest_replaces_changed_source_and_derived_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            sdg = root / "sdg"
            raw.mkdir()
            sdg.mkdir()
            article = raw / "notice.md"
            derived = sdg / "notice.md"
            article.write_text("---\ntitle: First title\nurl: https://example.org\n---\n\n"
                               "First body has enough words to become one indexed passage.", encoding="utf-8")
            db = root / "db.sqlite"
            self.assertEqual(ingest(raw, sdg, db)["articles"], 1)
            self.assertEqual(ingest(raw, sdg, db)["already_imported"], 1)
            article.write_text("---\ntitle: Second title\nurl: https://example.org\n---\n\n"
                               "Second body has enough words to become one indexed passage.", encoding="utf-8")
            derived.write_text("---\nsummary: New summary\nsdg_tags:\n"
                               "- code: SDG4.4\n  level: target\n  reason: education\n---\n",
                               encoding="utf-8")
            counts = ingest(raw, sdg, db)
            self.assertEqual(counts["updated"], 1)
            con = connect(db)
            self.assertEqual(con.execute("SELECT title,summary FROM articles").fetchone()["title"], "Second title")
            self.assertEqual(con.execute("SELECT code FROM labels").fetchone()[0], "SDG4.4")
            self.assertEqual(con.execute("SELECT count(*) FROM chunk_fts WHERE chunk_fts MATCH 'First'").fetchone()[0], 0)
            self.assertEqual(con.execute("SELECT count(*) FROM chunk_fts WHERE chunk_fts MATCH 'Second'").fetchone()[0], 1)
            con.close()
            derived.write_text("---\nsummary: Revised summary\nsdg_tags: []\n---\n", encoding="utf-8")
            self.assertEqual(ingest(raw, sdg, db)["updated"], 1)
            con = connect(db)
            self.assertEqual(con.execute("SELECT count(*) FROM labels").fetchone()[0], 0)
            self.assertEqual(con.execute("SELECT summary FROM articles").fetchone()[0], "Revised summary")
            con.close()

    def test_repair_metadata_updates_fts_title(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            article = raw / "20260301_notice.md"
            article.write_text("---\ntitle: Original\n---\n\n"
                               "This is a long enough paragraph for indexing.", encoding="utf-8")
            db = root / "db.sqlite"
            ingest(raw, root / "sdg", db)
            article.write_text("---\ntitle: Corrected\nurl: https://example.org\n---\n\n"
                               "This is a long enough paragraph for indexing.", encoding="utf-8")
            con = connect(db)
            repair_metadata(con, raw)
            self.assertEqual(con.execute("SELECT title FROM chunk_fts").fetchone()[0], "Corrected")
            con.close()

    def test_cli_json_survives_legacy_windows_encoding(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            (raw / "article.md").write_text(
                "---\ntitle: Campus event\nurl: https://example.org\n---\n\n"
                "Campus event details include a zero-width character \u200b in the source.",
                encoding="utf-8")
            db = root / "db.sqlite"
            ingest(raw, root / "sdg", db)
            env = {**os.environ, "PYTHONIOENCODING": "cp936"}
            result = subprocess.run(
                [sys.executable, "-m", "src.cli", "search", "--db", str(db),
                 "--query", "Campus event", "--mode", "lexical", "--top-k", "1"],
                cwd=Path(__file__).resolve().parents[1], env=env,
                capture_output=True, check=True)
            self.assertIn("\u200b", json.loads(result.stdout.decode("utf-8"))[0]["text"])

    def test_legacy_fts_mapping_is_rebuilt_before_update(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            raw.mkdir()
            article = raw / "article.md"
            article.write_text("---\ntitle: Initial\nurl: https://example.org\n---\n\n"
                               "Initial article content with enough words for indexing.", encoding="utf-8")
            db = root / "db.sqlite"
            ingest(raw, root / "sdg", db)
            con = connect(db)
            con.execute("DROP TABLE fts_rowids")
            con.execute("UPDATE articles SET derived_sha256=NULL")
            con.commit()
            con.close()
            article.write_text("---\ntitle: Revised\nurl: https://example.org\n---\n\n"
                               "Revised article content with enough words for indexing.", encoding="utf-8")
            self.assertEqual(ingest(raw, root / "sdg", db)["updated"], 1)
            con = connect(db)
            self.assertEqual(con.execute("SELECT count(*) FROM fts_rowids").fetchone()[0], 1)
            self.assertEqual(con.execute("SELECT count(*) FROM chunk_fts").fetchone()[0], 1)
            self.assertEqual(con.execute("SELECT title FROM chunk_fts").fetchone()[0], "Revised")
            con.close()


if __name__ == "__main__":
    unittest.main()

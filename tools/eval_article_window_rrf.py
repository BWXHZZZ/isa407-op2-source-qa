"""Compare article and window BGE rank fusion with article BGE and BM25."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean

from src import vector_index
from src.retrieval import search
from tools.eval_retrieval import load_questions, open_index, reciprocal_rank, run_config
from tools.exact_index import ExactIndex


RRF_K = 60


def fuse_article_window(article_hits: list[dict], window_hits: list[dict], top_k: int) -> list[dict]:
    """Score distinct articles per ranking and prefer a window as evidence when available."""
    scores: dict[str, float] = {}
    evidence: dict[str, dict] = {}
    for hits in (article_hits, window_hits):
        seen: set[str] = set()
        for hit in hits:
            article_id = hit["article_id"]
            if article_id in seen:
                continue
            seen.add(article_id)
            scores[article_id] = scores.get(article_id, 0.0) + 1 / (RRF_K + len(seen))
            evidence[article_id] = hit
    ranked_ids = sorted(scores, key=scores.__getitem__, reverse=True)
    return [dict(evidence[article_id], score=scores[article_id]) for article_id in ranked_ids[:top_k]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--db", type=Path)
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    if not 0 < args.top_k <= args.candidate_k:
        parser.error("Require 0 < top-k <= candidate-k")
    db = args.db or args.data_root / "data/corpus.db"
    if not db.is_file():
        parser.error(f"Corpus database not found: {db}")

    samples = load_questions(args.questions)
    candidates_by_query: dict[str, tuple[list[str], list[str]]] = {}
    db_uri = db.resolve().as_uri() + "?mode=ro"
    with (
        closing(sqlite3.connect(db_uri, uri=True)) as con,
        closing(open_index("article", args.data_root, vector_index, ExactIndex)) as article,
        closing(open_index("window", args.data_root, vector_index, ExactIndex)) as window,
    ):
        con.row_factory = sqlite3.Row
        if article.unit != "article" or window.unit != "window":
            raise ValueError("Expected article and window indexes")
        if article.manifest["model"] != window.manifest["model"]:
            raise ValueError("Both indexes must use the same embedding model for this comparison")
        article.validate_corpus(con)
        window.validate_corpus(con)

        def search_fused(connection, query, _mode, k, dense):
            article_hits = search(connection, query, "dense", args.candidate_k, dense)
            window_hits = search(connection, query, "dense", args.candidate_k, window)
            candidates_by_query[query] = (
                [hit["article_id"] for hit in article_hits],
                [hit["article_id"] for hit in window_hits],
            )
            return fuse_article_window(article_hits, window_hits, k)

        warmup = samples[0]["question"]
        search(con, warmup, "lexical", args.top_k)
        search(con, warmup, "dense", args.top_k, article)
        search_fused(con, warmup, "article_window_rrf", args.top_k, article)

        configs = []
        for mode, query_fn, index_name, index in (
            ("lexical", search, None, None),
            ("dense", search, "article", article),
            ("article_window_rrf", search_fused, "article+window", article),
        ):
            print(f"Evaluating {mode} on {len(samples)} questions", flush=True)
            configs.append(run_config(con, query_fn, samples, index_name, mode, args.top_k, index))
        manifests = {"article": article.manifest, "window": window.manifest}

    for config in configs:
        reciprocal_ranks = [
            reciprocal_rank(row["retrieved_article_ids"], set(row["gold_article_ids"]), args.top_k)
            for row in config["rows"] if row["answerable"] and row["gold_article_ids"]
        ]
        config["summary"]["strict_mrr"] = mean(reciprocal_ranks) if reciprocal_ranks else None
    fused = configs[-1]
    for sample, row in zip(samples, fused["rows"]):
        article_ids, window_ids = candidates_by_query.get(sample["question"], ([], []))
        row["article_candidate_ids"] = article_ids
        row["window_candidate_ids"] = window_ids

    payload = {
        "meta": {
            "db": str(db),
            "questions": str(args.questions),
            "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
            "candidate_k_per_index": args.candidate_k,
            "top_k": args.top_k,
            "rrf_k": RRF_K,
            "weights": {"article": 1, "window": 1},
            "index_manifests": manifests,
        },
        "configs": configs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({config["mode"]: config["summary"] for config in configs}, indent=2))
    return int(any(config["summary"]["errors"] for config in configs))


if __name__ == "__main__":
    raise SystemExit(main())

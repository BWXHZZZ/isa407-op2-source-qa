"""Evaluate article-level dense retrieval with a cross-encoder reranker."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean

from src.retrieval import search
from src.vector_index import DenseIndex
from tools.eval_retrieval import load_questions, recall_at, reciprocal_rank, run_config


def article_texts(con: sqlite3.Connection, ids: list[str]) -> list[str]:
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    rows = con.execute(
        f"""SELECT a.id, a.title, a.summary,
                   (SELECT c.text FROM chunks c WHERE c.article_id = a.id AND c.ordinal = 0) AS first
            FROM articles a WHERE a.id IN ({placeholders})""",
        ids,
    )
    by_id = {
        article_id: (title + "。" + (summary or first or ""))[:900]
        for article_id, title, summary, first in rows
    }
    return [by_id[article_id] for article_id in ids]


def rerank_hits(con: sqlite3.Connection, question: str, hits: list[dict],
                reranker, k: int, batch_size: int) -> list[dict]:
    if not hits:
        return []
    texts = article_texts(con, [hit["article_id"] for hit in hits])
    scores = list(reranker.rerank(question, texts, batch_size=batch_size))
    if len(scores) != len(hits) or not all(math.isfinite(score) for score in scores):
        raise ValueError("Reranker must return one finite score per article")
    ranked = sorted(zip(hits, scores), key=lambda pair: pair[1], reverse=True)
    return [dict(hit, dense_score=hit["score"], score=float(score)) for hit, score in ranked[:k]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=Path("data/corpus.db"))
    parser.add_argument("--vectors", type=Path, default=Path("data/vectors"))
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate-k", type=int, default=100)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--reranker", default="BAAI/bge-reranker-base")
    parser.add_argument("--reranker-cache", type=Path, default=Path("data/model_cache/reranker"))
    parser.add_argument("--reranker-snapshot", type=Path, help="Load a particular local model snapshot")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--directml-device", type=int)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 < args.top_k <= args.candidate_k or min(args.batch_size, args.threads) <= 0:
        parser.error("Require 0 < top-k <= candidate-k and positive batch size and threads")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if not args.db.is_file():
        parser.error(f"Corpus database not found: {args.db}")
    if args.reranker_snapshot is not None and not args.reranker_snapshot.is_dir():
        parser.error(f"Reranker snapshot not found: {args.reranker_snapshot}")

    from fastembed.rerank.cross_encoder import TextCrossEncoder

    samples = load_questions(args.questions)[:args.limit]
    providers = ["CPUExecutionProvider"]
    if args.directml_device is not None:
        providers.insert(0, ("DmlExecutionProvider", {"device_id": str(args.directml_device)}))
    reranker = TextCrossEncoder(
        model_name=args.reranker, cache_dir=str(args.reranker_cache.resolve()),
        specific_model_path=str(args.reranker_snapshot.resolve()) if args.reranker_snapshot else None,
        local_files_only=args.local_files_only, threads=args.threads, providers=providers,
        enable_mem_pattern=args.directml_device is None,
    )
    active_providers = reranker.model.model.get_providers()
    if args.directml_device is not None and "DmlExecutionProvider" not in active_providers:
        raise RuntimeError("The reranker fell back to CPU instead of using DirectML")

    candidates_by_query = {}

    def search_with_rerank(con, query, mode, k, dense):
        hits = search(con, query, "dense", args.candidate_k, dense)
        candidates_by_query[query] = [hit["article_id"] for hit in hits]
        return rerank_hits(con, query, hits, reranker, k, args.batch_size)

    db_uri = args.db.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(db_uri, uri=True)) as con, closing(DenseIndex(args.vectors)) as dense:
        con.row_factory = sqlite3.Row
        if dense.unit != "article":
            raise ValueError("Use an article-level vector index")
        dense.validate_corpus(con)
        # Warm up both models before collecting retrieval latencies.
        search_with_rerank(con, samples[0]["question"], "dense_rerank", args.top_k, dense)
        configs = []
        for mode, query_fn, index_name, idx in (
            ("lexical", search, None, None),
            ("dense", search, "article", dense),
            ("dense_rerank", search_with_rerank, "article", dense),
        ):
            print(f"Evaluating {mode} on {len(samples)} questions", flush=True)
            configs.append(run_config(con, query_fn, samples, index_name, mode, args.top_k, idx))
        index_manifest = dense.manifest

    for config in configs:
        scored = [row for row in config["rows"] if row["answerable"] and row["gold_article_ids"]]
        config["summary"]["strict_mrr"] = mean(
            reciprocal_rank(row["retrieved_article_ids"], set(row["gold_article_ids"]), args.top_k)
            for row in scored
        ) if scored else None
    reranked = configs[-1]
    candidate_recalls = []
    for sample, row in zip(samples, reranked["rows"]):
        candidates = candidates_by_query.get(sample["question"], [])
        row["candidate_article_ids"] = candidates
        if row["answerable"] and row["gold_article_ids"]:
            candidate_recalls.append(recall_at(candidates, set(row["gold_article_ids"]), args.candidate_k))
    reranked["summary"]["candidate_recall"] = mean(candidate_recalls) if candidate_recalls else None

    payload = {
        "meta": {
            "db": str(args.db),
            "questions": str(args.questions),
            "questions_sha256": hashlib.sha256(args.questions.read_bytes()).hexdigest(),
            "index_model": index_manifest["model"],
            "corpus_fingerprint": index_manifest.get("corpus_fingerprint"),
            "candidate_k": args.candidate_k,
            "top_k": args.top_k,
            "reranker": args.reranker,
            "reranker_snapshot": str(args.reranker_snapshot) if args.reranker_snapshot else None,
            "reranker_providers": active_providers,
            "batch_size": args.batch_size,
            "article_text": "title plus summary or first passage, truncated to 900 characters",
        },
        "configs": configs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({config["mode"]: config["summary"] for config in configs}, indent=2))
    return int(any(config["summary"]["errors"] for config in configs))


if __name__ == "__main__":
    raise SystemExit(main())

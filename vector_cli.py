"""Standalone command line entry point for the bundled vector retrieval code."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.corpus import connect
from src.retrieval import search
from src.vector_index import DenseIndex, build_vectors

DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"


def main() -> None:
    parser = argparse.ArgumentParser(description="ISA407 local vector retrieval")
    commands = parser.add_subparsers(dest="command", required=True)
    query = commands.add_parser("search", help="Search the bundled corpus")
    query.add_argument("query")
    query.add_argument("--db", type=Path, default=Path("data/corpus.db"))
    query.add_argument("--mode", choices=("lexical", "dense", "hybrid"), default="lexical")
    query.add_argument("--index", choices=("article", "chunk", "window"), default="window")
    query.add_argument("--vectors", type=Path)
    query.add_argument("--top-k", type=int, default=5)
    query.add_argument("--label")
    build = commands.add_parser("build", help="Rebuild an index after corpus changes")
    build.add_argument("--db", type=Path, default=Path("data/corpus.db"))
    build.add_argument("--out", type=Path, required=True)
    build.add_argument("--unit", choices=("article", "chunk", "window"), required=True)
    build.add_argument("--model", default=DEFAULT_MODEL)
    build.add_argument("--backend", choices=("exact", "usearch"))
    build.add_argument("--reuse-chunks", type=Path)
    args = parser.parse_args()
    if args.command == "build":
        result = build_vectors(args.db, args.out, args.model, unit=args.unit,
                               backend=args.backend, reuse_chunks=args.reuse_chunks)
    else:
        if args.top_k <= 0:
            parser.error("--top-k must be positive")
        if not args.db.is_file():
            parser.error(f"Corpus database not found: {args.db}")
        vectors = args.vectors or Path("data") / f"{args.index}_vectors"
        if args.vectors is None and args.index == "article":
            vectors = Path("data/vectors")
        dense = DenseIndex(vectors) if args.mode != "lexical" else None
        con = connect(args.db)
        try:
            result = search(con, args.query, args.mode, args.top_k, dense, args.label)
        finally:
            con.close()
            if dense is not None:
                dense.close()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

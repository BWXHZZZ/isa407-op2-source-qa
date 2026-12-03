from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus import connect, ingest, repair_metadata
from .diagnostics import corpus_report, label_workload
from .evaluation import evaluate, evaluate_answers
from .label_missing import run as label_missing
from .probe import title_probe
from .filter_probe import run as filter_probe
from .qa import answer
from .retrieval import DenseIndex, build_vectors, search
from .review import validate_reviews, validate_split


DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"


def main() -> None:
    parser = argparse.ArgumentParser(description="ISA 407 source-grounded Q&A")
    commands = parser.add_subparsers(dest="command", required=True)
    imp = commands.add_parser("ingest")
    imp.add_argument("--articles", type=Path, required=True)
    imp.add_argument("--sdg", type=Path, required=True)
    imp.add_argument("--db", type=Path, required=True)
    imp.add_argument("--limit", type=int)
    vec = commands.add_parser("build-vectors")
    vec.add_argument("--db", type=Path, required=True)
    vec.add_argument("--out", type=Path, required=True)
    vec.add_argument("--model", default=DEFAULT_MODEL)
    vec.add_argument("--limit", type=int)
    vec.add_argument("--unit", choices=("article", "chunk", "window"), default="article")
    vec.add_argument("--backend", choices=("exact", "usearch"))
    vec.add_argument("--reuse-chunks", type=Path)
    diag = commands.add_parser("diagnose")
    diag.add_argument("--db", type=Path, required=True)
    diag.add_argument("--out", type=Path)
    workload = commands.add_parser("label-workload")
    workload.add_argument("--db", type=Path, required=True)
    workload.add_argument("--code", required=True)
    workload.add_argument("--out", type=Path)
    labels = commands.add_parser("label-missing")
    labels.add_argument("--db", type=Path, required=True)
    labels.add_argument("--articles", type=Path, required=True)
    labels.add_argument("--vocabulary", type=Path, default=Path("data/sdg_targets.json"))
    labels.add_argument("--out", type=Path, required=True)
    labels.add_argument("--limit", type=int, default=38)
    labels.add_argument("--model", default="deepseek-chat")
    review = commands.add_parser("validate-reviews")
    review.add_argument("--suggestions", type=Path, required=True)
    review.add_argument("--reviews", type=Path, required=True)
    review.add_argument("--articles", type=Path, required=True)
    review.add_argument("--vocabulary", type=Path, default=Path("data/sdg_targets.json"))
    split = commands.add_parser("validate-split")
    split.add_argument("--dev", type=Path, required=True)
    split.add_argument("--test", type=Path, required=True)
    probe = commands.add_parser("probe")
    probe.add_argument("--db", type=Path, required=True)
    probe.add_argument("--vectors", type=Path)
    probe.add_argument("--sample-size", type=int, default=100)
    probe.add_argument("--out", type=Path)
    repair = commands.add_parser("repair-metadata")
    repair.add_argument("--db", type=Path, required=True)
    repair.add_argument("--articles", type=Path, required=True)
    filter_cmd = commands.add_parser("filter-probe")
    filter_cmd.add_argument("--db", type=Path, required=True)
    filter_cmd.add_argument("--vectors", type=Path)
    filter_cmd.add_argument("--mode", choices=["lexical", "dense", "hybrid"], default="lexical")
    filter_cmd.add_argument("--codes", nargs="+", default=["SDG4.7", "SDG17.17", "SDG11.3"])
    filter_cmd.add_argument("--per-code", type=int, default=20)
    filter_cmd.add_argument("--out", type=Path)
    for name in ("search", "ask", "evaluate", "evaluate-answers"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--db", type=Path, required=True)
        cmd.add_argument("--mode", choices=["lexical", "dense", "hybrid"], default="lexical")
        cmd.add_argument("--vectors", type=Path)
        cmd.add_argument("--top-k", type=int, default=5)
        cmd.add_argument("--label")
        cmd.add_argument("--filter-strategy", choices=["pre", "post"], default="pre")
        if name in {"evaluate", "evaluate-answers"}:
            cmd.add_argument("--questions", type=Path, required=True)
            cmd.add_argument("--out", type=Path)
            if name == "evaluate-answers":
                cmd.add_argument("--model", default="deepseek-chat")
                cmd.add_argument("--limit", type=int)
                cmd.add_argument("--fixed", action="store_true", help="Disable adaptive agent decisions")
        else:
            cmd.add_argument("--query", required=True)
        if name == "ask":
            cmd.add_argument("--model", default="deepseek-chat")
            cmd.add_argument("--fixed", action="store_true", help="Disable adaptive agent decisions")
    args = parser.parse_args()
    if args.command == "ingest":
        result = ingest(args.articles, args.sdg, args.db, args.limit)
    elif args.command == "build-vectors":
        result = build_vectors(args.db, args.out, args.model, args.limit, unit=args.unit,
                               backend=args.backend, reuse_chunks=args.reuse_chunks)
    elif args.command == "label-missing":
        result = label_missing(args.db, args.articles, args.vocabulary, args.out,
                               args.limit, args.model)
    elif args.command == "validate-reviews":
        result = validate_reviews(args.suggestions, args.reviews, args.articles, args.vocabulary)
    elif args.command == "validate-split":
        result = validate_split(args.dev, args.test)
    elif args.command == "probe":
        con = connect(args.db)
        dense = DenseIndex(args.vectors) if args.vectors else None
        result = title_probe(con, ["lexical", "dense", "hybrid"], dense, args.sample_size)
        con.close()
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.command == "repair-metadata":
        con = connect(args.db)
        result = repair_metadata(con, args.articles)
        con.close()
    elif args.command == "filter-probe":
        con = connect(args.db)
        dense = DenseIndex(args.vectors) if args.vectors else None
        result = filter_probe(con, args.codes, args.mode, dense, args.per_code)
        con.close()
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    elif args.command in {"diagnose", "label-workload"}:
        con = connect(args.db)
        result = corpus_report(con) if args.command == "diagnose" else label_workload(con, args.code)
        con.close()
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        con = connect(args.db)
        dense = DenseIndex(args.vectors) if args.vectors else None
        if args.command == "search":
            result = search(con, args.query, args.mode, args.top_k, dense, args.label, args.filter_strategy)
        elif args.command == "ask":
            result = answer(con, args.query, args.mode, dense, args.top_k, args.model,
                            args.label, agent=not args.fixed)
        elif args.command == "evaluate":
            result = evaluate(con, args.questions, args.mode, dense, args.top_k, args.label, args.filter_strategy)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            result = evaluate_answers(con, args.questions, args.mode, dense, args.top_k,
                                      args.model, args.limit, agent=not args.fixed)
            if args.out:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        con.close()
    sys.stdout.reconfigure(encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.command in {"validate-reviews", "validate-split"} and not result["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Single-variable retrieval evaluation for the bundled indexes.

Runs the production src.retrieval.search against the bundled article, chunk and
window indexes and reports article-level recall/MRR/NDCG plus passage-level hit
rates.  USearch is intentionally not imported: the article index is exact and the
chunk/window indexes are scanned exactly through tools.exact_index.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path

ANSWERABLE = {"factual", "paraphrase", "multi_doc"}
TOLERANCE = 0.056  # one question out of eighteen
REFERENCE = {
    ("article", "dense"): {5: 0.167, 20: 0.278, 100: 0.444},
    ("article", "hybrid"): {5: 0.556, 20: 0.778, 100: 0.833},
}
REFERENCE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
INDEX_ORDER = ("article", "chunk", "window")
MODE_ORDER = ("lexical", "dense", "hybrid")
FENCE = chr(96) * 3
TICK = chr(96)


def load_questions(path: Path) -> list[dict]:
    samples = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    if not samples:
        raise ValueError("Question set is empty")
    qids = [sample.get("qid") for sample in samples]
    if len(qids) != len(set(qids)):
        raise ValueError("Duplicate question IDs")
    for sample in samples:
        if not sample.get("question") or not sample.get("type"):
            raise ValueError(f"Missing required fields: {sample.get('qid')}")
    return samples


def recall_at(found: list[str], gold: set[str], k: int) -> float | None:
    if not gold:
        return None
    return len(set(found[:k]) & gold) / len(gold)


def reciprocal_rank(found: list[str], gold: set[str], k: int) -> float | None:
    if not gold:
        return None
    for rank, article_id in enumerate(found[:k], 1):
        if article_id in gold:
            return 1.0 / rank
    return 0.0


def ndcg_at(found: list[str], gold: set[str], k: int) -> float | None:
    if not gold:
        return None
    dcg = sum(1.0 / math.log2(rank + 1)
              for rank, article_id in enumerate(found[:k], 1) if article_id in gold)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def hit_groups(hits: list[dict]) -> list[set[str]]:
    """Each ranked hit may stand for several article IDs merged by de-duplication."""
    groups = []
    for hit in hits:
        ids = {hit["article_id"]}
        for alternate in hit.get("alternate_sources") or []:
            if isinstance(alternate, dict) and alternate.get("article_id"):
                ids.add(alternate["article_id"])
        groups.append(ids)
    return groups


def recall_groups(groups: list[set[str]], gold: set[str], k: int) -> float | None:
    if not gold:
        return None
    covered: set[str] = set()
    for group in groups[:k]:
        covered |= group & gold
    return len(covered) / len(gold)


def rr_groups(groups: list[set[str]], gold: set[str], k: int) -> float | None:
    if not gold:
        return None
    for rank, group in enumerate(groups[:k], 1):
        if group & gold:
            return 1.0 / rank
    return 0.0


def ndcg_groups(groups: list[set[str]], gold: set[str], k: int) -> float | None:
    if not gold:
        return None
    dcg = sum(1.0 / math.log2(rank + 1)
              for rank, group in enumerate(groups[:k], 1) if group & gold)
    ideal = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(gold), k) + 1))
    return dcg / ideal if ideal else 0.0


def passage_metrics(passage_ids: list[str], gold_chunks: set[str],
                    k: int) -> tuple[float | None, float | None]:
    if not gold_chunks:
        return None, None
    top = passage_ids[:k]
    if not top:
        return 0.0, 0.0
    hits = sum(1 for passage_id in top if passage_id in gold_chunks)
    return hits / len(top), (1.0 if hits else 0.0)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * fraction))]


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize(rows: list[dict], k: int) -> dict:
    answerable = [row for row in rows if row["answerable"] and row["recall_at_k"] is not None]
    latencies = [row["latency_ms"] for row in rows if row.get("latency_ms") is not None]
    passage_p = [row["passage_p_at_k"] for row in rows if row.get("passage_p_at_k") is not None]
    passage_r = [row["passage_r_at_k"] for row in rows if row.get("passage_r_at_k") is not None]
    return {
        "questions": len(rows),
        "answerable": len(answerable),
        "errors": sum(1 for row in rows if row.get("error")),
        "recall_at_k": _mean([row["recall_at_k"] for row in answerable]),
        "strict_recall_at_k": _mean([row["strict_recall_at_k"] for row in answerable
                                     if row.get("strict_recall_at_k") is not None]),
        "mrr": _mean([row["mrr"] for row in answerable]),
        "ndcg_at_k": _mean([row["ndcg_at_k"] for row in answerable]),
        "passage_p_at_k": _mean(passage_p),
        "passage_r_at_k": _mean(passage_r),
        "median_latency_ms": round(_percentile(latencies, 0.5), 2),
        "p95_latency_ms": round(_percentile(latencies, 0.95), 2),
    }


def per_type(rows: list[dict]) -> dict:
    result = {}
    for question_type in sorted({row["type"] for row in rows}):
        subset = [row for row in rows
                  if row["type"] == question_type and row["recall_at_k"] is not None]
        result[question_type] = {
            "questions": len(subset),
            "recall_at_k": _mean([row["recall_at_k"] for row in subset]),
            "mrr": _mean([row["mrr"] for row in subset]),
        }
    return result


def run_config(con: sqlite3.Connection, search, samples: list[dict], index_name: str | None,
               mode: str, k: int, dense) -> dict:
    rows = []
    for sample in samples:
        gold = set(sample.get("evidence_article_ids") or [])
        gold_chunks = set(sample.get("evidence_chunk_ids") or [])
        started = time.perf_counter()
        error = None
        try:
            hits = search(con, sample["question"], mode, k, dense)
        except Exception as exc:  # keep the batch alive, record the failure
            hits, error = [], f"{type(exc).__name__}: {exc}"
        elapsed_ms = (time.perf_counter() - started) * 1000
        found = [hit["article_id"] for hit in hits]
        groups = hit_groups(hits)
        passage_p = passage_r = None
        if error is None and dense is not None and getattr(dense, "unit", "article") in {"chunk", "window"}:
            passages = dense.search(sample["question"], k)
            chunk_ids = []
            for passage_id, _ in passages:
                if dense.unit == "window":
                    chunk_ids.append(dense.window_metadata[dense.id_to_index[passage_id]][0])
                else:
                    chunk_ids.append(passage_id)
            passage_p, passage_r = passage_metrics(chunk_ids, gold_chunks, k)
        rows.append({
            "qid": sample["qid"],
            "type": sample["type"],
            "answerable": sample["type"] in ANSWERABLE,
            "gold_article_ids": sorted(gold),
            "gold_chunk_ids": sorted(gold_chunks),
            "retrieved_article_ids": found,
            "recall_at_k": recall_groups(groups, gold, k),
            "strict_recall_at_k": recall_at(found, gold, k),
            "mrr": rr_groups(groups, gold, k),
            "ndcg_at_k": ndcg_groups(groups, gold, k),
            "passage_p_at_k": passage_p,
            "passage_r_at_k": passage_r,
            "latency_ms": round(elapsed_ms, 2),
            "error": error,
        })
    return {"index": index_name, "mode": mode, "k": k,
            "summary": summarize(rows, k), "per_type": per_type(rows), "rows": rows}


def open_index(name: str, data_root: Path, vector_index, exact_index):
    folder = data_root / "data" / ("vectors" if name == "article" else f"{name}_vectors")
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("backend", "exact") == "exact":
        return vector_index.DenseIndex(folder)
    return exact_index(folder)


def evaluate_gates(configs: list[dict], ks: list[int], models: dict | None = None) -> dict:
    models = models or {}
    def value(index: str | None, mode: str, k: int) -> float | None:
        for config in configs:
            if config["index"] == index and config["mode"] == mode and config["k"] == k:
                return config["summary"]["recall_at_k"]
        return None

    checks = []
    reference_applies = models.get("article") == REFERENCE_MODEL
    if reference_applies:
        for (index, mode), reference in REFERENCE.items():
            for k, expected in reference.items():
                if k not in ks:
                    continue
                actual = value(index, mode, k)
                ok = actual is not None and abs(actual - expected) <= TOLERANCE
                checks.append({"name": f"{index}/{mode}@{k}", "expected": expected,
                               "actual": None if actual is None else round(actual, 4), "ok": ok})
    gate_a = all(check["ok"] for check in checks) if checks else None

    lexical = value(None, "lexical", 5)
    article_hybrid = value("article", "hybrid", 5)
    chunk_dense = value("chunk", "dense", 5)
    best_hybrid = max([v for v in (value("chunk", "hybrid", 5), value("window", "hybrid", 5))
                       if v is not None], default=None)
    best_any = max([v for v in (lexical, chunk_dense, best_hybrid,
                                value("article", "dense", 5), value("article", "hybrid", 5))
                    if v is not None], default=None)
    gate_b = (chunk_dense is not None and chunk_dense >= 0.333
              and best_hybrid is not None and article_hybrid is not None
              and best_hybrid >= article_hybrid + 0.05)
    gate_c = (best_any is not None and lexical is not None and best_any >= lexical + 0.03)
    return {
        "reference_checks": checks,
        "reference_applies": reference_applies,
        "gate_a": gate_a,
        "gate_b": gate_b,
        "gate_c": gate_c,
        "lexical_r5": lexical,
        "article_hybrid_r5": article_hybrid,
        "chunk_dense_r5": chunk_dense,
        "best_hybrid_r5": best_hybrid,
        "best_any_r5": best_any,
        "adopt_chunk": bool(gate_b and gate_c),
    }


def _fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _code(text: str) -> str:
    return f"{TICK}{text}{TICK}"


def render_markdown(payload: dict, configs: list[dict]) -> str:
    gate = payload["gate"]
    meta = payload["meta"]
    lines = [
        "# ISA407 检索独立包 · article / chunk / window 单变量评测",
        "",
        f"- 生成时间：{meta['created_at']}",
        f"- 数据库：{_code(meta['db'])}（{meta['articles']:,} 篇 / {meta['chunks']:,} 段）",
        f"- 题集：{_code(meta['questions_path'])}（30 题，其中 18 道可答计入召回）",
        f"- 环境：Python {meta['python']}，exact 扫描（未使用 USearch/ANN）",
        "- 模型：" + "，".join(f"{name}={model}" for name, model in meta.get("models", {}).items()),
        f"- 用时：{meta['elapsed_seconds']} 秒",
        "",
        "## 结论",
        "",
    ]
    verdict = []
    if gate["gate_a"] is True:
        verdict.append("Gate A 通过：article 索引复现了记忆中的参考值，评测口径可信。")
    elif gate["gate_a"] is False:
        verdict.append("Gate A **未通过**：article 参考值未复现，先查口径再解读其它数字。")
    else:
        verdict.append("Gate A 跳过：article 索引不是 MiniLM，记忆里的参考值不适用，"
                       "本表只做同一模型内部的横向对比。")
    verdict.append(
        f"Gate B {'通过' if gate['gate_b'] else '未通过'}：chunk dense R@5 = "
        f"{_fmt(gate['chunk_dense_r5'])}（门槛 0.333），最佳 hybrid R@5 = "
        f"{_fmt(gate['best_hybrid_r5'])}（article hybrid = {_fmt(gate['article_hybrid_r5'])} + 0.05）。")
    verdict.append(
        f"Gate C {'通过' if gate['gate_c'] else '未通过'}：全局最佳 R@5 = "
        f"{_fmt(gate['best_any_r5'])}，当前 lexical R@5 = {_fmt(gate['lexical_r5'])}（门槛 +0.03）。")
    if gate["adopt_chunk"]:
        verdict.append("**建议：把默认稠密索引切到 chunk。**")
    else:
        verdict.append("**建议：保持 lexical 默认，chunk/window 只作可选模式，并记录负面结果。**")
    lines.extend(f"- {item}" for item in verdict)
    lines.extend([
        "",
        "## 主表（18 道可答题）",
        "",
        "| 索引 | 模式 | R@5 | R@10 | R@20 | R@100 | MRR@5 | NDCG@5 | 中位延迟 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for index in (None, *INDEX_ORDER):
        for mode in MODE_ORDER:
            row = [config for config in configs if config["index"] == index and config["mode"] == mode]
            if not row:
                continue
            by_k = {config["k"]: config for config in row}
            base = by_k.get(5) or row[0]
            cells = [_fmt(by_k[k]["summary"]["recall_at_k"]) if k in by_k else "-"
                     for k in meta["ks"]]
            lines.append("| {} | {} | {} | {} | {} | {} ms |".format(
                "-" if index is None else index, mode, " | ".join(cells),
                _fmt(base["summary"]["mrr"]), _fmt(base["summary"]["ndcg_at_k"]),
                f"{base['summary']['median_latency_ms']:.0f}"))
    lines.extend(["", "## 分题型 R@5", "",
                  "| 配置 | factual | paraphrase | multi_doc |",
                  "| --- | --- | --- | --- |"])
    for index in (None, *INDEX_ORDER):
        for mode in MODE_ORDER:
            config = next((item for item in configs
                           if item["index"] == index and item["mode"] == mode and item["k"] == 5),
                          None)
            if config is None:
                continue
            cells = [_fmt(config["per_type"].get(name, {}).get("recall_at_k"))
                     for name in ("factual", "paraphrase", "multi_doc")]
            lines.append(f"| {'-' if index is None else index} / {mode} | {' | '.join(cells)} |")
    passage = [config for config in configs
               if config["index"] in {"chunk", "window"} and config["mode"] in {"dense", "hybrid"}
               and config["k"] == 5]
    if passage:
        lines.extend(["", "## 段落级（k=5）", "",
                      "| 索引 | 模式 | P@5 | R@5（覆盖金标段落） |",
                      "| --- | --- | --- | --- |"])
        for config in passage:
            lines.append(f"| {config['index']} | {config['mode']} | "
                         f"{_fmt(config['summary']['passage_p_at_k'])} | "
                         f"{_fmt(config['summary']['passage_r_at_k'])} |")
    if gate["reference_checks"]:
        lines.extend(["", "## 与记忆参考值对照", "",
                      "| 检查 | 期望 | 实测 | 结果 |", "| --- | --- | --- | --- |"])
        for check in gate["reference_checks"]:
            lines.append(f"| {check['name']} | {check['expected']:.3f} | {_fmt(check['actual'])} | "
                         f"{'通过' if check['ok'] else '偏差'} |")
    else:
        lines.extend(["", "## 与记忆参考值对照", "",
                      "跳过：记忆中的 0.167/0.278/0.444 与 0.556/0.778/0.833 是 MiniLM 文章级结果，"
                      "当前索引模型不同，不能直接对照。"])
    lines.extend([
        "",
        "## 限制",
        "",
        "- R 列按重复感知计算：同题同文合并后，被并入的源文章仍算命中（strict_recall_at_k 见 JSON）。",
        "- 题集 test_locked.jsonl 已被开发使用，本表是诊断结果，不是留出集分数。",
        "- chunk/window 的向量文本带标题前缀（title + 句号 + passage），对关键词类匹配有天然加成；本表未做去标题消融。",
        "- 年份约束与同题去重只在 lexical 路径生效；dense/hybrid 不感知年份，跨年题仍可能返回旧年份。",
        "- 评测走 exact 全扫描，生产 USearch 为近似检索，k=100 时可能有 1 题级差异。",
        "",
        "## 复现",
        "",
        FENCE + "powershell",
        meta["reproduce"],
        FENCE,
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare article/chunk/window retrieval")
    parser.add_argument("--db", type=Path, default=Path("data/corpus.db"))
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--indexes", default="article,chunk,window")
    parser.add_argument("--modes", default="lexical,dense,hybrid")
    parser.add_argument("--ks", default="5,10,20,100")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--md", type=Path)
    parser.add_argument("--codebase", type=Path,
                        help="Import src from this checkout instead of the bundled one")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions")
    parser.add_argument("--smoke", action="store_true", help="2 questions, article+chunk, dense only")
    args = parser.parse_args(argv)

    if args.smoke:
        args.limit = 2
        args.indexes = "article,chunk"
        args.modes = "dense"
        args.ks = "5"
    if args.codebase is not None:
        sys.path.insert(0, str(args.codebase.resolve()))
    ks = [int(value) for value in args.ks.split(",") if value.strip()]
    indexes = [value for value in args.indexes.split(",") if value.strip()]
    modes = [value for value in args.modes.split(",") if value.strip()]

    import src.retrieval as retrieval

    vector_index = None
    ExactIndex = None
    if any(mode != "lexical" for mode in modes):
        import src.vector_index as vector_index
        from tools.exact_index import ExactIndex
    unknown = set(indexes) - set(INDEX_ORDER)
    if unknown:
        parser.error(f"Unknown indexes: {sorted(unknown)}")
    unknown = set(modes) - set(MODE_ORDER)
    if unknown:
        parser.error(f"Unknown modes: {sorted(unknown)}")

    samples = load_questions(args.questions)
    if args.limit is not None:
        samples = samples[:args.limit]
    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row
    configs: list[dict] = []
    started = time.perf_counter()
    try:
        if "lexical" in modes:
            for k in ks:
                print(f"[lexical] k={k}", flush=True)
                configs.append(run_config(con, retrieval.search, samples, None, "lexical", k, None))
        for index_name in indexes:
            if not any(mode != "lexical" for mode in modes):
                break
            dense = open_index(index_name, args.data_root, vector_index, ExactIndex)
            try:
                for mode in modes:
                    if mode == "lexical":
                        continue
                    for k in ks:
                        print(f"[{index_name}/{mode}] k={k}", flush=True)
                        configs.append(run_config(con, retrieval.search, samples,
                                                  index_name, mode, k, dense))
            finally:
                dense.close()
        articles = con.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
        chunks = con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    finally:
        con.close()

    models = {}
    for index_name in indexes:
        folder = (args.data_root / "data"
                  / ("vectors" if index_name == "article" else f"{index_name}_vectors"))
        try:
            models[index_name] = json.loads((folder / "manifest.json").read_text(
                encoding="utf-8"))["model"]
        except (OSError, ValueError, KeyError):
            pass
    gate = evaluate_gates(configs, ks, models)
    stamp = datetime.now().strftime("%Y-%m-%d")
    out = args.out or args.data_root / "results" / f"retrieval_matrix_{stamp}.json"
    md = args.md or args.data_root / "results" / f"retrieval_matrix_{stamp}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "db": str(args.db), "articles": articles, "chunks": chunks,
            "questions_path": str(args.questions), "questions": len(samples),
            "indexes": indexes, "modes": modes, "ks": ks, "models": models,
            "python": platform.python_version(),
            "codebase": str(args.codebase) if args.codebase else "bundled",
            "elapsed_seconds": round(time.perf_counter() - started, 1),
            "reproduce": (f'python -m tools.eval_retrieval --db {args.db} '
                          f'--questions "{args.questions}" --indexes {",".join(indexes)} '
                          f'--modes {",".join(modes)} --ks {",".join(str(k) for k in ks)}'),
        },
        "gate": gate,
        "configs": configs,
    }
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md.write_text(render_markdown(payload, configs), encoding="utf-8")
    print(json.dumps({"gate": gate, "out": str(out), "md": str(md)}, ensure_ascii=False, indent=2))
    return 0 if all(config["summary"]["errors"] == 0 for config in configs) else 1


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .qa import answer
from .retrieval import search


def evaluate(con, questions: Path, mode: str, dense=None, top_k: int = 5,
             label: str | None = None, filter_strategy: str = "pre") -> dict:
    samples = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not samples:
        raise ValueError("Question set is empty")
    qids = [sample.get("qid") for sample in samples]
    if len(qids) != len(set(qids)):
        raise ValueError("Duplicate question IDs")
    rows = []
    for item in samples:
        if not item.get("question") or not item.get("type"):
            raise ValueError(f"Missing required fields: {item.get('qid')}")
        gold = set(item.get("evidence_article_ids") or [])
        if item["type"] in {"factual", "paraphrase", "multi_doc"} and not gold:
            raise ValueError(f"Answerable question needs human-verified evidence IDs: {item.get('qid')}")
        started = time.perf_counter()
        hits = search(con, item["question"], mode, top_k, dense, label, filter_strategy)
        elapsed = time.perf_counter() - started
        found = [hit["article_id"] for hit in hits]
        correct = [idx + 1 for idx, article_id in enumerate(found) if article_id in gold]
        recall = len(set(found) & gold) / len(gold) if gold else None
        reciprocal_rank = 1 / min(correct) if correct else 0.0
        ideal_dcg = sum(1 / math.log2(i + 2) for i in range(min(len(gold), top_k)))
        dcg = sum(1 / math.log2(rank + 1) for rank in correct)
        rows.append({"qid": item["qid"], "type": item["type"], "recall_at_k": recall,
                     "mrr": reciprocal_rank if gold else None,
                     "ndcg_at_k": dcg / ideal_dcg if gold and ideal_dcg else None,
                     "latency_ms": round(elapsed * 1000, 2),
                     "gold_article_ids": sorted(gold), "retrieved_article_ids": found})
    answerable = [row for row in rows if row["recall_at_k"] is not None]
    latencies = sorted(row["latency_ms"] for row in rows)
    return {"mode": mode, "top_k": top_k, "label": label,
            "filter_strategy": filter_strategy, "questions": len(rows),
            "recall_at_k": sum(row["recall_at_k"] for row in answerable) / len(answerable) if answerable else None,
            "mrr": sum(row["mrr"] for row in answerable) / len(answerable) if answerable else None,
            "ndcg_at_k": sum(row["ndcg_at_k"] for row in answerable) / len(answerable) if answerable else None,
            "median_latency_ms": latencies[len(latencies) // 2],
            "p95_latency_ms": latencies[min(len(latencies) - 1, int(len(latencies) * 0.95))],
            "rows": rows}


def evaluate_answers(con, questions: Path, mode: str, dense=None, top_k: int = 6,
                     model: str = "deepseek-chat", limit: int | None = None,
                     agent: bool = True) -> dict:
    samples = [json.loads(line) for line in questions.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit:
        samples = samples[:limit]
    rows = []
    for item in samples:
        if not item.get("question") or not item.get("qid"):
            raise ValueError("Each question requires qid and question")
        started = time.perf_counter()
        result = answer(con, item["question"], mode, dense, top_k, model, agent=agent)
        gold = set(item.get("evidence_article_ids") or [])
        cited = {citation["article_id"] for citation in result["citations"]}
        rows.append({"qid": item["qid"], "type": item.get("type"),
                     "question": item["question"], "reference_answer": item.get("reference_answer"),
                     "should_abstain": item.get("should_abstain"),
                     "expected_action": item.get("expected_action"),
                     "answer": result["answer"], "status": result["status"],
                     "action": result.get("action", result["status"]),
                     "decisions": result.get("decisions", []),
                     "citation_check": result.get("citation_check"),
                     "citations": result["citations"], "evidence": result["evidence"],
                     "gold_article_ids": sorted(gold),
                     "citation_in_gold_rate": len(cited & gold) / len(cited) if cited and gold else None,
                     "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                     "usage": result.get("usage", {}),
                     "human_answer_correct": None, "human_citations_supported": None,
                     "human_notes": ""})
    known_actions = [row for row in rows if row["expected_action"]]
    action_accuracy = (sum(row["action"] == row["expected_action"] for row in known_actions)
                       / len(known_actions)) if known_actions else None
    return {"mode": mode, "model": model, "agent": agent, "questions": len(rows),
            "action_accuracy_heuristic": action_accuracy,
            "warning": "Citation membership is not citation support. Fill the human review fields before reporting answer accuracy or support rate.",
            "rows": rows}

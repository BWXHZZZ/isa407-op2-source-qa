from __future__ import annotations

import random
import time

from .retrieval import POST_FILTER_MAX_CANDIDATES, search


def run(con, codes: list[str], mode: str, dense=None, per_code: int = 20,
        top_k: int = 5, seed: int = 407) -> dict:
    rng = random.Random(seed)
    total = con.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    groups = []
    for code in codes:
        rows = con.execute("""SELECT a.id,a.title FROM articles a JOIN labels l ON l.article_id=a.id
                              WHERE l.code=? AND a.url<>'' AND length(a.title)>12 ORDER BY a.id""", (code,)).fetchall()
        if not rows:
            continue
        sampled = rng.sample(rows, min(per_code, len(rows)))
        for strategy in ("pre", "post"):
            cases = []
            for item in sampled:
                diagnostics = {}
                start = time.perf_counter()
                hits = search(con, item["title"], mode, top_k, dense, code, strategy,
                              diagnostics=diagnostics)
                cases.append({"source_article_id": item["id"],
                              "target_returned": item["id"] in {hit["article_id"] for hit in hits},
                              "results": len(hits),
                              "candidate_count": diagnostics.get("candidate_count"),
                              "capped": diagnostics.get("capped", False),
                              "latency_ms": round((time.perf_counter() - start) * 1000, 2)})
            times = sorted(case["latency_ms"] for case in cases)
            groups.append({"code": code, "strategy": strategy, "mode": mode,
                           "selectivity": len(rows) / total, "queries": len(cases),
                           "title_recall_at_k": sum(case["target_returned"] for case in cases) / len(cases),
                           "insufficient_results_rate": sum(case["results"] < top_k for case in cases) / len(cases),
                           "capped_cases": sum(case["capped"] for case in cases),
                           "median_latency_ms": times[len(times) // 2],
                           "p95_latency_ms": times[min(len(times) - 1, int(len(times) * .95))],
                           "cases": cases})
    return {"purpose": "filter infrastructure diagnostic, not QA quality or ground-truth label accuracy",
            "top_k": top_k, "seed": seed, "candidate_cap": POST_FILTER_MAX_CANDIDATES,
            "groups": groups}

from __future__ import annotations

import random
import time

from .retrieval import search


def title_probe(con, modes: list[str], dense=None, sample_size: int = 100,
                seed: int = 407, top_k: int = 5) -> dict:
    rows = con.execute("""SELECT id,title,date FROM articles
                          WHERE length(title)>=12 AND length(title)<=100
                          ORDER BY id""").fetchall()
    rng = random.Random(seed)
    sampled = rng.sample(rows, min(sample_size, len(rows)))
    results = {}
    for mode in modes:
        if mode != "lexical" and dense is None:
            continue
        cases = []
        for row in sampled:
            started = time.perf_counter()
            hits = search(con, row["title"], mode, top_k, dense)
            latency = (time.perf_counter() - started) * 1000
            found = [hit["article_id"] for hit in hits]
            cases.append({"article_id": row["id"], "title": row["title"],
                          "hit": row["id"] in found, "rank": found.index(row["id"]) + 1 if row["id"] in found else None,
                          "latency_ms": round(latency, 2)})
        times = sorted(item["latency_ms"] for item in cases)
        results[mode] = {"recall_at_k": sum(item["hit"] for item in cases) / len(cases),
                         "median_latency_ms": times[len(times) // 2],
                         "p95_latency_ms": times[min(len(times) - 1, int(len(times) * .95))],
                         "cases": cases}
    return {"purpose": "infrastructure diagnostic; title appears in the index text and this is not QA accuracy",
            "sample_size": len(sampled), "seed": seed, "top_k": top_k, "modes": results}

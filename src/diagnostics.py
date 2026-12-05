from __future__ import annotations

import json
import random
import sqlite3
from collections import Counter


def corpus_report(con: sqlite3.Connection) -> dict:
    by_state = dict(con.execute("SELECT sdg_state,COUNT(*) FROM articles GROUP BY sdg_state").fetchall())
    missing = [dict(row) for row in con.execute(
        "SELECT id,relpath,title,date,url FROM articles WHERE sdg_state='unavailable' ORDER BY relpath")]
    tags = [dict(row) for row in con.execute(
        "SELECT code,COUNT(*) frequency FROM labels GROUP BY code ORDER BY frequency DESC")]
    return {"articles": con.execute("SELECT COUNT(*) FROM articles").fetchone()[0],
            "chunks": con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "sdg_states": by_state,
            "date_min": con.execute("SELECT MIN(date) FROM articles").fetchone()[0],
            "date_max": con.execute("SELECT MAX(date) FROM articles").fetchone()[0],
            "accounts": con.execute("SELECT COUNT(DISTINCT account) FROM articles").fetchone()[0],
            "missing_urls": con.execute("SELECT COUNT(*) FROM articles WHERE url='' ").fetchone()[0],
            "empty_articles": con.execute("SELECT COUNT(*) FROM articles WHERE body_chars=0").fetchone()[0],
            "missing_sdg": missing, "label_frequencies": tags}


def label_workload(con: sqlite3.Connection, code: str, seed: int = 407) -> dict:
    universe = [row[0] for row in con.execute("SELECT id FROM articles WHERE sdg_state!='unavailable'")]
    matched = {row[0] for row in con.execute("SELECT article_id FROM labels WHERE code=?", (code,))}
    rng = random.Random(seed)
    random_match = set(rng.sample(universe, min(len(matched), len(universe))))
    wrong_pool = [item for item in universe if item not in matched]
    wrong = set(rng.sample(wrong_pool, min(len(matched), len(wrong_pool))))
    return {"code": code, "seed": seed, "universe": len(universe),
            "matched": len(matched), "selectivity": len(matched) / len(universe) if universe else 0,
            "existing_ids": sorted(matched), "random_ids": sorted(random_match),
            "wrong_ids": sorted(wrong),
            "note": "Random and wrong sets preserve only positive count; they are stress tests, not label accuracy estimates."}

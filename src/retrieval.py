from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import time
from pathlib import Path

import numpy as np

from .corpus import connect


def terms(query: str) -> list[str]:
    result: list[str] = []
    for word in re.findall(r"[\u4e00-\u9fff]+|[A-Za-z0-9]+", query):
        if re.match(r"[\u4e00-\u9fff]", word):
            result.extend(word[i:i + 3] for i in range(max(0, len(word) - 2)))
            if len(word) >= 4:
                result.append(word[:min(len(word), 10)])
        elif len(word) >= 3:
            result.append(word)
    return list(dict.fromkeys(result))[:24]


POST_FILTER_MAX_CANDIDATES = 2000
FILTERED_SCAN_MAX_FRACTION = 0.25


def lexical(con: sqlite3.Connection, query: str, limit: int = 30,
            label: str | None = None, article_ids: list[str] | None = None,
            offset: int = 0) -> list[dict]:
    words = terms(query)
    if not words:
        return []
    expression = " OR ".join('"' + w.replace('"', '') + '"' for w in words)
    params: list = [expression]
    where = ["chunk_fts MATCH ?"]
    if label:
        where.append("EXISTS (SELECT 1 FROM labels l WHERE l.article_id=f.article_id AND l.code=?)")
        params.append(label)
    if article_ids is not None:
        if not article_ids:
            return []
        where.append("f.article_id IN (" + ",".join("?" for _ in article_ids) + ")")
        params.extend(article_ids)
    params.extend((limit, offset))
    sql = f"""SELECT f.chunk_id, f.article_id, a.title, a.date, a.url, c.text,
                     bm25(chunk_fts, 2.0, 1.0) AS score
              FROM chunk_fts f JOIN chunks c ON c.id=f.chunk_id
              JOIN articles a ON a.id=f.article_id
              WHERE a.url<>'' AND {' AND '.join(where)} ORDER BY score, f.rowid LIMIT ? OFFSET ?"""
    return [dict(row) for row in con.execute(sql, params)]


def lexical_articles(con: sqlite3.Connection, query: str, limit: int,
                     label: str | None = None) -> list[dict]:
    if limit <= 0:
        return []
    batch_size = min(512, max(32, limit * 2))
    offset = 0
    seen: set[str] = set()
    articles: list[dict] = []
    while len(articles) < limit:
        batch = lexical(con, query, batch_size, label, offset=offset)
        for hit in batch:
            if hit["article_id"] not in seen:
                seen.add(hit["article_id"])
                articles.append(hit)
                if len(articles) >= limit:
                    break
        offset += len(batch)
        if len(batch) < batch_size:
            break
    return articles


def build_vectors(db_path: Path, out: Path, model_name: str, limit: int | None = None) -> dict:
    from fastembed import TextEmbedding

    con = connect(db_path)
    query = "SELECT id,title,summary FROM articles ORDER BY id"
    if limit:
        query += f" LIMIT {int(limit)}"
    rows = con.execute(query).fetchall()
    ids = [row["id"] for row in rows]
    texts = []
    for row in rows:
        excerpt = con.execute("SELECT text FROM chunks WHERE article_id=? ORDER BY ordinal LIMIT 1",
                              (row["id"],)).fetchone()
        texts.append((row["title"] + "。" + (row["summary"] or (excerpt[0] if excerpt else "")))[:900])
    cache = Path(os.environ.get("ISA407_MODEL_CACHE", str(out / "model_cache")))
    model = TextEmbedding(model_name=model_name, cache_dir=str(cache),
                          local_files_only=False)
    started = time.perf_counter()
    vectors = np.asarray(list(model.embed(texts, batch_size=64)), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors /= np.maximum(norms, 1e-8)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "vectors.npy", vectors)
    (out / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    manifest = {"model": model_name, "articles": len(ids), "dimension": vectors.shape[1],
                "embedding_seconds": round(time.perf_counter() - started, 2),
                "unit": "article", "text": "title plus summary or first passage, truncated to 900 characters"}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    con.close()
    return manifest


class DenseIndex:
    def __init__(self, folder: Path):
        from fastembed import TextEmbedding

        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        self.ids = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
        self.vectors = np.load(folder / "vectors.npy", mmap_mode="r")
        if len(self.ids) != len(self.vectors):
            raise ValueError("Vector index IDs and matrix rows differ")
        self.id_to_index = {article_id: i for i, article_id in enumerate(self.ids)}
        cache = Path(os.environ.get("ISA407_MODEL_CACHE", str(folder / "model_cache")))
        self.model = TextEmbedding(model_name=self.manifest["model"],
                                   cache_dir=str(cache), local_files_only=True)

    def search(self, query: str, limit: int = 50, allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if limit <= 0 or not self.ids or allowed is not None and not allowed:
            return []
        vector = next(iter(self.model.query_embed(query))).astype(np.float32)
        vector /= max(np.linalg.norm(vector), 1e-8)
        if allowed is None:
            indices = np.arange(len(self.ids))
            scores = self.vectors @ vector
        else:
            indices = np.fromiter((self.id_to_index[item] for item in allowed
                                   if item in self.id_to_index), dtype=np.intp)
            if len(indices) == 0:
                return []
            if len(indices) < FILTERED_SCAN_MAX_FRACTION * len(self.ids):
                indices.sort()
                scores = np.empty(len(indices), dtype=np.float32)
                for start in range(0, len(indices), 8192):
                    stop = min(start + 8192, len(indices))
                    scores[start:stop] = self.vectors[indices[start:stop]] @ vector
            else:
                scores = self.vectors @ vector
                permitted = np.zeros(len(self.ids), dtype=bool)
                permitted[indices] = True
                scores[~permitted] = -math.inf
                indices = np.arange(len(self.ids))
        count = min(limit, len(scores))
        top = np.argpartition(scores, -count)[-count:]
        top = top[np.argsort(scores[top])[::-1]]
        return [(self.ids[int(indices[i])], float(scores[i])) for i in top
                if math.isfinite(scores[i])]


def _search_core(con: sqlite3.Connection, query: str, mode: str, top_k: int,
                 dense: DenseIndex | None, label: str | None) -> list[dict]:
    if mode not in {"lexical", "dense", "hybrid"}:
        raise ValueError(f"Unknown mode: {mode}")
    if mode != "lexical" and dense is None:
        raise ValueError("Dense or hybrid search requires --vectors")
    allowed = None
    if label:
        allowed = {row[0] for row in con.execute("SELECT article_id FROM labels WHERE code=?", (label,))}
        if not allowed:
            return []
    candidate_count = top_k if mode == "lexical" else max(80, top_k)
    lexical_hits = []
    if mode == "lexical":
        lexical_hits = lexical_articles(con, query, top_k, label)
    elif mode == "hybrid":
        lexical_hits = lexical(con, query, candidate_count, label)
        if len({hit["article_id"] for hit in lexical_hits}) < top_k:
            lexical_hits = lexical_articles(con, query, top_k, label)
    dense_hits = dense.search(query, candidate_count, allowed) if dense and mode != "lexical" else []
    if mode == "lexical":
        return lexical_hits[:top_k]
    dense_ids = [item[0] for item in dense_hits]
    dense_passages = lexical(con, query, max(100, top_k), label, dense_ids)
    best_by_article: dict[str, dict] = {}
    for hit in dense_passages:
        best_by_article.setdefault(hit["article_id"], hit)
    for article_id, score in dense_hits:
        if article_id not in best_by_article:
            row = con.execute("""SELECT c.id chunk_id,a.id article_id,a.title,a.date,a.url,c.text
                                 FROM articles a JOIN chunks c ON c.article_id=a.id
                                 WHERE a.id=? AND a.url<>'' ORDER BY c.ordinal LIMIT 1""", (article_id,)).fetchone()
            if row:
                best_by_article[article_id] = dict(row)
    if mode == "dense":
        return [dict(best_by_article[a], score=s) for a, s in dense_hits if a in best_by_article][:top_k]
    rank: dict[str, float] = {}
    passage: dict[str, dict] = {}
    lexical_seen: set[str] = set()
    lexical_rank = 0
    for hit in lexical_hits:
        article_id = hit["article_id"]
        if article_id in lexical_seen:
            continue
        lexical_seen.add(article_id)
        lexical_rank += 1
        rank[article_id] = rank.get(article_id, 0) + 2 / (60 + lexical_rank)
        passage.setdefault(article_id, hit)
    for i, (article_id, _) in enumerate(dense_hits):
        rank[article_id] = rank.get(article_id, 0) + 1 / (60 + i + 1)
        passage.setdefault(article_id, best_by_article.get(article_id))
    return [dict(passage[a], score=score) for a, score in sorted(rank.items(), key=lambda x: -x[1])
            if passage.get(a)][:top_k]


def search(con: sqlite3.Connection, query: str, mode: str = "lexical", top_k: int = 5,
           dense: DenseIndex | None = None, label: str | None = None,
           filter_strategy: str = "pre", diagnostics: dict | None = None) -> list[dict]:
    if filter_strategy not in {"pre", "post"}:
        raise ValueError("filter_strategy must be pre or post")
    if not label or filter_strategy == "pre":
        return _search_core(con, query, mode, top_k, dense, label)
    total = con.execute("SELECT COUNT(*) FROM articles").fetchone()[0]
    matched = con.execute("SELECT COUNT(DISTINCT article_id) FROM labels WHERE code=?", (label,)).fetchone()[0]
    if not matched:
        return []
    selectivity = matched / total
    ceiling = min(total, POST_FILTER_MAX_CANDIDATES)
    probe = min(ceiling, max(top_k, math.ceil(top_k / selectivity)))
    allowed = {row[0] for row in con.execute("SELECT article_id FROM labels WHERE code=?", (label,))}
    while True:
        candidates = _search_core(con, query, mode, probe, dense, None)
        qualified = [item for item in candidates if item["article_id"] in allowed]
        exhausted = len(candidates) < probe
        capped = probe == ceiling and ceiling < total and not exhausted and len(qualified) < top_k
        if diagnostics is not None:
            diagnostics.update({"candidate_count": len(candidates), "candidate_cap": ceiling,
                                "capped": capped, "selectivity": selectivity})
        if len(qualified) >= top_k or probe >= ceiling or exhausted:
            return qualified[:top_k]
        probe = min(ceiling, probe * 2)

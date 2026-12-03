from __future__ import annotations

import math
import hashlib
import re
import sqlite3
from datetime import date

from .vector_index import DenseIndex, build_vectors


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
YEAR = re.compile(r"(?<!\d)20\d{2}(?!\d)")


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


def _query_year(query: str) -> str | None:
    years = set(YEAR.findall(query))
    return next(iter(years)) if len(years) == 1 else None


def _matches_year(con: sqlite3.Connection, hit: dict, year: str) -> bool:
    title_years = set(YEAR.findall(hit["title"] or ""))
    if title_years and year not in title_years:
        return False
    if year in title_years or (hit["date"] or "").startswith(year):
        return True
    return con.execute("""SELECT 1 FROM chunks WHERE article_id=? AND instr(text, ?) > 0
                          LIMIT 1""", (hit["article_id"], year)).fetchone() is not None


def _copy_signature(con: sqlite3.Connection, article_id: str, title: str) -> str | None:
    body = "\n".join(row[0] for row in con.execute(
        "SELECT text FROM chunks WHERE article_id=? ORDER BY ordinal", (article_id,)))
    lines = body.splitlines()
    if (len(lines) >= 3 and lines[0].strip() == title.strip()
            and "·" in lines[1] and re.search(r"20\d{2}-\d{2}-\d{2}", lines[1])):
        lines = lines[2:]
    normalized = re.sub(r"\s+", "", "".join(lines))
    if len(normalized) < 200:
        return None
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _near_publication(left: str | None, right: str | None) -> bool:
    try:
        return abs((date.fromisoformat(left) - date.fromisoformat(right)).days) <= 7
    except (TypeError, ValueError):
        return False


def _curated_lexical_articles(con: sqlite3.Connection, query: str, top_k: int,
                              label: str | None) -> list[dict]:
    year = _query_year(query)
    pool_size = max(top_k + min(50, top_k), 100 if year else 50)
    candidates = lexical_articles(con, query, pool_size, label)
    if year:
        candidates = [hit for hit in candidates if _matches_year(con, hit, year)]
    collisions: dict[str, int] = {}
    signatures: dict[str, str | None] = {}
    selected: list[dict] = []
    for hit in candidates:
        key = (hit["title"] or "").strip()
        prior = collisions.get(key)
        if prior is not None:
            if hit["article_id"] not in signatures:
                signatures[hit["article_id"]] = _copy_signature(
                    con, hit["article_id"], hit["title"] or "")
            signature = signatures[hit["article_id"]]
            for index in range(prior, len(selected)):
                other = selected[index]
                if (other["title"] or "").strip() != key or not _near_publication(
                        other["date"], hit["date"]):
                    continue
                if other["article_id"] not in signatures:
                    signatures[other["article_id"]] = _copy_signature(
                        con, other["article_id"], other["title"] or "")
                other_signature = signatures[other["article_id"]]
                if signature is not None and signature == other_signature:
                    other.setdefault("alternate_sources", []).append(
                        {"article_id": hit["article_id"], "date": hit["date"],
                         "url": hit["url"]})
                    break
            else:
                selected.append(hit)
        else:
            collisions[key] = len(selected)
            selected.append(hit)
    return selected[:top_k]


def _search_core(con: sqlite3.Connection, query: str, mode: str, top_k: int,
                 dense: DenseIndex | None, label: str | None) -> list[dict]:
    if mode not in {"lexical", "dense", "hybrid"}:
        raise ValueError(f"Unknown mode: {mode}")
    if mode != "lexical" and dense is None:
        raise ValueError("Dense or hybrid search requires --vectors")
    if dense is not None and mode != "lexical" and hasattr(dense, "validate_corpus"):
        dense.validate_corpus(con)
    allowed = None
    if label:
        allowed = {row[0] for row in con.execute("SELECT article_id FROM labels WHERE code=?", (label,))}
        if not allowed:
            return []
    candidate_count = top_k if mode == "lexical" else max(80, top_k)
    lexical_hits = []
    if mode == "lexical":
        lexical_hits = _curated_lexical_articles(con, query, top_k, label)
    elif mode == "hybrid":
        lexical_hits = lexical(con, query, candidate_count, label)
        if len({hit["article_id"] for hit in lexical_hits}) < top_k:
            lexical_hits = lexical_articles(con, query, top_k, label)
    dense_hits = []
    if dense and mode != "lexical":
        if getattr(dense, "unit", "article") in {"chunk", "window"}:
            probe = min(len(dense.ids), max(100, candidate_count * 4))
            while True:
                passage_hits = dense.search(query, probe, allowed)
                seen_articles = {item_id.split(":", 1)[0] for item_id, _ in passage_hits}
                if len(seen_articles) >= candidate_count or probe >= min(len(dense.ids), 4000):
                    break
                probe = min(len(dense.ids), 4000, probe * 2)
            dense_hits = passage_hits
        else:
            dense_hits = dense.search(query, candidate_count, allowed)
    if mode == "lexical":
        return lexical_hits[:top_k]
    if dense and getattr(dense, "unit", "article") in {"chunk", "window"}:
        best_by_article: dict[str, dict] = {}
        for item_id, score in dense_hits:
            if dense.unit == "window":
                chunk_id, start, end = dense.window_metadata[dense.id_to_index[item_id]]
            else:
                chunk_id, start, end = item_id, None, None
            article_id = chunk_id.split(":", 1)[0]
            if article_id in best_by_article:
                continue
            row = con.execute("""SELECT c.id chunk_id,a.id article_id,a.title,a.date,a.url,c.text
                                 FROM chunks c JOIN articles a ON a.id=c.article_id
                                 WHERE c.id=? AND a.url<>''""", (chunk_id,)).fetchone()
            if row:
                hit = dict(row, score=score)
                if dense.unit == "window":
                    hit["text"] = hit["text"][start:end]
                    hit["window_id"] = item_id
                best_by_article[article_id] = hit
            if len(best_by_article) >= candidate_count:
                break
        if mode == "dense":
            return list(best_by_article.values())[:top_k]
        dense_hits = [(article_id, hit["score"]) for article_id, hit in best_by_article.items()]
    else:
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

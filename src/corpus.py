from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from pathlib import Path

import yaml


FRONT = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
OCR = re.compile(r'<details data-sdg-ocr="true">(.*?)</details>', re.S)
LINK = re.compile(r"!?\[([^]]*)\]\([^)]+\)")
IMAGE = re.compile(r"!\[[^]]*\]\([^)]+\)")
SOURCE_LINK = re.compile(r"(?m)^>\s*原文地址:\s*\[([^]]+)\]\([^)]+\)")
HEADER_DATE = re.compile(r"\b(20\d{2}-\d{2}-\d{2})\b")


def read_markdown(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8-sig", errors="replace")
    match = FRONT.match(text)
    if not match:
        title = re.search(r"(?m)^#\s+(.+)$", text)
        source = SOURCE_LINK.search(text)
        date = HEADER_DATE.search(text[:1000])
        return {"title": title.group(1).strip() if title else path.stem,
                "url": source.group(1).strip() if source else "",
                "date": date.group(1) if date else ""}, text
    try:
        meta = yaml.safe_load(match.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return meta if isinstance(meta, dict) else {}, text[match.end():]


def plain_text(body: str) -> str:
    body = OCR.sub("", body)
    body = IMAGE.sub("", body)
    body = LINK.sub(r"\1", body)
    body = re.sub(r"(?m)^\s*([#>*-]|\d+\.)\s*", "", body)
    body = re.sub(r"<[^>]+>", " ", body)
    return re.sub(r"[ \t]+", " ", body).strip()


def paragraphs(body: str, max_chars: int = 750) -> list[str]:
    parts = [plain_text(p) for p in re.split(r"\n\s*\n", body)]
    parts = [p for p in parts if len(p) >= 20]
    chunks: list[str] = []
    current = ""
    for part in parts:
        while len(part) > max_chars:
            cut = max(part.rfind("。", 0, max_chars), part.rfind(". ", 0, max_chars))
            cut = cut + 1 if cut > max_chars // 2 else max_chars
            if current:
                chunks.append(current)
                current = ""
            chunks.append(part[:cut].strip())
            part = part[cut:].strip()
        if len(current) + len(part) + 1 > max_chars and current:
            chunks.append(current)
            current = ""
        current = f"{current}\n{part}".strip()
    if current:
        chunks.append(current)
    return chunks


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    return con


def initialize(con: sqlite3.Connection) -> None:
    con.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS articles (
          id TEXT PRIMARY KEY, relpath TEXT UNIQUE, title TEXT, account TEXT,
          date TEXT, url TEXT, summary TEXT, sdg_state TEXT, ocr_state TEXT,
          body_chars INTEGER, source_sha256 TEXT, derived_sha256 TEXT
        );
        CREATE TABLE IF NOT EXISTS chunks (
          id TEXT PRIMARY KEY, article_id TEXT, ordinal INTEGER, text TEXT,
          FOREIGN KEY(article_id) REFERENCES articles(id)
        );
        CREATE TABLE IF NOT EXISTS labels (
          article_id TEXT, code TEXT, level TEXT, reason TEXT,
          PRIMARY KEY(article_id, code)
        );
        CREATE INDEX IF NOT EXISTS chunks_article ON chunks(article_id);
        CREATE INDEX IF NOT EXISTS labels_code ON labels(code);
        CREATE TABLE IF NOT EXISTS fts_rowids (
          chunk_id TEXT PRIMARY KEY, fts_rowid INTEGER UNIQUE
        );
        CREATE TABLE IF NOT EXISTS corpus_version (
          id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL
        );
        INSERT OR IGNORE INTO corpus_version VALUES (1, 0);
        CREATE VIRTUAL TABLE IF NOT EXISTS chunk_fts USING fts5(
          title, text, article_id UNINDEXED, chunk_id UNINDEXED,
          tokenize='trigram'
        );
    """)
    columns = {row["name"] for row in con.execute("PRAGMA table_info(articles)")}
    if "derived_sha256" not in columns:
        con.execute("ALTER TABLE articles ADD COLUMN derived_sha256 TEXT")
    mapped = con.execute("SELECT COUNT(*) FROM fts_rowids").fetchone()[0]
    indexed = con.execute("SELECT COUNT(*) FROM chunk_fts").fetchone()[0]
    if mapped != indexed:
        con.execute("DELETE FROM fts_rowids")
        con.execute("INSERT INTO fts_rowids SELECT chunk_id, rowid FROM chunk_fts")


def repair_metadata(con: sqlite3.Connection, raw_root: Path) -> dict:
    initialize(con)
    con.commit()
    rows = con.execute("SELECT id,relpath,title,url,date FROM articles WHERE url='' OR date='' ").fetchall()
    fixed_urls = fixed_dates = 0
    changed = False
    for row in rows:
        meta, _ = read_markdown(raw_root / row["relpath"])
        url = str(meta.get("url") or "").strip()
        date = str(meta.get("date") or "")[:10]
        if not date:
            match = re.match(r"(\d{4})(\d{2})(\d{2})_", Path(row["relpath"]).name)
            if match:
                date = "-".join(match.groups())
        title = str(meta.get("title") or "").strip()
        con.execute("UPDATE articles SET title=COALESCE(NULLIF(?,''),title),date=COALESCE(NULLIF(?,''),date),url=COALESCE(NULLIF(?,''),url) WHERE id=?",
                    (title, date, url, row["id"]))
        if title and title != row["title"]:
            con.execute("""UPDATE chunk_fts SET title=? WHERE rowid IN (
                        SELECT m.fts_rowid FROM fts_rowids m JOIN chunks c ON c.id=m.chunk_id
                        WHERE c.article_id=?)""", (title, row["id"]))
        changed |= bool((title and title != row["title"]) or (url and url != row["url"])
                        or (date and date != row["date"]))
        fixed_urls += bool(url)
        fixed_dates += bool(date)
    if changed:
        con.execute("UPDATE corpus_version SET revision=revision+1 WHERE id=1")
    con.commit()
    return {"examined": len(rows), "recovered_urls": fixed_urls, "recovered_dates": fixed_dates}


def _delete_article(con: sqlite3.Connection, article_id: str) -> None:
    con.execute("""DELETE FROM chunk_fts WHERE rowid IN (
                SELECT m.fts_rowid FROM fts_rowids m JOIN chunks c ON c.id=m.chunk_id
                WHERE c.article_id=?)""", (article_id,))
    con.execute("DELETE FROM fts_rowids WHERE chunk_id IN (SELECT id FROM chunks WHERE article_id=?)",
                (article_id,))
    con.execute("DELETE FROM chunks WHERE article_id=?", (article_id,))
    con.execute("DELETE FROM labels WHERE article_id=?", (article_id,))
    con.execute("DELETE FROM articles WHERE id=?", (article_id,))


def ingest(raw_root: Path, sdg_root: Path, db_path: Path, limit: int | None = None,
           prune_missing: bool = False) -> dict:
    if not raw_root.is_dir():
        raise ValueError(f"Article directory does not exist: {raw_root}")
    if prune_missing and limit is not None:
        raise ValueError("Cannot prune missing articles during a limited ingestion")
    files = sorted(raw_root.rglob("*.md"))
    if not files:
        raise ValueError(f"Article directory contains no Markdown files: {raw_root}")
    if limit is not None:
        files = files[:limit]
    con = connect(db_path)
    initialize(con)
    con.commit()
    con.execute("PRAGMA synchronous=NORMAL")
    counts = {"articles": 0, "updated": 0, "chunks": 0, "already_imported": 0, "sdg_available": 0,
              "sdg_empty": 0, "sdg_unavailable": 0, "missing_url": 0,
              "empty_body": 0, "parse_errors": 0, "missing_source_files": 0, "deleted": 0}
    seen_ids: set[str] = set()
    for path in files:
        rel = path.relative_to(raw_root)
        try:
            article_id = hashlib.sha256(str(rel).encode("utf-8")).hexdigest()[:16]
            seen_ids.add(article_id)
            source_sha = hashlib.sha256(path.read_bytes()).hexdigest()
            derived = sdg_root / rel
            derived_sha = hashlib.sha256(derived.read_bytes()).hexdigest() if derived.exists() else None
            existing = con.execute("SELECT source_sha256,derived_sha256 FROM articles WHERE id=?",
                                   (article_id,)).fetchone()
            if existing and existing["source_sha256"] == source_sha and existing["derived_sha256"] == derived_sha:
                counts["already_imported"] += 1
                continue
            meta, body = read_markdown(path)
            derived_meta, derived_body = read_markdown(derived) if derived.exists() else ({}, "")
            title = str(meta.get("title") or path.stem).strip()
            url = str(meta.get("url") or "").strip()
            date = str(meta.get("date") or "")[:10]
            labels = derived_meta.get("sdg_tags") or []
            if not derived.exists():
                state = "unavailable"
            elif labels:
                state = "available"
            else:
                state = "empty"
            clean = plain_text(body)
            ocr_match = OCR.search(derived_body)
            ocr = plain_text(ocr_match.group(1)) if ocr_match else ""
            if not clean:
                counts["empty_body"] += 1
            if not url:
                counts["missing_url"] += 1
            con.execute("SAVEPOINT article")
            if existing:
                _delete_article(con, article_id)
            con.execute("INSERT INTO articles VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (article_id, str(rel), title, str(meta.get("account") or ""),
                         date, url, str(derived_meta.get("summary") or ""), state,
                         str((derived_meta.get("sdg_ocr") or {}).get("status") or ""),
                         len(clean), source_sha, derived_sha))
            for label in labels if isinstance(labels, list) else []:
                if isinstance(label, dict) and label.get("code"):
                    con.execute("INSERT OR IGNORE INTO labels VALUES (?,?,?,?)",
                                (article_id, str(label["code"]),
                                 str(label.get("level") or ""), str(label.get("reason") or "")))
            all_chunks = paragraphs(body)
            if ocr:
                all_chunks += ["[图片 OCR] " + x for x in paragraphs(ocr)]
            for ordinal, chunk in enumerate(all_chunks):
                chunk_id = f"{article_id}:{ordinal}"
                con.execute("INSERT INTO chunks VALUES (?,?,?,?)",
                            (chunk_id, article_id, ordinal, chunk))
                cursor = con.execute("INSERT INTO chunk_fts VALUES (?,?,?,?)",
                                     (title, chunk, article_id, chunk_id))
                con.execute("INSERT INTO fts_rowids VALUES (?,?)", (chunk_id, cursor.lastrowid))
            counts["articles"] += 1
            counts["updated"] += bool(existing)
            counts["chunks"] += len(all_chunks)
            counts[f"sdg_{state}"] += 1
            con.execute("RELEASE SAVEPOINT article")
        except (OSError, ValueError, TypeError, sqlite3.Error) as exc:
            if con.in_transaction:
                try:
                    con.execute("ROLLBACK TO SAVEPOINT article")
                    con.execute("RELEASE SAVEPOINT article")
                except sqlite3.Error:
                    pass
            counts["parse_errors"] += 1
            if counts["parse_errors"] <= 10:
                print(f"Skipped {rel}: {exc}")
        if counts["articles"] and counts["articles"] % 500 == 0:
            con.commit()
            print(f"Imported {counts['articles']}/{len(files)}", flush=True)
    if limit is None:
        missing = [row[0] for row in con.execute("SELECT id FROM articles") if row[0] not in seen_ids]
        counts["missing_source_files"] = len(missing)
        if prune_missing:
            for article_id in missing:
                con.execute("SAVEPOINT article")
                try:
                    _delete_article(con, article_id)
                    con.execute("RELEASE SAVEPOINT article")
                    counts["deleted"] += 1
                except sqlite3.Error:
                    con.execute("ROLLBACK TO SAVEPOINT article")
                    con.execute("RELEASE SAVEPOINT article")
                    raise
    if counts["articles"] or counts["deleted"]:
        con.execute("UPDATE corpus_version SET revision=revision+1 WHERE id=1")
    con.commit()
    con.close()
    return counts

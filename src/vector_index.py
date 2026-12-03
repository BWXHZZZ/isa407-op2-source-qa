from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
import sys
import time
import uuid
import warnings
from pathlib import Path

import numpy as np

from .corpus import connect, initialize


FILTERED_SCAN_MAX_FRACTION = 0.25


def corpus_fingerprint(con: sqlite3.Connection, include_chunks: bool = False) -> str:
    """Fingerprint the metadata and source hashes used to derive vector text."""
    digest = hashlib.sha256()
    for row in con.execute("""SELECT id,title,summary,date,url,source_sha256,derived_sha256
                              FROM articles ORDER BY id"""):
        digest.update(json.dumps(tuple(row), ensure_ascii=False,
                                 separators=(",", ":")).encode("utf-8"))
        digest.update(b"\n")
    if include_chunks:
        for row in con.execute("SELECT id,text FROM chunks ORDER BY id"):
            digest.update(json.dumps(tuple(row), ensure_ascii=False,
                                     separators=(",", ":")).encode("utf-8"))
            digest.update(b"\n")
    return digest.hexdigest()


def corpus_revision(con: sqlite3.Connection) -> int | None:
    try:
        row = con.execute("SELECT revision FROM corpus_version WHERE id=1").fetchone()
    except sqlite3.OperationalError:
        return None
    return int(row[0]) if row else None


def _vector_rows(con: sqlite3.Connection, unit: str, limit: int | None):
    if unit == "article":
        query = """SELECT a.id,a.title,a.summary,c.text FROM articles a
                   LEFT JOIN chunks c ON c.article_id=a.id AND c.ordinal=0 ORDER BY a.id"""
    else:
        query = """SELECT c.id,a.title,c.text FROM chunks c
                   JOIN articles a ON a.id=c.article_id ORDER BY c.id"""
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    for row in con.execute(query):
        if unit == "article":
            item_id, title, summary, first = row
            yield item_id, (title + "。" + (summary or first or ""))[:900]
        else:
            item_id, title, passage = row
            yield item_id, title + "。" + passage


def _window_tokenizer(model):
    from tokenizers import Tokenizer

    model_dir = Path(model.model._model_dir)
    config = json.loads((model_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
    token_limit = int(config.get("max_length") or config["model_max_length"])
    if token_limit < 8:
        raise ValueError("Embedding model token limit is too small for windows")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, token_limit


def _window_rows(con: sqlite3.Connection, tokenizer, token_limit: int,
                 limit: int | None = None):
    query = """SELECT c.id,a.title,c.text FROM chunks c
               JOIN articles a ON a.id=c.article_id ORDER BY c.id"""
    if limit is not None:
        query += f" LIMIT {int(limit)}"
    for chunk_id, title, passage in con.execute(query):
        prefix = title + "。"
        source = prefix + passage
        encoded = tokenizer.encode(source)
        offsets = [pair for pair in encoded.offsets if pair[1] > pair[0]]
        payload_limit = token_limit - 2
        overlap = min(24, max(1, payload_limit // 4))
        start_token = 0
        ordinal = 0
        while start_token < len(offsets):
            end_token = min(start_token + payload_limit, len(offsets))
            start_char = offsets[start_token][0]
            end_char = offsets[end_token - 1][1]
            window_text = source[start_char:end_char]
            while end_token > start_token + 1 and len(tokenizer.encode(window_text).ids) > token_limit:
                end_token -= 1
                end_char = offsets[end_token - 1][1]
                window_text = source[start_char:end_char]
            if len(tokenizer.encode(window_text).ids) > token_limit:
                raise ValueError(f"Cannot fit window for {chunk_id}")
            passage_start = max(0, start_char - len(prefix))
            passage_end = max(0, end_char - len(prefix))
            if passage_end > passage_start:
                yield (f"{chunk_id}@{ordinal}", chunk_id, passage_start,
                       passage_end, window_text)
            ordinal += 1
            if end_token == len(offsets):
                break
            start_token = max(start_token + 1, end_token - overlap)


def _build_window_vectors(con: sqlite3.Connection, db_path: Path, out: Path,
                          model, model_name: str, cache: Path, limit: int | None,
                          backend: str, fingerprint: str, revision: int | None,
                          reuse_chunks: Path | None) -> dict:
    tokenizer, token_limit = _window_tokenizer(model)
    full_fingerprint = corpus_fingerprint(con, include_chunks=True)
    source = None
    source_lookup = None
    if reuse_chunks is not None:
        source = DenseIndex(reuse_chunks)
        if source.unit != "chunk" or source.manifest["model"] != model_name:
            raise ValueError("Reusable vectors must be chunk vectors from the same model")
        source.validate_corpus(con)
        source_lookup = source.id_to_index
    out.mkdir(parents=True, exist_ok=True)
    build_id = uuid.uuid4().hex[:12]
    files = {"vectors": f"vectors_{build_id}.npy", "ids": f"ids_{build_id}.json",
             "windows": f"windows_{build_id}.jsonl"}
    if backend == "usearch":
        files["index"] = f"index_{build_id}.usearch"
    started = time.perf_counter()
    count = sum(1 for _ in _window_rows(con, tokenizer, token_limit, limit))
    if count == 0:
        raise ValueError("Cannot build windows from an empty corpus")
    dimension = model.embedding_size
    matrix = np.lib.format.open_memmap(out / files["vectors"], mode="w+",
                                        dtype=np.float32, shape=(count, dimension))
    ann = None
    if backend == "usearch":
        from usearch.index import Index
        ann = Index(ndim=dimension, metric="cos", dtype="f32",
                    connectivity=16, expansion_search=64)
    written = 0
    reused = 0
    rows = iter(_window_rows(con, tokenizer, token_limit, limit))
    with (out / files["ids"]).open("w", encoding="utf-8") as id_stream, \
         (out / files["windows"]).open("w", encoding="utf-8") as metadata_stream:
        id_stream.write("[")
        while written < count:
            batch = []
            for _ in range(min(256, count - written)):
                try:
                    batch.append(next(rows))
                except StopIteration:
                    break
            if not batch:
                break
            vectors = np.empty((len(batch), dimension), dtype=np.float32)
            new_positions = []
            for pos, (window_id, chunk_id, _, _, _) in enumerate(batch):
                if source_lookup is not None and window_id.endswith("@0") and chunk_id in source_lookup:
                    vectors[pos] = source.vectors[source_lookup[chunk_id]]
                    reused += 1
                else:
                    new_positions.append(pos)
            if new_positions:
                embedded = np.asarray(list(model.embed([batch[i][4] for i in new_positions],
                                                       batch_size=256)), dtype=np.float32)
                if len(embedded) != len(new_positions):
                    raise ValueError("Embedding model returned the wrong number of windows")
                vectors[new_positions] = embedded
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
            matrix[written:written + len(batch)] = vectors
            if ann is not None:
                ann.add(np.arange(written, written + len(batch), dtype=np.uint64), vectors)
            for window_id, chunk_id, start, end, _ in batch:
                if written:
                    id_stream.write(",")
                id_stream.write(json.dumps(window_id, ensure_ascii=False))
                metadata_stream.write(json.dumps([chunk_id, start, end],
                                                 ensure_ascii=False) + "\n")
                written += 1
            if count >= 4096 and (written % 4096 < len(batch) or written == count):
                print(f"Embedded {written}/{count} windows ({reused} reused)",
                      file=sys.stderr, flush=True)
        id_stream.write("]")
    if written != count:
        raise ValueError(f"Corpus changed during window build: expected {count}, got {written}")
    matrix.flush()
    del matrix
    if ann is not None:
        ann.save(out / files["index"])
    if source is not None:
        source.close()
    check = connect(db_path)
    try:
        if corpus_fingerprint(check, include_chunks=True) != full_fingerprint or corpus_revision(check) != revision:
            raise ValueError("Corpus changed during window build; new index was not published")
    finally:
        check.close()
    manifest = {"model": model_name, "unit": "window", "backend": backend,
                "items": count, "dimension": dimension,
                "corpus_fingerprint": full_fingerprint, "fingerprint_scope": "articles_and_chunks",
                "corpus_revision": revision,
                "partial": limit is not None, "token_limit": token_limit,
                "overlap_tokens": min(24, max(1, (token_limit - 2) // 4)),
                "reused_chunk_vectors": reused,
                "embedding_seconds": round(time.perf_counter() - started, 2),
                "model_cache": os.path.relpath(cache, out), "files": files,
                "text": "token-bounded windows with offsets into source chunks"}
    pending = out / f"manifest_{build_id}.tmp"
    pending.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(pending, out / "manifest.json")
    return manifest


def build_vectors(db_path: Path, out: Path, model_name: str,
                  limit: int | None = None, unit: str = "article",
                  backend: str | None = None,
                  reuse_chunks: Path | None = None) -> dict:
    from fastembed import TextEmbedding

    if unit not in {"article", "chunk", "window"}:
        raise ValueError("unit must be article, chunk or window")
    backend = backend or ("usearch" if unit in {"chunk", "window"} else "exact")
    if backend not in {"exact", "usearch"}:
        raise ValueError("backend must be exact or usearch")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if reuse_chunks is not None and unit != "window":
        raise ValueError("--reuse-chunks requires --unit window")
    con = connect(db_path)
    initialize(con)
    con.commit()
    count = con.execute("SELECT COUNT(*) FROM " + ("articles" if unit == "article" else "chunks")).fetchone()[0]
    count = min(count, limit) if limit is not None else count
    if count == 0:
        con.close()
        raise ValueError("Cannot build vectors from an empty corpus")
    fingerprint = corpus_fingerprint(con)
    revision = corpus_revision(con)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(os.environ.get("ISA407_MODEL_CACHE", str(out / "model_cache"))).resolve()
    model = TextEmbedding(model_name=model_name, cache_dir=str(cache), local_files_only=False)
    if unit == "window":
        try:
            return _build_window_vectors(con, db_path, out, model, model_name, cache,
                                         limit, backend, fingerprint, revision, reuse_chunks)
        finally:
            con.close()
    build_id = uuid.uuid4().hex[:12]
    files = {"vectors": f"vectors_{build_id}.npy", "ids": f"ids_{build_id}.json"}
    if backend == "usearch":
        files["index"] = f"index_{build_id}.usearch"
    started = time.perf_counter()
    rows = iter(_vector_rows(con, unit, limit))
    matrix = None
    ann = None
    written = 0
    with (out / files["ids"]).open("w", encoding="utf-8") as id_stream:
        id_stream.write("[")
        while written < count:
            batch = []
            for _ in range(min(256, count - written)):
                try:
                    batch.append(next(rows))
                except StopIteration:
                    break
            if not batch:
                break
            vectors = np.asarray(list(model.embed([text for _, text in batch], batch_size=256)),
                                 dtype=np.float32)
            if len(vectors) != len(batch):
                raise ValueError("Embedding model returned the wrong number of vectors")
            vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-8)
            if matrix is None:
                matrix = np.lib.format.open_memmap(out / files["vectors"], mode="w+",
                                                    dtype=np.float32, shape=(count, vectors.shape[1]))
                if backend == "usearch":
                    from usearch.index import Index
                    ann = Index(ndim=vectors.shape[1], metric="cos", dtype="f32",
                                connectivity=16, expansion_search=64)
            if vectors.shape[1] != matrix.shape[1]:
                raise ValueError("Embedding dimensions changed during the build")
            matrix[written:written + len(batch)] = vectors
            if ann is not None:
                ann.add(np.arange(written, written + len(batch), dtype=np.uint64), vectors)
            for item_id, _ in batch:
                if written:
                    id_stream.write(",")
                id_stream.write(json.dumps(item_id, ensure_ascii=False))
                written += 1
            if count >= 4096 and (written % 4096 < len(batch) or written == count):
                print(f"Embedded {written}/{count} {unit}s", file=sys.stderr, flush=True)
        id_stream.write("]")
    if written != count:
        raise ValueError(f"Corpus changed during vector build: expected {count}, got {written}")
    matrix.flush()
    del matrix
    if ann is not None:
        ann.save(out / files["index"])
    con.close()
    check = connect(db_path)
    try:
        if corpus_fingerprint(check) != fingerprint or corpus_revision(check) != revision:
            raise ValueError("Corpus changed during vector build; new index was not published")
    finally:
        check.close()
    manifest = {"model": model_name, "unit": unit, "backend": backend, "items": count,
                "articles": count if unit == "article" else None,
                "dimension": vectors.shape[1], "corpus_fingerprint": fingerprint,
                "corpus_revision": revision, "partial": limit is not None,
                "embedding_seconds": round(time.perf_counter() - started, 2),
                "model_cache": os.path.relpath(cache, out), "files": files,
                "text": "title plus summary or first passage, truncated to 900 characters"
                        if unit == "article" else "title plus indexed passage; model token limit applies"}
    pending = out / f"manifest_{build_id}.tmp"
    pending.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(pending, out / "manifest.json")
    return manifest


class DenseIndex:
    def __init__(self, folder: Path, allow_partial: bool = False):
        from fastembed import TextEmbedding

        self.manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("partial") and not allow_partial:
            raise ValueError("Partial vector index is for smoke tests only; build the full index")
        self.unit = self.manifest.get("unit", "article")
        self.backend = self.manifest.get("backend", "exact")
        files = self.manifest.get("files", {})
        self.ids = json.loads((folder / files.get("ids", "ids.json")).read_text(encoding="utf-8"))
        self.vectors = np.load(folder / files.get("vectors", "vectors.npy"), mmap_mode="r")
        if len(self.ids) != len(self.vectors) or self.vectors.ndim != 2:
            raise ValueError("Vector index IDs and matrix rows differ")
        if self.manifest.get("dimension", self.vectors.shape[1]) != self.vectors.shape[1]:
            raise ValueError("Vector index dimension differs from manifest")
        self.id_to_index = {item_id: i for i, item_id in enumerate(self.ids)}
        self.article_to_indices: dict[str, list[int]] = {}
        self.window_metadata: list[tuple[str, int, int]] = []
        if self.unit == "window":
            with (folder / files["windows"]).open(encoding="utf-8") as metadata_stream:
                for line in metadata_stream:
                    chunk_id, start, end = json.loads(line)
                    self.window_metadata.append((chunk_id, start, end))
            if len(self.window_metadata) != len(self.ids):
                raise ValueError("Window metadata and vector matrix differ")
            for i, (window_id, (chunk_id, start, end)) in enumerate(zip(self.ids, self.window_metadata)):
                if not window_id.startswith(chunk_id + "@") or start < 0 or end <= start:
                    raise ValueError("Invalid window source mapping")
                self.article_to_indices.setdefault(chunk_id.split(":", 1)[0], []).append(i)
        elif self.unit == "chunk":
            for i, chunk_id in enumerate(self.ids):
                self.article_to_indices.setdefault(chunk_id.split(":", 1)[0], []).append(i)
        cache = Path(os.environ.get("ISA407_MODEL_CACHE", str(folder / self.manifest.get("model_cache", "model_cache"))))
        self.model = TextEmbedding(model_name=self.manifest["model"],
                                   cache_dir=str(cache), local_files_only=True)
        self.ann = None
        if self.backend == "usearch":
            from usearch.index import Index
            self.ann = Index(ndim=self.vectors.shape[1], metric="cos", dtype="f32")
            self.ann.view(folder / files["index"])
            if len(self.ann) != len(self.ids):
                raise ValueError("Approximate index and vector matrix differ")
        self._validated_state: tuple[str, int, int] | None = None

    def close(self) -> None:
        self.ann = None
        mapping = getattr(self.vectors, "_mmap", None)
        if mapping is not None:
            mapping.close()

    def validate_corpus(self, con: sqlite3.Connection) -> None:
        manifest = getattr(self, "manifest", {})
        db_path = str(con.execute("PRAGMA database_list").fetchone()[2])
        revision = corpus_revision(con)
        if manifest.get("corpus_revision") is not None and revision != manifest["corpus_revision"]:
            raise ValueError("Vector index is stale: corpus revision changed; rebuild vectors")
        state = (db_path, int(con.execute("PRAGMA data_version").fetchone()[0]), con.total_changes)
        if getattr(self, "_validated_state", None) == state:
            return
        fingerprint = manifest.get("corpus_fingerprint")
        if fingerprint:
            if corpus_fingerprint(con, include_chunks=manifest.get("fingerprint_scope") == "articles_and_chunks") != fingerprint:
                raise ValueError("Vector index is stale: corpus contents changed; rebuild vectors")
        else:
            if revision not in (None, 0):
                raise ValueError("Legacy vector index cannot verify corpus changes; rebuild vectors")
            expected = {row[0] for row in con.execute("SELECT id FROM articles")}
            if getattr(self, "unit", "article") != "article" or set(self.ids) != expected:
                raise ValueError("Legacy vector index does not match article IDs; rebuild vectors")
            warnings.warn("Legacy vector index has no content fingerprint; rebuild it to verify freshness",
                          RuntimeWarning, stacklevel=2)
        self._validated_state = state

    def search(self, query: str, limit: int = 50,
               allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if limit <= 0 or not self.ids or allowed is not None and not allowed:
            return []
        vector = next(iter(self.model.query_embed(query))).astype(np.float32)
        vector /= max(np.linalg.norm(vector), 1e-8)
        unit = getattr(self, "unit", "article")
        ann = getattr(self, "ann", None)
        if allowed is None and ann is not None:
            matches = ann.search(vector, count=min(limit, len(self.ids)))
            return [(self.ids[int(i)], 1.0 - float(distance))
                    for i, distance in zip(matches.keys, matches.distances)]
        if allowed is None:
            indices = np.arange(len(self.ids))
            scores = self.vectors @ vector
        else:
            if unit in {"chunk", "window"}:
                lookup = getattr(self, "article_to_indices", {})
                indices = np.fromiter((i for article in allowed for i in lookup.get(article, [])),
                                      dtype=np.intp)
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

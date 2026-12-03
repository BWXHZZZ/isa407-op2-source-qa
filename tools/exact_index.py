"""Exact-scan vector index exposing the same interface as DenseIndex.

USearch is not installed in the evaluation environment and the package archives
ship USearch indexes for the chunk and window units.  Scoring every vector with
one matrix-vector product is both dependency-free and exact, which is preferable
for a controlled comparison.  Only a handful of questions are evaluated, so the
extra scan time is negligible (about 0.1 s for 225k chunk vectors).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import warnings
from pathlib import Path

import numpy as np


FILTERED_SCAN_MAX_FRACTION = 0.25


class ExactIndex:
    """Read manifest/ids/vectors and answer cosine queries without USearch."""

    def __init__(self, folder: Path, allow_partial: bool = False) -> None:
        from fastembed import TextEmbedding

        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("partial") and not allow_partial:
            raise ValueError("Partial vector index is for smoke tests only; build the full index")
        self.unit = self.manifest.get("unit", "article")
        self.backend = self.manifest.get("backend", "exact")
        files = self.manifest.get("files", {})
        self.ids = json.loads((self.folder / files.get("ids", "ids.json")).read_text(encoding="utf-8"))
        self.vectors = np.load(self.folder / files.get("vectors", "vectors.npy"), mmap_mode="r")
        if len(self.ids) != len(self.vectors) or self.vectors.ndim != 2:
            raise ValueError("Vector index IDs and matrix rows differ")
        if self.manifest.get("dimension", self.vectors.shape[1]) != self.vectors.shape[1]:
            raise ValueError("Vector index dimension differs from manifest")
        self.id_to_index = {item_id: i for i, item_id in enumerate(self.ids)}
        self.article_to_indices: dict[str, list[int]] = {}
        self.window_metadata: list[tuple[str, int, int]] = []
        if self.unit == "window":
            with (self.folder / files["windows"]).open(encoding="utf-8") as metadata_stream:
                for line in metadata_stream:
                    chunk_id, start, end = json.loads(line)
                    self.window_metadata.append((chunk_id, start, end))
            if len(self.window_metadata) != len(self.ids):
                raise ValueError("Window metadata and vector matrix differ")
            for i, (window_id, (chunk_id, start, end)) in enumerate(
                    zip(self.ids, self.window_metadata)):
                if not window_id.startswith(chunk_id + "@") or start < 0 or end <= start:
                    raise ValueError("Invalid window source mapping")
                self.article_to_indices.setdefault(chunk_id.split(":", 1)[0], []).append(i)
        elif self.unit == "chunk":
            for i, chunk_id in enumerate(self.ids):
                self.article_to_indices.setdefault(chunk_id.split(":", 1)[0], []).append(i)
        cache = Path(os.environ.get(
            "ISA407_MODEL_CACHE",
            str(self.folder / self.manifest.get("model_cache", "model_cache"))))
        self.model = TextEmbedding(model_name=self.manifest["model"],
                                   cache_dir=str(cache), local_files_only=True)
        self._validated_state: tuple[str, int, int] | None = None
        self._query: str | None = None
        self._scores: np.ndarray | None = None
        self._order: np.ndarray | None = None
        self._permitted_state: set[str] | None = None
        self._permitted: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.ids)

    def close(self) -> None:
        mapping = getattr(self.vectors, "_mmap", None)
        if mapping is not None:
            mapping.close()

    def validate_corpus(self, con: sqlite3.Connection) -> None:
        """Mirror DenseIndex.validate_corpus so search() behaves identically."""
        from src.vector_index import corpus_fingerprint, corpus_revision

        manifest = self.manifest
        db_path = str(con.execute("PRAGMA database_list").fetchone()[2])
        revision = corpus_revision(con)
        if manifest.get("corpus_revision") is not None and revision != manifest["corpus_revision"]:
            raise ValueError("Vector index is stale: corpus revision changed; rebuild vectors")
        state = (db_path, int(con.execute("PRAGMA data_version").fetchone()[0]), con.total_changes)
        if self._validated_state == state:
            return
        fingerprint = manifest.get("corpus_fingerprint")
        if fingerprint:
            scope = manifest.get("fingerprint_scope") == "articles_and_chunks"
            if corpus_fingerprint(con, include_chunks=scope) != fingerprint:
                raise ValueError("Vector index is stale: corpus contents changed; rebuild vectors")
        else:
            if revision not in (None, 0):
                raise ValueError("Legacy vector index cannot verify corpus changes; rebuild vectors")
            expected = {row[0] for row in con.execute("SELECT id FROM articles")}
            if self.unit != "article" or set(self.ids) != expected:
                raise ValueError("Legacy vector index does not match article IDs; rebuild vectors")
            warnings.warn("Legacy vector index has no content fingerprint; rebuild it to verify freshness",
                          RuntimeWarning, stacklevel=2)
        self._validated_state = state

    def _rank(self, query: str) -> None:
        if self._query == query and self._order is not None:
            return
        vector = next(iter(self.model.query_embed(query))).astype(np.float32)
        vector /= max(float(np.linalg.norm(vector)), 1e-8)
        scores = np.asarray(self.vectors @ vector, dtype=np.float32)
        self._query = query
        self._scores = scores
        self._order = np.argsort(-scores, kind="stable")

    def _permitted_indices(self, allowed: set[str]) -> np.ndarray:
        if self._permitted_state == allowed and self._permitted is not None:
            return self._permitted
        if self.unit in {"chunk", "window"}:
            indices = np.fromiter(
                (i for article in allowed for i in self.article_to_indices.get(article, [])),
                dtype=np.intp)
        else:
            indices = np.fromiter(
                (self.id_to_index[item] for item in allowed if item in self.id_to_index),
                dtype=np.intp)
        permitted = np.zeros(len(self.ids), dtype=bool)
        permitted[indices] = True
        self._permitted_state = allowed
        self._permitted = permitted
        return permitted

    def search(self, query: str, limit: int = 50,
               allowed: set[str] | None = None) -> list[tuple[str, float]]:
        if limit <= 0 or not self.ids or (allowed is not None and not allowed):
            return []
        self._rank(query)
        assert self._order is not None and self._scores is not None
        count = min(limit, len(self.ids))
        if allowed is None:
            picked = self._order[:count]
        else:
            permitted = self._permitted_indices(allowed)
            picked = np.fromiter((i for i in self._order if permitted[int(i)]),
                                 dtype=np.intp)
            picked = picked[:count]
        return [(self.ids[int(i)], float(self._scores[int(i)])) for i in picked
                if math.isfinite(float(self._scores[int(i)]))]

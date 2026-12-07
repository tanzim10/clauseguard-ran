"""Shared retrieval service used by the search API."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import isfinite
from pathlib import Path
from sqlite3 import Error as SQLiteError
from typing import Any

from clauseguard.api.schemas import SearchHit
from clauseguard.config import Settings, get_settings
from clauseguard.retrieval import bm25_store
from clauseguard.retrieval.embeddings import embed_texts
from clauseguard.retrieval.fusion import RRF_CONSTANT, fuse
from clauseguard.retrieval.index_release import IndexRelease, load_release, sqlite_path
from clauseguard.retrieval.qdrant_store import search as search_qdrant


class SearchDependencyError(RuntimeError):
    """Raised when an external retrieval dependency is unavailable."""


class SearchConfigurationError(RuntimeError):
    """Raised when local retrieval configuration or data is invalid."""


EmbeddingFunction = Callable[..., list[list[float]]]
QdrantSearchFunction = Callable[..., list[dict[str, Any]]]


@lru_cache(maxsize=4)
def _load_published_release(path: Path) -> IndexRelease:
    return load_release(path)


@dataclass
class SearchService:
    """Compose query embedding, vector search, and public result projection."""

    settings: Settings | None = None
    embedder: EmbeddingFunction = embed_texts
    qdrant_search: QdrantSearchFunction = search_qdrant

    @cached_property
    def runtime_settings(self) -> Settings:
        return self.settings or get_settings()

    @cached_property
    def manifest_path(self) -> Path | None:
        configured = self.runtime_settings.retrieval_release_manifest
        return Path(configured).resolve() if configured else None

    @cached_property
    def release(self) -> IndexRelease | None:
        settings = self.runtime_settings
        if self.manifest_path is None:
            if settings.retrieval_mode != "dense":
                raise SearchConfigurationError("BM25 and hybrid search require an index release")
            return None
        try:
            release = _load_published_release(self.manifest_path)
        except (ValueError, OSError) as exc:
            raise SearchConfigurationError("cannot load the configured index release") from exc
        if settings.retrieval_mode != "bm25" and (
            release.embedding_model != settings.nvidia_embedding_model
            or release.embedding_dimensions != settings.embedding_dimensions
            or release.distance != settings.qdrant_distance.casefold()
        ):
            raise SearchConfigurationError("dense settings differ from the index release")
        return release

    def provenance(self, top_k: int) -> dict:
        settings = self.runtime_settings
        release = self.release
        mode = settings.retrieval_mode
        return {
            "mode": mode,
            "release_id": release.release_id if release else None,
            "collection": release.collection if release else settings.qdrant_collection,
            "candidate_depth": max(settings.retrieval_candidate_floor, top_k) if mode == "hybrid" else top_k,
            "rrf_constant": RRF_CONSTANT if mode == "hybrid" else None,
        }

    def search(self, query: str, top_k: int) -> list[SearchHit]:
        if top_k < 1:
            raise SearchConfigurationError("top_k must be positive")
        provenance = self.provenance(top_k)
        mode = provenance["mode"]
        if mode == "dense":
            return self._dense_search(query, top_k, provenance["collection"])
        if mode == "bm25":
            return self._bm25_search(query, top_k)

        depth = provenance["candidate_depth"]
        with ThreadPoolExecutor(max_workers=2) as executor:
            dense = executor.submit(self._dense_search, query, depth, provenance["collection"])
            sparse = executor.submit(self._bm25_search, query, depth)
            rankings = (dense.result(), sparse.result())
        try:
            return fuse(rankings, top_k)
        except ValueError as exc:
            raise SearchConfigurationError(str(exc)) from exc

    def _bm25_search(self, query: str, top_k: int) -> list[SearchHit]:
        if self.manifest_path is None:
            raise SearchConfigurationError("BM25 search requires an index release")
        try:
            points = bm25_store.search(sqlite_path(self.manifest_path), query, top_k)
        except (OSError, SQLiteError) as exc:
            raise SearchDependencyError from exc
        return [self._project_hit(point) for point in points]

    def _dense_search(self, query: str, top_k: int, collection: str) -> list[SearchHit]:
        settings = self.runtime_settings
        try:
            embeddings = self.embedder([query], settings=settings, input_type="query")
        except ValueError as exc:
            raise SearchConfigurationError(str(exc)) from exc
        except Exception as exc:
            raise SearchDependencyError from exc

        if len(embeddings) != 1:
            raise SearchConfigurationError(
                f"expected one query embedding, received {len(embeddings)}"
            )

        try:
            points = self.qdrant_search(
                collection,
                embeddings[0],
                top_k,
                settings=settings,
            )
        except ValueError as exc:
            raise SearchConfigurationError(str(exc)) from exc
        except Exception as exc:
            raise SearchDependencyError from exc

        return [self._project_hit(point) for point in points]

    @staticmethod
    def _project_hit(point: dict[str, Any]) -> SearchHit:
        if not isinstance(point, dict):
            raise SearchConfigurationError("retrieval result is not an object")

        payload = point.get("payload")
        if not isinstance(payload, dict):
            raise SearchConfigurationError("retrieval result has no payload")

        required_fields = ("text", "spec_id", "section", "source_file", "chunk_id")
        if any(not isinstance(payload.get(field), str) or not payload[field].strip() for field in required_fields):
            raise SearchConfigurationError("retrieval result is missing required metadata")

        point_id = point.get("id")
        score = point.get("score")
        if not isinstance(point_id, str) or not point_id:
            raise SearchConfigurationError("retrieval result is missing an id")
        if not isinstance(score, (int, float)) or isinstance(score, bool) or not isfinite(score):
            raise SearchConfigurationError("retrieval result has an invalid score")

        return SearchHit(
            id=point_id,
            score=float(score),
            text=payload["text"],
            spec_id=payload["spec_id"],
            section=payload["section"],
            source_file=payload["source_file"],
            chunk_id=payload["chunk_id"],
        )

"""Publish and load matched dense and BM25 indexes."""

import hashlib
import json
from contextlib import closing, nullcontext
from pathlib import Path
from tempfile import mkdtemp
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient

from clauseguard.config import Settings
from clauseguard.retrieval import bm25_store
from clauseguard.retrieval.qdrant_store import _point_id, ensure_collection, upsert_chunks


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class IndexRelease(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: Literal[1] = 1
    release_id: str
    collection: str
    sqlite_sha256: str
    corpus_sha256: str
    documents: dict[str, dict[str, str]]
    tokenizer: str
    embedding_model: str
    embedding_dimensions: int = Field(gt=0)
    distance: Literal["cosine"] = "cosine"
    chunk_sha256: dict[str, str] = Field(min_length=1)
    rejected_chunk_ids: list[str]


def sqlite_path(manifest_path: Path) -> Path:
    return manifest_path.with_name("bm25.sqlite3")


def load_release(path: Path) -> IndexRelease:
    release = IndexRelease.model_validate_json(path.read_bytes())
    if digest(release.model_dump(exclude={"release_id"})) != release.release_id:
        raise ValueError("index release ID does not match the manifest")
    if release.tokenizer != bm25_store.TOKENIZER or file_digest(sqlite_path(path)) != release.sqlite_sha256:
        raise ValueError("the BM25 index does not match the release manifest")
    return release


def _inventory(payloads) -> dict[str, str]:
    inventory = {}
    for payload in payloads:
        chunk_id = payload["chunk_id"]
        if chunk_id in inventory:
            raise ValueError(f"duplicate chunk ID: {chunk_id}")
        inventory[chunk_id] = digest({key: payload[key] for key in bm25_store.CITATION_FIELDS})
    return inventory


def _qdrant_payloads(client, collection):
    offset = None
    while True:
        points, offset = client.scroll(collection, offset=offset, with_payload=True, with_vectors=False)
        for point in points:
            if str(point.id) != _point_id(point.payload["chunk_id"]):
                raise ValueError("Qdrant point ID conflicts with the chunk ID")
            yield point.payload
        if offset is None:
            return


def publish_release(root: Path, corpus_sha256: str, documents, chunks, embeddings, rejected, settings: Settings,
                    *, client=None) -> Path:
    expected = _inventory(chunk["metadata"] | {"text": chunk["text"]} for chunk in chunks)
    if not expected:
        raise ValueError("cannot publish an empty index release")
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="release-", dir=root))
    directory.chmod(0o755)
    manifest_path = directory / "manifest.json"
    collection = f"{settings.qdrant_collection}_{directory.name}"
    connection = nullcontext(client) if client is not None else closing(QdrantClient(url=settings.qdrant_url))
    database = sqlite_path(manifest_path)
    with connection as qdrant:
        if qdrant.collection_exists(collection_name=collection):
            raise ValueError(f"release collection already exists: {collection}")
        ensure_collection(collection, client=qdrant, settings=settings)
        upsert_chunks(collection, chunks, embeddings=embeddings, client=qdrant, settings=settings)
        bm25_store.build_index(database, chunks)
        if (_inventory(_qdrant_payloads(qdrant, collection)) != expected
                or _inventory(bm25_store.payloads(database)) != expected):
            raise ValueError("index release inventories do not match")
    record = IndexRelease(
        release_id="", collection=collection, sqlite_sha256=file_digest(database),
        corpus_sha256=corpus_sha256, documents=documents, tokenizer=bm25_store.TOKENIZER,
        embedding_model=settings.nvidia_embedding_model, embedding_dimensions=settings.embedding_dimensions,
        chunk_sha256={chunk["id"]: hashlib.sha256(chunk["text"].encode()).hexdigest() for chunk in chunks},
        rejected_chunk_ids=rejected,
    )
    record = record.model_copy(update={"release_id": digest(record.model_dump(exclude={"release_id"}))})
    temporary = manifest_path.with_suffix(".tmp")
    temporary.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)
    return manifest_path

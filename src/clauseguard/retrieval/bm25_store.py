"""Build and search a SQLite index of specification passages."""

import re
import sqlite3
from contextlib import closing
from pathlib import Path

from clauseguard.retrieval.qdrant_store import _point_id

CITATION_FIELDS = ("spec_id", "section", "text", "source_file", "chunk_id")
TOKENIZER = "unicode61-v1"
_TERMS = re.compile(r"[^\W_]+(?:[.\-_][^\W_]+)*")


def build_index(path: Path, chunks: list[dict]) -> None:
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE VIRTUAL TABLE passages USING fts5("
            "spec_id, section, text, source_file UNINDEXED, chunk_id UNINDEXED, tokenize='unicode61')"
        )
        connection.executemany(
            "INSERT INTO passages VALUES (?, ?, ?, ?, ?)",
            (tuple((chunk["metadata"] | {"text": chunk["text"]})[key] for key in CITATION_FIELDS)
             for chunk in chunks),
        )


def _open_index(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)


def payloads(path: Path) -> list[dict]:
    with closing(_open_index(path)) as connection:
        return [
            dict(zip(CITATION_FIELDS, row, strict=True))
            for row in connection.execute("SELECT spec_id, section, text, source_file, chunk_id FROM passages")
        ]


def search(path: Path, query: str, top_k: int) -> list[dict]:
    if top_k < 1:
        raise ValueError("top_k must be positive")
    terms = {term.casefold(): term for term in _TERMS.findall(query)}
    if not terms:
        return []
    expression = " OR ".join(f'"{term}"' for term in terms.values())
    with closing(_open_index(path)) as connection:
        rows = connection.execute(
            "SELECT spec_id, section, text, source_file, chunk_id, -bm25(passages) AS score "
            "FROM passages WHERE passages MATCH ? ORDER BY score DESC, chunk_id LIMIT ?",
            (expression, top_k),
        )
        return [
            {"id": _point_id(row[4]), "payload": dict(zip(CITATION_FIELDS, row[:5], strict=True)), "score": row[5]}
            for row in rows
        ]

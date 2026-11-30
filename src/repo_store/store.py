import json
import sqlite3
import threading
from collections.abc import Iterable, Sequence
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np
import numpy.typing as npt

from .embedder import Vectors
from .models import CodeEntity, EntityKind, StoredEntity

SCHEMA_VERSION = "2"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS files (
    path   TEXT PRIMARY KEY,
    sha256 TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS entities (
    id             INTEGER PRIMARY KEY,
    file_path      TEXT NOT NULL REFERENCES files(path) ON DELETE CASCADE,
    kind           TEXT NOT NULL,
    name           TEXT NOT NULL,
    qualified_name TEXT NOT NULL,
    signature      TEXT NOT NULL,
    docstring      TEXT,
    decorators     TEXT NOT NULL,
    start_line     INTEGER NOT NULL,
    end_line       INTEGER NOT NULL,
    code           TEXT NOT NULL,
    embedding      BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_entities_name ON entities(name);
CREATE INDEX IF NOT EXISTS idx_entities_file ON entities(file_path);
"""

_ENTITY_COLUMNS = (
    "id, file_path, kind, name, qualified_name, signature, docstring, "
    "decorators, start_line, end_line, code"
)


class _VectorCache:
    """In-memory copy of all embeddings, rebuilt lazily after writes."""

    def __init__(
        self,
        ids: npt.NDArray[np.int64],
        kinds: npt.NDArray[np.str_],
        paths: npt.NDArray[np.str_],
        matrix: Vectors,
    ) -> None:
        self.ids = ids
        self.kinds = kinds
        self.paths = paths
        self.matrix = matrix


class SQLiteStore:
    """Persists code entities and their embeddings in a SQLite file.

    Search is brute-force cosine similarity over all embeddings, done as one
    matrix-vector product. Embeddings are kept in memory between searches and
    reloaded only after the index changes. This is fast enough for repositories
    with tens of thousands of entities.

    All methods are thread-safe.
    """

    def __init__(self, db_path: str | Path) -> None:
        """Open (and create if needed) the database at ``db_path``."""
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA journal_mode = WAL")
        self._lock = threading.RLock()
        self._cache: _VectorCache | None = None
        with self._lock, self._conn:
            self._conn.executescript(_SCHEMA)
            stored = self.get_meta("schema_version")
            if stored is None:
                self._set_meta("schema_version", SCHEMA_VERSION)
            elif stored != SCHEMA_VERSION:
                raise RuntimeError(
                    f"Database {self._db_path} uses schema version {stored}, "
                    f"expected {SCHEMA_VERSION}. Delete it and index again.",
                )

    @property
    def db_path(self) -> str:
        """Path of the database file."""
        return self._db_path

    def __enter__(self) -> Self:
        """Return the store itself."""
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        """Close the store."""
        self.close()

    def close(self) -> None:
        """Close the database connection."""
        with self._lock:
            self._conn.close()

    # -- metadata ---------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        """Return a metadata value, or ``None`` if it is not set."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?",
                (key,),
            ).fetchone()
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        """Set a metadata value."""
        with self._lock, self._conn:
            self._set_meta(key, value)

    def _set_meta(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    # -- writes -----------------------------------------------------------

    def file_hashes(self) -> dict[str, str]:
        """Return ``{relative path: sha256}`` for every indexed file."""
        with self._lock:
            rows = self._conn.execute("SELECT path, sha256 FROM files")
            return {row["path"]: row["sha256"] for row in rows}

    def replace_file(
        self,
        file_path: str,
        sha256: str,
        entities: Sequence[CodeEntity],
        embeddings: Vectors,
    ) -> None:
        """Atomically replace everything stored for ``file_path``."""
        if len(entities) != len(embeddings):
            raise ValueError("Need exactly one embedding per entity")
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM files WHERE path = ?", (file_path,))
            self._conn.execute(
                "INSERT INTO files (path, sha256) VALUES (?, ?)",
                (file_path, sha256),
            )
            self._conn.executemany(
                "INSERT INTO entities (file_path, kind, name, qualified_name, "
                "signature, docstring, decorators, start_line, end_line, code, "
                "embedding) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        e.file_path,
                        e.kind.value,
                        e.name,
                        e.qualified_name,
                        e.signature,
                        e.docstring,
                        json.dumps(e.decorators),
                        e.start_line,
                        e.end_line,
                        e.code,
                        np.asarray(vector, dtype=np.float32).tobytes(),
                    )
                    for e, vector in zip(entities, embeddings, strict=True)
                ],
            )
            self._cache = None

    def remove_files(self, file_paths: Iterable[str]) -> None:
        """Remove the given files and their entities from the index."""
        with self._lock, self._conn:
            self._conn.executemany(
                "DELETE FROM files WHERE path = ?",
                [(path,) for path in file_paths],
            )
            self._cache = None

    def clear(self) -> None:
        """Remove all files and entities; metadata is kept."""
        with self._lock, self._conn:
            self._conn.execute("DELETE FROM files")
            self._cache = None

    # -- reads ------------------------------------------------------------

    def count(self) -> int:
        """Return the number of stored entities."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM entities").fetchone()
        return int(row[0])

    def get(self, entity_id: int) -> StoredEntity | None:
        """Return the entity with the given id, or ``None``."""
        found = self.get_many([entity_id])
        return found[0] if found else None

    def get_many(self, entity_ids: Sequence[int]) -> list[StoredEntity]:
        """Return entities in the order of ``entity_ids``; missing ones are
        skipped.
        """
        if not entity_ids:
            return []
        placeholders = ",".join("?" * len(entity_ids))
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {_ENTITY_COLUMNS} FROM entities WHERE id IN ({placeholders})",
                list(entity_ids),
            ).fetchall()
        by_id = {row["id"]: _row_to_entity(row) for row in rows}
        return [by_id[i] for i in entity_ids if i in by_id]

    def find_by_name(
        self,
        name: str,
        file_path: str | None = None,
    ) -> list[StoredEntity]:
        """Return entities whose name or qualified name equals ``name``."""
        query = (
            f"SELECT {_ENTITY_COLUMNS} FROM entities "
            "WHERE (name = ? OR qualified_name = ?)"
        )
        params: list[str] = [name, name]
        if file_path is not None:
            query += " AND file_path = ?"
            params.append(file_path)
        query += " ORDER BY file_path, start_line"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [_row_to_entity(row) for row in rows]

    def search(
        self,
        query: Vectors,
        limit: int,
        *,
        kind: EntityKind | None = None,
        path_prefix: str | None = None,
    ) -> list[tuple[StoredEntity, float]]:
        """Return up to ``limit`` entities most similar to ``query``.

        Args:
            query: Normalized query vector, shape ``(dimension,)``.
            limit: Maximum number of results.
            kind: Only return entities of this kind.
            path_prefix: Only return entities in files starting with this
                prefix, e.g. ``"src/auth/"``.
        """
        # Load all embeddings into memory once; writes reset the cache.
        with self._lock:
            if self._cache is None:
                rows = self._conn.execute(
                    "SELECT id, kind, file_path, embedding FROM entities ORDER BY id",
                ).fetchall()
                if rows:
                    matrix = np.vstack(
                        [np.frombuffer(r["embedding"], np.float32) for r in rows],
                    )
                else:
                    matrix = np.zeros((0, 0), dtype=np.float32)
                self._cache = _VectorCache(
                    ids=np.array([r["id"] for r in rows], dtype=np.int64),
                    kinds=np.array([r["kind"] for r in rows], dtype=np.str_),
                    paths=np.array(
                        [r["file_path"] for r in rows],
                        dtype=np.str_,
                    ),
                    matrix=matrix,
                )
            cache = self._cache
        if limit <= 0 or len(cache.ids) == 0:
            return []
        scores = cache.matrix @ np.asarray(query, dtype=np.float32)
        mask = np.ones(len(scores), dtype=bool)
        if kind is not None:
            mask &= cache.kinds == kind.value
        if path_prefix:
            mask &= np.char.startswith(cache.paths, path_prefix)
        candidates = np.flatnonzero(mask)
        if len(candidates) == 0:
            return []
        if len(candidates) > limit:
            top = np.argpartition(-scores[candidates], limit - 1)[:limit]
            candidates = candidates[top]
        order = candidates[np.argsort(-scores[candidates], kind="stable")]
        entities = self.get_many([int(cache.ids[i]) for i in order])
        score_by_id = {int(cache.ids[i]): float(scores[i]) for i in order}
        return [(e, score_by_id[e.id]) for e in entities]


def _row_to_entity(row: sqlite3.Row) -> StoredEntity:
    return StoredEntity(
        id=row["id"],
        file_path=row["file_path"],
        kind=EntityKind(row["kind"]),
        name=row["name"],
        qualified_name=row["qualified_name"],
        signature=row["signature"],
        docstring=row["docstring"],
        decorators=json.loads(row["decorators"]),
        start_line=row["start_line"],
        end_line=row["end_line"],
        code=row["code"],
    )

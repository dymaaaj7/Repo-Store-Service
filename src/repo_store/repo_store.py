import hashlib
import logging
from pathlib import Path
from types import TracebackType
from typing import Self

from .embedder import Embedder
from .files import iter_source_files
from .models import (
    CodeEntity,
    EntityKind,
    IndexStats,
    SearchResult,
    StoredEntity,
)
from .parser import PythonParser
from .store import SQLiteStore

logger = logging.getLogger(__name__)

MAX_SEARCH_LIMIT = 50
"""Upper bound on the number of results returned by one search."""


def embedding_text(entity: CodeEntity) -> str:
    """Build the text that is embedded for ``entity``.

    The signature, docstring and path come first, because they describe the
    entity most compactly and the model truncates long inputs.
    """
    parts = [
        f"{entity.kind.value} {entity.qualified_name}",
        f"file: {entity.file_path}",
        entity.signature,
    ]
    if entity.docstring:
        parts.append(entity.docstring)
    parts.append(entity.code)
    return "\n".join(parts)


class RepoStore:
    """Indexes a repository and searches it by meaning.

    One ``RepoStore`` (and one database file) holds one repository. Indexing
    is incremental: only files whose content changed since the last run are
    parsed and embedded again, and deleted files are removed.
    """

    def __init__(self, db_path: str | Path, embedder: Embedder) -> None:
        """Open the index stored at ``db_path``.

        Args:
            db_path: SQLite database file; created if it does not exist.
            embedder: Model used to embed both code and queries.
        """
        self._store = SQLiteStore(db_path)
        self._embedder = embedder
        self._parser = PythonParser()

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
        """Close the underlying database."""
        self._store.close()

    @property
    def repo_root(self) -> Path | None:
        """Root of the indexed repository, or ``None`` if nothing is indexed."""
        value = self._store.get_meta("repo_root")
        return None if value is None else Path(value)

    def entity_count(self) -> int:
        """Return the number of indexed entities."""
        return self._store.count()

    def index(self, repo_path: str | Path, *, force: bool = False) -> IndexStats:
        """Index (or update the index of) the repository at ``repo_path``.

        Args:
            repo_path: Repository root directory.
            force: Re-index every file, even unchanged ones.

        Raises:
            NotADirectoryError: If ``repo_path`` is not a directory.
        """
        root = Path(repo_path).expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {root}")

        if self._needs_reset(root) or force:
            self._store.clear()
        self._store.set_meta("repo_root", str(root))
        self._store.set_meta("embedding_model", self._embedder.model_name)

        stats = IndexStats()
        known = self._store.file_hashes()
        seen: set[str] = set()

        for path in iter_source_files(root):
            stats.files_scanned += 1
            rel_path = path.relative_to(root).as_posix()
            seen.add(rel_path)
            try:
                source = path.read_bytes()
            except OSError as exc:
                logger.warning("Could not read %s: %s", rel_path, exc)
                stats.files_failed += 1
                continue

            sha256 = hashlib.sha256(source).hexdigest()
            if known.get(rel_path) == sha256:
                stats.files_unchanged += 1
                continue

            entities = self._parser.parse(source, rel_path)
            embeddings = self._embedder.embed(
                [embedding_text(e) for e in entities],
            )
            self._store.replace_file(rel_path, sha256, entities, embeddings)
            stats.files_indexed += 1
            stats.entities_indexed += len(entities)
            logger.debug("Indexed %s (%d entities)", rel_path, len(entities))

        removed = set(known) - seen
        self._store.remove_files(removed)
        stats.files_removed = len(removed)
        stats.total_entities = self._store.count()
        logger.info("Indexed %s: %s", root, stats)
        return stats

    def _needs_reset(self, root: Path) -> bool:
        """Whether existing data is unusable for indexing ``root``."""
        old_root = self._store.get_meta("repo_root")
        old_model = self._store.get_meta("embedding_model")
        if old_root is not None and old_root != str(root):
            logger.info("Repository changed (%s -> %s), rebuilding", old_root, root)
            return True
        if old_model is not None and old_model != self._embedder.model_name:
            logger.info(
                "Embedding model changed (%s -> %s), rebuilding",
                old_model,
                self._embedder.model_name,
            )
            return True
        return False

    def search(
        self,
        query: str,
        limit: int = 5,
        *,
        kind: EntityKind | None = None,
        path_prefix: str | None = None,
    ) -> list[SearchResult]:
        """Return the entities most relevant to a natural-language ``query``.

        Args:
            query: What to look for, e.g. ``"where are passwords hashed"``.
            limit: Maximum number of results (at most ``MAX_SEARCH_LIMIT``).
            kind: Only return functions, methods or classes.
            path_prefix: Only return entities in files under this path.

        Raises:
            ValueError: If ``query`` is empty.
        """
        if not query.strip():
            raise ValueError("Query must not be empty")
        model = self._store.get_meta("embedding_model")
        if model is not None and model != self._embedder.model_name:
            raise RuntimeError(
                f"Index was built with {model!r} but the current embedder is "
                f"{self._embedder.model_name!r}; index the repository again.",
            )
        vector = self._embedder.embed([query])[0]
        hits = self._store.search(
            vector,
            min(limit, MAX_SEARCH_LIMIT),
            kind=kind,
            path_prefix=path_prefix,
        )
        return [SearchResult(entity=e, score=s) for e, s in hits]

    def get_entity(self, entity_id: int) -> StoredEntity | None:
        """Return the entity with the given id, or ``None``."""
        return self._store.get(entity_id)

    def find_by_name(
        self,
        name: str,
        file_path: str | None = None,
    ) -> list[StoredEntity]:
        """Return entities named ``name`` (short or qualified name)."""
        return self._store.find_by_name(name, file_path)

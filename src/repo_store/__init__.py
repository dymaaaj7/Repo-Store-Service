"""Index code repositories and search them by meaning."""

from .embedder import (
    DEFAULT_MODEL,
    Embedder,
    HashingEmbedder,
    TransformerEmbedder,
    Vectors,
)
from .files import DEFAULT_EXCLUDED_DIRS, iter_source_files
from .models import (
    CodeEntity,
    EntityKind,
    IndexStats,
    SearchResult,
    StoredEntity,
)
from .parser import PythonParser
from .repo_store import MAX_SEARCH_LIMIT, RepoStore, embedding_text
from .store import SQLiteStore

__version__ = "0.2.0"

__all__ = [
    "DEFAULT_EXCLUDED_DIRS",
    "DEFAULT_MODEL",
    "MAX_SEARCH_LIMIT",
    "CodeEntity",
    "Embedder",
    "EntityKind",
    "HashingEmbedder",
    "IndexStats",
    "PythonParser",
    "RepoStore",
    "SQLiteStore",
    "SearchResult",
    "StoredEntity",
    "TransformerEmbedder",
    "Vectors",
    "embedding_text",
    "iter_source_files",
]

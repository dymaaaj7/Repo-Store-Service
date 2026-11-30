import os
from collections.abc import Iterator
from pathlib import Path

DEFAULT_EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".tox",
        ".nox",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "build",
        "dist",
        "site-packages",
    },
)
"""Directory names that are never scanned."""

SOURCE_SUFFIXES = frozenset({".py"})
"""File suffixes that are indexed."""


def iter_source_files(
    root: Path,
    excluded_dirs: frozenset[str] = DEFAULT_EXCLUDED_DIRS,
) -> Iterator[Path]:
    """Yield source files under ``root``, skipping excluded directories.

    Hidden directories and ``*.egg-info`` directories are skipped as well.
    Results are sorted, so the order is stable between runs.
    """
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d
            for d in dirnames
            if d not in excluded_dirs
            and not d.startswith(".")
            and not d.endswith(".egg-info")
        )
        for filename in sorted(filenames):
            path = Path(dirpath) / filename
            if path.suffix in SOURCE_SUFFIXES and path.is_file():
                yield path

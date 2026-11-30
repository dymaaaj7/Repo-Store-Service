import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from repo_store import HashingEmbedder, RepoStore

FIXTURE_REPO = Path(__file__).parent / "fixtures" / "sample_repo"


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A writable copy of the sample repository."""
    target = tmp_path / "repo"
    shutil.copytree(FIXTURE_REPO, target)
    return target


@pytest.fixture
def store(tmp_path: Path) -> Iterator[RepoStore]:
    """An empty index using the offline hashing embedder."""
    with RepoStore(tmp_path / "index.db", HashingEmbedder()) as s:
        yield s


@pytest.fixture
def indexed(store: RepoStore, repo: Path) -> RepoStore:
    """The sample repository, indexed."""
    store.index(repo)
    return store


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"

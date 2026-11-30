from pathlib import Path

import pytest

from repo_store import EntityKind, HashingEmbedder, RepoStore


def test_index_skips_excluded_dirs(indexed: RepoStore) -> None:
    assert indexed.find_by_name("should_not_be_indexed") == []
    paths = {e.file_path for e in indexed.find_by_name("Cart")}
    assert paths == {"shop/cart.py"}


def test_index_stats(store: RepoStore, repo: Path) -> None:
    stats = store.index(repo)
    assert stats.files_scanned == 2
    assert stats.files_indexed == 2
    assert stats.entities_indexed == stats.total_entities > 0
    assert store.repo_root == repo.resolve()


def test_reindex_is_incremental(indexed: RepoStore, repo: Path) -> None:
    before = indexed.entity_count()
    stats = indexed.index(repo)
    assert stats.files_indexed == 0
    assert stats.files_unchanged == 2
    assert indexed.entity_count() == before  # no duplicates


def test_reindex_picks_up_changes(indexed: RepoStore, repo: Path) -> None:
    cart = repo / "shop" / "cart.py"
    cart.write_text(cart.read_text() + "\n\ndef checkout():\n    pass\n")
    (repo / "shop" / "auth.py").unlink()

    stats = indexed.index(repo)

    assert stats.files_indexed == 1
    assert stats.files_removed == 1
    assert indexed.find_by_name("checkout")
    assert indexed.find_by_name("hash_password") == []


def test_force_reindexes_everything(indexed: RepoStore, repo: Path) -> None:
    before = indexed.entity_count()
    stats = indexed.index(repo, force=True)
    assert stats.files_indexed == 2
    assert indexed.entity_count() == before


def test_indexing_another_repo_replaces_index(
    indexed: RepoStore,
    tmp_path: Path,
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "x.py").write_text("def only_here():\n    pass\n")
    indexed.index(other)
    assert indexed.find_by_name("Cart") == []
    assert indexed.entity_count() == 1


def test_index_rejects_missing_dir(store: RepoStore, tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        store.index(tmp_path / "missing")


def test_search_ranks_relevant_entity_first(indexed: RepoStore) -> None:
    results = indexed.search("hash password", limit=3)
    assert results[0].entity.qualified_name == "hash_password"
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_search_filters(indexed: RepoStore) -> None:
    methods = indexed.search("cart", limit=50, kind=EntityKind.METHOD)
    assert methods
    assert all(r.entity.kind is EntityKind.METHOD for r in methods)

    in_auth = indexed.search("cart", limit=50, path_prefix="shop/auth")
    assert in_auth
    assert all(r.entity.file_path == "shop/auth.py" for r in in_auth)


def test_search_limit_and_empty_query(indexed: RepoStore) -> None:
    assert len(indexed.search("password", limit=2)) == 2
    with pytest.raises(ValueError, match="empty"):
        indexed.search("   ")


def test_search_empty_index(store: RepoStore) -> None:
    assert store.search("anything") == []


def test_get_entity_roundtrip(indexed: RepoStore) -> None:
    hit = indexed.search("shopping cart total", limit=1)[0].entity
    fetched = indexed.get_entity(hit.id)
    assert fetched == hit
    assert indexed.get_entity(999_999) is None


def test_find_by_qualified_name(indexed: RepoStore) -> None:
    [login] = indexed.find_by_name("SessionManager.login")
    assert login.kind is EntityKind.METHOD
    assert indexed.find_by_name("login", file_path="shop/cart.py") == []


def test_changing_model_resets_index(
    indexed: RepoStore,
    repo: Path,
    tmp_path: Path,
) -> None:
    db = indexed._store.db_path
    indexed.close()
    with RepoStore(db, HashingEmbedder(dimension=64)) as other:
        with pytest.raises(RuntimeError, match="index the repository again"):
            other.search("cart")
        other.index(repo)
        assert other.search("cart")
    assert tmp_path.exists()


def test_index_persists_between_opens(indexed: RepoStore, repo: Path) -> None:
    db = indexed._store.db_path
    count = indexed.entity_count()
    indexed.close()
    with RepoStore(db, HashingEmbedder()) as reopened:
        assert reopened.entity_count() == count
        assert reopened.index(repo).files_unchanged == 2

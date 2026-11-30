from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from repo_store import RepoStore
from repo_store.api import create_app


@pytest.fixture
def client(store: RepoStore, repo: Path) -> Iterator[TestClient]:
    with TestClient(create_app(store, default_repo=repo)) as c:
        yield c


def test_health_before_indexing(client: TestClient) -> None:
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["entities"] == 0


def test_index_then_search(client: TestClient) -> None:
    stats = client.post("/index", json={}).json()
    assert stats["files_indexed"] == 2

    response = client.post("/search", json={"query": "verify password"})
    assert response.status_code == 200
    results = response.json()["results"]
    assert results[0]["entity"]["qualified_name"] == "verify_password"
    assert "code" in results[0]["entity"]
    assert -1 <= results[0]["score"] <= 1


def test_search_filters(client: TestClient) -> None:
    client.post("/index", json={})
    results = client.post(
        "/search",
        json={"query": "cart", "kind": "class", "limit": 10},
    ).json()["results"]
    assert {r["entity"]["kind"] for r in results} == {"class"}


@pytest.mark.parametrize(
    "body",
    [{"query": ""}, {"query": "x", "limit": 0}, {"query": "x", "kind": "x"}],
)
def test_search_validation(client: TestClient, body: dict[str, object]) -> None:
    assert client.post("/search", json=body).status_code == 422


def test_get_and_find_entities(client: TestClient) -> None:
    client.post("/index", json={})
    [cart] = client.get("/entities", params={"name": "Cart"}).json()
    entity = client.get(f"/entities/{cart['id']}").json()
    assert entity["signature"] == "class Cart"
    assert client.get("/entities/999999").status_code == 404


def test_index_bad_path(client: TestClient, tmp_path: Path) -> None:
    response = client.post(
        "/index",
        json={"repo_path": str(tmp_path / "missing")},
    )
    assert response.status_code == 400


def test_index_without_any_repo(store: RepoStore) -> None:
    with TestClient(create_app(store)) as c:
        assert c.post("/index", json={}).status_code == 400

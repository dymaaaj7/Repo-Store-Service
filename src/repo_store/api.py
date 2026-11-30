from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query, status
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import __version__
from .models import EntityKind, IndexStats, SearchResult, StoredEntity
from .repo_store import MAX_SEARCH_LIMIT, RepoStore


class IndexRequest(BaseModel):
    """Body of ``POST /index``."""

    repo_path: str | None = Field(
        default=None,
        description="Repository to index; defaults to the server's repository.",
    )
    force: bool = Field(
        default=False,
        description="Re-index every file, even if it did not change.",
    )


class SearchRequest(BaseModel):
    """Body of ``POST /search``."""

    query: str = Field(
        min_length=1,
        description="Natural-language description of the code to find.",
    )
    limit: int = Field(
        default=5,
        ge=1,
        le=MAX_SEARCH_LIMIT,
        description="Maximum number of results.",
    )
    kind: EntityKind | None = Field(
        default=None,
        description="Only return functions, methods or classes.",
    )
    path_prefix: str | None = Field(
        default=None,
        description="Only return entities in files under this path, e.g. src/auth/.",
    )


class SearchResponse(BaseModel):
    """Body returned by ``POST /search``."""

    results: list[SearchResult]


class HealthResponse(BaseModel):
    """Body returned by ``GET /health``."""

    status: str
    version: str
    repo_root: str | None
    entities: int


def create_app(
    store: RepoStore,
    *,
    default_repo: Path | None = None,
    warm_up: bool = True,
) -> FastAPI:
    """Create the FastAPI application serving ``store``.

    Args:
        store: The index to serve. It is closed when the app shuts down.
        default_repo: Repository indexed by ``POST /index`` when the request
            does not name one.
        warm_up: Load the embedding model at startup, so the first search
            is not slow.
    """

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        if warm_up:
            await run_in_threadpool(store.search, "warm up", 1)
        yield
        store.close()

    app = FastAPI(
        title="Repo Store",
        version=__version__,
        description="Index code repositories and search them by meaning.",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> HealthResponse:
        """Report service status and index size."""
        root = store.repo_root
        return HealthResponse(
            status="ok",
            version=__version__,
            repo_root=None if root is None else str(root),
            entities=store.entity_count(),
        )

    @app.post("/index")
    def index(request: IndexRequest) -> IndexStats:
        """Index the repository, re-processing only changed files."""
        repo = request.repo_path or default_repo or store.repo_root
        if repo is None:
            raise HTTPException(
                status.HTTP_400_BAD_REQUEST,
                "No repo_path given and the server has no default repository",
            )
        try:
            return store.index(repo, force=request.force)
        except NotADirectoryError as exc:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from exc

    @app.post("/search")
    def search(request: SearchRequest) -> SearchResponse:
        """Return the code entities most relevant to the query."""
        try:
            results = store.search(
                request.query,
                request.limit,
                kind=request.kind,
                path_prefix=request.path_prefix,
            )
        except ValueError as exc:
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                str(exc),
            ) from exc
        except RuntimeError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        return SearchResponse(results=results)

    @app.get("/entities/{entity_id}")
    def get_entity(entity_id: int) -> StoredEntity:
        """Return one entity, including its full source code."""
        entity = store.get_entity(entity_id)
        if entity is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Entity not found")
        return entity

    @app.get("/entities")
    def find_entities(
        name: Annotated[str, Query(min_length=1)],
        file_path: str | None = None,
    ) -> list[StoredEntity]:
        """Return entities with the given short or qualified name."""
        return store.find_by_name(name, file_path)

    return app

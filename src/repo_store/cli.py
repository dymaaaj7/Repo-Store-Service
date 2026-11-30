"""Command-line interface: ``repo-store index|search|serve|mcp``."""

import argparse
import logging
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .embedder import DEFAULT_MODEL, Embedder, HashingEmbedder, TransformerEmbedder
from .models import EntityKind
from .repo_store import MAX_SEARCH_LIMIT, RepoStore

DEFAULT_DB = "repo_store.db"
HASHING_MODEL = "hashing"


def make_embedder(model: str) -> Embedder:
    """Create the embedder for ``model``.

    ``"hashing"`` selects the offline bag-of-words baseline; any other value
    is a Hugging Face model id.
    """
    if model == HASHING_MODEL:
        return HashingEmbedder()
    return TransformerEmbedder(model)


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--db",
        default=os.environ.get("REPO_STORE_DB", DEFAULT_DB),
        help="SQLite index file (env: REPO_STORE_DB, default: %(default)s)",
    )
    common.add_argument(
        "--model",
        default=os.environ.get("REPO_STORE_MODEL", DEFAULT_MODEL),
        help=(
            "embedding model: a Hugging Face id, or 'hashing' for an offline "
            "lexical baseline (env: REPO_STORE_MODEL, default: %(default)s)"
        ),
    )
    common.add_argument(
        "--log-level",
        default=os.environ.get("REPO_STORE_LOG_LEVEL", "WARNING"),
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
    )

    parser = argparse.ArgumentParser(
        prog="repo-store",
        description="Index code repositories and search them by meaning.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", parents=[common], help="index a repository")
    index.add_argument("repo", type=Path, help="repository root")
    index.add_argument(
        "--force",
        action="store_true",
        help="re-index all files, even unchanged ones",
    )

    search = sub.add_parser("search", parents=[common], help="search the index")
    search.add_argument("query", help="natural-language query")
    search.add_argument("-n", "--limit", type=int, default=5)
    search.add_argument("--kind", choices=[k.value for k in EntityKind])
    search.add_argument("--path", dest="path_prefix", help="path prefix filter")

    serve = sub.add_parser("serve", parents=[common], help="run the HTTP API")
    serve.add_argument("--repo", type=Path, help="default repository")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    mcp = sub.add_parser(
        "mcp",
        parents=[common],
        help="run the MCP server over stdio",
    )
    mcp.add_argument(
        "--repo",
        type=Path,
        help="repository to index at startup and use as default",
    )
    return parser


def _cmd_index(args: argparse.Namespace, store: RepoStore) -> int:
    stats = store.index(args.repo, force=args.force)
    print(
        f"Indexed {stats.files_indexed} file(s) "
        f"({stats.entities_indexed} entities), "
        f"{stats.files_unchanged} unchanged, {stats.files_removed} removed, "
        f"{stats.files_failed} failed. Total entities: {stats.total_entities}",
    )
    return 0


def _cmd_search(args: argparse.Namespace, store: RepoStore) -> int:
    results = store.search(
        args.query,
        max(1, min(args.limit, MAX_SEARCH_LIMIT)),
        kind=None if args.kind is None else EntityKind(args.kind),
        path_prefix=args.path_prefix,
    )
    if not results:
        print("No results.")
        return 1
    for result in results:
        e = result.entity
        print(
            f"{result.score:.3f}  {e.file_path}:{e.start_line}  "
            f"{e.kind.value} {e.qualified_name}",
        )
    return 0


def _cmd_serve(args: argparse.Namespace, store: RepoStore) -> int:
    import uvicorn

    from .api import create_app

    app = create_app(store, default_repo=args.repo)
    uvicorn.run(app, host=args.host, port=args.port, log_config=None)
    return 0


def _cmd_mcp(args: argparse.Namespace, store: RepoStore) -> int:
    from .mcp_server import create_mcp_server

    if args.repo is not None:
        # Bring the index up to date before serving; only changed files are
        # processed, so this is quick after the first run.
        store.index(args.repo)
    create_mcp_server(store, default_repo=args.repo).run("stdio")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command-line interface."""
    args = _build_parser().parse_args(argv)
    # Logs go to stderr; stdout is reserved for MCP protocol messages.
    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    commands = {
        "index": _cmd_index,
        "search": _cmd_search,
        "serve": _cmd_serve,
        "mcp": _cmd_mcp,
    }
    try:
        with RepoStore(args.db, make_embedder(args.model)) as store:
            return commands[args.command](args, store)
    except (NotADirectoryError, ValueError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())

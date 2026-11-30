"""Measure how well search finds the right code for natural-language queries.

Indexes Flask (pinned to a release tag) with one or more embedding models,
runs every query in ``flask_queries.json`` and reports:

* Recall@k: fraction of queries with at least one relevant result in the
  top k.
* MRR@10: mean reciprocal rank of the first relevant result (0 if it is not
  in the top 10). 1.0 means it was always ranked first.

Usage::

    python evals/run_eval.py                       # Jina model + baseline
    python evals/run_eval.py --models hashing      # baseline only (fast)
"""

import argparse
import json
import subprocess
from pathlib import Path

from repo_store import RepoStore
from repo_store.cli import make_embedder

HERE = Path(__file__).parent
FLASK_URL = "https://github.com/pallets/flask.git"
FLASK_TAG = "3.1.0"
K_VALUES = (1, 5, 10)


def ensure_repo(path: Path) -> None:
    """Clone Flask at the pinned tag if it is not there yet."""
    if not path.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--depth",
                "1",
                "--branch",
                FLASK_TAG,
                FLASK_URL,
                str(path),
            ],
            check=True,
        )


def first_relevant_rank(store: RepoStore, query: str, relevant: set[str]) -> int | None:
    """Return the 1-based rank of the first relevant hit in the top 10."""
    for rank, result in enumerate(store.search(query, limit=max(K_VALUES)), 1):
        e = result.entity
        if f"{e.file_path}::{e.qualified_name}" in relevant:
            return rank
    return None


def evaluate(model: str, repo: Path, queries: list[dict], out_dir: Path) -> dict:
    db = out_dir / f"flask_{model.replace('/', '_')}.db"
    with RepoStore(db, make_embedder(model)) as store:
        store.index(repo)  # incremental: instant if already indexed
        ranks = [
            first_relevant_rank(store, q["query"], set(q["relevant"])) for q in queries
        ]
    n = len(ranks)
    return {
        "model": model,
        "queries": n,
        **{
            f"recall@{k}": sum(r is not None and r <= k for r in ranks) / n
            for k in K_VALUES
        },
        "mrr@10": sum(1 / r for r in ranks if r is not None) / n,
        "ranks": {q["query"]: r for q, r in zip(queries, ranks, strict=True)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--models",
        nargs="+",
        default=["hashing", "jinaai/jina-embeddings-v2-base-code"],
    )
    parser.add_argument("--repo", type=Path, default=HERE / "repos" / "flask")
    parser.add_argument("--verbose", action="store_true", help="per-query ranks")
    args = parser.parse_args()

    ensure_repo(args.repo)
    queries = json.loads((HERE / "flask_queries.json").read_text())
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)

    results = [evaluate(m, args.repo, queries, out_dir) for m in args.models]
    (out_dir / "results.json").write_text(json.dumps(results, indent=2))

    print(f"\n{len(queries)} queries over Flask {FLASK_TAG}\n")
    print("| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 |")
    print("|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r['model']} | {r['recall@1']:.2f} | {r['recall@5']:.2f} "
            f"| {r['recall@10']:.2f} | {r['mrr@10']:.2f} |"
        )
    if args.verbose:
        for r in results:
            print(f"\n{r['model']}:")
            for query, rank in r["ranks"].items():
                print(f"  {rank if rank else '-':>2}  {query}")


if __name__ == "__main__":
    main()

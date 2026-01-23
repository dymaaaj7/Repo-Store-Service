#!/usr/bin/env python3
"""
Universal script to index any repository into a metadata database.
Each repository gets its own database file.
Usage: python index_repos.py --path /path/to/repo
"""

import os
import sys
import argparse
from pathlib import Path
from indexer import RepoIndexer
from storage import MetadataStorage


def get_db_name_from_repo_path(repo_path: str) -> str:
    """
    Generate a database name from the repository path.

    Args:
        repo_path: Path to the repository

    Returns:
        Database filename (e.g., "flask_api_metadata.db")
    """
    # Get the last directory name from the path
    repo_name = Path(repo_path).name.lower()

    # Replace spaces and special chars with underscores
    repo_name = repo_name.replace(" ", "_").replace("-", "_")

    return f"{repo_name}_metadata.db"


def is_repo_already_indexed(db_path: str) -> bool:
    """
    Check if a database already has indexed entities.

    Args:
        db_path: Path to the database file

    Returns:
        True if database has entities, False otherwise
    """
    if not os.path.exists(db_path):
        return False

    try:
        storage = MetadataStorage(db_path)
        stats = storage.get_stats()
        storage.close()
        return stats["entity_count"] > 0
    except Exception as e:
        print(f"Warning: Could not check database status: {e}")
        return False


def main():
    """Main function to index a repository."""
    parser = argparse.ArgumentParser(
        description="Index a repository into metadata storage"
    )
    parser.add_argument(
        "--path", type=str, required=True, help="Path to the repository to index"
    )
    parser.add_argument(
        "--force", action="store_true", help="Force re-indexing even if database exists"
    )

    args = parser.parse_args()

    repo_path = args.path

    # Generate database path
    db_name = get_db_name_from_repo_path(repo_path)
    db_dir = "databases/metadata"
    db_path = os.path.join(db_dir, db_name)

    # Create database directory if it doesn't exist
    os.makedirs(db_dir, exist_ok=True)

    print(f"\n{'=' * 80}")
    print(f"Repository Indexer")
    print(f"{'=' * 80}")
    print(f"Repository: {repo_path}")
    print(f"Database: {db_path}")
    print(f"Storage Strategy: metadata")
    print(f"{'=' * 80}\n")

    # Check if repo exists
    if not os.path.exists(repo_path):
        print(f"ERROR: Repository path does not exist: {repo_path}")
        sys.exit(1)

    # Check if already indexed (unless --force)
    if is_repo_already_indexed(db_path) and not args.force:
        print(f"✓ Database already exists with indexed entities.")
        print(f"  Path: {db_path}")

        # Show current stats
        try:
            storage = MetadataStorage(db_path)
            stats = storage.get_stats()
            storage.close()

            print(f"  Entities: {stats['entity_count']}")
            print(f"  Storage size: {stats['storage_size_mb']:.2f} MB")
        except Exception as e:
            print(f"  Warning: Could not fetch stats: {e}")

        print(f"\nTo re-index, use the --force flag:")
        print(f"  python index_repos.py --path {repo_path} --force")
        print(f"  Or delete the database file:")
        print(f"  rm {db_path}")
        print(f"\nSkipping indexing...\n")
        return

    print("Starting indexing...\n")

    # Create indexer
    indexer = RepoIndexer(repo_path=repo_path, strategy="metadata", db_path=db_path)

    # Index repository
    stats = indexer.index_repo()

    print(f"\n{'=' * 80}")
    print(f"Indexing Complete!")
    print(f"{'=' * 80}")
    print(f"Files indexed: {stats['files_indexed']}")
    print(f"Total entities: {stats['total_entities']}")
    print(f"Functions: {stats['functions']}")
    print(f"Classes: {stats['classes']}")
    print(f"Errors: {stats['errors']}")
    print(f"{'=' * 80}\n")

    print(f"Database saved to: {db_path}")
    print(f"\nYou can now use CodeTool to search this repository!")
    print(f"Example:")
    print(
        f"  python -c \"from code_tool import CodeTool; tool = CodeTool(storage_strategy='metadata', db_path='{db_path}'); results = tool.search('your query'); print(results)\""
    )


if __name__ == "__main__":
    main()

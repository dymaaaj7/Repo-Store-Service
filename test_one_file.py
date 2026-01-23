#!/usr/bin/env python3
"""Test indexing with one file to verify description quality"""

from indexer import RepoIndexer
import json

# Test with one file
indexer = RepoIndexer(
    repo_path="test-repo/repositories/flaskapi/flask-api", strategy="metadata"
)

# Get one Python file to test
import os

test_file = None
for root, dirs, files in os.walk(indexer.repo_path):
    for file in files:
        if file.endswith(".py") and not file.startswith("test_"):
            test_file = os.path.join(root, file)
            break
    if test_file:
        break

if test_file:
    print("=" * 80)
    print(f"TESTING WITH: {test_file}")
    print("=" * 80)

    # Index just this file
    stats = indexer.index_file(test_file)

    print("\n" + "=" * 80)
    print("INDEXING COMPLETE")
    print("=" * 80)
    print(json.dumps(stats, indent=2))

    # Show what was stored
    print("\n" + "=" * 80)
    print("SAMPLE ENTRIES IN DATABASE")
    print("=" * 80)

    import sqlite3

    conn = sqlite3.connect("repo_store.db")
    cursor = conn.cursor()

    cursor.execute("SELECT name, entity_type, description FROM code_metadata LIMIT 5")
    rows = cursor.fetchall()

    for i, (name, entity_type, desc) in enumerate(rows, 1):
        print(f"\n{i}. {entity_type}: {name}")
        print(f"   Description: {desc}")

    conn.close()
    print("\n✅ Test complete! Check if descriptions meet your requirements.")
else:
    print("No Python files found for testing")

indexer.close()

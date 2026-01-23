#!/usr/bin/env python3
"""Test inserting scent.py into metadata database"""

from indexer import RepoIndexer
from pathlib import Path
import json


def main():
    print("=" * 80)
    print("Testing Metadata Database Insertion")
    print("=" * 80)

    # File to test
    scent_file = Path("test-repo/repositories/flaskapi/flask-api/scent.py")

    if not scent_file.exists():
        print(f"❌ File not found: {scent_file}")
        return

    print(f"\n📄 File: {scent_file}")
    print(f"📏 Size: {scent_file.stat().st_size} bytes\n")

    # Create indexer with metadata strategy
    print("🔧 Creating RepoIndexer with metadata strategy...")
    indexer = RepoIndexer(
        repo_path="test-repo/repositories/flaskapi/flask-api", strategy="metadata"
    )

    print("✅ Indexer created\n")

    # Parse the file
    print(f"🔍 Parsing {scent_file.name}...")
    entities = indexer._parse_file(
        str(scent_file),
        str(scent_file.relative_to("test-repo/repositories/flaskapi/flask-api")),
    )

    print(f"\n✅ Found {len(entities)} entities\n")

    # Display each entity before insertion
    for i, entity in enumerate(entities, 1):
        print("=" * 80)
        print(f"Entity #{i}: {entity['name']}")
        print("=" * 80)
        print(f"Type: {entity['entity_type']}")
        print(f"File: {entity['file_path']}")
        print(f"Lines: {entity['start_line']}-{entity['end_line']}")

        if entity["entity_type"] == "function":
            print(f"Parameters: {entity.get('params', [])}")
            print(f"Return Type: {entity.get('return_type', 'N/A')}")
        elif entity["entity_type"] == "class":
            print(f"Base Classes: {entity.get('base_classes', [])}")
            print(f"Methods: {entity.get('methods', [])}")
            print(f"Attributes: {entity.get('attributes', [])}")

        print(f"\nDocstring: {entity.get('docstring', 'N/A')}")

        if entity.get("dependencies"):
            print(f"Dependencies: {entity['dependencies'][:5]}")

        print(f"\nLLM Description:")
        print("-" * 80)
        print(entity["description"])
        print("-" * 80)
        print(f"\nEmbedding dimensions: {len(entity['embedding'])}")
        print(
            f"First 5 embedding values: {[round(x, 4) for x in entity['embedding'][:5]]}"
        )
        print()

    # Store entities
    print("\n💾 Storing entities in database...")
    try:
        indexer.storage.store_batch(entities)
        print("✅ Entities stored successfully\n")
    except Exception as e:
        print(f"❌ Error storing entities: {e}\n")
        import traceback

        traceback.print_exc()
        return

    # Query the database to verify
    print("🔍 Verifying database contents...")
    try:
        all_entities = indexer.storage.search(
            [0.0] * 768, limit=100
        )  # Dummy embedding to get all
        print(f"✅ Database now contains {len(all_entities)} entities\n")

        print("📊 Database Statistics:")
        stats = indexer.storage.get_stats()
        print(json.dumps(stats, indent=2))

    except Exception as e:
        print(f"❌ Error querying database: {e}\n")
        import traceback

        traceback.print_exc()

    # Close indexer
    indexer.close()
    print("\n✅ Test completed!")


if __name__ == "__main__":
    main()

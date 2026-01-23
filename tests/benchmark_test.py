import os
import sys
import pytest
import tempfile
import shutil
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from storage import RawCodeStorage, MetadataStorage


class TestBenchmark:
    """Benchmark tests comparing RawCodeStorage vs MetadataStorage for RAG scenarios"""

    @pytest.fixture
    def sample_entities(self):
        """Generate sample entities for benchmarking"""
        entities = []
        for i in range(100):
            entity_type = "function" if i % 2 == 0 else "class"

            if entity_type == "function":
                entity = {
                    "name": f"function_{i}",
                    "entity_type": "function",
                    "file_path": f"module_{i // 10}.py",
                    "start_line": i * 10 + 1,
                    "end_line": (i + 1) * 10,
                    "start_byte": i * 100,
                    "end_byte": (i + 1) * 100,
                    "code_snippet": f"def function_{i}(a, b):\n    return a + b + {i}",
                    "embedding": [float(i % 100) / 100] * 255,
                }
            else:
                entity = {
                    "name": f"Class_{i}",
                    "entity_type": "class",
                    "file_path": f"module_{i // 10}.py",
                    "start_line": i * 10 + 1,
                    "end_line": (i + 1) * 10,
                    "start_byte": i * 100,
                    "end_byte": (i + 1) * 100,
                    "code_snippet": f"class Class_{i}:\n    def __init__(self, value={i}):\n        self.value = value",
                    "embedding": [float(i % 100) / 100] * 255,
                }
            entities.append(entity)
        return entities

    @pytest.fixture
    def sample_metadata_entities(self):
        """Generate sample metadata entities for benchmarking"""
        entities = []
        for i in range(100):
            entity_type = "function" if i % 2 == 0 else "class"

            if entity_type == "function":
                entity = {
                    "name": f"function_{i}",
                    "entity_type": "function",
                    "description": f"function: function_{i}\nLocation: module_{i // 10}.py (lines {i * 10 + 1}-{(i + 1) * 10})\nParameters: a, b\nReturns: int\nDescription: Adds two numbers",
                    "file_path": f"module_{i // 10}.py",
                    "start_line": i * 10 + 1,
                    "end_line": (i + 1) * 10,
                    "params": ["a", "b"],
                    "return_type": "int",
                    "base_classes": [],
                    "methods": [],
                    "decorators": [],
                    "attributes": [],
                    "docstring": f"Function {i} documentation",
                    "dependencies": [],
                    "call_sites": [],
                    "embedding": [float(i % 100) / 100] * 255,
                }
            else:
                entity = {
                    "name": f"Class_{i}",
                    "entity_type": "class",
                    "description": f"class: Class_{i}\nLocation: module_{i // 10}.py (lines {i * 10 + 1}-{(i + 1) * 10})\nExtends: object\nMethods: __init__\nDescription: A test class",
                    "file_path": f"module_{i // 10}.py",
                    "start_line": i * 10 + 1,
                    "end_line": (i + 1) * 10,
                    "params": [],
                    "return_type": None,
                    "base_classes": ["object"],
                    "methods": ["__init__"],
                    "decorators": [],
                    "attributes": ["value"],
                    "docstring": f"Class {i} documentation",
                    "dependencies": [],
                    "call_sites": [],
                    "embedding": [float(i % 100) / 100] * 255,
                }
            entities.append(entity)
        return entities

    @pytest.fixture
    def temp_dbs(self):
        """Create temporary database directories"""
        raw_code_dir = tempfile.mkdtemp()
        metadata_dir = tempfile.mkdtemp()

        raw_code_path = os.path.join(raw_code_dir, "test.db")
        metadata_path = os.path.join(metadata_dir, "test.db")

        yield (raw_code_path, metadata_path)

        # Cleanup
        shutil.rmtree(raw_code_dir, ignore_errors=True)
        shutil.rmtree(metadata_dir, ignore_errors=True)

    def test_add_entity_performance_raw_code(
        self, benchmark, temp_dbs, sample_entities
    ):
        """Benchmark: How fast can we index code (RawCodeStorage)"""
        db_path = temp_dbs[0]
        storage = RawCodeStorage(db_path)

        def add_entities():
            for entity in sample_entities:
                storage.add_entity(entity)

        benchmark(add_entities)

        storage.close()

    def test_add_entity_performance_metadata(
        self, benchmark, temp_dbs, sample_metadata_entities
    ):
        """Benchmark: How fast can we index code (MetadataStorage)"""
        db_path = temp_dbs[1]
        storage = MetadataStorage(db_path)

        def add_entities():
            for entity in sample_metadata_entities:
                storage.add_entity(entity)

        benchmark(add_entities)

        storage.close()

    def test_search_performance_raw_code(self, benchmark, temp_dbs, sample_entities):
        """Benchmark: How fast can we find relevant code (RawCodeStorage)"""
        db_path = temp_dbs[0]
        storage = RawCodeStorage(db_path)

        # Index entities first
        for entity in sample_entities:
            storage.add_entity(entity)

        query_embedding = [0.5] * 255

        def search():
            storage.search(query_embedding, limit=10)

        benchmark(search)

        storage.close()

    def test_search_performance_metadata(
        self, benchmark, temp_dbs, sample_metadata_entities
    ):
        """Benchmark: How fast can we find relevant code (MetadataStorage)"""
        db_path = temp_dbs[1]
        storage = MetadataStorage(db_path)

        # Index entities first
        for entity in sample_metadata_entities:
            storage.add_entity(entity)

        query_embedding = [0.5] * 255

        def search():
            storage.search(query_embedding, limit=10)

        benchmark(search)

        storage.close()

    def test_get_entity_performance_raw_code(
        self, benchmark, temp_dbs, sample_entities
    ):
        """Benchmark: How fast can we get context for RAG (RawCodeStorage)"""
        db_path = temp_dbs[0]
        storage = RawCodeStorage(db_path)

        # Index entities first
        entity_ids = []
        for entity in sample_entities:
            entity_id = storage.add_entity(entity)
            entity_ids.append(entity_id)

        def get_entity():
            for entity_id in entity_ids:
                storage.get_entity(entity_id)

        benchmark(get_entity)

        storage.close()

    def test_get_entity_performance_metadata(
        self, benchmark, temp_dbs, sample_metadata_entities
    ):
        """Benchmark: How fast can we get context for RAG (MetadataStorage)"""
        db_path = temp_dbs[1]
        storage = MetadataStorage(db_path)

        # Index entities first
        entity_ids = []
        for entity in sample_metadata_entities:
            entity_id = storage.add_entity(entity)
            entity_ids.append(entity_id)

        def get_entity():
            for entity_id in entity_ids:
                storage.get_entity(entity_id)

        benchmark(get_entity)

        storage.close()

    def test_storage_size_comparison(
        self, temp_dbs, sample_entities, sample_metadata_entities
    ):
        """Compare: How much disk space does each strategy use?"""
        raw_code_path = temp_dbs[0]
        metadata_path = temp_dbs[1]

        # Index entities in RawCodeStorage
        raw_code_storage = RawCodeStorage(raw_code_path)
        for entity in sample_entities:
            raw_code_storage.add_entity(entity)
        raw_code_stats = raw_code_storage.get_stats()
        raw_code_storage.close()

        # Index entities in MetadataStorage
        metadata_storage = MetadataStorage(metadata_path)
        for entity in sample_metadata_entities:
            metadata_storage.add_entity(entity)
        metadata_stats = metadata_storage.get_stats()
        metadata_storage.close()

        # Print comparison
        print("\n" + "=" * 80)
        print("STORAGE SIZE COMPARISON")
        print("=" * 80)
        print(f"RawCodeStorage:")
        print(f"  - Entities: {raw_code_stats['entity_count']}")
        print(f"  - Size: {raw_code_stats['storage_size_mb']:.2f} MB")
        print(
            f"  - Size per entity: {raw_code_stats['storage_size_bytes'] / raw_code_stats['entity_count']:.2f} bytes"
        )
        print(f"\nMetadataStorage:")
        print(f"  - Entities: {metadata_stats['entity_count']}")
        print(f"  - Size: {metadata_stats['storage_size_mb']:.2f} MB")
        print(
            f"  - Size per entity: {metadata_stats['storage_size_bytes'] / metadata_stats['entity_count']:.2f} bytes"
        )
        print(f"\nDifference:")
        print(
            f"  - Absolute: {raw_code_stats['storage_size_mb'] - metadata_stats['storage_size_mb']:.2f} MB"
        )
        print(
            f"  - Percentage: {((raw_code_stats['storage_size_mb'] - metadata_stats['storage_size_mb']) / raw_code_stats['storage_size_mb'] * 100):.2f}% smaller"
        )
        print("=" * 80)

        # MetadataStorage should be significantly smaller
        assert metadata_stats["storage_size_mb"] < raw_code_stats["storage_size_mb"]

    def test_memory_usage_comparison(
        self, temp_dbs, sample_entities, sample_metadata_entities
    ):
        """Compare: How much memory is used for RAG context retrieval?"""
        import tracemalloc

        raw_code_path = temp_dbs[0]
        metadata_path = temp_dbs[1]

        # Index entities in RawCodeStorage
        raw_code_storage = RawCodeStorage(raw_code_path)
        entity_ids_raw = []
        for entity in sample_entities:
            entity_id = raw_code_storage.add_entity(entity)
            entity_ids_raw.append(entity_id)

        # Index entities in MetadataStorage
        metadata_storage = MetadataStorage(metadata_path)
        entity_ids_metadata = []
        for entity in sample_metadata_entities:
            entity_id = metadata_storage.add_entity(entity)
            entity_ids_metadata.append(entity_id)

        # Measure memory for loading entities from RawCodeStorage
        tracemalloc.start()
        for entity_id in entity_ids_raw:
            raw_code_storage.get_entity(entity_id)
        current_raw, peak_raw = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Measure memory for loading entities from MetadataStorage
        tracemalloc.start()
        for entity_id in entity_ids_metadata:
            metadata_storage.get_entity(entity_id)
        current_metadata, peak_metadata = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        raw_code_storage.close()
        metadata_storage.close()

        print("\n" + "=" * 80)
        print("MEMORY USAGE COMPARISON (Loading all entities for RAG context)")
        print("=" * 80)
        print(f"RawCodeStorage:")
        print(f"  - Peak memory: {peak_raw / 1024:.2f} KB")
        print(f"\nMetadataStorage:")
        print(f"  - Peak memory: {peak_metadata / 1024:.2f} KB")
        print(f"\nDifference:")
        print(f"  - Absolute: {(peak_raw - peak_metadata) / 1024:.2f} KB")
        print(
            f"  - Percentage: {((peak_raw - peak_metadata) / peak_raw * 100):.2f}% less memory"
        )
        print("=" * 80)

        # MetadataStorage should use less memory
        assert peak_metadata < peak_raw

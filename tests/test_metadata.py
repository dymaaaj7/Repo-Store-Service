import os
import sys
import pytest
import tempfile
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from storage import MetadataStorage


class TestMetadataStorage:
    """Test suite for MetadataStorage"""

    @pytest.fixture
    def db_path(self):
        """Create a temporary database path"""
        with tempfile.NamedTemporaryFile(delete=False, suffix=".db") as f:
            db_path = f.name
        yield db_path
        # Cleanup
        if os.path.exists(db_path):
            os.remove(db_path)

    @pytest.fixture
    def storage(self, db_path):
        """Create a MetadataStorage instance"""
        return MetadataStorage(db_path)

    def test_init_db(self, storage):
        """Test that database is initialized correctly"""
        assert os.path.exists(storage.db_path)

    def test_add_entity_function(self, storage):
        """Test adding a function entity with metadata"""
        entity = {
            "name": "test_function",
            "entity_type": "function",
            "description": "function: test_function\nLocation: test_file.py (lines 1-10)\nParameters: a, b\nReturns: int\nDescription: Adds two numbers",
            "file_path": "test_file.py",
            "start_line": 1,
            "end_line": 10,
            "params": ["a", "b"],
            "return_type": "int",
            "base_classes": [],
            "methods": [],
            "decorators": [],
            "attributes": [],
            "docstring": "Adds two numbers",
            "dependencies": [],
            "call_sites": [],
            "embedding": [0.1, 0.2, 0.3] * 85,
        }

        entity_id = storage.add_entity(entity)
        assert entity_id > 0
        assert isinstance(entity_id, int)

    def test_add_entity_class(self, storage):
        """Test adding a class entity with metadata"""
        entity = {
            "name": "TestClass",
            "entity_type": "class",
            "description": "class: TestClass\nLocation: test_file.py (lines 1-20)\nExtends: object\nMethods: method1, method2\nDescription: A test class",
            "file_path": "test_file.py",
            "start_line": 1,
            "end_line": 20,
            "params": [],
            "return_type": None,
            "base_classes": ["object"],
            "methods": ["method1", "method2"],
            "decorators": [],
            "attributes": ["value"],
            "docstring": "A test class",
            "dependencies": [],
            "call_sites": [],
            "embedding": [0.1, 0.2, 0.3] * 85,
        }

        entity_id = storage.add_entity(entity)
        assert entity_id > 0
        assert isinstance(entity_id, int)

    def test_get_entity(self, storage):
        """Test retrieving an entity by ID"""
        entity = {
            "name": "test_function",
            "entity_type": "function",
            "description": "function: test_function\nLocation: test_file.py (lines 1-10)",
            "file_path": "test_file.py",
            "start_line": 1,
            "end_line": 10,
            "params": ["a", "b"],
            "return_type": "int",
            "base_classes": [],
            "methods": [],
            "decorators": [],
            "attributes": [],
            "docstring": "Test function",
            "dependencies": [],
            "call_sites": [],
            "embedding": [0.1, 0.2, 0.3] * 85,
        }

        entity_id = storage.add_entity(entity)
        retrieved = storage.get_entity(entity_id)

        assert retrieved is not None
        assert retrieved["name"] == "test_function"
        assert retrieved["entity_type"] == "function"
        assert retrieved["file_path"] == "test_file.py"
        assert retrieved["start_line"] == 1
        assert retrieved["end_line"] == 10
        assert "description" in retrieved
        assert "code_snippet" not in retrieved  # MetadataStorage doesn't store raw code

    def test_get_entity_not_found(self, storage):
        """Test retrieving a non-existent entity"""
        retrieved = storage.get_entity(99999)
        assert retrieved is None

    def test_get_entity_by_name(self, storage):
        """Test retrieving an entity by name"""
        entity = {
            "name": "unique_function",
            "entity_type": "function",
            "description": "function: unique_function\nLocation: test_file.py (lines 1-10)",
            "file_path": "test_file.py",
            "start_line": 1,
            "end_line": 10,
            "params": [],
            "return_type": None,
            "base_classes": [],
            "methods": [],
            "decorators": [],
            "attributes": [],
            "docstring": None,
            "dependencies": [],
            "call_sites": [],
            "embedding": [0.1, 0.2, 0.3] * 85,
        }

        storage.add_entity(entity)
        retrieved = storage.get_entity_by_name("unique_function")

        assert retrieved is not None
        assert retrieved["name"] == "unique_function"

    def test_get_entity_by_name_with_file(self, storage):
        """Test retrieving an entity by name with file path filter"""
        entity1 = {
            "name": "common_function",
            "entity_type": "function",
            "description": "function: common_function\nLocation: file1.py (lines 1-10)",
            "file_path": "file1.py",
            "start_line": 1,
            "end_line": 10,
            "params": [],
            "return_type": None,
            "base_classes": [],
            "methods": [],
            "decorators": [],
            "attributes": [],
            "docstring": "First implementation",
            "dependencies": [],
            "call_sites": [],
            "embedding": [0.1, 0.2, 0.3] * 85,
        }

        entity2 = {
            "name": "common_function",
            "entity_type": "function",
            "description": "function: common_function\nLocation: file2.py (lines 1-10)",
            "file_path": "file2.py",
            "start_line": 1,
            "end_line": 10,
            "params": [],
            "return_type": None,
            "base_classes": [],
            "methods": [],
            "decorators": [],
            "attributes": [],
            "docstring": "Second implementation",
            "dependencies": [],
            "call_sites": [],
            "embedding": [0.2, 0.3, 0.4] * 85,
        }

        storage.add_entity(entity1)
        storage.add_entity(entity2)

        retrieved = storage.get_entity_by_name("common_function", "file1.py")
        assert retrieved is not None
        assert retrieved["file_path"] == "file1.py"

    def test_search(self, storage):
        """Test searching for entities by embedding similarity"""
        # Add similar entities
        entity1 = {
            "name": "calculate_sum",
            "entity_type": "function",
            "description": "function: calculate_sum\nLocation: math.py (lines 1-10)\nParameters: a, b\nReturns: int\nDescription: Adds two numbers together",
            "file_path": "math.py",
            "start_line": 1,
            "end_line": 10,
            "params": ["a", "b"],
            "return_type": "int",
            "base_classes": [],
            "methods": [],
            "decorators": [],
            "attributes": [],
            "docstring": "Adds two numbers together",
            "dependencies": [],
            "call_sites": [],
            "embedding": [0.1, 0.2, 0.3] * 85,
        }

        entity2 = {
            "name": "calculate_product",
            "entity_type": "function",
            "description": "function: calculate_product\nLocation: math.py (lines 11-20)\nParameters: a, b\nReturns: int\nDescription: Multiplies two numbers",
            "file_path": "math.py",
            "start_line": 11,
            "end_line": 20,
            "params": ["a", "b"],
            "return_type": "int",
            "base_classes": [],
            "methods": [],
            "decorators": [],
            "attributes": [],
            "docstring": "Multiplies two numbers",
            "dependencies": [],
            "call_sites": [],
            "embedding": [0.15, 0.25, 0.35] * 85,  # Similar to entity1
        }

        storage.add_entity(entity1)
        storage.add_entity(entity2)

        # Search with similar embedding
        query_embedding = [0.12, 0.22, 0.32] * 85
        results = storage.search(query_embedding, limit=5)

        assert len(results) > 0
        assert "similarity" in results[0]
        assert "name" in results[0]
        assert "description" in results[0]
        assert "code_snippet" not in results[0]  # No raw code
        assert results[0]["similarity"] > 0

    def test_search_empty_database(self, storage):
        """Test searching in an empty database"""
        query_embedding = [0.1, 0.2, 0.3] * 85
        results = storage.search(query_embedding, limit=5)
        assert len(results) == 0

    def test_get_stats(self, storage):
        """Test getting storage statistics"""
        # Add some entities
        for i in range(5):
            entity_type = "function" if i % 2 == 0 else "class"
            entity = {
                "name": f"function_{i}",
                "entity_type": entity_type,
                "description": f"{entity_type}: function_{i}\nLocation: file.py",
                "file_path": "test_file.py",
                "start_line": 1,
                "end_line": 10,
                "params": [],
                "return_type": None,
                "base_classes": [],
                "methods": [],
                "decorators": [],
                "attributes": [],
                "docstring": None,
                "dependencies": [],
                "call_sites": [],
                "embedding": [float(i % 10) / 10] * 255,
            }
            storage.add_entity(entity)

        stats = storage.get_stats()
        assert stats["strategy"] == "metadata"
        assert stats["entity_count"] == 5
        assert "storage_size_bytes" in stats
        assert "storage_size_mb" in stats
        assert "entity_types" in stats
        assert "function" in stats["entity_types"] or "class" in stats["entity_types"]
        assert stats["storage_size_bytes"] > 0

    def test_clear(self, storage):
        """Test clearing all entities"""
        # Add an entity
        entity = {
            "name": "test_function",
            "entity_type": "function",
            "description": "function: test_function\nLocation: test_file.py (lines 1-10)",
            "file_path": "test_file.py",
            "start_line": 1,
            "end_line": 10,
            "params": [],
            "return_type": None,
            "base_classes": [],
            "methods": [],
            "decorators": [],
            "attributes": [],
            "docstring": None,
            "dependencies": [],
            "call_sites": [],
            "embedding": [0.1, 0.2, 0.3] * 85,
        }
        storage.add_entity(entity)

        # Clear
        storage.clear()

        # Verify empty
        stats = storage.get_stats()
        assert stats["entity_count"] == 0

    def test_add_multiple_entities(self, storage):
        """Test adding multiple entities of different types"""
        entities = []
        for i in range(10):
            entity = {
                "name": f"entity_{i}",
                "entity_type": "function" if i % 2 == 0 else "class",
                "description": f"entity: entity_{i}\nLocation: test_file.py (lines {i * 10 + 1}-{(i + 1) * 10})",
                "file_path": "test_file.py",
                "start_line": i * 10 + 1,
                "end_line": (i + 1) * 10,
                "params": ["a"] if i % 2 == 0 else [],
                "return_type": "int" if i % 2 == 0 else None,
                "base_classes": ["object"] if i % 2 == 1 else [],
                "methods": ["method1"] if i % 2 == 1 else [],
                "decorators": [],
                "attributes": ["value"] if i % 2 == 1 else [],
                "docstring": "Test entity",
                "dependencies": [],
                "call_sites": [],
                "embedding": [float(i % 10) / 10] * 255,
            }
            entity_id = storage.add_entity(entity)
            entities.append(entity_id)

        assert len(entities) == 10
        assert all(eid > 0 for eid in entities)

        # Verify all are retrievable
        stats = storage.get_stats()
        assert stats["entity_count"] == 10

    def test_close(self, storage):
        """Test closing storage"""
        storage.close()  # Should not raise an exception

    def test_search_limit(self, storage):
        """Test search with limit parameter"""
        # Add more entities than the limit
        for i in range(10):
            entity = {
                "name": f"function_{i}",
                "entity_type": "function",
                "description": f"function: function_{i}\nLocation: test_file.py (lines 1-10)",
                "file_path": "test_file.py",
                "start_line": 1,
                "end_line": 10,
                "params": [],
                "return_type": None,
                "base_classes": [],
                "methods": [],
                "decorators": [],
                "attributes": [],
                "docstring": None,
                "dependencies": [],
                "call_sites": [],
                "embedding": [float(i % 10) / 10] * 255,
            }
            storage.add_entity(entity)

        query_embedding = [0.5, 0.5, 0.5] * 85
        results = storage.search(query_embedding, limit=3)
        assert len(results) <= 3

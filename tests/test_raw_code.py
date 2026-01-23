import os
import sys
import pytest
import tempfile
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from storage import RawCodeStorage


class TestRawCodeStorage:
    """Test suite for RawCodeStorage"""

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
        """Create a RawCodeStorage instance"""
        return RawCodeStorage(db_path)

    def test_init_db(self, storage):
        """Test that database is initialized correctly"""
        assert os.path.exists(storage.db_path)

    def test_add_entity(self, storage):
        """Test adding an entity"""
        entity = {
            "name": "test_function",
            "entity_type": "function",
            "file_path": "test_file.py",
            "start_line": 1,
            "end_line": 10,
            "start_byte": 0,
            "end_byte": 100,
            "code_snippet": "def test_function():\n    pass",
            "embedding": [0.1, 0.2, 0.3] * 85,  # 255 dimensions (for jina model)
        }

        entity_id = storage.add_entity(entity)
        assert entity_id > 0
        assert isinstance(entity_id, int)

    def test_get_entity(self, storage):
        """Test retrieving an entity by ID"""
        entity = {
            "name": "test_function",
            "entity_type": "function",
            "file_path": "test_file.py",
            "start_line": 1,
            "end_line": 10,
            "start_byte": 0,
            "end_byte": 100,
            "code_snippet": "def test_function():\n    pass",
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
        assert "code_snippet" in retrieved
        assert retrieved["code_snippet"] == "def test_function():\n    pass"

    def test_get_entity_not_found(self, storage):
        """Test retrieving a non-existent entity"""
        retrieved = storage.get_entity(99999)
        assert retrieved is None

    def test_get_entity_by_name(self, storage):
        """Test retrieving an entity by name"""
        entity = {
            "name": "unique_function",
            "entity_type": "function",
            "file_path": "test_file.py",
            "start_line": 1,
            "end_line": 10,
            "start_byte": 0,
            "end_byte": 100,
            "code_snippet": "def unique_function():\n    pass",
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
            "file_path": "file1.py",
            "start_line": 1,
            "end_line": 10,
            "start_byte": 0,
            "end_byte": 100,
            "code_snippet": "def common_function():\n    pass",
            "embedding": [0.1, 0.2, 0.3] * 85,
        }

        entity2 = {
            "name": "common_function",
            "entity_type": "function",
            "file_path": "file2.py",
            "start_line": 1,
            "end_line": 10,
            "start_byte": 0,
            "end_byte": 100,
            "code_snippet": "def common_function():\n    return 42",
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
            "file_path": "math.py",
            "start_line": 1,
            "end_line": 10,
            "start_byte": 0,
            "end_byte": 100,
            "code_snippet": "def calculate_sum(a, b):\n    return a + b",
            "embedding": [0.1, 0.2, 0.3] * 85,
        }

        entity2 = {
            "name": "calculate_product",
            "entity_type": "function",
            "file_path": "math.py",
            "start_line": 11,
            "end_line": 20,
            "start_byte": 101,
            "end_byte": 200,
            "code_snippet": "def calculate_product(a, b):\n    return a * b",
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
        assert "code_snippet" in results[0]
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
            entity = {
                "name": f"function_{i}",
                "entity_type": "function",
                "file_path": f"file_{i}.py",
                "start_line": 1,
                "end_line": 10,
                "start_byte": 0,
                "end_byte": 100,
                "code_snippet": f"def function_{i}():\n    pass",
                "embedding": [float(i % 10) / 10] * 255,
            }
            storage.add_entity(entity)

        stats = storage.get_stats()
        assert stats["strategy"] == "raw_code"
        assert stats["entity_count"] == 5
        assert "storage_size_bytes" in stats
        assert "storage_size_mb" in stats
        assert stats["storage_size_bytes"] > 0

    def test_clear(self, storage):
        """Test clearing all entities"""
        # Add an entity
        entity = {
            "name": "test_function",
            "entity_type": "function",
            "file_path": "test_file.py",
            "start_line": 1,
            "end_line": 10,
            "start_byte": 0,
            "end_byte": 100,
            "code_snippet": "def test_function():\n    pass",
            "embedding": [0.1, 0.2, 0.3] * 85,
        }
        storage.add_entity(entity)

        # Clear
        storage.clear()

        # Verify empty
        stats = storage.get_stats()
        assert stats["entity_count"] == 0

    def test_add_multiple_entities(self, storage):
        """Test adding multiple entities"""
        entities = []
        for i in range(10):
            entity = {
                "name": f"function_{i}",
                "entity_type": "function",
                "file_path": "test_file.py",
                "start_line": i * 10 + 1,
                "end_line": (i + 1) * 10,
                "start_byte": i * 100,
                "end_byte": (i + 1) * 100,
                "code_snippet": f"def function_{i}():\n    pass",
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
                "file_path": "test_file.py",
                "start_line": 1,
                "end_line": 10,
                "start_byte": 0,
                "end_byte": 100,
                "code_snippet": f"def function_{i}():\n    pass",
                "embedding": [float(i % 10) / 10] * 255,
            }
            storage.add_entity(entity)

        query_embedding = [0.5, 0.5, 0.5] * 85
        results = storage.search(query_embedding, limit=3)
        assert len(results) <= 3

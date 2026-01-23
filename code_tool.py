import os
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv

# Import storage components
from storage import StorageFactory
from indexer import EmbeddingModel

load_dotenv()


class CodeTool:
    """
    Semantic search over indexed code entities using configurable storage strategies
    """

    def __init__(
        self, storage_strategy: str = "raw_code", db_path: Optional[str] = None
    ):
        """
        Initialize the code tool

        Args:
            storage_strategy: Storage strategy ('raw_code' or 'metadata')
            db_path: Optional custom database path
        """
        self.storage_strategy = storage_strategy
        self.storage = StorageFactory.create_storage(storage_strategy, db_path)
        self.embedding_model = EmbeddingModel()

    def search(
        self,
        query: str,
        threshold: float = 0.2,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Semantic search using cosine similarity.

        Args:
            query: Text query to search for
            threshold: Minimum similarity score (0-1, higher is better)
            limit: Maximum number of results to return

        Returns:
            List of matching entities with similarity scores
        """
        # Generate embedding for query
        query_embedding = self.embedding_model.embed([query])[0]

        # Search in storage
        results = self.storage.search(query_embedding, limit=limit)

        # Filter by threshold
        filtered_results = [r for r in results if r.get("similarity", 0) >= threshold]

        return filtered_results

    def search_by_embedding(
        self,
        query_embedding: List[float],
        threshold: float = 0.2,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Search using pre-computed embedding.

        Args:
            query_embedding: Pre-computed embedding vector
            threshold: Minimum similarity score (0-1, higher is better)
            limit: Maximum number of results to return

        Returns:
            List of matching entities with similarity scores
        """
        # Search in storage
        results = self.storage.search(query_embedding, limit=limit)

        # Filter by threshold
        filtered_results = [r for r in results if r.get("similarity", 0) >= threshold]

        return filtered_results

    def get_entity(self, entity_id: int) -> Optional[Dict[str, Any]]:
        """
        Get entity by ID

        Args:
            entity_id: ID of the entity to retrieve

        Returns:
            Entity data or None if not found
        """
        return self.storage.get_entity(entity_id)

    def get_entity_by_name(
        self, name: str, file_path: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Get entity by name, optionally filtered by file

        Args:
            name: Name of the entity
            file_path: Optional file path to filter by

        Returns:
            Entity data or None if not found
        """
        return self.storage.get_entity_by_name(name, file_path)

    def get_stats(self) -> Dict[str, Any]:
        """
        Get storage statistics

        Returns:
            Dictionary with storage stats including entity count, size, etc.
        """
        stats = self.storage.get_stats()
        stats["storage_strategy"] = self.storage_strategy
        return stats

    def close(self):
        """Close the code tool"""
        self.storage.close()

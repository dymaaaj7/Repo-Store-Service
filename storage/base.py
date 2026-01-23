from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class BaseStorage(ABC):
    """Abstract base class for all storage strategies"""

    def __init__(self, db_path: str):
        self.db_path = db_path

    @abstractmethod
    def add_entity(self, entity: Dict[str, Any]) -> int:
        """
        Add an entity to storage and return its ID

        Args:
            entity: Dictionary containing entity data

        Returns:
            Entity ID
        """
        pass

    @abstractmethod
    def search(
        self, query_embedding: List[float], limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for entities by embedding similarity

        Args:
            query_embedding: Query vector
            limit: Maximum number of results

        Returns:
            List of matching entities with similarity scores
        """
        pass

    @abstractmethod
    def get_entity(self, entity_id: int) -> Optional[Dict[str, Any]]:
        """
        Get entity by ID

        Args:
            entity_id: Entity ID

        Returns:
            Entity data or None if not found
        """
        pass

    @abstractmethod
    def get_entity_by_name(
        self, name: str, file_path: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Get entity by name, optionally filtered by file

        Args:
            name: Entity name
            file_path: Optional file path filter

        Returns:
            Entity data or None if not found
        """
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """
        Get storage statistics

        Returns:
            Dictionary with stats like entity count, storage size, etc.
        """
        pass

    @abstractmethod
    def clear(self) -> None:
        """Clear all entities from storage"""
        pass

    @abstractmethod
    def close(self) -> None:
        """Close storage connection"""
        pass

from typing import Optional
from .base import BaseStorage
from .raw_code_storage import RawCodeStorage
from .metadata_storage import MetadataStorage


class StorageFactory:
    """
    Factory class for creating storage instances based on strategy

    Supported strategies:
    - 'raw_code': Stores only raw code and its embedding
    - 'metadata': Stores only metadata (no raw code) and its embedding
    """

    @staticmethod
    def create_storage(strategy: str, db_path: Optional[str] = None) -> BaseStorage:
        """
        Create a storage instance based on the specified strategy

        Args:
            strategy: Storage strategy ('raw_code' or 'metadata')
            db_path: Optional database path. If not provided, uses default path based on strategy

        Returns:
            Storage instance

        Raises:
            ValueError: If strategy is not supported
        """
        if db_path is None:
            db_path = StorageFactory._get_default_db_path(strategy)

        if strategy == "raw_code":
            return RawCodeStorage(db_path)
        elif strategy == "metadata":
            return MetadataStorage(db_path)
        else:
            raise ValueError(
                f"Unsupported storage strategy: {strategy}. "
                f"Supported strategies: 'raw_code', 'metadata'"
            )

    @staticmethod
    def _get_default_db_path(strategy: str) -> str:
        """
        Get default database path for a strategy

        Args:
            strategy: Storage strategy

        Returns:
            Default database path
        """
        import os

        # Get project root (where main.py is)
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        if strategy == "raw_code":
            return os.path.join(project_root, "databases", "raw_code", "code.db")
        elif strategy == "metadata":
            return os.path.join(project_root, "databases", "metadata", "code.db")
        else:
            raise ValueError(f"Unsupported strategy: {strategy}")

    @staticmethod
    def list_strategies() -> list[str]:
        """
        List all supported storage strategies

        Returns:
            List of strategy names
        """
        return ["raw_code", "metadata"]

    @staticmethod
    def clear_all_databases() -> None:
        """
        Clear all databases (delete and recreate)
        WARNING: This will delete all indexed data!
        """
        import os

        strategies = StorageFactory.list_strategies()
        for strategy in strategies:
            db_path = StorageFactory._get_default_db_path(strategy)
            if os.path.exists(db_path):
                os.remove(db_path)
                print(f"Cleared database: {db_path}")

            # Recreate storage to initialize empty database
            storage = StorageFactory.create_storage(strategy)
            print(f"Initialized empty database for strategy: {strategy}")

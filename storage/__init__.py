"""
Storage module for code indexing with multiple strategies

This module provides storage strategies for indexing code:
- BaseStorage: Abstract interface for all storage strategies
- RawCodeStorage: Stores raw code and its embedding
- MetadataStorage: Stores metadata (no raw code) and its embedding
- StorageFactory: Factory for creating storage instances
- MetadataExtractor: Extracts metadata from code
"""

from .base import BaseStorage
from .raw_code_storage import RawCodeStorage
from .metadata_storage import MetadataStorage
from .metadata_extractor import MetadataExtractor
from .llm_description_generator import LLMDescriptionGenerator
from .factory import StorageFactory

__all__ = [
    "BaseStorage",
    "RawCodeStorage",
    "MetadataStorage",
    "MetadataExtractor",
    "LLMDescriptionGenerator",
    "StorageFactory",
]

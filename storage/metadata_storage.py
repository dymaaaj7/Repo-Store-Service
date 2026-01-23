import sqlite3
import os
from typing import List, Dict, Any, Optional
import numpy as np
import json
from .base import BaseStorage


class MetadataStorage(BaseStorage):
    """
    Storage strategy that stores ONLY metadata (no raw code)
    - Stores: name, description, params, return type, dependencies, call sites, location
    - Does NOT store: raw code
    - Embedding is computed from the description (metadata summary)
    """

    def __init__(self, db_path: str):
        super().__init__(db_path)
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database with schema for metadata storage"""
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS code_metadata (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                description TEXT NOT NULL,
                file_path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                params TEXT,
                return_type TEXT,
                base_classes TEXT,
                methods TEXT,
                decorators TEXT,
                attributes TEXT,
                docstring TEXT,
                dependencies TEXT,
                call_sites TEXT,
                embedding BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Index for faster search by name
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_name 
            ON code_metadata(name)
        """)

        # Index for file path
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_file_path 
            ON code_metadata(file_path)
        """)

        # Index for entity type
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_entity_type 
            ON code_metadata(entity_type)
        """)

        conn.commit()
        conn.close()

    def store_batch(self, entities: List[Dict[str, Any]]) -> int:
        """
        Store multiple entities in batch

        Args:
            entities: List of entity dictionaries

        Returns:
            Number of entities stored
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        stored_count = 0

        for entity in entities:
            # Convert embedding to bytes if it's a numpy array
            embedding = entity["embedding"]
            if isinstance(embedding, np.ndarray):
                embedding_bytes = embedding.tobytes()
            else:
                embedding_bytes = np.array(embedding, dtype=np.float32).tobytes()

            # Convert lists to JSON strings
            params_json = json.dumps(entity.get("params", []))
            base_classes_json = json.dumps(entity.get("base_classes", []))
            methods_json = json.dumps(entity.get("methods", []))
            decorators_json = json.dumps(entity.get("decorators", []))
            attributes_json = json.dumps(entity.get("attributes", []))
            dependencies_json = json.dumps(entity.get("dependencies", []))
            call_sites_json = json.dumps(entity.get("call_sites", []))

            cursor.execute(
                """
                INSERT INTO code_metadata 
                (name, entity_type, description, file_path, start_line, end_line,
                 params, return_type, base_classes, methods, decorators, attributes,
                 docstring, dependencies, call_sites, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entity["name"],
                    entity["entity_type"],
                    entity["description"],
                    entity["file_path"],
                    entity["start_line"],
                    entity["end_line"],
                    params_json,
                    entity.get("return_type"),
                    base_classes_json,
                    methods_json,
                    decorators_json,
                    attributes_json,
                    entity.get("docstring"),
                    dependencies_json,
                    call_sites_json,
                    embedding_bytes,
                ),
            )
            stored_count += 1

        conn.commit()
        conn.close()

        return stored_count

    def add_entity(self, entity: Dict[str, Any]) -> int:
        """
        Add entity with metadata and embedding

        Expected entity keys:
        - name: Entity name
        - entity_type: 'function' or 'class'
        - description: Textual description for embedding
        - file_path: Path to the file
        - start_line: Start line number
        - end_line: End line number
        - params: List of parameters (for functions)
        - return_type: Return type (for functions)
        - base_classes: List of base classes (for classes)
        - methods: List of method names (for classes)
        - decorators: List of decorators
        - attributes: List of attributes (for classes)
        - docstring: Docstring text
        - dependencies: List of dependencies
        - call_sites: List of call sites
        - embedding: List[float] or numpy array
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Convert embedding to bytes if it's a numpy array
        embedding = entity["embedding"]
        if isinstance(embedding, np.ndarray):
            embedding_bytes = embedding.tobytes()
        else:
            embedding_bytes = np.array(embedding, dtype=np.float32).tobytes()

        # Convert lists to JSON strings
        params_json = json.dumps(entity.get("params", []))
        base_classes_json = json.dumps(entity.get("base_classes", []))
        methods_json = json.dumps(entity.get("methods", []))
        decorators_json = json.dumps(entity.get("decorators", []))
        attributes_json = json.dumps(entity.get("attributes", []))
        dependencies_json = json.dumps(entity.get("dependencies", []))
        call_sites_json = json.dumps(entity.get("call_sites", []))

        cursor.execute(
            """
            INSERT INTO code_metadata 
            (name, entity_type, description, file_path, start_line, end_line,
             params, return_type, base_classes, methods, decorators, attributes,
             docstring, dependencies, call_sites, embedding)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                entity["name"],
                entity["entity_type"],
                entity["description"],
                entity["file_path"],
                entity["start_line"],
                entity["end_line"],
                params_json,
                entity.get("return_type"),
                base_classes_json,
                methods_json,
                decorators_json,
                attributes_json,
                entity.get("docstring"),
                dependencies_json,
                call_sites_json,
                embedding_bytes,
            ),
        )

        entity_id = cursor.lastrowid
        conn.commit()
        conn.close()

        return entity_id

    def search(
        self, query_embedding: List[float], limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for entities by cosine similarity of embeddings
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Get all entities with their embeddings
        cursor.execute(
            """
            SELECT id, name, entity_type, description, file_path, start_line, end_line,
                   params, return_type, base_classes, methods, decorators, attributes,
                   docstring, dependencies, call_sites, embedding
            FROM code_metadata
            """
        )

        rows = cursor.fetchall()

        # Convert query embedding to numpy array
        query_vec = np.array(query_embedding, dtype=np.float32)

        # Calculate cosine similarity for each entity
        results = []
        for row in rows:
            (
                entity_id,
                name,
                entity_type,
                description,
                file_path,
                start_line,
                end_line,
                params_json,
                return_type,
                base_classes_json,
                methods_json,
                decorators_json,
                attributes_json,
                docstring,
                dependencies_json,
                call_sites_json,
                embedding_bytes,
            ) = row

            # Convert stored embedding back to numpy array
            stored_vec = np.frombuffer(embedding_bytes, dtype=np.float32)

            # Calculate cosine similarity
            similarity = self._cosine_similarity(query_vec, stored_vec)

            # Parse JSON fields
            params = json.loads(params_json) if params_json else []
            base_classes = json.loads(base_classes_json) if base_classes_json else []
            methods = json.loads(methods_json) if methods_json else []
            decorators = json.loads(decorators_json) if decorators_json else []
            attributes = json.loads(attributes_json) if attributes_json else []
            dependencies = json.loads(dependencies_json) if dependencies_json else []
            call_sites = json.loads(call_sites_json) if call_sites_json else []

            results.append(
                {
                    "id": entity_id,
                    "similarity": float(similarity),
                    "name": name,
                    "entity_type": entity_type,
                    "description": description,
                    "file_path": file_path,
                    "start_line": start_line,
                    "end_line": end_line,
                    "params": params,
                    "return_type": return_type,
                    "base_classes": base_classes,
                    "methods": methods,
                    "decorators": decorators,
                    "attributes": attributes,
                    "docstring": docstring,
                    "dependencies": dependencies,
                    "call_sites": call_sites,
                }
            )

        conn.close()

        # Sort by similarity (descending) and return top results
        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:limit]

    def get_entity(self, entity_id: int) -> Optional[Dict[str, Any]]:
        """Get entity by ID"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT id, name, entity_type, description, file_path, start_line, end_line,
                   params, return_type, base_classes, methods, decorators, attributes,
                   docstring, dependencies, call_sites
            FROM code_metadata
            WHERE id = ?
            """,
            (entity_id,),
        )

        row = cursor.fetchone()
        conn.close()

        if row is None:
            return None

        (
            entity_id,
            name,
            entity_type,
            description,
            file_path,
            start_line,
            end_line,
            params_json,
            return_type,
            base_classes_json,
            methods_json,
            decorators_json,
            attributes_json,
            docstring,
            dependencies_json,
            call_sites_json,
        ) = row

        return {
            "id": entity_id,
            "name": name,
            "entity_type": entity_type,
            "description": description,
            "file_path": file_path,
            "start_line": start_line,
            "end_line": end_line,
            "params": json.loads(params_json) if params_json else [],
            "return_type": return_type,
            "base_classes": json.loads(base_classes_json) if base_classes_json else [],
            "methods": json.loads(methods_json) if methods_json else [],
            "decorators": json.loads(decorators_json) if decorators_json else [],
            "attributes": json.loads(attributes_json) if attributes_json else [],
            "docstring": docstring,
            "dependencies": json.loads(dependencies_json) if dependencies_json else [],
            "call_sites": json.loads(call_sites_json) if call_sites_json else [],
        }

    def get_entity_by_name(
        self, name: str, file_path: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Get entity by name, optionally filtered by file"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        if file_path:
            cursor.execute(
                """
                SELECT id, name, entity_type, description, file_path, start_line, end_line,
                       params, return_type, base_classes, methods, decorators, attributes,
                       docstring, dependencies, call_sites
                FROM code_metadata
                WHERE name = ? AND file_path = ?
                """,
                (name, file_path),
            )
        else:
            cursor.execute(
                """
                SELECT id, name, entity_type, description, file_path, start_line, end_line,
                       params, return_type, base_classes, methods, decorators, attributes,
                       docstring, dependencies, call_sites
                FROM code_metadata
                WHERE name = ?
                LIMIT 1
                """,
                (name,),
            )

        row = cursor.fetchone()
        conn.close()

        if row is None:
            return None

        (
            entity_id,
            name,
            entity_type,
            description,
            file_path,
            start_line,
            end_line,
            params_json,
            return_type,
            base_classes_json,
            methods_json,
            decorators_json,
            attributes_json,
            docstring,
            dependencies_json,
            call_sites_json,
        ) = row

        return {
            "id": entity_id,
            "name": name,
            "entity_type": entity_type,
            "description": description,
            "file_path": file_path,
            "start_line": start_line,
            "end_line": end_line,
            "params": json.loads(params_json) if params_json else [],
            "return_type": return_type,
            "base_classes": json.loads(base_classes_json) if base_classes_json else [],
            "methods": json.loads(methods_json) if methods_json else [],
            "decorators": json.loads(decorators_json) if decorators_json else [],
            "attributes": json.loads(attributes_json) if attributes_json else [],
            "docstring": docstring,
            "dependencies": json.loads(dependencies_json) if dependencies_json else [],
            "call_sites": json.loads(call_sites_json) if call_sites_json else [],
        }

    def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Count entities
        cursor.execute("SELECT COUNT(*) FROM code_metadata")
        count = cursor.fetchone()[0]

        # Get storage size
        cursor.execute("SELECT SUM(LENGTH(embedding)) FROM code_metadata")
        total_embedding_size = cursor.fetchone()[0] or 0

        # Count by entity type
        cursor.execute(
            "SELECT entity_type, COUNT(*) FROM code_metadata GROUP BY entity_type"
        )
        type_counts = {row[0]: row[1] for row in cursor.fetchall()}

        # Get file size
        file_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0

        conn.close()

        return {
            "strategy": "metadata",
            "entity_count": count,
            "storage_size_bytes": file_size,
            "storage_size_mb": round(file_size / (1024 * 1024), 2),
            "total_embedding_size_bytes": total_embedding_size,
            "avg_embedding_size_bytes": (
                total_embedding_size // count if count > 0 else 0
            ),
            "entity_types": type_counts,
        }

    def clear(self) -> None:
        """Clear all entities from storage"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("DELETE FROM code_metadata")
        conn.commit()
        conn.close()

    def close(self) -> None:
        """Close storage connection (no-op for SQLite)"""
        pass

    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """Calculate cosine similarity between two vectors"""
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)

        if norm1 == 0 or norm2 == 0:
            return 0.0

        return float(dot_product / (norm1 * norm2))

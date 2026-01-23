import sqlite3
import os
from typing import List, Dict, Any, Optional
import numpy as np
from .base import BaseStorage


class RawCodeStorage(BaseStorage):
    """
    Storage strategy that stores ONLY raw code and its embedding
    - No metadata
    - No summaries
    - Just the raw code and its Jina embedding
    """

    def __init__(self, db_path: str):
        super().__init__(db_path)
        self._init_db()

    def _init_db(self):
        """Initialize SQLite database with schema for raw code storage"""
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)

        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS code_entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                raw_code TEXT NOT NULL,
                file_path TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                entity_type TEXT NOT NULL,
                embedding BLOB NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Index for faster search by file
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_file_path 
            ON code_entities(file_path)
        """)

        # Index for entity type
        cursor.execute("""
            CREATE INDEX IF NOT EXISTS idx_entity_type 
            ON code_entities(entity_type)
        """)

        conn.commit()
        conn.close()

    def add_entity(self, entity: Dict[str, Any]) -> int:
        """
        Add entity with raw code and embedding

        Expected entity keys:
        - raw_code: The full source code
        - file_path: Path to the file
        - start_line: Start line number
        - end_line: End line number
        - entity_type: 'function' or 'class'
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

        cursor.execute(
            """
            INSERT INTO code_entities 
            (raw_code, file_path, start_line, end_line, entity_type, embedding)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                entity["raw_code"],
                entity["file_path"],
                entity["start_line"],
                entity["end_line"],
                entity["entity_type"],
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
            SELECT id, raw_code, file_path, start_line, end_line, entity_type, embedding
            FROM code_entities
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
                raw_code,
                file_path,
                start_line,
                end_line,
                entity_type,
                embedding_bytes,
            ) = row

            # Convert stored embedding back to numpy array
            stored_vec = np.frombuffer(embedding_bytes, dtype=np.float32)

            # Calculate cosine similarity
            similarity = self._cosine_similarity(query_vec, stored_vec)

            results.append(
                {
                    "id": entity_id,
                    "similarity": float(similarity),
                    "raw_code": raw_code,
                    "file_path": file_path,
                    "start_line": start_line,
                    "end_line": end_line,
                    "entity_type": entity_type,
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
            SELECT id, raw_code, file_path, start_line, end_line, entity_type
            FROM code_entities
            WHERE id = ?
            """,
            (entity_id,),
        )

        row = cursor.fetchone()
        conn.close()

        if row is None:
            return None

        return {
            "id": row[0],
            "raw_code": row[1],
            "file_path": row[2],
            "start_line": row[3],
            "end_line": row[4],
            "entity_type": row[5],
        }

    def get_entity_by_name(
        self, name: str, file_path: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Get entity by searching raw code for function/class definition
        Note: This is a slower operation as we need to parse raw code
        """
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Build query
        query = """
            SELECT id, raw_code, file_path, start_line, end_line, entity_type
            FROM code_entities
            WHERE raw_code LIKE ?
        """
        params = [f"%def {name}%", f"%class {name}%"]

        if file_path:
            query += " AND file_path = ?"
            params.append(file_path)

        cursor.execute(query, params)
        row = cursor.fetchone()
        conn.close()

        if row is None:
            return None

        return {
            "id": row[0],
            "raw_code": row[1],
            "file_path": row[2],
            "start_line": row[3],
            "end_line": row[4],
            "entity_type": row[5],
        }

    def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()

        # Count entities
        cursor.execute("SELECT COUNT(*) FROM code_entities")
        count = cursor.fetchone()[0]

        # Get storage size
        cursor.execute("SELECT SUM(LENGTH(embedding)) FROM code_entities")
        total_embedding_size = cursor.fetchone()[0] or 0

        # Count by entity type
        cursor.execute(
            "SELECT entity_type, COUNT(*) FROM code_entities GROUP BY entity_type"
        )
        type_counts = {row[0]: row[1] for row in cursor.fetchall()}

        conn.close()

        # Get file size
        file_size = os.path.getsize(self.db_path) if os.path.exists(self.db_path) else 0

        return {
            "strategy": "raw_code",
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
        cursor.execute("DELETE FROM code_entities")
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

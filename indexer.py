import os
import json
import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional
from dotenv import load_dotenv
from tree_sitter import Language, Parser, Node
import tree_sitter_python

# Load embedding model
from transformers import AutoTokenizer, AutoModel
from storage import StorageFactory, MetadataExtractor, LLMDescriptionGenerator
import torch
import numpy as np

load_dotenv()


def cosine_similarity(a: List[float], b: List[float]) -> float:
    """Calculate cosine similarity between two vectors"""
    a_arr = np.array(a)
    b_arr = np.array(b)
    return float(np.dot(a_arr, b_arr) / (np.linalg.norm(a_arr) * np.linalg.norm(b_arr)))


class EmbeddingModel:
    """Singleton for jinaai/jina-embeddings-v2-base-code model"""

    _instance: Optional["EmbeddingModel"] = None
    _tokenizer = None
    _model = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            print("Loading jinaai/jina-embeddings-v2-base-code model...")
            cls._instance._tokenizer = AutoTokenizer.from_pretrained(
                "jinaai/jina-embeddings-v2-base-code", trust_remote_code=True
            )
            cls._instance._model = AutoModel.from_pretrained(
                "jinaai/jina-embeddings-v2-base-code", trust_remote_code=True
            )
            cls._instance._model.eval()
            print("Model loaded.")
        return cls._instance

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings using mean pooling"""
        with torch.no_grad():
            inputs = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
                max_length=512,
            )
            outputs = self._model(**inputs)
            # Mean pooling
            embeddings = outputs.last_hidden_state.mean(dim=1).cpu().numpy().tolist()
        return embeddings


class RepoIndexer:
    """Repository indexer that uses modular storage strategies"""

    def __init__(self, repo_path: str, strategy: str = "metadata", db_path: str = None):
        """
        Initialize repository indexer.

        Args:
            repo_path: Path to the repository
            strategy: Storage strategy ('metadata', 'raw_code', or 'hybrid')
            db_path: Path to database file (optional)
        """
        self.repo_path = repo_path
        self.strategy = strategy
        self.db_path = db_path

        # Initialize storage
        self.storage = StorageFactory.create_storage(
            strategy=strategy, db_path=db_path or "repo_store.db"
        )

        # Initialize tree-sitter for parsing
        PY_LANGUAGE = Language(tree_sitter_python.language())
        self.parser = Parser(PY_LANGUAGE)

        # Initialize embedding model
        self.embedding_model = EmbeddingModel()

        # Initialize metadata extractor
        self.metadata_extractor = MetadataExtractor()

        # Initialize LLM description generator
        self.llm_generator = LLMDescriptionGenerator()

    def index_repo(self) -> Dict[str, int]:
        """
        Index all Python files in the repository.

        Returns:
            Dictionary with indexing statistics
        """
        repo = Path(self.repo_path)
        if not repo.exists():
            raise ValueError(f"Repository path does not exist: {self.repo_path}")

        # Find all Python files
        py_files = list(repo.rglob("*.py"))
        all_entities = []
        errors = 0

        print(f"Found {len(py_files)} Python files to index...")
        print(f"{'=' * 80}")

        for i, py_file in enumerate(py_files, 1):
            rel_path = str(py_file.relative_to(repo))
            print(
                f"[{i}/{len(py_files)}] Processing: {rel_path}...", end=" ", flush=True
            )
            entities = self._parse_file(str(py_file), rel_path)
            print(f"Found {len(entities)} entities", flush=True)
            all_entities.extend(entities)

        print(f"{'=' * 80}")
        print(f"Extracted {len(all_entities)} entities total")

        # Store entities using storage strategy
        try:
            self.storage.store_batch(all_entities)
        except Exception as e:
            print(f"Error storing entities: {e}")
            errors += 1

        # Calculate statistics
        functions = sum(1 for e in all_entities if e["entity_type"] == "function")
        classes = sum(1 for e in all_entities if e["entity_type"] == "class")

        return {
            "files_indexed": len(py_files),
            "total_entities": len(all_entities),
            "functions": functions,
            "classes": classes,
            "errors": errors,
        }

    def _parse_file(self, file_path: str, rel_path: str) -> List[Dict[str, Any]]:
        """Parse a Python file and extract functions and classes with metadata"""
        try:
            with open(file_path, "rb") as f:
                source_code = f.read()

            # Phase 1: Generate file summary (if LLM is enabled)
            file_content_str = source_code.decode("utf-8")
            file_summary = None
            if self.llm_generator.enabled:
                print()
                file_summary = self.llm_generator.generate_file_summary(
                    rel_path, file_content_str
                )
                if file_summary:
                    print("\n" + "=" * 80)
                    print("📝 FILE SUMMARY (Context for LLM)")
                    print("=" * 80)
                    print(f"📄 File: {rel_path}")
                    print(f"📖 Summary: {file_summary}")
                    print("=" * 80 + "\n")

            tree = self.parser.parse(source_code)
            entities = []

            def find_entities(node: Node):
                if node.type in ("function_definition", "class_definition"):
                    entity_type = (
                        "function" if node.type == "function_definition" else "class"
                    )
                    name_node = node.child_by_field_name("name")
                    name = name_node.text.decode("utf-8") if name_node else "anonymous"

                    # Get code snippet
                    code_snippet = source_code[node.start_byte : node.end_byte].decode(
                        "utf-8"
                    )

                    # Create basic entity dict for MetadataExtractor
                    basic_entity = {
                        "name": name,
                        "entity_type": entity_type,
                        "code_snippet": code_snippet,
                        "file_path": rel_path,
                        "start_line": node.start_point[0] + 1,
                        "end_line": node.end_point[0] + 1,
                    }

                    # Use MetadataExtractor to extract rich metadata
                    metadata = self.metadata_extractor.extract(basic_entity)

                    # Phase 2: Generate LLM description with file context
                    llm_description = self.llm_generator.generate_description(
                        metadata, file_summary=file_summary
                    )

                    # Generate embedding from LLM description
                    descriptions = [llm_description]
                    embeddings = self.embedding_model.embed(descriptions)

                    # Combine metadata with LLM description and embedding
                    entity = {
                        "name": metadata["name"],
                        "entity_type": metadata["entity_type"],
                        "description": llm_description,
                        "file_path": metadata["file_path"],
                        "start_line": metadata["start_line"],
                        "end_line": metadata["end_line"],
                        "embedding": embeddings[0],
                    }

                    # Add type-specific metadata
                    if entity_type == "function":
                        entity["params"] = metadata.get("params", [])
                        entity["return_type"] = metadata.get("return_type")
                    elif entity_type == "class":
                        entity["base_classes"] = metadata.get("base_classes", [])
                        entity["methods"] = metadata.get("methods", [])
                        entity["attributes"] = metadata.get("attributes", [])

                    # Add common metadata
                    entity["docstring"] = metadata.get("docstring")
                    entity["dependencies"] = metadata.get("dependencies", [])
                    entity["decorators"] = metadata.get("decorators", [])
                    entity["call_sites"] = metadata.get("call_sites", [])

                    entities.append(entity)

                    # Print LLM description for verification
                    print(f"  └─ {entity_type.capitalize()}: {name}")
                    print(f"     Description: {llm_description}")
                    print()

                for child in node.children:
                    find_entities(child)

            find_entities(tree.root_node)
            return entities

        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return []

    def _extract_docstring(self, source_code: bytes, node: Node) -> Optional[str]:
        """Extract docstring from function or class"""
        body_node = node.child_by_field_name("body")
        if not body_node:
            return None

        for child in body_node.children:
            if child.type == "expression_statement":
                string_node = child.child_by_field_name("string")
                if string_node:
                    return string_node.text.decode("utf-8").strip("\"'")

        return None

    def _extract_params(self, node: Node) -> List[str]:
        """Extract parameters from function definition"""
        params = []
        params_node = node.child_by_field_name("parameters")
        if params_node:
            for child in params_node.children:
                if child.type == "identifier":
                    params.append(child.text.decode("utf-8"))
        return params

    def _extract_return_type(self, node: Node) -> Optional[str]:
        """Extract return type annotation from function"""
        return_type_node = node.child_by_field_name("return_type")
        if return_type_node:
            return return_type_node.text.decode("utf-8")
        return None

    def close(self):
        """Close storage connection"""
        self.storage.close()


class CodeIndexer:
    def __init__(self, db_path: str = "repo_store.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_db()
        self.embedding_model = EmbeddingModel()

        # Initialize tree-sitter
        PY_LANGUAGE = Language(tree_sitter_python.language())
        self.parser = Parser(PY_LANGUAGE)

    def _init_db(self):
        """Create table if not exists"""
        cursor = self.conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS code_entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                name TEXT NOT NULL,
                start_line INTEGER NOT NULL,
                end_line INTEGER NOT NULL,
                start_byte INTEGER NOT NULL,
                end_byte INTEGER NOT NULL,
                code_snippet TEXT NOT NULL,
                embedding TEXT NOT NULL,
                summary TEXT,
                params TEXT,
                dependencies TEXT,
                last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_name ON code_entities(name)")
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_file_path ON code_entities(file_path)"
        )
        self.conn.commit()

    def _get_db_cursor(self):
        return self.conn.cursor()

    def _extract_entity_details(
        self, node: Node, source_code: bytes, file_path: str
    ) -> Optional[Dict[str, Any]]:
        """Extract details from a function or class node"""
        entity_type = "function" if node.type == "function_definition" else "class"

        # Get name
        name_node = node.child_by_field_name("name")
        name = name_node.text.decode("utf-8") if name_node else "anonymous"

        # Get parameters for functions
        params = []
        if entity_type == "function":
            params_node = node.child_by_field_name("parameters")
            if params_node:
                for child in params_node.children:
                    if child.type == "identifier":
                        params.append(child.text.decode("utf-8"))

        # Get body
        body_node = node.child_by_field_name("body")
        code_snippet = source_code[node.start_byte : node.end_byte].decode("utf-8")

        # Extract dependencies (simple: find all identifiers in body)
        dependencies = []
        if body_node:
            for child in body_node.walk():
                if (
                    child.type == "identifier"
                    and child.text.decode("utf-8") not in params
                ):
                    dep = child.text.decode("utf-8")
                    if dep and dep not in dependencies and dep != name:
                        dependencies.append(dep)

        return {
            "file_path": file_path,
            "entity_type": entity_type,
            "name": name,
            "start_line": node.start_point[0] + 1,
            "end_line": node.end_point[0] + 1,
            "start_byte": node.start_byte,
            "end_byte": node.end_byte,
            "code_snippet": code_snippet,
            "params": params if entity_type == "function" else [],
            "dependencies": dependencies[:20],  # Limit to first 20
        }

    def _parse_file(self, file_path: str) -> List[Dict[str, Any]]:
        """Parse a Python file and extract functions and classes"""
        try:
            with open(file_path, "rb") as f:
                source_code = f.read()

            tree = self.parser.parse(source_code)
            entities = []

            def find_entities(node: Node):
                if node.type in ("function_definition", "class_definition"):
                    details = self._extract_entity_details(node, source_code, file_path)
                    if details:
                        entities.append(details)
                for child in node.children:
                    find_entities(child)

            find_entities(tree.root_node)
            return entities
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return []

    def index_repo(self, repo_path: str) -> int:
        """Index all Python files in the repository"""
        repo = Path(repo_path)
        if not repo.exists():
            raise ValueError(f"Repository path does not exist: {repo_path}")

        cursor = self._get_db_cursor()

        # Clear old data
        cursor.execute("DELETE FROM code_entities")

        # Find all Python files
        py_files = list(repo.rglob("*.py"))
        all_entities = []

        for py_file in py_files:
            rel_path = str(py_file.relative_to(repo))
            entities = self._parse_file(str(py_file))
            for ent in entities:
                ent["file_path"] = rel_path
                all_entities.append(ent)

        if not all_entities:
            return 0

        # Generate embeddings in batches
        batch_size = 8
        summaries = [
            f"{e['entity_type']}: {e['name']}\n{e['code_snippet'][:500]}"
            for e in all_entities
        ]

        for i in range(0, len(all_entities), batch_size):
            batch = all_entities[i : i + batch_size]
            batch_summaries = summaries[i : i + batch_size]
            embeddings = self.embedding_model.embed(batch_summaries)

            for entity, emb in zip(batch, embeddings):
                cursor.execute(
                    """
                    INSERT INTO code_entities
                    (file_path, entity_type, name, start_line, end_line, start_byte, end_byte,
                     code_snippet, embedding, summary, params, dependencies)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        entity["file_path"],
                        entity["entity_type"],
                        entity["name"],
                        entity["start_line"],
                        entity["end_line"],
                        entity["start_byte"],
                        entity["end_byte"],
                        entity["code_snippet"],
                        json.dumps(emb),  # Store as JSON string
                        f"{entity['entity_type']}: {entity['name']}",
                        json.dumps(entity["params"]),
                        json.dumps(entity["dependencies"]),
                    ),
                )

        self.conn.commit()
        cursor.close()
        return len(all_entities)

    def _reindex_file(self, file_path: str) -> int:
        """Re-index a single file (delete old entities, add new ones)"""
        repo_path = os.getenv("REPO_PATH")
        if not repo_path:
            return 0

        cursor = self._get_db_cursor()

        # Delete old entities for this file
        cursor.execute("DELETE FROM code_entities WHERE file_path = ?", (file_path,))

        # Parse file
        full_path = str(Path(repo_path) / file_path)
        entities = self._parse_file(full_path)

        if not entities:
            self.conn.commit()
            cursor.close()
            return 0

        # Insert new entities
        for entity in entities:
            entity["file_path"] = file_path

        batch_size = 8
        summaries = [
            f"{e['entity_type']}: {e['name']}\n{e['code_snippet'][:500]}"
            for e in entities
        ]

        for i in range(0, len(entities), batch_size):
            batch = entities[i : i + batch_size]
            batch_summaries = summaries[i : i + batch_size]
            embeddings = self.embedding_model.embed(batch_summaries)

            for entity, emb in zip(batch, embeddings):
                cursor.execute(
                    """
                    INSERT INTO code_entities
                    (file_path, entity_type, name, start_line, end_line, start_byte, end_byte,
                     code_snippet, embedding, summary, params, dependencies)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                    (
                        entity["file_path"],
                        entity["entity_type"],
                        entity["name"],
                        entity["start_line"],
                        entity["end_line"],
                        entity["start_byte"],
                        entity["end_byte"],
                        entity["code_snippet"],
                        json.dumps(emb),
                        f"{entity['entity_type']}: {entity['name']}",
                        json.dumps(entity["params"]),
                        json.dumps(entity["dependencies"]),
                    ),
                )

        self.conn.commit()
        cursor.close()
        return len(entities)

    def close(self):
        self.conn.close()

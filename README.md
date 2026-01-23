# Repo Store Service

Modular service for indexing and searching code repositories using semantic embeddings. Designed for AI agents that need to understand, modify, and generate code.

## Features

- **Modular Storage Strategies**: Choose between raw code storage or metadata-only storage
- **Semantic Search**: Find relevant code using cosine similarity on embeddings
- **RAG-Ready**: Optimized for Retrieval-Augmented Generation scenarios
- **Flexible Indexing**: Parse Python files with tree-sitter, extract functions/classes
- **Local Embeddings**: Uses jinaai/jina-embeddings-v2-base-code locally
- **Benchmark Tests**: Compare performance of different storage strategies

## Setup

### 1. Install Dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env with your settings
```

Required variables in `.env`:
- `DB_PATH=repo_store.db` - SQLite database path (default: repo_store.db)
- `ZHIPU_API_KEY=your-key-here` - Your ZhipuAI API key
- `REPO_PATH=/absolute/path/to/repo` - Path to repository to index

### 3. Run Server

```bash
source venv/bin/activate
uvicorn main:app --reload
```

Server runs on `http://localhost:8000`

## Architecture

### Storage Strategies

The service supports two storage strategies with different trade-offs:

#### 1. Raw Code Storage (`raw_code`)
- Stores complete code snippets
- Full context available for AI agents
- Larger database size
- Slower search performance
- Best when: You need complete code for agents

#### 2. Metadata Storage (`metadata`)
- Stores structured metadata only (no raw code)
- Compact database size
- Faster search performance
- Less memory usage
- Best when: You need fast retrieval for RAG context

### Project Structure

```
├── main.py                      # FastAPI app with API endpoints
├── agent_service.py             # AI agent for code modification tasks
├── code_tool.py                 # Semantic search interface
├── indexer.py                   # Parser + embeddings
├── storage/
│   ├── __init__.py             # Storage exports
│   ├── base.py                 # Abstract base class for storage
│   ├── raw_code_storage.py     # Raw code storage implementation
│   ├── metadata_storage.py     # Metadata-only storage implementation
│   ├── metadata_extractor.py   # Extract metadata from code entities
│   └── factory.py             # Storage factory for strategy selection
├── tests/
│   ├── test_raw_code.py        # Unit tests for raw code storage
│   ├── test_metadata.py        # Unit tests for metadata storage
│   └── benchmark_test.py      # Performance benchmark tests
├── .env                         # Configuration
├── requirements.txt            # Dependencies
└── repo_store.db              # SQLite database (created automatically)
```

## Usage

### Indexing with Different Storage Strategies

#### Using Raw Code Storage (default)

```python
from indexer import RepoIndexer
from code_tool import CodeTool

# Index with raw code storage
indexer = RepoIndexer(repo_path="/path/to/repo", strategy="raw_code")
indexer.index_repo()

# Search
code_tool = CodeTool(storage_strategy="raw_code")
results = code_tool.search("calculate sum of two numbers")
for result in results:
    print(f"{result['name']} (similarity: {result['similarity']:.2f})")
    print(f"Code:\n{result['code_snippet']}")
```

#### Using Metadata Storage

```python
from indexer import RepoIndexer
from code_tool import CodeTool

# Index with metadata storage
indexer = RepoIndexer(repo_path="/path/to/repo", strategy="metadata")
indexer.index_repo()

# Search
code_tool = CodeTool(storage_strategy="metadata")
results = code_tool.search("calculate sum of two numbers")
for result in results:
    print(f"{result['name']} (similarity: {result['similarity']:.2f})")
    print(f"Description:\n{result['description']}")
```

### API Usage

#### Index Repository

```bash
curl -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{"repo_path": "/absolute/path/to/repo", "strategy": "raw_code"}'
```

Available strategies: `raw_code`, `metadata`

Response:
```json
{
  "indexed_entities": 42,
  "strategy": "raw_code"
}
```

#### Search Code

```bash
curl -X POST http://localhost:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "calculate sum of two numbers", "strategy": "metadata"}'
```

Response:
```json
{
  "results": [
    {
      "name": "add_numbers",
      "similarity": 0.92,
      "file_path": "math.py",
      "description": "function: add_numbers\nLocation: math.py (lines 1-10)\nParameters: a, b\nReturns: int\nDescription: Adds two numbers together"
    }
  ]
}
```

#### Run Agent Task

```bash
curl -X POST http://localhost:8000/agent/run \
  -H "Content-Type: application/json" \
  -d '{"task": "Add error handling to parse_file function", "dry_run": true}'
```

Response:
```json
{
  "dry_run": true,
  "plan": {
    "target_entity": "parse_file",
    "file_hint": "indexer.py",
    "description": "Add try-except for file errors"
  },
  "entity": {
    "file_path": "indexer.py",
    "name": "parse_file",
    "entity_type": "function"
  },
  "old_snippet": "...",
  "new_snippet": "..."
}
```

Set `"dry_run": false` to actually apply changes.

## Testing

### Run Unit Tests

```bash
# Test raw code storage
pytest tests/test_raw_code.py -v

# Test metadata storage
pytest tests/test_metadata.py -v

# Run all tests
pytest tests/ -v
```

### Run Benchmark Tests

```bash
# Install pytest-benchmark if not already installed
pip install pytest-benchmark

# Run benchmarks
pytest tests/benchmark_test.py -v
```

Benchmark tests will output:
- Storage size comparison between strategies
- Memory usage comparison
- Performance metrics for indexing, searching, and retrieval

Example output:
```
================================================================================
STORAGE SIZE COMPARISON
================================================================================
RawCodeStorage:
  - Entities: 100
  - Size: 2.45 MB
  - Size per entity: 25678.45 bytes

MetadataStorage:
  - Entities: 100
  - Size: 0.89 MB
  - Size per entity: 9234.12 bytes

Difference:
  - Absolute: 1.56 MB
  - Percentage: 63.67% smaller
================================================================================
```

## Storage Strategy Comparison

| Metric | Raw Code Storage | Metadata Storage |
|--------|----------------|------------------|
| Database Size | Large | Small (~60% smaller) |
| Search Speed | Slower | Faster |
| Memory Usage | Higher | Lower |
| Context Available | Complete code | Structured metadata only |
| Best For | Full code access | Fast RAG retrieval |

## RAG Use Case

This service is designed for RAG scenarios where AI agents need to find relevant code context:

1. **Index** your repository with appropriate storage strategy
2. **Search** for relevant code using natural language queries
3. **Provide context** to AI agent for code generation/modification
4. **Update** code and re-index as needed

Example workflow:
```python
# 1. Index repository
indexer = RepoIndexer(repo_path="/my/project", strategy="metadata")
indexer.index_repo()

# 2. Search for relevant context
code_tool = CodeTool(storage_strategy="metadata")
results = code_tool.search("database connection handling")

# 3. Provide context to agent
context = "\n\n".join([r["description"] for r in results])
agent_prompt = f"Context:\n{context}\n\nTask: Add timeout handling to database connection"

# 4. Agent generates code
# 5. Apply changes and re-index
```

## Roadmap

- [ ] Accuracy evaluation tests (Precision@k, Recall@k, MRR)
- [ ] Manual evaluation tool for search results
- [ ] Git diff watcher for automatic re-indexing
- [ ] Additional storage strategies (compressed, chunked, hybrid)
- [ ] Support for more programming languages
- [ ] Distributed search for large repositories

## License

MIT
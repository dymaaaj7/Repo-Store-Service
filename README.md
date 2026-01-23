# Repo Store Service

A service for vectorizing and searching Python code using semantic embeddings. Designed for coding agents to efficiently find relevant code sections, and for **testing and comparing different storage and search strategies**.

## What It Does

1. **Code Vectorization**: Converts Python files into vector embeddings using different strategies
2. **Semantic Search**: Finds relevant code using vector similarity for coding agents
3. **Strategy Testing**: Compare different storage and search approaches to find the most effective

## Use Case

This service helps coding agents work more efficiently by providing fast semantic code search. Additionally, it serves as a **testing framework** to evaluate and compare different vectorization and storage strategies.

### Example Scenario

When a coding agent needs to modify code, it can:
- **Old way**: Search through entire project and code simultaneously (slow, inefficient)
- **New way**: Query vectorized code database to find relevant sections (fast, accurate)

### Testing Framework

The project is designed to experiment with:
- Different **storage strategies** (raw code, metadata-only, compressed, chunked, hybrid)
- Different **search approaches** (cosine similarity, alternative similarity metrics)
- Different **embedding strategies** (direct code embedding, summarization + text embedding)
- Performance and accuracy comparisons between approaches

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
# Edit .env if needed
```

Environment variables in `.env`:
- `DB_PATH=repo_store.db` - SQLite database path (default: repo_store.db)
- `ZHIPUAI_API_KEY=your-key-here` - API key for LLM description generation (optional)

## Usage

### Vectorize a Repository

```bash
# Vectorize repository with raw code storage (default)
python index_repos.py --path /path/to/repo --strategy raw_code --db fastapi.db

# Vectorize with metadata storage (smaller database, faster search)
python index_repos.py --path /path/to/repo --strategy metadata --db fastapi.db

# Force re-vectorization (delete existing)
python index_repos.py --path /path/to/repo --strategy raw_code --db fastapi.db --force
```

**Note**: Use separate databases for different repositories (e.g., `fastapi.db`, `flaskapi.db`, `myproject.db`)

**Storage Strategies:**

- **raw_code**: Stores complete code + embeddings in database - larger database, full code available
- **metadata**: Stores only metadata + embeddings - smaller database (~60% smaller), faster search

### Search Code

```python
from code_tool import CodeTool

# Create tool
code_tool = CodeTool(storage_strategy="raw_code", db_path="fastapi.db")

# Search using natural language
results = code_tool.search("calculate sum of two numbers")

# Display results
for result in results:
    print(f"Name: {result['name']}")
    print(f"File: {result['file_path']}")
    print(f"Similarity: {result['similarity']:.2f}")
    print(f"Code:\n{result['code_snippet']}")
```

### Programmatic Usage

```python
from indexer import CodeIndexer

# Vectorize repository
indexer = CodeIndexer("fastapi.db")
count = indexer.index_repo("/path/to/repo", strategy="raw_code")
print(f"Vectorized {count} entities")
indexer.close()
```

## Architecture

```
├── index_repos.py              # CLI tool for vectorization
├── code_tool.py                # Semantic search interface
├── indexer.py                  # Core logic (parser + embeddings)
├── storage/
│   ├── base.py                 # Abstract base class
│   ├── raw_code_storage.py     # Raw code storage
│   ├── metadata_storage.py     # Metadata-only storage
│   ├── metadata_extractor.py   # Metadata extraction
│   └── factory.py              # Factory for strategy selection
├── tests/
│   ├── test_raw_code.py        # Unit tests
│   ├── test_metadata.py        # Unit tests
│   └── benchmark_test.py      # Performance benchmarks
├── .env                         # Configuration
└── requirements.txt            # Dependencies
```

## Example Workflow

### 1. Prepare Repository

```bash
# Clone or copy repository to test-repo folder
cd test-repo/repositories
git clone https://github.com/some/repo
```

### 2. Vectorize

```bash
# Vectorize repository
python index_repos.py --path ./test-repo/repositories/repo --strategy metadata --db flaskapi.db --force
```

### 3. Search

```python
# search_example.py
from code_tool import CodeTool

tool = CodeTool(storage_strategy="metadata", db_path="flaskapi.db")
results = tool.search("database connection setup")

for r in results:
    print(f"\n{r['name']} in {r['file_path']}")
    print(f"Similarity: {r['similarity']:.2f}")
```

### 4. Compare Strategies

```bash
# Vectorize same repository with different strategies
python index_repos.py --path ./test-repo/repositories/repo --strategy raw_code --db repo_raw.db --force
python index_repos.py --path ./test-repo/repositories/repo --strategy metadata --db repo_metadata.db --force

# Run benchmarks to compare
pytest tests/benchmark_test.py -v
```

## How It Works

1. **Parsing**: Uses tree-sitter to parse Python files
2. **Extraction**: Extracts functions, classes, and methods
3. **Vectorization**: Generates embeddings using jinaai/jina-embeddings-v2-base-code
4. **Storage**: Saves vectors and data to SQLite database
5. **Search**: Uses cosine similarity to find relevant code

### Current Embedding Strategy

Currently uses **jinaai/jina-embeddings-v2-base-code** for code vectorization.

**Future Plans**:
- Explore alternative strategies: summarize code chunks/files and use text embedding tools
- Compare different embedding approaches for accuracy
- Test different summarization techniques

## Design Decisions

### One Database Per Repository

Each repository gets its own database file (e.g., `fastapi.db`, `flaskapi.db`):
- Clear separation of projects
- Easier to manage and backup
- Better performance for large repositories
- Easier to compare strategies for the same repo

### Accuracy Over Speed

The project prioritizes **accuracy of results** over search speed:
- Better semantic understanding
- More relevant code for agents
- Reduced false positives

### Scalability

Designed to handle repositories of all sizes:
- Small: Hundreds of lines of code
- Large: Hundreds of files with millions of lines of code

### Experimental Framework

The project is designed to test and compare:
- **Storage strategies**: raw_code, metadata, compressed, chunked, hybrid
- **Search approaches**: different similarity metrics, ranking methods
- **Embedding strategies**: direct code embedding, summarization + text embedding
- **Performance metrics**: storage size, search speed, accuracy, memory usage

## Testing

```bash
# Run all tests
pytest tests/ -v

# Run benchmarks to compare strategies
pytest tests/benchmark_test.py -v
```

## Roadmap

### Storage Strategies
- [ ] Compressed storage (smaller footprint)
- [ ] Chunked storage (split code into smaller pieces)
- [ ] Hybrid storage (combine approaches)

### Search Approaches
- [ ] Alternative similarity metrics (e.g., MMR, re-ranking)
- [ ] Multi-stage search (coarse-to-fine)
- [ ] Hybrid search (semantic + keyword)

### Embedding Strategies
- [ ] Summarization + text embedding approach
- [ ] Different chunking strategies
- [ ] Context-aware embeddings

### Evaluation
- [ ] Accuracy evaluation (Precision@k, Recall@k, MRR)
- [ ] Manual evaluation tool for search results
- [ ] A/B testing framework

### Automation
- [ ] Automatic re-vectorization on code changes (future feature)
- [ ] Git watcher for auto-updates (future feature)
- [ ] CI/CD integration for testing

### Other
- [ ] Support for multiple programming languages
- [ ] Distributed search for large repositories (future)
- [ ] Performance optimization

## License

MIT
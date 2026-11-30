# Repo Store

Index a code repository and search it by meaning, so an AI agent can ask
*"where are passwords hashed?"* instead of grepping for names it doesn't
know yet.

- **Parses** Python with tree-sitter into functions, methods and classes
- **Embeds** each one with a code embedding model (`jina-embeddings-v2-base-code`)
- **Stores** everything in a single SQLite file and searches by cosine similarity
- **Serves** it as a FastAPI HTTP API and as an MCP server for agents like Claude Code

```
                   ┌──────────────┐   ┌────────────┐   ┌──────────────────┐
 repo/**/*.py ───▶ │ tree-sitter  │──▶│  embedder  │──▶│ SQLite (entities │
  (changed files)  │   parser     │   │ (Jina v2)  │   │  + vectors)      │
                   └──────────────┘   └────────────┘   └────────┬─────────┘
                                                                │
 "where are passwords hashed?" ──▶ embed query ──▶ matrix · q ──┴──▶ top-k
```

## Quick start

```bash
python3 -m venv venv && source venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu  # optional: smaller CPU-only torch
pip install -e ".[dev]"

repo-store index path/to/repo            # first run downloads the model (~300 MB)
repo-store search "where are session cookies signed"
```

Real output on Flask's codebase:

```
0.543  src/flask/sessions.py:298  class SecureCookieSessionInterface
0.534  tests/test_basic.py:519  function test_session_vary_cookie.get
0.533  src/flask/sessions.py:336  method SecureCookieSessionInterface.open_session
0.529  src/flask/sessions.py:350  method SecureCookieSessionInterface.save_session
```

### HTTP API

```bash
repo-store serve --repo path/to/repo     # http://127.0.0.1:8000/docs
```

| Endpoint | |
|---|---|
| `POST /index` | `{"repo_path"?: str, "force"?: bool}`. Re-indexes changed files |
| `POST /search` | `{"query": str, "limit"?: 1-50, "kind"?: "function"\|"method"\|"class", "path_prefix"?: str}` |
| `GET /entities/{id}` | One entity with its full source |
| `GET /entities?name=` | Look up by name, e.g. `save` or `Repository.save` |
| `GET /health` | Status and index size |

### MCP server (for AI agents)

```bash
claude mcp add repo-store -- /abs/path/to/venv/bin/repo-store mcp \
    --repo /abs/path/to/repo --db /abs/path/to/repo_store.db
```

The agent gets four tools: `search_code` (by meaning), `find_symbol` (by
name), `get_code` (full source of a result) and `index_repository` (refresh
after edits). Results show a 30-line preview, so a search doesn't fill the
agent's context window; `get_code` fetches the rest only when needed.

## How it works, and why

**Chunking by syntax, not by line count.** A common RAG approach splits
files into fixed-size text windows, which cut functions in half. Here each
chunk is one function, method or class, taken from the tree-sitter syntax
tree. So a search result is always a complete, meaningful unit, with exact
line numbers, its signature, docstring and decorators. Nested definitions
get qualified names (`Cart.apply_discount.clamp`). Tree-sitter is also
error-tolerant, so a file with a syntax error still yields its valid
functions.

**What gets embedded.** `kind + qualified name`, file path, signature,
docstring, then the code. The descriptive parts go first because the model
truncates long inputs (at 1,024 tokens), and for a 500-line class the start
is what describes it best.

**Embedding model.** `jina-embeddings-v2-base-code` is trained on pairs of
natural language and code, so "securely store user credentials" lands near a
`pbkdf2_hmac` call even though they share no words. Embeddings use
**attention-masked mean pooling**: only real tokens are averaged. A naive
`.mean(dim=1)` also averages the padding tokens, so the same text would get
a different vector depending on what else was in its batch. A test checks
for exactly that. Vectors are **L2-normalized** when stored, so cosine
similarity reduces to a dot product.

**Search.** Brute-force: all vectors stay in memory as one `(n, 768)` float32
matrix, and a query is a single matrix-vector product followed by
`argpartition` for the top-k. That is exact (no approximation error) and
needs no extra infrastructure. Measured on a laptop CPU: 0.5 ms per query
for Flask (1.6k entities) and 13 ms for 50k entities, which take
50k × 768 × 4 bytes ≈ 150 MB of memory. Past a few hundred
thousand entities I would switch to an approximate nearest-neighbour index
(HNSW via FAISS or `sqlite-vec`), which trades a little recall for
sub-linear search time.

**Incremental indexing.** Each file's SHA-256 is stored. Re-indexing only
parses and embeds files whose content changed, and removes deleted ones.
Each file is replaced in a single transaction, so an interrupted run never
leaves half a file indexed. Because the model name is stored too, switching
models rebuilds the index instead of mixing vectors from different
embedding spaces, which can't be compared with each other.

## Evaluation

`evals/run_eval.py` indexes [Flask 3.1.0](https://github.com/pallets/flask)
(83 files, 1,577 entities, including Flask's own tests as distractors) and
runs 35 hand-written queries. Each query is phrased the way a developer
would ask, mostly *without* the function's actual name, with the correct
answers labelled by hand.

| Model | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|
| Keyword baseline (hashed bag of words) | 0.20 | 0.43 | 0.51 | 0.30 |
| `jina-embeddings-v2-base-code` | **0.43** | **0.66** | **0.80** | **0.54** |

*Recall@k*: share of queries with a correct answer in the top k.
*MRR*: average of 1/rank of the first correct answer.

The keyword baseline only matches shared words (split on `snake_case` and
`camelCase`). The gap between the two rows is what semantic search adds: it
more than doubles top-1 accuracy, and finds a correct answer in the top 10
for 80% of queries versus 51%.

**Where it fails.** Most misses happen because Flask's *tests* outrank the
real implementation. For "handle an exception raised during a request and
return an error page", the top 4 hits are error handlers defined inside
`tests/test_user_error_handler.py`. They really are semantically close, just
not what the user meant. Fixes, from cheapest to most involved: filter with
`path_prefix="src/"` (already supported), down-weight test files, or re-rank
with a cross-encoder.

```bash
python evals/run_eval.py --verbose      # clones Flask, prints per-query ranks
```

## Project layout

```
src/repo_store/
  parser.py      tree-sitter → CodeEntity (functions, methods, classes)
  embedder.py    TransformerEmbedder (Jina) and HashingEmbedder (baseline/tests)
  store.py       SQLite storage + in-memory vector search
  repo_store.py  RepoStore: incremental indexing and search
  api.py         FastAPI app
  mcp_server.py  MCP tools
  cli.py         `repo-store index | search | serve | mcp`
tests/           pytest; uses the hashing embedder, so no model download
evals/           retrieval evaluation on Flask
```

```bash
pytest -m "not model"   # fast tests (~1 s)
pytest -m model         # also exercise the real model
```

## Limitations / next steps

- Python only. tree-sitter has grammars for most languages, so adding one
  means mapping its node types in the parser.
- **Hybrid search**: combining vector scores with BM25 would help queries
  that contain exact identifiers, where keyword matching is strong.
- **Re-ranking** the top 20 with a cross-encoder usually improves top-1
  precision.
- Embedding on CPU is slow: the first full index of Flask (1,577 entities)
  took ~17 minutes on a 16-core CPU. Re-indexing is incremental, so later
  runs only pay for changed files. A GPU, a smaller `max_length`, or a
  smaller model would speed up the first run.

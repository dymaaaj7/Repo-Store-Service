# Contributing to Repo Store Service

Thank you for your interest in contributing to Repo Store Service! This document provides guidelines and instructions for contributing to the project.

## Table of Contents

- [Code of Conduct](#code-of-conduct)
- [Getting Started](#getting-started)
- [Development Workflow](#development-workflow)
- [Running Tests](#running-tests)
- [Project Structure](#project-structure)
- [Coding Standards](#coding-standards)
- [Submitting Changes](#submitting-changes)
- [Reporting Issues](#reporting-issues)

## Code of Conduct

By participating in this project, you agree to maintain a respectful and inclusive environment. Be constructive, welcoming, and respectful in all interactions.

## Getting Started

### Prerequisites

- Python 3.8 or higher
- Git
- Virtual environment (venv or conda)

### Setup Development Environment

1. **Fork and Clone the Repository**

```bash
# Fork the repository on GitHub
git clone https://github.com/YOUR_USERNAME/repo-store-service.git
cd repo-store-service
```

2. **Create Virtual Environment**

```bash
# Using venv
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# OR using conda
conda create -n repo-store-service python=3.8
conda activate repo-store-service
```

3. **Install Dependencies**

```bash
pip install -r requirements.txt
```

4. **Configure Environment**

```bash
cp .env.example .env
# Edit .env with your configuration
```

Required environment variables:
- `DB_PATH=repo_store.db` - SQLite database path
- `ZHIPUAI_API_KEY=your-key-here` - Your ZhipuAI API key (optional, for LLM features)
- `REPO_PATH=/absolute/path/to/test/repo` - Path to repository for testing

5. **Verify Installation**

```bash
python -c "from storage import StorageFactory; print('Installation successful!')"
```

## Development Workflow

### Branch Naming

Use descriptive branch names:

- `feature/add-new-storage-strategy`
- `fix/embedding-generation-error`
- `docs/update-readme`
- `test/add-benchmark-tests`

### Making Changes

1. **Create a New Branch**

```bash
git checkout -b feature/your-feature-name
```

2. **Make Your Changes**

- Write clean, readable code
- Follow the coding standards (see below)
- Add tests for new functionality
- Update documentation if needed

3. **Test Your Changes**

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_metadata.py -v

# Run with coverage
pytest tests/ --cov=storage --cov-report=html
```

4. **Commit Your Changes**

```bash
git add .
git commit -m "feat: add new storage strategy for compressed storage

- Add CompressedStorage class
- Implement compression/decompression logic
- Add unit tests
- Update documentation"
```

Follow [Conventional Commits](https://www.conventionalcommits.org/) specification:
- `feat:` - New feature
- `fix:` - Bug fix
- `docs:` - Documentation changes
- `test:` - Test changes
- `refactor:` - Code refactoring
- `perf:` - Performance improvements

5. **Push and Create Pull Request**

```bash
git push origin feature/your-feature-name
```

Then create a pull request on GitHub with a clear description of your changes.

## Running Tests

### Unit Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_raw_code.py -v

# Run specific test function
pytest tests/test_metadata.py::test_insert_entity -v

# Run with verbose output
pytest tests/ -vv
```

### Benchmark Tests

```bash
# Run benchmarks
pytest tests/benchmark_test.py -v

# Run benchmarks with specific options
pytest tests/benchmark_test.py --benchmark-only
```

### Test Coverage

```bash
# Generate coverage report
pytest tests/ --cov=. --cov-report=html

# View coverage in browser
open htmlcov/index.html  # On Windows: start htmlcov/index.html
```

### Integration Tests

Test with actual repositories:

```bash
# Index a test repository
python index_repos.py --path test-repo/repositories/flaskapi/flask-api --force

# Check database
python check_database.py

# Test search functionality
python test_one_file.py
```

## Project Structure

```
repo-store-service/
├── main.py                      # FastAPI application entry point
├── agent_service.py             # AI agent for code modifications
├── code_tool.py                 # Semantic search interface
├── index_repos.py              # CLI for indexing repositories
├── indexer.py                  # Core indexing logic
├── storage/                    # Storage implementations
│   ├── __init__.py            # Public API exports
│   ├── base.py                # Abstract base class
│   ├── factory.py             # Storage factory
│   ├── raw_code_storage.py    # Raw code storage
│   ├── metadata_storage.py    # Metadata storage
│   ├── metadata_extractor.py  # Metadata extraction
│   └── llm_description_generator.py  # LLM descriptions
├── tests/                     # Test suite
│   ├── test_raw_code.py      # Raw code storage tests
│   ├── test_metadata.py      # Metadata storage tests
│   └── benchmark_test.py    # Performance benchmarks
├── databases/                # Database files (gitignored)
├── .env.example              # Environment template
├── requirements.txt          # Python dependencies
└── README.md                # Project documentation
```

## Coding Standards

### Python Style Guide

Follow PEP 8 style guide:

```bash
# Install linter
pip install flake8 black

# Format code
black .

# Check style
flake8 .
```

### Code Organization

- Keep functions focused on a single responsibility
- Use descriptive variable and function names
- Add docstrings to all public functions and classes
- Type hints for function signatures

Example:

```python
from typing import Dict, Any, List
from storage.base import BaseStorage

class NewStorageStrategy(BaseStorage):
    """New storage strategy implementation.
    
    Implements efficient storage with custom optimization.
    """
    
    def __init__(self, db_path: str, config: Dict[str, Any] = None):
        """Initialize the storage strategy.
        
        Args:
            db_path: Path to SQLite database
            config: Optional configuration dictionary
        """
        super().__init__(db_path)
        self.config = config or {}
    
    def insert_entity(self, entity: Dict[str, Any]) -> None:
        """Insert an entity into storage.
        
        Args:
            entity: Dictionary containing entity data
        """
        # Implementation
        pass
```

### Documentation

- Update README.md for user-facing changes
- Update inline code comments for complex logic
- Add examples for new features
- Keep CHANGELOG.md (create if needed) for version history

### Testing

- Write tests for all new functionality
- Aim for >80% code coverage
- Include edge cases and error conditions
- Use pytest fixtures for test setup

Example test:

```python
import pytest
from storage.metadata_storage import MetadataStorage

@pytest.fixture
def storage(tmp_path):
    """Create a temporary storage for testing."""
    db_path = tmp_path / "test.db"
    return MetadataStorage(str(db_path))

def test_insert_entity(storage):
    """Test inserting an entity."""
    entity = {
        "name": "test_function",
        "entity_type": "function",
        "file_path": "test.py",
        "start_line": 1,
        "end_line": 10
    }
    storage.insert_entity(entity)
    
    # Verify insertion
    results = storage.search("test_function")
    assert len(results) == 1
    assert results[0]["name"] == "test_function"
```

## Submitting Changes

### Pull Request Checklist

Before submitting a PR, ensure:

- [ ] Code follows PEP 8 style guidelines
- [ ] All tests pass (`pytest tests/ -v`)
- [ ] New tests added for new functionality
- [ ] Documentation updated (README, docstrings)
- [ ] Commit messages follow Conventional Commits
- [ ] Branch is up-to-date with main branch

### Pull Request Template

```markdown
## Description
Brief description of changes

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation update

## Testing
- [ ] Tests added/updated
- [ ] All tests pass

## Checklist
- [ ] Code follows style guidelines
- [ ] Self-review completed
- [ ] Documentation updated
- [ ] No merge conflicts
```

## Reporting Issues

### Bug Reports

When reporting bugs, include:

1. **Environment Information**
   - Python version
   - OS version
   - Project version

2. **Steps to Reproduce**
   ```bash
   # Commands to reproduce the issue
   ```

3. **Expected Behavior**
   - What should happen

4. **Actual Behavior**
   - What actually happens
   - Error messages or stack traces

5. **Additional Context**
   - Screenshots if applicable
   - Related issues or pull requests

### Feature Requests

For new features, provide:

1. **Problem Statement**
   - What problem does this solve?

2. **Proposed Solution**
   - How should it work?

3. **Alternatives Considered**
   - Other approaches you've considered

4. **Additional Context**
   - Use cases, examples, mockups

## Development Tools

### Useful Scripts

```bash
# Index a repository
python index_repos.py --path /path/to/repo --strategy metadata --force

# Run the API server
uvicorn main:app --reload --port 8000

# Test search functionality
python -c "from code_tool import CodeTool; ct = CodeTool(); print(ct.search('database connection'))"

# Check database contents
python check_database.py
```

### Debugging

```bash
# Run with verbose logging
python index_repos.py --path /path/to/repo --verbose

# Debug mode with pdb
python -m pdb index_repos.py --path /path/to/repo
```

## Getting Help

- **Documentation**: Check README.md and inline docstrings
- **Issues**: Search existing issues on GitHub
- **Discussions**: Use GitHub Discussions for questions
- **Pull Requests**: Review open PRs to understand development patterns

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

## Recognition

Contributors will be acknowledged in the project's contributors section. Thank you for your contributions!

---

**Happy Contributing! 🚀**
"""Test LLM API connection"""

from storage import LLMDescriptionGenerator
from dotenv import load_dotenv

load_dotenv()

print("=" * 80)
print("Testing LLM API Connection")
print("=" * 80)

generator = LLMDescriptionGenerator()

test_entity = {
    "name": "test_function",
    "entity_type": "function",
    "code_snippet": """def test_function(x, y):
    \"\"\"This is a test function that adds two numbers.\"\"\"
    return x + y
""",
    "file_path": "test.py",
    "start_line": 1,
    "end_line": 4,
    "params": ["x", "y"],
    "return_type": None,
    "docstring": "This is a test function that adds two numbers.",
    "dependencies": [],
    "decorators": [],
    "call_sites": [],
}

print(f"\nEnabled: {generator.enabled}")
print(f"Client: {generator.client}")

if generator.enabled:
    print("\nGenerating description...")
    description = generator.generate_description(test_entity)
    print(f"\nResult: {description}")
else:
    print("\nLLM is disabled, testing fallback...")
    description = generator._fallback_description(test_entity)
    print(f"\nResult: {description}")

print("\n" + "=" * 80)

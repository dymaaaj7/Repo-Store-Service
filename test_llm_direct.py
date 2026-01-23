from storage.llm_description_generator import LLMDescriptionGenerator

llm = LLMDescriptionGenerator()
print(f"LLM enabled: {llm.enabled}\n")

# Test file summary
print("=" * 80)
print("TEST 1: File Summary")
print("=" * 80)
file_content = """def add(a, b):
    return a + b

def multiply(x, y):
    return x * y

class Calculator:
    def __init__(self):
        self.value = 0
    
    def add(self, num):
        self.value += num
        return self.value"""

summary = llm.generate_file_summary("test.py", file_content)
print(f"Summary: {summary}\n")

# Test entity description with summary
print("=" * 80)
print("TEST 2: Entity Description with Summary")
print("=" * 80)
test_entity = {
    "name": "add",
    "entity_type": "function",
    "code_snippet": "def add(a, b):\n    return a + b",
    "docstring": "Add two numbers",
    "params": ["a", "b"],
    "file_path": "test.py"
}

desc = llm.generate_description(test_entity, file_summary=summary)
print(f"Description: {desc}")
print(f"Length: {len(desc)} chars\n")

# Test entity description without summary
print("=" * 80)
print("TEST 3: Entity Description WITHOUT Summary")
print("=" * 80)
desc2 = llm.generate_description(test_entity)
print(f"Description: {desc2}")
print(f"Length: {len(desc2)} chars\n")

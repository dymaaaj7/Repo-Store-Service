from typing import Dict, Any, Optional, List
import re


class MetadataExtractor:
    """
    Extracts metadata from Python code entities
    - Does NOT store raw code
    - Only extracts: name, description, params, return type, dependencies, call sites
    """

    def __init__(self):
        pass

    def extract(self, entity: Dict[str, Any]) -> Dict[str, Any]:
        """
        Extract metadata from a code entity

        Expected input keys:
        - name: Entity name
        - entity_type: 'function' or 'class'
        - code_snippet: Source code
        - file_path: Path to file
        - start_line: Start line
        - end_line: End line

        Returns:
            Dictionary with metadata (NO raw code)
        """
        code = entity["code_snippet"]
        entity_type = entity["entity_type"]

        metadata = {
            "name": entity["name"],
            "entity_type": entity_type,
            "file_path": entity["file_path"],
            "start_line": entity["start_line"],
            "end_line": entity["end_line"],
        }

        if entity_type == "function":
            metadata.update(self._extract_function_metadata(code))
        elif entity_type == "class":
            metadata.update(self._extract_class_metadata(code))

        # Extract dependencies (imports and function calls)
        metadata["dependencies"] = self._extract_dependencies(code)

        # Build description for embedding
        metadata["description"] = self._build_description(metadata)

        return metadata

    def _extract_function_metadata(self, code: str) -> Dict[str, Any]:
        """Extract metadata from a function"""
        metadata = {
            "params": [],
            "return_type": None,
            "docstring": None,
            "decorators": [],
        }

        # Extract function signature
        signature_match = re.search(r"def\s+\w+\s*\((.*?)\)\s*(->\s*\w+)?", code)
        if signature_match:
            # Extract parameters
            params_str = signature_match.group(1)
            metadata["params"] = self._parse_params(params_str)

            # Extract return type
            if signature_match.group(2):
                metadata["return_type"] = (
                    signature_match.group(2).replace("->", "").strip()
                )

        # Extract decorators
        decorators = re.findall(r"@\s*(\w+)", code)
        metadata["decorators"] = decorators

        # Extract docstring
        docstring_match = re.search(r'"""(.*?)"""', code, re.DOTALL)
        if not docstring_match:
            docstring_match = re.search(r"'''(.*?)'''", code, re.DOTALL)

        if docstring_match:
            metadata["docstring"] = docstring_match.group(1).strip()

        return metadata

    def _extract_class_metadata(self, code: str) -> Dict[str, Any]:
        """Extract metadata from a class"""
        metadata = {
            "base_classes": [],
            "methods": [],
            "docstring": None,
            "attributes": [],
        }

        # Extract base classes
        class_match = re.search(r"class\s+\w+\s*\((.*?)\):", code)
        if class_match:
            bases_str = class_match.group(1)
            metadata["base_classes"] = [
                b.strip() for b in bases_str.split(",") if b.strip()
            ]

        # Extract methods
        methods = re.findall(r"def\s+(\w+)\s*\((.*?)\)\s*(->\s*\w+)?", code)
        metadata["methods"] = [
            {
                "name": m[0],
                "params": self._parse_params(m[1]),
                "return_type": m[2].replace("->", "").strip() if m[2] else None,
            }
            for m in methods
        ]

        # Extract docstring
        docstring_match = re.search(r'"""(.*?)"""', code, re.DOTALL)
        if not docstring_match:
            docstring_match = re.search(r"'''(.*?)'''", code, re.DOTALL)

        if docstring_match:
            metadata["docstring"] = docstring_match.group(1).strip()

        # Extract attributes (simplified)
        attr_patterns = re.findall(r"self\.\s*(\w+)\s*=", code)
        metadata["attributes"] = list(set(attr_patterns))

        return metadata

    def _parse_params(self, params_str: str) -> List[str]:
        """Parse function parameters"""
        params = []
        if not params_str.strip():
            return params

        # Split by comma, handling nested parentheses
        param_list = []
        current = ""
        depth = 0

        for char in params_str:
            if char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            elif char == "," and depth == 0:
                param_list.append(current.strip())
                current = ""
            else:
                current += char

        if current.strip():
            param_list.append(current.strip())

        # Simplify parameter info
        for param in param_list:
            # Extract just the parameter name
            name = re.split(r"[:=]", param.strip())[0].strip()
            params.append(name)

        return params

    def _extract_dependencies(self, code: str) -> List[str]:
        """Extract dependencies (imports and external calls)"""
        dependencies = []

        # Extract import statements
        imports = re.findall(r"(?:from\s+(\S+)\s+import|import\s+([^,\n]+))", code)
        for imp in imports:
            if imp[0]:
                dependencies.append(imp[0])
            if imp[1]:
                dependencies.append(imp[1].strip().split(" as ")[0].strip())

        # Extract function calls (simplified)
        calls = re.findall(r"(\w+)\s*\(", code)
        # Filter out Python built-ins and common keywords
        builtins = {
            "print",
            "len",
            "range",
            "str",
            "int",
            "float",
            "list",
            "dict",
            "set",
            "tuple",
            "bool",
            "open",
            "type",
            "isinstance",
            "super",
            "self",
        }
        dependencies.extend(
            [c for c in calls if c not in builtins and not c[0].isupper()]
        )

        # Remove duplicates
        dependencies = list(set(dependencies))

        return dependencies

    def _build_description(self, metadata: Dict[str, Any]) -> str:
        """Build a textual description for embedding"""
        parts = []

        # Entity type and name
        parts.append(f"{metadata['entity_type']}: {metadata['name']}")

        # Location
        parts.append(
            f"Location: {metadata['file_path']} (lines {metadata['start_line']}-{metadata['end_line']})"
        )

        # Type-specific info
        if metadata["entity_type"] == "function":
            if metadata.get("params"):
                parts.append(f"Parameters: {', '.join(metadata['params'])}")
            if metadata.get("return_type"):
                parts.append(f"Returns: {metadata['return_type']}")
            if metadata.get("docstring"):
                doc_summary = (
                    metadata["docstring"][:200] + "..."
                    if len(metadata["docstring"]) > 200
                    else metadata["docstring"]
                )
                parts.append(f"Description: {doc_summary}")

        elif metadata["entity_type"] == "class":
            if metadata.get("base_classes"):
                parts.append(f"Extends: {', '.join(metadata['base_classes'])}")
            if metadata.get("methods"):
                methods = [
                    m["name"] for m in metadata["methods"][:5]
                ]  # Limit to first 5
                parts.append(f"Methods: {', '.join(methods)}")
            if metadata.get("docstring"):
                doc_summary = (
                    metadata["docstring"][:200] + "..."
                    if len(metadata["docstring"]) > 200
                    else metadata["docstring"]
                )
                parts.append(f"Description: {doc_summary}")

        # Dependencies
        if metadata.get("dependencies"):
            deps = metadata["dependencies"][:10]  # Limit to first 10
            parts.append(f"Dependencies: {', '.join(deps)}")

        return "\n".join(parts)

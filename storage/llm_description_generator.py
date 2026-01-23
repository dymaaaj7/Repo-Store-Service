"""
LLM-powered description generator for code entities
Uses ZHIPU API (ChatGLM) to generate natural language descriptions
"""

import os
from typing import Dict, Any, Optional
from dotenv import load_dotenv
from zhipuai import ZhipuAI

load_dotenv()


class LLMDescriptionGenerator:
    """Generate code descriptions using ZHIPU LLM API"""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize LLM description generator

        Args:
            api_key: ZHIPU API key (default: from environment variable)
        """
        self.api_key = api_key or os.getenv("ZHIPUAI_API_KEY")

        if not self.api_key:
            print(
                "Warning: ZHIPUAI_API_KEY not found. LLM description generation will be disabled."
            )
            self.enabled = False
            self.client = None
        else:
            print(f"LLM: API key found, initializing ZhipuAI client...")
            try:
                self.enabled = True
                self.client = ZhipuAI(api_key=self.api_key)
                print(f"LLM: Client initialized successfully, LLM enabled")
            except Exception as e:
                print(f"LLM: Error initializing client: {e}")
                self.enabled = False
                self.client = None

    def generate_description(
        self, entity: Dict[str, Any], file_summary: str = None
    ) -> str:
        """
        Generate a natural language description for a code entity

        Args:
            entity: Entity dictionary with metadata
            file_summary: Optional summary of the entire file for context

        Returns:
            Natural language description of what the code does
        """
        if not self.enabled:
            # Fallback to docstring or basic description
            return self._fallback_description(entity)

        # Build prompt with file summary if provided
        prompt = self._build_prompt(entity, file_summary)

        try:
            print(
                f"  [LLM] Generating description for {entity['name']}...",
                end=" ",
                flush=True,
            )
            # Call ZHIPU API using SDK
            response = self.client.chat.completions.create(
                model="glm-4.7",
                messages=[
                    {
                        "role": "system",
                        "content": "You are a helpful code assistant. Generate simple, natural language descriptions that explain what the code does in plain English. Focus on WHAT it does, not technical details. Write as if explaining to another developer.",
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=500,  # Increased from 300
                temperature=0.7,  # Increased for more natural, human-like language
            )

            # Extract from content or reasoning_content
            msg = response.choices[0].message
            description = (
                msg.content.strip()
                if msg.content
                else (
                    msg.reasoning_content.strip()
                    if hasattr(msg, "reasoning_content") and msg.reasoning_content
                    else ""
                )
            )

            # Fallback if response is too short
            if len(description) < 20:
                print(f"[FAILED - too short: {len(description)} chars]", flush=True)
                return self._fallback_description(entity)

            print(f"[OK - {len(description)} chars]", flush=True)
            return description

        except Exception as e:
            print(f"[FAILED - {e}]", flush=True)
            return self._fallback_description(entity)

    def generate_file_summary(self, file_path: str, file_content: str) -> str:
        """
        Generate a summary of what the entire file does

        Args:
            file_path: Path to the file
            file_content: Full file content

        Returns:
            Summary of the file's purpose and structure
        """
        if not self.enabled:
            return ""

        try:
            prompt = f"""File: {file_path}

```python
{file_content[:3000]}
```

Analyze this file and provide a 2-3 sentence summary:
1. What is the main purpose of this file?
2. What are the key components (classes, functions)?
3. How do these components work together?"""

            print(f"  [LLM] Analyzing file context...", end=" ", flush=True)
            response = self.client.chat.completions.create(
                model="glm-4.7",
                messages=[
                    {
                        "role": "system",
                        "content": "You are an expert code analyst. Generate concise, information-dense file summaries.",
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=500,  # Increased from 200
                temperature=0.3,
            )

            # Extract from content or reasoning_content (GLM-4.7 uses reasoning for complex tasks)
            msg = response.choices[0].message
            summary = (
                msg.content.strip()
                if msg.content
                else (
                    msg.reasoning_content.strip()
                    if hasattr(msg, "reasoning_content") and msg.reasoning_content
                    else ""
                )
            )
            print(f"[OK - {len(summary)} chars]", flush=True)
            return summary

        except Exception as e:
            print(f"[FAILED - {e}]", flush=True)
            return ""

    def generate_batch_descriptions(
        self, entities: list[Dict[str, Any]], file_summary: str = None
    ) -> list[str]:
        """
        Generate descriptions for multiple entities (batch processing)

        Args:
            entities: List of entity dictionaries
            file_summary: Optional file summary for context

        Returns:
            List of descriptions
        """
        if not self.enabled:
            return [self._fallback_description(e) for e in entities]

        descriptions = []
        for entity in entities:
            desc = self.generate_description(entity, file_summary)
            descriptions.append(desc)

        return descriptions

    def _build_prompt(self, entity: Dict[str, Any], file_summary: str = None) -> str:
        """Build a prompt for the LLM based on entity metadata"""

        parts = []

        # Add file summary if provided (Phase 1 result)
        if file_summary:
            parts.append("FILE SUMMARY (Context):")
            parts.append(file_summary)
            parts.append("\n" + "=" * 80 + "\n")

        # Entity type and name
        entity_type = entity["entity_type"]
        name = entity["name"]
        parts.append(f"This is a {entity_type} named '{name}'.")

        # Code snippet
        code_snippet = entity.get("code_snippet", "")
        if code_snippet:
            parts.append("\nHere's the code:")
            parts.append("```python")
            # Increase limit for more detailed analysis
            parts.append(code_snippet[:2000])
            parts.append("```")

        # Docstring
        docstring = entity.get("docstring", "")
        if docstring:
            parts.append(f"\nDocstring: {docstring[:500]}")

        # Type-specific info
        if entity_type == "function":
            params = entity.get("params", [])
            if params:
                parts.append(f"\nParameters: {', '.join(params)}")

            return_type = entity.get("return_type")
            if return_type:
                parts.append(f"Returns: {return_type}")

        elif entity_type == "class":
            methods = entity.get("methods", [])
            if methods:
                method_names = [m.get("name", "") for m in methods[:5]]
                parts.append(f"Methods: {', '.join(method_names)}")

        # Dependencies
        dependencies = entity.get("dependencies", [])
        if dependencies:
            parts.append(f"Uses/depends on: {', '.join(dependencies[:5])}")

        parts.append(
            "\n\nGenerate a simple, natural language description in 2-3 sentences:"
            "\n- Explain what this code does in plain, simple English"
            "\n- Write as if you're explaining to another developer"
            "\n- Focus on the purpose and main behavior, not technical implementation"
            "\n- Use everyday language, avoid jargon when possible"
        )

        return "\n".join(parts)

    def _fallback_description(self, entity: Dict[str, Any]) -> str:
        """
        Generate a description without LLM (fallback)

        Args:
            entity: Entity dictionary

        Returns:
            Basic description
        """
        parts = []

        entity_type = entity["entity_type"]
        name = entity["name"]

        # Start with type and name
        parts.append(f"{entity_type}: {name}")

        # Try to use existing docstring
        docstring = entity.get("docstring", "")
        if docstring:
            # Extract first sentence
            first_period = docstring.find(".")
            if first_period > 0:
                parts.append(docstring[: first_period + 1])
            else:
                parts.append(docstring[:200])
        else:
            # Basic description based on type
            if entity_type == "function":
                params = entity.get("params", [])
                if params:
                    parts.append(f"Function that processes {', '.join(params[:3])}")
                else:
                    parts.append("Function with no parameters")
            elif entity_type == "class":
                parts.append("Class definition")

        return " ".join(parts)

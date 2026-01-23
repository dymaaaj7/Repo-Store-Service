import os
from pathlib import Path
from typing import Dict, Any, Optional, List
from zhipuai import ZhipuAI
from dotenv import load_dotenv
from indexer import EmbeddingModel
from code_tool import CodeTool

load_dotenv()


class AgentService:
    """Agent service for executing code modification tasks"""

    def __init__(self, repo_path: str, db_path: str = "repo_store.db"):
        self.repo_path = Path(repo_path)
        self.db_path = db_path
        self.client = ZhipuAI(api_key=os.getenv("ZHIPUAI_API_KEY"))
        self.embedding_model = EmbeddingModel()
        self.code_tool = CodeTool(db_path)

    def _create_plan(self, task: str) -> Dict[str, Any]:
        """Create execution plan using OpenAI"""
        response = self.client.chat.completions.create(
            model="glm-4.7",
            messages=[
                {
                    "role": "system",
                    "content": """You are a code modification agent. Given a task, create a plan to:
1. Find the relevant function/class to modify
2. Describe what changes are needed

Respond ONLY in JSON format:
{
    "target_entity": "function_name",
    "file_hint": "optional_file.py",
    "description": "what to change",
    "reasoning": "why this approach"
}""",
                },
                {"role": "user", "content": f"Task: {task}"},
            ],
            response_format={"type": "json_object"},
        )
        import json

        return json.loads(response.choices[0].message.content)

    def _generate_code_patch(
        self, task: str, entity: Dict[str, Any], context: str
    ) -> str:
        """Generate new code for the entity"""
        response = self.client.chat.completions.create(
            model="glm-4.7",
            messages=[
                {
                    "role": "system",
                    "content": f"""You are a code modification assistant.
Given a task and current code, generate the COMPLETE new version of the function/class.
Respond ONLY with the raw code, no markdown, no explanations.
Make sure to include all imports and maintain the same function/class signature.

Context:
{context}

Current entity ({entity["entity_type"]}: {entity["name"]}):
{entity["code_snippet"]}""",
                },
                {
                    "role": "user",
                    "content": f"Task: {task}\n\nGenerate the complete new version of {entity['entity_type']} {entity['name']}:",
                },
            ],
        )
        return response.choices[0].message.content.strip()

    def _apply_patch(
        self, file_path: str, new_code: str, start_line: int, end_line: int
    ) -> str:
        """Apply patch to file and return diff"""
        full_path = self.repo_path / file_path

        with open(full_path, "r") as f:
            lines = f.readlines()

        # Extract old code for diff
        old_code = "".join(lines[start_line - 1 : end_line])

        # Calculate indentation from first line
        first_line = lines[start_line - 1]
        indent = len(first_line) - len(first_line.lstrip())

        # Apply new code with proper indentation
        new_lines = new_code.split("\n")
        indented_new = (
            "\n".join(
                " " * indent + line if line.strip() else line for line in new_lines
            )
            + "\n"
        )

        # Replace the old code
        new_file_lines = lines[: start_line - 1] + [indented_new] + lines[end_line:]

        # Generate simple diff
        diff_lines = [
            f"--- {file_path}",
            f"+++ {file_path}",
            f"@@ -{start_line},{end_line - start_line + 1} +{start_line},{len(new_lines)} @@",
        ]

        old_split = old_code.rstrip().split("\n")
        new_split = indented_new.rstrip().split("\n")

        for i, line in enumerate(old_split):
            diff_lines.append(f"-{line}")
        for line in new_split:
            diff_lines.append(f"+{line}")

        diff = "\n".join(diff_lines)

        # Write modified file (if not dry run)
        with open(full_path, "w") as f:
            f.writelines(new_file_lines)

        return diff

    def run(self, task: str, dry_run: bool = True) -> Dict[str, Any]:
        """Execute the agent task"""
        try:
            # Step 1: Create plan
            plan = self._create_plan(task)

            # Step 2: Find entity via semantic search
            query_emb = self.embedding_model.embed([plan["description"]])[0]
            results = self.code_tool.search(query_emb, threshold=0.2, limit=1)

            if not results:
                # Try exact name match
                entity = self.code_tool.get_entity_by_name(
                    plan["target_entity"], plan.get("file_hint")
                )
                if not entity:
                    return {
                        "error": f"Could not find entity: {plan['target_entity']}",
                        "plan": plan,
                    }
            else:
                entity = results[0]
                # Get full details
                entity = self.code_tool.get_entity(entity["id"])

            # Step 3: Generate new code
            context = f"File: {entity['file_path']}\nLines: {entity['start_line']}-{entity['end_line']}"
            new_code = self._generate_code_patch(task, entity, context)

            if dry_run:
                return {
                    "dry_run": True,
                    "plan": plan,
                    "entity": {
                        "file_path": entity["file_path"],
                        "name": entity["name"],
                        "entity_type": entity["entity_type"],
                        "start_line": entity["start_line"],
                        "end_line": entity["end_line"],
                    },
                    "old_snippet": entity["code_snippet"],
                    "new_snippet": new_code,
                    "diff": "(dry run - no changes made)",
                }

            # Step 4: Apply patch
            diff = self._apply_patch(
                entity["file_path"], new_code, entity["start_line"], entity["end_line"]
            )

            # Step 5: Re-index the file
            from indexer import CodeIndexer

            indexer = CodeIndexer(self.db_path)
            indexer._reindex_file(entity["file_path"])
            indexer.close()

            return {
                "dry_run": False,
                "plan": plan,
                "entity": {
                    "file_path": entity["file_path"],
                    "name": entity["name"],
                    "entity_type": entity["entity_type"],
                    "start_line": entity["start_line"],
                    "end_line": entity["end_line"],
                },
                "diff": diff,
                "new_snippet": new_code,
            }

        except Exception as e:
            import traceback

            return {"error": str(e), "traceback": traceback.format_exc(), "task": task}

    def close(self):
        self.code_tool.close()

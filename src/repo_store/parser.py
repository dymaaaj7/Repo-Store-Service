import tree_sitter_python
from tree_sitter import Language, Node, Parser

from .models import CodeEntity, EntityKind

_PY_LANGUAGE = Language(tree_sitter_python.language())


def _text(node: Node | None) -> str:
    if node is None or node.text is None:
        return ""
    return node.text.decode("utf-8", errors="replace")


def _docstring(body: Node | None) -> str | None:
    """Return the docstring of a function or class body, if any."""
    if body is None:
        return None
    for child in body.named_children:
        if child.type == "comment":
            continue
        if child.type != "expression_statement":
            return None
        string = child.named_children[0] if child.named_children else None
        if string is None or string.type != "string":
            return None
        content = "".join(
            _text(part)
            for part in string.named_children
            if part.type == "string_content"
        )
        return _dedent_docstring(content)
    return None


def _is_compound(node: Node) -> bool:
    """Whether ``node`` is a block or compound statement that may nest defs."""
    if node.type in ("block", "expression_statement"):
        return node.type == "block"
    return node.type.endswith(("_statement", "_clause"))


def _dedent_docstring(text: str) -> str:
    """Clean docstring indentation, like ``inspect.cleandoc``."""
    lines = text.expandtabs().splitlines()
    if not lines:
        return ""
    indents = [len(line) - len(line.lstrip()) for line in lines[1:] if line.strip()]
    margin = min(indents, default=0)
    cleaned = [lines[0].strip()] + [line[margin:] for line in lines[1:]]
    return "\n".join(cleaned).strip()


class PythonParser:
    """Extracts functions, methods and classes from Python source code.

    Uses tree-sitter, so it works on code that would not import and is
    tolerant of syntax errors elsewhere in the file.
    """

    def __init__(self) -> None:
        """Initialize the parser."""
        self._parser = Parser(_PY_LANGUAGE)

    def parse(self, source: bytes, file_path: str) -> list[CodeEntity]:
        """Parse ``source`` and return every function, method and class.

        Nested definitions are returned as separate entities, with the
        enclosing names in ``qualified_name``.
        """
        tree = self._parser.parse(source)
        entities: list[CodeEntity] = []
        self._visit(tree.root_node, source, file_path, [], None, entities)
        return entities

    def _visit(
        self,
        node: Node,
        source: bytes,
        file_path: str,
        scope: list[str],
        parent_kind: EntityKind | None,
        out: list[CodeEntity],
    ) -> None:
        for child in node.named_children:
            definition, decorators = child, []
            if child.type == "decorated_definition":
                inner = child.child_by_field_name("definition")
                if inner is None:
                    continue
                definition = inner
                decorators = [
                    _text(d).removeprefix("@").strip()
                    for d in child.named_children
                    if d.type == "decorator"
                ]

            if definition.type not in (
                "function_definition",
                "class_definition",
            ):
                # Recurse into compound statements such as ``if``/``try`` so
                # that conditionally defined functions are found too.
                if _is_compound(definition):
                    self._visit(
                        definition,
                        source,
                        file_path,
                        scope,
                        parent_kind,
                        out,
                    )
                continue

            entity = self._make_entity(
                outer=child,
                definition=definition,
                decorators=decorators,
                source=source,
                file_path=file_path,
                scope=scope,
                parent_kind=parent_kind,
            )
            out.append(entity)
            body = definition.child_by_field_name("body")
            if body is not None:
                self._visit(
                    body,
                    source,
                    file_path,
                    [*scope, entity.name],
                    entity.kind,
                    out,
                )

    def _make_entity(
        self,
        *,
        outer: Node,
        definition: Node,
        decorators: list[str],
        source: bytes,
        file_path: str,
        scope: list[str],
        parent_kind: EntityKind | None,
    ) -> CodeEntity:
        name = _text(definition.child_by_field_name("name")) or "<anonymous>"
        if definition.type == "class_definition":
            kind = EntityKind.CLASS
        elif parent_kind == EntityKind.CLASS:
            kind = EntityKind.METHOD
        else:
            kind = EntityKind.FUNCTION

        body = definition.child_by_field_name("body")
        sig_end = body.start_byte if body is not None else definition.end_byte
        signature = (
            source[definition.start_byte : sig_end]
            .decode("utf-8", errors="replace")
            .strip()
            .removesuffix(":")
            .strip()
        )
        code = source[outer.start_byte : outer.end_byte].decode(
            "utf-8",
            errors="replace",
        )
        return CodeEntity(
            file_path=file_path,
            kind=kind,
            name=name,
            qualified_name=".".join([*scope, name]),
            signature=" ".join(signature.split()),
            docstring=_docstring(body),
            decorators=decorators,
            start_line=outer.start_point[0] + 1,
            end_line=outer.end_point[0] + 1,
            code=code,
        )

"""Reusable Tree-sitter extraction and Relate storage for the CodeGraph POC.

The current extractor handles top-level Python classes and functions, local
inheritance, and class names used in annotated function parameters.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import relate
import tree_sitter_python
from tree_sitter import Language, Parser


LABEL_FOR_KIND = {"class": "Class", "function": "Function"}
ALLOWED_RELATIONSHIPS = {"INHERITS_FROM", "PARAMETER_TYPE"}


def node_text(source_bytes: bytes, node: Any) -> str:
    """Return the exact source text covered by a Tree-sitter node."""
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8")


def descendants(node: Any) -> Iterator[Any]:
    """Yield a node and all of its named descendants, depth first."""
    if node is None:
        return
    yield node
    for child in node.named_children:
        yield from descendants(child)


def parse_python_source(
    source_bytes: bytes,
    file_path: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Extract top-level symbols and simple relationships from Python bytes.

    ``file_path`` should be repository-relative when the result will be stored
    in a repository-wide graph. Symbol IDs include it to avoid collisions
    between same-named symbols in different files.
    """
    language = Language(tree_sitter_python.language())
    parser = Parser(language)
    tree = parser.parse(source_bytes)
    if tree.root_node.has_error:
        raise SyntaxError(f"Tree-sitter found a syntax error in {file_path}")

    symbols: list[dict[str, Any]] = []
    symbol_ids: dict[tuple[str, str], str] = {}

    for declaration in tree.root_node.named_children:
        if declaration.type not in {"class_definition", "function_definition"}:
            continue

        name_node = declaration.child_by_field_name("name")
        if name_node is None:
            continue

        name = node_text(source_bytes, name_node)
        kind = "class" if declaration.type == "class_definition" else "function"
        symbol_id = f"{file_path}::{kind}:{name}"
        symbol_ids[(kind, name)] = symbol_id
        symbols.append(
            {
                "id": symbol_id,
                "name": name,
                "kind": kind,
                "file": file_path,
                "start_line": declaration.start_point.row + 1,
                "end_line": declaration.end_point.row + 1,
            }
        )

    class_ids = {
        symbol["name"]: symbol["id"]
        for symbol in symbols
        if symbol["kind"] == "class"
    }
    relationships: list[dict[str, str]] = []

    for declaration in tree.root_node.named_children:
        name_node = declaration.child_by_field_name("name")
        if name_node is None:
            continue
        owner_name = node_text(source_bytes, name_node)

        if declaration.type == "class_definition":
            bases = declaration.child_by_field_name("superclasses")
            for candidate in descendants(bases):
                if candidate.type != "identifier":
                    continue
                base_name = node_text(source_bytes, candidate)
                if base_name in class_ids:
                    relationships.append(
                        {
                            "source_id": symbol_ids[("class", owner_name)],
                            "target_id": class_ids[base_name],
                            "type": "INHERITS_FROM",
                        }
                    )

        elif declaration.type == "function_definition":
            parameters = declaration.child_by_field_name("parameters")
            referenced_types: set[str] = set()
            for parameter in descendants(parameters):
                if parameter.type not in {"typed_parameter", "typed_default_parameter"}:
                    continue
                annotation = parameter.child_by_field_name("type")
                for candidate in descendants(annotation):
                    if candidate.type != "identifier":
                        continue
                    type_name = node_text(source_bytes, candidate)
                    if type_name in class_ids:
                        referenced_types.add(type_name)

            for type_name in sorted(referenced_types):
                relationships.append(
                    {
                        "source_id": symbol_ids[("function", owner_name)],
                        "target_id": class_ids[type_name],
                        "type": "PARAMETER_TYPE",
                    }
                )

    return symbols, relationships


def parse_python_file(
    source_path: str | Path,
    repo_root: str | Path | None = None) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Read and parse a Python file, using a repository-relative file path."""
    path = Path(source_path).resolve()
    if repo_root is None:
        file_path = path.name
    else:
        file_path = path.relative_to(Path(repo_root).resolve()).as_posix()
    return parse_python_source(path.read_bytes(), file_path)


def write_graph(
    symbols: list[dict[str, Any]],
    relationships: list[dict[str, str]],
    database_path: str | Path) -> None:
    """Replace the contents of a POC Relate database with these records."""
    database = Path(database_path)
    database.parent.mkdir(parents=True, exist_ok=True)

    with relate.connect(str(database)) as conn:
        conn.autocommit = False
        conn.execute("MATCH (n) DETACH DELETE n").consume()

        for symbol in symbols:
            label = LABEL_FOR_KIND[symbol["kind"]]
            query = (
                f"CREATE (n:Symbol:{label} {{"
                "id: $id, name: $name, kind: $kind, file: $file, "
                "start_line: $start_line, end_line: $end_line"
                "})"
            )
            conn.execute(query, symbol).consume()

        for relationship in relationships:
            rel_type = relationship["type"]
            if rel_type not in ALLOWED_RELATIONSHIPS:
                raise ValueError(f"Unexpected relationship type: {rel_type}")
            query = (
                "MATCH (source:Symbol {id: $source_id}), "
                "(target:Symbol {id: $target_id}) "
                f"CREATE (source)-[:{rel_type}]->(target)"
            )
            conn.execute(query, relationship).consume()

        conn.commit()


def index_python_file(
    source_path: str | Path,
    database_path: str | Path,
    repo_root: str | Path | None = None) -> dict[str, Any]:
    """Parse one Python file, write its graph, and return parsed records."""
    symbols, relationships = parse_python_file(source_path, repo_root=repo_root)
    write_graph(symbols, relationships, database_path)
    return {"symbols": symbols, "relationships": relationships}

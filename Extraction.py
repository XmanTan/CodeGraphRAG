"""Reusable Tree-sitter extraction and Relate storage for the CodeGraph POC.

The extractor handles top-level classes/functions, inheritance, annotated
parameter and field types, and direct function calls across scanned files.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable, Iterator

import relate
import tree_sitter_python
from tree_sitter import Language, Parser


LABEL_FOR_KIND = {"class": "Class", "function": "Function"}
ALLOWED_RELATIONSHIPS = {"INHERITS_FROM", "PARAMETER_TYPE", "FIELD_TYPE", "CALLS"}
DEFAULT_EXCLUDED_DIRECTORIES = {
    ".git",
    ".hg",
    ".svn",
    ".codegraph",
    ".mypy_cache",
    ".pytest_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "dist",
    "env",
    "node_modules",
    "venv",
}


def node_text(source_bytes: bytes, node: Any) -> str:
    """Return the exact source text covered by a Tree-sitter node."""
    # Byte offsets keep the slice correct even when earlier text contains Unicode.
    return source_bytes[node.start_byte : node.end_byte].decode("utf-8")


def descendants(node: Any) -> Iterator[Any]:
    """Yield a node and all of its named descendants, depth first."""
    # Named children preserve code-bearing nodes while skipping punctuation.
    if node is None:
        return
    yield node
    for child in node.named_children:
        yield from descendants(child)


def _comments_in_body(source_bytes: bytes, body: Any, max_chars: int = 1000) -> str:
    """Collect comments inside a symbol body as a compact searchable field."""
    # Bound stored text so long comment blocks do not overwhelm retrieval.
    if body is None:
        return ""
    comments = [
        node_text(source_bytes, candidate).lstrip("# ").strip()
        for candidate in descendants(body)
        if candidate.type == "comment"
    ]
    normalized = " ".join(" ".join(comments).split())
    if len(normalized) > max_chars:
        return normalized[: max_chars - 3].rstrip() + "..."
    return normalized


def _unwrap_definition(node: Any) -> Any | None:
    """Return a class/function definition, including decorated definitions."""
    # Decorators wrap declarations in another node, so unwrap before reading fields.
    if node.type in {"class_definition", "function_definition"}:
        return node
    if node.type == "decorated_definition":
        return next(
            (
                child
                for child in node.named_children
                if child.type in {"class_definition", "function_definition"}
            ),
            None,
        )
    return None


def parse_python_source(
    source_bytes: bytes,
    file_path: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Extract top-level symbols and simple relationships from Python bytes.

    ``file_path`` should be repository-relative when the result will be stored
    in a repository-wide graph. Symbol IDs include it to avoid collisions
    between same-named symbols in different files.
    """
    # Build IDs first so relationship extraction can refer to known local classes.
    language = Language(tree_sitter_python.language())
    parser = Parser(language)
    tree = parser.parse(source_bytes)
    if tree.root_node.has_error:
        raise SyntaxError(f"Tree-sitter found a syntax error in {file_path}")

    symbols: list[dict[str, Any]] = []
    symbol_ids: dict[tuple[str, str], str] = {}

    for outer_declaration in tree.root_node.named_children:
        declaration = _unwrap_definition(outer_declaration)
        if declaration is None:
            continue

        name_node = declaration.child_by_field_name("name")
        if name_node is None:
            continue

        name = node_text(source_bytes, name_node)
        kind = "class" if declaration.type == "class_definition" else "function"
        symbol_id = f"{file_path}::{kind}:{name}"
        symbol_ids[(kind, name)] = symbol_id
        body = declaration.child_by_field_name("body")
        symbols.append(
            {
                "id": symbol_id,
                "name": name,
                "kind": kind,
                "file": file_path,
                "comments": _comments_in_body(source_bytes, body),
                "start_line": outer_declaration.start_point.row + 1,
                "end_line": outer_declaration.end_point.row + 1,
            }
        )

    class_ids = {
        symbol["name"]: symbol["id"]
        for symbol in symbols
        if symbol["kind"] == "class"
    }
    relationships: list[dict[str, str]] = []

    for outer_declaration in tree.root_node.named_children:
        declaration = _unwrap_definition(outer_declaration)
        if declaration is None:
            continue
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

            referenced_field_types: set[str] = set()
            body = declaration.child_by_field_name("body")
            for candidate in (body.named_children if body is not None else []):
                if candidate.type != "assignment":
                    continue
                annotation = candidate.child_by_field_name("type")
                for type_node in descendants(annotation):
                    if type_node.type != "identifier":
                        continue
                    type_name = node_text(source_bytes, type_node)
                    if type_name in class_ids:
                        referenced_field_types.add(type_name)

            for type_name in sorted(referenced_field_types):
                relationships.append(
                    {
                        "source_id": symbol_ids[("class", owner_name)],
                        "target_id": class_ids[type_name],
                        "type": "FIELD_TYPE",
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
    # Relative paths make symbol IDs stable when the repository moves.
    path = Path(source_path).resolve()
    if repo_root is None:
        file_path = path.name
    else:
        file_path = path.relative_to(Path(repo_root).resolve()).as_posix()
    return parse_python_source(path.read_bytes(), file_path)


def _function_call_references(
    source_bytes: bytes,
    file_path: str,
) -> list[tuple[str, str]]:
    """Return (caller ID, directly called function name) pairs."""
    # Keep only direct calls because attribute calls need scope-aware resolution.
    language = Language(tree_sitter_python.language())
    parser = Parser(language)
    tree = parser.parse(source_bytes)
    references: list[tuple[str, str]] = []

    for outer_declaration in tree.root_node.named_children:
        declaration = _unwrap_definition(outer_declaration)
        if declaration is None or declaration.type != "function_definition":
            continue
        name_node = declaration.child_by_field_name("name")
        if name_node is None:
            continue
        caller_id = f"{file_path}::function:{node_text(source_bytes, name_node)}"

        for candidate in descendants(declaration):
            if candidate.type != "call":
                continue
            function_node = candidate.child_by_field_name("function")
            # Resolve direct calls such as read_graph(...). Attribute calls
            # are skipped because they may refer to methods or external code.
            if function_node is None or function_node.type != "identifier":
                continue
            references.append((caller_id, node_text(source_bytes, function_node)))

    return references


def parse_python_repository(
    source_paths: Iterable[str | Path],
    repo_root: str | Path,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Parse files together and resolve direct function calls across them.

    Calls are linked only when their target name identifies a single function
    in the scanned repository, avoiding guesses for ambiguous names.
    """
    # Resolve calls after collecting all files so scan order cannot affect links.
    root = Path(repo_root).resolve()
    symbols: list[dict[str, Any]] = []
    relationships: list[dict[str, str]] = []
    call_references: list[tuple[str, str]] = []

    for source_path in source_paths:
        path = Path(source_path).resolve()
        file_path = path.relative_to(root).as_posix()
        source_bytes = path.read_bytes()
        file_symbols, file_relationships = parse_python_source(source_bytes, file_path)
        symbols.extend(file_symbols)
        relationships.extend(file_relationships)
        call_references.extend(_function_call_references(source_bytes, file_path))

    function_ids_by_name: dict[str, list[str]] = {}
    for symbol in symbols:
        if symbol["kind"] == "function":
            function_ids_by_name.setdefault(symbol["name"], []).append(symbol["id"])

    known_relationships = {
        (edge["source_id"], edge["target_id"], edge["type"])
        for edge in relationships
    }
    for caller_id, called_name in call_references:
        candidates = function_ids_by_name.get(called_name, [])
        if len(candidates) != 1:
            continue
        edge_key = (caller_id, candidates[0], "CALLS")
        if edge_key not in known_relationships:
            relationships.append(
                {
                    "source_id": caller_id,
                    "target_id": candidates[0],
                    "type": "CALLS",
                }
            )
            known_relationships.add(edge_key)

    return symbols, relationships


def write_graph(
    symbols: list[dict[str, Any]],
    relationships: list[dict[str, str]],
    database_path: str | Path) -> None:
    """Replace the contents of a POC Relate database with these records."""
    # Create all nodes before edges so each relationship endpoint is available.
    database = Path(database_path)
    database.parent.mkdir(parents=True, exist_ok=True)

    with relate.connect(str(database)) as conn:
        conn.autocommit = False
        conn.execute("MATCH (n) DETACH DELETE n").consume()

        for symbol in symbols:
            label = LABEL_FOR_KIND[symbol["kind"]]
            query = (
                f"CREATE (n:Symbol:{label} {{"
                "id: $id, name: $name, kind: $kind, file: $file, comments: $comments, "
                "start_line: $start_line, end_line: $end_line"
                "})"
            )
            graph_symbol = {
                **symbol,
                "comments": symbol.get("comments", ""),
            }
            conn.execute(query, graph_symbol).consume()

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


def discover_python_files(
    repo_root: str | Path,
    exclude_dirs: Iterable[str] = DEFAULT_EXCLUDED_DIRECTORIES,
) -> list[Path]:
    """Return Python files below a repository, skipping generated/vendor folders."""
    root = Path(repo_root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root is not a directory: {root}")

    # Prune excluded folders before os.walk descends into generated or vendored code.
    excluded = {name.casefold() for name in exclude_dirs}
    python_files: list[Path] = []
    for current_dir, child_dirs, filenames in os.walk(root, followlinks=False):
        child_dirs[:] = sorted(
            name for name in child_dirs if name.casefold() not in excluded
        )
        for filename in filenames:
            if filename.casefold().endswith(".py"):
                python_files.append(Path(current_dir) / filename)

    return sorted(path.resolve() for path in python_files)


def index_python_repository(
    repo_root: str | Path,
    database_path: str | Path | None = None,
    exclude_dirs: Iterable[str] = DEFAULT_EXCLUDED_DIRECTORIES,
) -> dict[str, Any]:
    """Discover, parse, and index a Python repository in its own Relate database."""
    root = Path(repo_root).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root is not a directory: {root}")

    source_paths = discover_python_files(root, exclude_dirs=exclude_dirs)
    if not source_paths:
        raise ValueError(f"No Python files found under repository root: {root}")

    # Resolve repository-wide relationships before replacing this project's graph.
    symbols, relationships = parse_python_repository(source_paths, repo_root=root)
    destination = (
        Path(database_path).expanduser().resolve()
        if database_path is not None
        else root / ".codegraph" / "graph.rl"
    )
    write_graph(symbols, relationships, destination)
    return {
        "repo_root": str(root),
        "database_path": str(destination),
        "file_count": len(source_paths),
        "symbol_count": len(symbols),
        "relationship_count": len(relationships),
        "comment_count": sum(bool(symbol.get("comments")) for symbol in symbols),
    }


def index_python_file(
    source_path: str | Path,
    database_path: str | Path,
    repo_root: str | Path | None = None) -> dict[str, Any]:
    """Parse one Python file, write its graph, and return parsed records."""
    # Route single-file indexing through the repository parser for consistent IDs.
    resolved_path = Path(source_path).resolve()
    effective_root = Path(repo_root).resolve() if repo_root is not None else resolved_path.parent
    symbols, relationships = parse_python_repository([resolved_path], repo_root=effective_root)
    write_graph(symbols, relationships, database_path)
    return {"symbols": symbols, "relationships": relationships}

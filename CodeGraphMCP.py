"""Local MCP tools for searching and inspecting a CodeGraph index.

The MCP host launches this file as a local stdio subprocess. By default, the
process indexes the configured repository into ``.codegraph/graph.rl`` the
first time it runs. The Relate database and source files remain local.
"""

from __future__ import annotations

import argparse
import logging
import os
from pathlib import Path
import sys
from threading import RLock
from typing import Any

from Extraction import index_python_repository
from RelateQueries import (
    impact_analysis as query_impact_analysis,
    inspect_symbol as query_inspect_symbol,
    retrieve_context,
)

try:
    from mcp.server import MCPServer
except ImportError as error:  # Keep the indexing command usable without MCP installed.
    MCPServer = None  # type: ignore[assignment,misc]
    MCP_IMPORT_ERROR: ImportError | None = error
else:
    MCP_IMPORT_ERROR = None


REPO_ROOT = Path(os.environ.get("CODEGRAPH_REPO_ROOT", Path.cwd())).expanduser().resolve()
_ENV_DATABASE = os.environ.get("CODEGRAPH_DATABASE")
DATABASE_PATH = (
    Path(_ENV_DATABASE).expanduser().resolve()
    if _ENV_DATABASE
    else REPO_ROOT / ".codegraph" / "graph.rl"
)
_INDEX_LOCK = RLock()


def _require_database() -> None:
    """Raise a useful error when the configured repository has not been indexed."""
    # Avoid returning empty search results when setup or indexing was skipped.
    if not DATABASE_PATH.is_file():
        raise ValueError(
            f"CodeGraph index not found at {DATABASE_PATH}. "
            "Run CodeGraphMCP.py with --index-only or call refresh_index."
        )


def _source_for_symbol(symbol: dict[str, Any]) -> dict[str, Any]:
    """Read a symbol's source lines while keeping the path inside the repository."""
    # Resolve stored relative paths and reject any path that escapes this project.
    source_path = (REPO_ROOT / str(symbol["file"])).resolve()
    if not source_path.is_relative_to(REPO_ROOT):
        raise ValueError(f"Symbol source path escapes repository root: {symbol['file']}")

    if not source_path.is_file():
        return {"source": "", "source_available": False}

    lines = source_path.read_text(encoding="utf-8").splitlines()
    start = max(1, int(symbol["start_line"]))
    end = min(len(lines), int(symbol["end_line"]))
    source = "\n".join(lines[start - 1 : end])
    return {"source": source, "source_available": bool(source)}


def search_code(
    query: str,
    token_budget: int = 4000,
    use_embeddings: bool = True,
    use_comments: bool = True,
    graph_hops: int = 2,
    max_seed_nodes: int = 5,
    exclude_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Retrieve ranked code, optionally skipping sections already in context.

    To continue a search, repeat the same query and options and pass the IDs
    from prior ``selected`` entries in ``exclude_ids``. The result then starts
    with the highest-ranked section not already returned.
    """
    # Reuse the same scoring and budget logic as the graph viewer.
    with _INDEX_LOCK:
        try:
            _require_database()
            return retrieve_context(
                DATABASE_PATH,
                REPO_ROOT,
                query,
                token_budget=token_budget,
                graph_hops=graph_hops,
                max_seed_nodes=max_seed_nodes,
                embedding_model="glove-wiki-gigaword-100" if use_embeddings else None,
                use_comments=use_comments,
                exclude_ids=set(exclude_ids or []),
            )
        except Exception:
            # Keep the MCP error behavior, but emit the underlying traceback to stderr.
            logging.exception("search_code failed")
            raise


def inspect_symbol(symbol_name_or_id: str) -> dict[str, Any]:
    """Return matching symbol source, comments, direct dependencies, and dependents."""
    # Enrich every matching graph node with source, including duplicate names.
    with _INDEX_LOCK:
        _require_database()
        matches = query_inspect_symbol(DATABASE_PATH, symbol_name_or_id)
        inspected = []
        for match in matches:
            symbol = match["symbol"]
            inspected.append(
                {
                    **match,
                    **_source_for_symbol(symbol),
                }
            )
        return {"matches": inspected}


def analyze_impact(symbol_name_or_id: str, max_depth: int = 3) -> dict[str, Any]:
    """List direct and transitive dependents that may be affected by a change."""
    # The query follows incoming edges from the changed symbol to its dependents.
    with _INDEX_LOCK:
        _require_database()
        impacts = query_impact_analysis(
            DATABASE_PATH,
            symbol_name_or_id,
            max_depth=max_depth,
        )
        return {
            "changed_symbol": symbol_name_or_id,
            "max_depth": max_depth,
            "impacts": impacts,
        }


def refresh_index() -> dict[str, Any]:
    """Rebuild this repository's local Relate graph from its Python files."""
    # Rebuild only the local graph; indexed source files are never modified.
    with _INDEX_LOCK:
        return index_python_repository(REPO_ROOT, database_path=DATABASE_PATH)


mcp = None
if MCPServer is not None:
    mcp = MCPServer(
        "CodeGraph",
        instructions=(
            "Use search_code to retrieve task-relevant code before answering "
            "repository questions or proposing edits. If its context is not "
            "enough, call search_code again with the same query and options, "
            "passing all IDs already in the accumulated context in exclude_ids; "
            "append the new context and continue as needed. Use inspect_symbol to see "
            "one symbol and its direct relationships. Use analyze_impact before "
            "changing a symbol to find known dependents. Call refresh_index after "
            "source files change if search results may be stale. If search_code "
            "times out, retry it once; if that retry also fails, report the error "
            "and stop rather than repeating the same call."
        ),
    )
    mcp.tool()(search_code)
    mcp.tool()(inspect_symbol)
    mcp.tool()(analyze_impact)
    mcp.tool()(refresh_index)


def _database_path_for(repo_root: Path, configured_path: Path | None) -> Path:
    """Resolve a user-supplied index path relative to the selected repository."""
    # Keep relative database overrides anchored to the project being indexed.
    if configured_path is None:
        return repo_root / ".codegraph" / "graph.rl"
    expanded = configured_path.expanduser()
    return (expanded if expanded.is_absolute() else repo_root / expanded).resolve()


def main() -> None:
    """Configure one repository, optionally index it, and serve local MCP tools."""
    global DATABASE_PATH, REPO_ROOT

    parser = argparse.ArgumentParser(description="Run local CodeGraph MCP tools")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository to index and search (defaults to CODEGRAPH_REPO_ROOT or cwd)",
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(_ENV_DATABASE).expanduser() if _ENV_DATABASE else None,
        help="Relate database path (defaults to <repo-root>/.codegraph/graph.rl)",
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Build the index and exit without starting the MCP server",
    )
    parser.add_argument(
        "--no-auto-index",
        action="store_true",
        help="Do not automatically build a missing index when starting the server",
    )
    args = parser.parse_args()

    # Bind this server process to one repository so agent queries stay project-scoped.
    REPO_ROOT = args.repo_root.expanduser().resolve()
    if not REPO_ROOT.is_dir():
        parser.error(f"Repository root is not a directory: {REPO_ROOT}")
    DATABASE_PATH = _database_path_for(REPO_ROOT, args.database)

    if not args.index_only and (MCPServer is None or mcp is None):
        raise SystemExit(
            "The MCP Python SDK is required to serve agent tools. "
            "Install it in this environment with: python -m pip install 'mcp[cli]'"
        ) from MCP_IMPORT_ERROR

    if args.index_only or (not DATABASE_PATH.is_file() and not args.no_auto_index):
        try:
            result = refresh_index()
        except (OSError, SyntaxError, UnicodeError, ValueError) as error:
            parser.error(f"Could not index repository: {error}")
        logging.basicConfig(stream=sys.stderr, level=logging.INFO)
        logging.info(
            "Indexed %s: %s Python files, %s symbols, %s relationships",
            result["repo_root"],
            result["file_count"],
            result["symbol_count"],
            result["relationship_count"],
        )
        if args.index_only:
            return

    if not DATABASE_PATH.is_file():
        parser.error(
            f"CodeGraph index not found at {DATABASE_PATH}; run with --index-only "
            "or remove --no-auto-index."
        )

    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()

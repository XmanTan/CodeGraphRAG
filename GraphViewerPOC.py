"""Local FastAPI + Cytoscape.js viewer for a CodeGraph Relate database.

Run from the project root in the ``neo4j`` conda environment:

    python GraphViewerPOC.py

By default, the viewer reads ``codegraph_poc/shape_graph.rl`` and serves the
project root as the source repository. Override either path with:

    python GraphViewerPOC.py --database path/to/graph.rl --repo-root path/to/repo
"""

from __future__ import annotations

import argparse
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from Extraction import parse_python_repository, write_graph
from RelateQueries import read_graph, retrieve_context


PROJECT_ROOT = Path(__file__).resolve().parent
DATABASE_PATH = PROJECT_ROOT / "codegraph_poc" / "shape_graph.rl"
REPO_ROOT = PROJECT_ROOT


class PromptScoreRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    token_budget: int = Field(default=500, ge=1, le=50000)
    use_embeddings: bool = True
    use_comments: bool = True


class PythonFileInput(BaseModel):
    name: str
    content: str


class ScanRequest(BaseModel):
    files: list[PythonFileInput]


app = FastAPI(title="CodeGraph Relate Viewer")


def _safe_python_relative_path(name: str) -> Path:
    """Validate a browser-supplied relative Python filename."""
    # Reject path traversal so uploads stay inside the isolated repository root.
    normalized = name.replace("\\", "/")
    relative = PurePosixPath(normalized)
    if (
        not normalized
        or relative.is_absolute()
        or any(part in {".", ".."} or ":" in part for part in relative.parts)
        or relative.suffix.casefold() != ".py"
    ):
        raise ValueError(f"Invalid Python file path: {name!r}")
    return Path(*relative.parts)


@app.get("/", response_class=HTMLResponse)
def graph_viewer() -> str:
    """Serve the small single-page Cytoscape graph viewer."""
    # Read the page from disk so UI changes do not need to be embedded in Python.
    if not HTML_PAGE_PATH.is_file():
        raise HTTPException(status_code=500, detail=f"Viewer page not found: {HTML_PAGE_PATH}")
    return HTML_PAGE_PATH.read_text(encoding="utf-8")


@app.get("/api/graph")
def graph_data() -> dict[str, Any]:
    """Return the Relate graph as Cytoscape nodes and edges."""
    # Convert Relate records into the data shape Cytoscape expects.
    if not DATABASE_PATH.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Relate database not found: {DATABASE_PATH}",
        )

    try:
        graph = read_graph(DATABASE_PATH)
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Could not read Relate graph: {error}") from error

    nodes = [
        {
            "data": {
                "id": str(node["id"]),
                "label": str(node["name"]),
                "name": str(node["name"]),
                "kind": str(node["kind"]),
                "file": str(node["file"]),
                "comments": str(node.get("comments") or ""),
                "start_line": node["start_line"],
                "end_line": node["end_line"],
            }
        }
        for node in graph["nodes"]
    ]
    edges = [
        {
            "data": {
                "id": f"edge:{index}",
                "source": str(edge["source_id"]),
                "target": str(edge["target_id"]),
                "relationship": str(edge["relationship"]),
            }
        }
        for index, edge in enumerate(graph["edges"])
    ]

    return {
        "elements": {"nodes": nodes, "edges": edges},
        "overview": {
            "node_count": len(nodes),
            "edge_count": len(edges),
            "class_count": sum(node["data"]["kind"] == "class" for node in nodes),
            "function_count": sum(node["data"]["kind"] == "function" for node in nodes),
            "comment_count": sum(bool(node["data"]["comments"]) for node in nodes),
            "relationship_types": sorted(
                {edge["data"]["relationship"] for edge in edges}
            ),
        },
    }


@app.post("/api/retrieve")
def score_prompt(request: PromptScoreRequest) -> dict[str, Any]:
    """Run graph-guided retrieval and return selected symbols with scores."""
    # Keep retrieval settings in the request/API layer and return viewer-ready results.
    if not DATABASE_PATH.is_file():
        raise HTTPException(status_code=404, detail=f"Relate database not found: {DATABASE_PATH}")
    if not request.prompt.strip():
        raise HTTPException(status_code=422, detail="Prompt cannot be blank")

    try:
        result = retrieve_context(
            DATABASE_PATH,
            REPO_ROOT,
            request.prompt,
            token_budget=request.token_budget,
            graph_hops=2,
            max_seed_nodes=5,
            embedding_model="glove-wiki-gigaword-100" if request.use_embeddings else None,
            use_comments=request.use_comments,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {error}") from error

    return {
        "task": result["task"],
        "tokens_used": result["tokens_used"],
        "token_budget": result["token_budget"],
        "selected": result["selected"],
    }


@app.post("/api/scan")
def scan_python_files(request: ScanRequest) -> dict[str, Any]:
    """Parse uploaded Python files and replace the active graph."""
    # Store each upload in its own directory so its source stays paired with its graph.
    global DATABASE_PATH, REPO_ROOT

    if not request.files:
        raise HTTPException(status_code=422, detail="Upload at least one Python file")
    if len(request.files) > 100:
        raise HTTPException(status_code=413, detail="Upload no more than 100 Python files at a time")

    total_bytes = sum(len(item.content.encode("utf-8")) for item in request.files)
    if total_bytes > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Combined upload size must be 10 MB or less")

    upload_id = uuid4().hex
    upload_root = PROJECT_ROOT / "codegraph_poc" / "uploads" / upload_id
    repo_root = upload_root / "repo"
    database_path = upload_root / "graph.rl"
    repo_root.mkdir(parents=True, exist_ok=True)

    source_paths = []
    seen_paths: set[str] = set()
    try:
        for item in request.files:
            relative_path = _safe_python_relative_path(item.name)
            relative_key = relative_path.as_posix().casefold()
            if relative_key in seen_paths:
                raise ValueError(f"Duplicate filename in upload: {item.name!r}")
            seen_paths.add(relative_key)

            source_path = repo_root / relative_path
            source_path.parent.mkdir(parents=True, exist_ok=True)
            source_path.write_text(item.content, encoding="utf-8")
            source_paths.append(source_path)

        symbols, relationships = parse_python_repository(source_paths, repo_root=repo_root)
        write_graph(symbols, relationships, database_path)
    except (OSError, SyntaxError, UnicodeError, ValueError) as error:
        raise HTTPException(status_code=422, detail=f"Could not scan upload: {error}") from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Could not create Relate graph: {error}") from error

    DATABASE_PATH = database_path
    REPO_ROOT = repo_root
    return {
        "file_count": len(request.files),
        "symbol_count": len(symbols),
        "relationship_count": len(relationships),
        "comment_count": sum(bool(symbol.get("comments")) for symbol in symbols),
    }


@app.get("/api/symbol/{symbol_id:path}")
def symbol_details(symbol_id: str) -> dict[str, Any]:
    """Return a symbol's source excerpt and incoming/outgoing relationships."""
    # Resolve the node's stored relative path and guard source reads to the repo root.
    if not DATABASE_PATH.is_file():
        raise HTTPException(status_code=404, detail=f"Relate database not found: {DATABASE_PATH}")

    graph = read_graph(DATABASE_PATH)
    node = next((item for item in graph["nodes"] if item["id"] == symbol_id), None)
    if node is None:
        raise HTTPException(status_code=404, detail=f"Symbol not found: {symbol_id}")

    source_path = (REPO_ROOT / node["file"]).resolve()
    repo_root = REPO_ROOT.resolve()
    if not source_path.is_relative_to(repo_root):
        raise HTTPException(status_code=400, detail="Symbol source path escapes the repository root")

    source = ""
    source_available = source_path.is_file()
    if source_available:
        lines = source_path.read_text(encoding="utf-8").splitlines()
        source = "\n".join(lines[node["start_line"] - 1 : node["end_line"]])

    return {
        "symbol": node,
        "comments": node.get("comments") or "",
        "source": source,
        "source_available": source_available,
        "dependencies": [edge for edge in graph["edges"] if edge["source_id"] == symbol_id],
        "dependents": [edge for edge in graph["edges"] if edge["target_id"] == symbol_id],
    }


HTML_PAGE_PATH = PROJECT_ROOT / "GraphViewerPOC.html"


def main() -> None:
    # Allow the local viewer to use a chosen database, source root, host, and port.
    global DATABASE_PATH, REPO_ROOT

    parser = argparse.ArgumentParser(description="Run the local CodeGraph Relate viewer")
    parser.add_argument("--database", type=Path, default=DATABASE_PATH, help="Path to the Relate database")
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT, help="Repository root for source excerpts")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface (default: localhost only)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default: 8000)")
    args = parser.parse_args()

    DATABASE_PATH = args.database.expanduser().resolve()
    REPO_ROOT = args.repo_root.expanduser().resolve()

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

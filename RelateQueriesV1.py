"""Graph reading, inspection, impact, and context retrieval for CodeGraph."""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path
import re
from typing import Any

import relate


def read_graph(database_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Read symbol nodes and relationships from a Relate database."""
    with relate.connect(str(database_path), read_only=True) as conn:
        node_rows = conn.execute(
            "MATCH (n:Symbol) "
            "RETURN n.id AS id, n.kind AS kind, n.name AS name, n.file AS file, "
            "n.start_line AS start_line, n.end_line AS end_line "
            "ORDER BY n.kind, n.name"
        ).fetchall()
        edge_rows = conn.execute(
            "MATCH (source:Symbol)-[r]->(target:Symbol) "
            "RETURN source.id AS source_id, source.name AS source, "
            "type(r) AS relationship, target.id AS target_id, target.name AS target "
            "ORDER BY source, relationship, target"
        ).fetchall()

    return {
        "nodes": [dict(row) for row in node_rows],
        "edges": [dict(row) for row in edge_rows],
    }

def inspect_symbol(
    database_path: str | Path,
    symbol_name_or_id: str,
) -> list[dict[str, Any]]:
    """Return each matching symbol with its dependencies and dependents."""
    graph = read_graph(database_path)
    matches = [
        node
        for node in graph["nodes"]
        if node["name"] == symbol_name_or_id or node["id"] == symbol_name_or_id
    ]
    if not matches:
        raise ValueError(f"No symbol found for {symbol_name_or_id!r}")

    result = []
    for node in matches:
        result.append(
            {
                "symbol": node,
                "dependencies": [
                    edge for edge in graph["edges"] if edge["source_id"] == node["id"]
                ],
                "dependents": [
                    edge for edge in graph["edges"] if edge["target_id"] == node["id"]
                ],
            }
        )
    return result

def impact_analysis(
    database_path: str | Path,
    symbol_name_or_id: str,
    max_depth: int = 3,
) -> list[dict[str, Any]]:
    """Find symbols that depend on the selected symbol, following edges back.

    For example, a change to ``Shape`` affects ``Square`` through inheritance,
    then functions typed with ``Square`` at the next hop.
    """
    if max_depth < 1:
        raise ValueError("max_depth must be at least 1")

    graph = read_graph(database_path)
    nodes_by_id = {node["id"]: node for node in graph["nodes"]}
    roots = [
        node
        for node in graph["nodes"]
        if node["name"] == symbol_name_or_id or node["id"] == symbol_name_or_id
    ]
    if not roots:
        raise ValueError(f"No symbol found for {symbol_name_or_id!r}")

    # An edge A -> B means A depends on B, so impact travels from B back to A.
    dependents_by_target: dict[str, list[dict[str, Any]]] = {}
    for edge in graph["edges"]:
        dependents_by_target.setdefault(edge["target_id"], []).append(edge)

    impacts: dict[str, dict[str, Any]] = {}
    for root in roots:
        queue = deque([(root["id"], 0, [])])
        visited = {root["id"]}

        while queue:
            current_id, depth, path = queue.popleft()
            if depth >= max_depth:
                continue

            for edge in dependents_by_target.get(current_id, []):
                dependent_id = edge["source_id"]
                if dependent_id in visited:
                    continue
                visited.add(dependent_id)

                next_depth = depth + 1
                next_path = [*path, edge]
                candidate = {
                    "symbol": nodes_by_id[dependent_id],
                    "depth": next_depth,
                    "path": next_path,
                }
                existing = impacts.get(dependent_id)
                if existing is None or next_depth < existing["depth"]:
                    impacts[dependent_id] = candidate
                queue.append((dependent_id, next_depth, next_path))

    return sorted(impacts.values(), key=lambda item: (item["depth"], item["symbol"]["name"]))

def _terms(text: str) -> set[str]:
    """Split snake_case and camelCase text into lowercase search terms."""
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    return set(re.findall(r"[A-Za-z0-9]+", text.casefold()))

def retrieve_context(
    database_path: str | Path,
    repo_root: str | Path,
    task: str,
    token_budget: int = 500,
    encoding_name: str = "cl100k_base",
    graph_hops: int = 2,
) -> dict[str, Any]:
    """Select graph-related source snippets that fit a tiktoken budget.

    Task terms seed matching symbols. The search expands across both incoming
    and outgoing graph edges, ranks nearer and stronger lexical matches first,
    and reads the selected symbol line ranges from the repository.
    """
    if token_budget < 1:
        raise ValueError("token_budget must be at least 1")
    if graph_hops < 0:
        raise ValueError("graph_hops cannot be negative")

    try:
        import tiktoken
    except ImportError as error:
        raise RuntimeError("Context retrieval requires the installed tiktoken package") from error

    encoding = tiktoken.get_encoding(encoding_name)
    graph = read_graph(database_path)
    nodes_by_id = {node["id"]: node for node in graph["nodes"]}
    task_terms = _terms(task)
    if not task_terms:
        return {
            "task": task,
            "context": "",
            "tokens_used": 0,
            "token_budget": token_budget,
            "selected": [],
        }

    adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for edge in graph["edges"]:
        adjacency.setdefault(edge["source_id"], []).append((edge["target_id"], edge))
        adjacency.setdefault(edge["target_id"], []).append((edge["source_id"], edge))

    # A direct symbol-name match outranks a path-only match.
    seed_scores: dict[str, float] = {}
    seed_terms: dict[str, list[str]] = {}
    for node in graph["nodes"]:
        node_terms = _terms(f"{node['name']} {node['file']}")
        matched = sorted(task_terms & node_terms)
        if matched:
            exact_name_bonus = 2.0 if node["name"].casefold() in task.casefold() else 0.0
            seed_scores[node["id"]] = 10.0 * len(matched) + exact_name_bonus
            seed_terms[node["id"]] = matched

    if not seed_scores:
        return {
            "task": task,
            "context": "",
            "tokens_used": 0,
            "token_budget": token_budget,
            "selected": [],
        }

    candidate_scores = dict(seed_scores)
    candidate_depths = {symbol_id: 0 for symbol_id in seed_scores}
    candidate_reasons = {
        symbol_id: f"matched task terms: {', '.join(seed_terms[symbol_id])}"
        for symbol_id in seed_scores
    }

    for seed_id, seed_score in seed_scores.items():
        queue = deque([(seed_id, 0)])
        visited = {seed_id}
        while queue:
            current_id, depth = queue.popleft()
            if depth >= graph_hops:
                continue
            for neighbor_id, edge in adjacency.get(current_id, []):
                if neighbor_id in visited:
                    continue
                visited.add(neighbor_id)
                next_depth = depth + 1
                propagated_score = seed_score - (2.0 * next_depth)
                if propagated_score > candidate_scores.get(neighbor_id, float("-inf")):
                    candidate_scores[neighbor_id] = propagated_score
                    candidate_depths[neighbor_id] = next_depth
                    candidate_reasons[neighbor_id] = (
                        f"connected {next_depth} hop(s) via {edge['relationship']} "
                        f"from {nodes_by_id[seed_id]['name']}"
                    )
                queue.append((neighbor_id, next_depth))

    repo = Path(repo_root).resolve()
    ranked = sorted(
        candidate_scores,
        key=lambda symbol_id: (
            -candidate_scores[symbol_id],
            candidate_depths[symbol_id],
            nodes_by_id[symbol_id]["file"],
            nodes_by_id[symbol_id]["start_line"],
        ),
    )

    selected: list[dict[str, Any]] = []
    context_parts: list[str] = []
    tokens_used = 0
    for symbol_id in ranked:
        node = nodes_by_id[symbol_id]
        source_path = (repo / node["file"]).resolve()
        if not source_path.is_relative_to(repo):
            raise ValueError(f"Graph source path escapes repository root: {node['file']}")
        lines = source_path.read_text(encoding="utf-8").splitlines()
        start = max(1, int(node["start_line"]))
        end = min(len(lines), int(node["end_line"]))
        snippet = "\n".join(lines[start - 1 : end]).strip("\n")
        if not snippet:
            continue

        section = (
            f"### {node['file']}:{start}-{end} — {node['kind']} {node['name']}\n"
            f"```python\n{snippet}\n```"
        )
        section_tokens = len(encoding.encode(section))
        tentative_context = "\n\n".join([*context_parts, section])
        tentative_tokens = len(encoding.encode(tentative_context))
        if tentative_tokens > token_budget:
            continue

        context_parts.append(section)
        tokens_used = tentative_tokens
        selected.append(
            {
                "id": node["id"],
                "name": node["name"],
                "kind": node["kind"],
                "file": node["file"],
                "start_line": start,
                "end_line": end,
                "score": candidate_scores[symbol_id],
                "graph_distance": candidate_depths[symbol_id],
                "reason": candidate_reasons[symbol_id],
                "tokens": section_tokens,
            }
        )

    return {
        "task": task,
        "context": "\n\n".join(context_parts),
        "tokens_used": tokens_used,
        "token_budget": token_budget,
        "selected": selected,
    }

def _print_inspection(database_path: str, symbol: str) -> None:
    for item in inspect_symbol(database_path, symbol):
        node = item["symbol"]
        print(f"{node['kind']} {node['name']} — {node['file']}:{node['start_line']}-{node['end_line']}")
        print("  Dependencies:")
        if not item["dependencies"]:
            print("    (none)")
        for edge in item["dependencies"]:
            print(f"    -[{edge['relationship']}]-> {edge['target']}")
        print("  Dependents:")
        if not item["dependents"]:
            print("    (none)")
        for edge in item["dependents"]:
            print(f"    {edge['source']} -[{edge['relationship']}]->")

def _print_impact(database_path: str, symbol: str, max_depth: int) -> None:
    impacts = impact_analysis(database_path, symbol, max_depth=max_depth)
    if not impacts:
        print(f"No dependents found for {symbol!r} within {max_depth} hop(s).")
        return

    print(f"Potentially affected by changing {symbol!r}:")
    for item in impacts:
        node = item["symbol"]
        print(f"  {node['name']} ({node['kind']}, {node['file']}:{node['start_line']}) — {item['depth']} hop(s)")
        for edge in item["path"]:
            print(f"    {edge['source']} -[{edge['relationship']}]-> {edge['target']}")

def _print_context(
    database_path: str,
    repo_root: str,
    task: str,
    token_budget: int,
    encoding_name: str,
    graph_hops: int) -> None:
    result = retrieve_context(
        database_path,
        repo_root,
        task,
        token_budget=token_budget,
        encoding_name=encoding_name,
        graph_hops=graph_hops,
    )
    print(f"Selected {len(result['selected'])} symbol(s), {result['tokens_used']}/{token_budget} tokens.")
    for item in result["selected"]:
        print(
            f"  {item['name']} ({item['file']}:{item['start_line']}-{item['end_line']}) "
            f"score={item['score']:.1f}; {item['reason']}"
        )
    if result["context"]:
        print("\n--- Context ---\n")
        print(result["context"])
    else:
        print("No matching symbols fit the token budget.")
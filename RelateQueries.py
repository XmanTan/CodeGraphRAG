"""Graph reading, inspection, impact, and context retrieval for CodeGraph."""

from __future__ import annotations

import argparse
from collections import deque
from functools import lru_cache
from pathlib import Path
import re
from typing import Any
import tiktoken
import gensim.downloader
from gensim.parsing.preprocessing import STOPWORDS

import relate


def read_graph(database_path: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Read symbol nodes and relationships from a Relate database."""
    # Keep graph loading in one place so analysis and retrieval share a schema.
    with relate.connect(str(database_path), read_only=True) as conn:
        node_rows = conn.execute(
            "MATCH (n:Symbol) "
            "RETURN n.id AS id, n.kind AS kind, n.name AS name, n.file AS file, "
            "n.start_line AS start_line, n.end_line AS end_line, n.comments AS comments "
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
    # Preserve all matches because short names can occur in multiple files.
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
    # Follow incoming edges because those symbols depend on the changed node.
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
    """Split identifiers into words and remove common English filler words."""
    # Split camelCase and snake_case before comparing task and symbol vocabulary.
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    terms = set(re.findall(r"[A-Za-z0-9]+", text.casefold()))
    # Keep negation words because dropping them can reverse the task meaning.
    keep_stopwords = {"no", "not", "never", "none", "without"}
    return {term for term in terms if term not in STOPWORDS or term in keep_stopwords}


@lru_cache(maxsize=2)
def _load_embedding_model(model_name: str) -> Any:
    """Load and cache a pretrained Gensim word-vector model."""
    # Cache model downloads so each prompt does not reload the vector file.
    return gensim.downloader.load(model_name)


def _best_embedding_match(
    query_terms: set[str],
    candidate_terms: set[str],
    vectors: Any,
) -> tuple[float, str | None, str | None]:
    """Return the highest cosine similarity between in-vocabulary word pairs."""
    # Ignore out-of-vocabulary words rather than inventing a semantic score.
    best_similarity = 0.0
    best_query_term = None
    best_candidate_term = None
    vocabulary = vectors.key_to_index

    for query_term in query_terms:
        if query_term not in vocabulary:
            continue
        for candidate_term in candidate_terms:
            if candidate_term not in vocabulary:
                continue
            similarity = float(vectors.similarity(query_term, candidate_term))
            if similarity > best_similarity:
                best_similarity = similarity
                best_query_term = query_term
                best_candidate_term = candidate_term

    return best_similarity, best_query_term, best_candidate_term

def retrieve_context(
    database_path: str | Path,
    repo_root: str | Path,
    task: str,
    token_budget: int = 500,
    encoding_name: str = "cl100k_base",
    graph_hops: int = 2,
    max_seed_nodes: int = 5,
    embedding_model: str | None = "glove-wiki-gigaword-100",
    min_similarity: float = 0.35,
    use_comments: bool = True,
    exclude_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Score and rank graph symbol nodes for a task prompt, then retrieve source context.

    Scores combine symbol/file terms, source comments, and word embeddings.
    Top-ranked nodes seed graph-neighbor traversal, and source sections are
    added in score order until the next section would exceed the token budget.
    Symbol IDs in ``exclude_ids`` are omitted so callers can retrieve further
    sections for the same task without repeating context they already have.
    The highest-ranked available section is always included, even if it alone
    exceeds the budget.
    The default GloVe vectors are downloaded and cached on first use; pass
    ``embedding_model=None`` to use lexical matching only.
    """
    # Comments help rank candidates; packed context remains source code.
    if token_budget < 1:
        raise ValueError("token_budget must be at least 1")
    if graph_hops < 0:
        raise ValueError("graph_hops cannot be negative")
    if max_seed_nodes < 1:
        raise ValueError("max_seed_nodes must be at least 1")
    if not 0.0 <= min_similarity <= 1.0:
        raise ValueError("min_similarity must be between 0 and 1")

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

    vectors = _load_embedding_model(embedding_model) if embedding_model else None

    adjacency: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for edge in graph["edges"]:
        adjacency.setdefault(edge["source_id"], []).append((edge["target_id"], edge))
        adjacency.setdefault(edge["target_id"], []).append((edge["source_id"], edge))

    # Combine lexical overlap with a weaker semantic score for candidate seeds.
    seed_scores: dict[str, float] = {}
    seed_reasons: dict[str, str] = {}
    for node in graph["nodes"]:
        symbol_terms = _terms(f"{node['name']} {node['file']}")
        comments_terms = _terms(node.get("comments") or "") if use_comments else set()
        matched_symbol_terms = sorted(task_terms & symbol_terms)
        matched_comments_terms = sorted(task_terms & comments_terms)
        node_terms = symbol_terms | comments_terms
        matched = sorted(set(matched_symbol_terms) | set(matched_comments_terms))
        exact_name_bonus = 2.0 if node["name"].casefold() in task.casefold() else 0.0
        lexical_score = 10.0 * len(matched) + exact_name_bonus
        unmatched_task_terms = task_terms - set(matched)
        if vectors is None or not unmatched_task_terms:
            similarity, query_word, candidate_word = 0.0, None, None
        else:
            similarity, query_word, candidate_word = _best_embedding_match(
                unmatched_task_terms, node_terms, vectors
            )

        if matched or similarity >= min_similarity:
            # Keep embedding-only matches below a direct term overlap.
            semantic_score = 8.0 * similarity
            seed_scores[node["id"]] = lexical_score + semantic_score
            if matched:
                reason_parts = []
                if matched_symbol_terms:
                    reason_parts.append(f"matched symbol/file terms: {', '.join(matched_symbol_terms)}")
                if matched_comments_terms:
                    reason_parts.append(f"matched comment terms: {', '.join(matched_comments_terms)}")
                seed_reasons[node["id"]] = "; ".join(reason_parts)
                if similarity >= min_similarity and query_word and candidate_word:
                    seed_reasons[node["id"]] += (
                        f"; related words: {query_word} ~ {candidate_word} "
                        f"({similarity:.2f})"
                    )
            else:
                seed_reasons[node["id"]] = (
                    f"embedding match: {query_word} ~ {candidate_word} ({similarity:.2f})"
                )

    if not seed_scores:
        return {
            "task": task,
            "context": "",
            "tokens_used": 0,
            "token_budget": token_budget,
            "selected": [],
        }

    # Limit graph traversal to the strongest lexical/semantic starting nodes.
    ranked_seed_ids = sorted(
        seed_scores,
        key=lambda symbol_id: (
            -seed_scores[symbol_id],
            nodes_by_id[symbol_id]["file"],
            nodes_by_id[symbol_id]["start_line"],
        ),
    )
    seed_ids = ranked_seed_ids[:max_seed_nodes]
    seed_scores = {symbol_id: seed_scores[symbol_id] for symbol_id in seed_ids}
    seed_reasons = {symbol_id: seed_reasons[symbol_id] for symbol_id in seed_ids}

    candidate_scores = dict(seed_scores)
    candidate_depths = {symbol_id: 0 for symbol_id in seed_scores}
    candidate_reasons = {
        symbol_id: seed_reasons[symbol_id]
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
    # Keep the original ranking stable while allowing callers to page forward
    # by excluding sections they have already added to their context.
    excluded_ids = exclude_ids or set()
    ranked = [symbol_id for symbol_id in ranked if symbol_id not in excluded_ids]

    selected: list[dict[str, Any]] = []
    context_parts: list[str] = []
    tokens_used = 0
    prompt_prefix = f"Task: {task}\n\nRelevant code:\n"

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
        tentative_prompt = prompt_prefix + tentative_context
        tentative_tokens = len(encoding.encode(tentative_prompt))
        if tentative_tokens > token_budget and selected:
            # Preserve score order: once the next symbol no longer fits, stop.
            break

        # Always retain the highest-ranked source section, even if it is oversized.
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
    # Present both outgoing dependencies and incoming dependents for each match.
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
    # Print each affected symbol together with the relationship path from the root.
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
    graph_hops: int,
    max_seed_nodes: int = 5,
    embedding_model: str | None = "glove-wiki-gigaword-100",
    min_similarity: float = 0.35,
) -> None:
    # Show the ranked symbols first, then print the exact context chosen by the budget.
    result = retrieve_context(
        database_path,
        repo_root,
        task,
        token_budget=token_budget,
        encoding_name=encoding_name,
        graph_hops=graph_hops,
        max_seed_nodes=max_seed_nodes,
        embedding_model=embedding_model,
        min_similarity=min_similarity,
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

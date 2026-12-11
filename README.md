# CodeGraph

**Give a coding agent the code it needs, not the entire codebase.**

CodeGraph indexes a Python repository into a local Relate graph, then exposes
graph-guided code retrieval to coding agents through MCP. The agent remains the
LLM host; CodeGraph supplies relevant source and structural relationships when
the agent asks for them. The graph database and source code stay on the local
machine.

## Why CodeGraph

File-based retrieval often gives an agent whole files that contain unrelated
code. CodeGraph ranks symbols using prompt terms, comments, and optional
pretrained word embeddings, then expands from strong matches through graph
relationships. It adds source sections in score order under a token budget,
always retaining the highest-ranked section. If that section alone exceeds
the budget, the returned token count reports the overage.

The project combines:

- **Structural code indexing:** Tree-sitter extracts Python classes,
  functions, comments, and supported relationships.
- **Graph-guided retrieval:** Relate stores symbol nodes and their relationships
  in an embedded database, so a separate graph database service is not needed.
- **MCP tools for coding agents:** Search code, inspect symbols, and explore
  likely change impact through a local stdio process.
- **Human exploration:** The optional FastAPI and Cytoscape viewer displays the
  graph and lets a developer search and inspect symbols.

```mermaid
flowchart TD
    Agent["Coding agent"] --> MCP["CodeGraph MCP process"]
    MCP --> Retrieval["Graph-guided retrieval"]
    Retrieval --> Local["Relate index and local source"]
```

## Current scope

The current extractor handles Python files and indexes top-level classes and
functions. It records comments from symbol bodies, inheritance and annotated
type relationships it can resolve, plus direct function calls when a call name
identifies a single function in the indexed repository. Search uses embeddings
and comments by default; embeddings can be disabled for an individual search.

The graph is an aid to navigation, not a complete model of Python execution.
Dynamic dispatch, reflection, and relationships the extractor cannot resolve
may not appear in the graph. Additional Tree-sitter grammars and extraction
rules are needed to index other languages.

## How it uses Relate

- **Mode:** Single file, persisted at `<repo-root>/.codegraph/graph.rl`.
- **Why this mode:** The index stays local and can be reused across sessions
  and agents that point to the same repository, without running a separate
  database service.
- **What the graph models:** Each indexed function or class is a `Symbol` node
  with its name, kind, repository-relative file, source line range, and
  comments. Typed edges model `CALLS`, `INHERITS_FROM`, `PARAMETER_TYPE`, and
  `FIELD_TYPE` relationships. Source text remains in the repository and is
  read when a search returns a code section.

## Requirements

- Python 3.11 or newer
- The CodeGraph environment with its existing dependencies: Tree-sitter,
  `tree-sitter-python`, Relate, Gensim, and tiktoken
- The MCP Python SDK for agent tools
- Node.js and `npx` for the web MCP Inspector

Activate the environment used for CodeGraph and install the MCP SDK if needed:

```powershell
conda activate neo4j
python -m pip install "mcp[cli]"
```

## Index a project

Each repository gets its own Relate database at
`<project-root>/.codegraph/graph.rl`. The `.codegraph/` directory is ignored by
Git.

```powershell
$codegraph = "C:\path\to\Neo4jHackathon2026"
$project = "C:\path\to\your\project"

python "$codegraph\CodeGraphMCP.py" --repo-root "$project" --index-only
```

The indexer discovers Python files recursively and skips common generated or
dependency directories, including `.git`, `.venv`, `venv`, `node_modules`,
`build`, `dist`, and `__pycache__`. Starting the MCP process for an unindexed
project also creates its initial index. Re-index after code changes by calling
the `refresh_index` tool.

## Connect a coding agent

Configure an MCP-capable coding agent to launch `CodeGraphMCP.py` with the
project root. Use the Python interpreter from the `neo4j` Conda environment:

```json
{
  "mcpServers": {
    "codegraph-my-project": {
      "command": "C:\\path\\to\\conda\\envs\\neo4j\\python.exe",
      "args": [
        "C:\\path\\to\\Neo4jHackathon2026\\CodeGraphMCP.py",
        "--repo-root",
        "C:\\path\\to\\your\\project"
      ]
    }
  }
}
```

The exact configuration location varies by agent. Use one server entry per
project, with its own repository root and index. The server uses MCP stdio, so
the agent starts a local process; CodeGraph does not need a network port or an
always-running service. For a complete Codex CLI setup on Windows, see
[`CODEGRAPH_MCP.md`](CODEGRAPH_MCP.md).

Ask the coding agent to use `search_code` before answering repository-specific
questions or proposing edits. The server instructions also encourage this.

## Test with MCP Inspector

From a PowerShell session with the `neo4j` environment active:

```powershell
$codegraph = "C:\path\to\Neo4jHackathon2026"
$project = "C:\path\to\your\project"
$pythonExe = (Get-Command python).Source

npx -y @modelcontextprotocol/inspector `
  $pythonExe `
  "$codegraph\CodeGraphMCP.py" `
  --repo-root "$project"
```

The Inspector launches CodeGraph as a local MCP process. In its Tools view,
call `search_code` with a natural-language query. The first search may download
the `cl100k_base` tokenizer. The first embedding search may also download GloVe;
set `use_embeddings` to `false` to skip the GloVe model, though token counting
still uses the tokenizer. The `query` tool argument is required; other search
options have defaults.

## MCP tools

| Tool | Purpose | Main arguments |
| --- | --- | --- |
| `search_code` | Return ranked source context, always including the top-ranked section. Lower-ranked sections are added until the next one would exceed the budget. Results include selected symbols, scores, match reasons, and token counts. | `query`, `token_budget` (default 4000), `use_embeddings` (default true), `use_comments` (default true), `graph_hops` (default 2), `max_seed_nodes` (default 5) |
| `inspect_symbol` | Return source, comments, direct dependencies, and direct dependents for every exact name or ID match. | `symbol_name_or_id` |
| `analyze_impact` | Follow incoming graph relationships to list direct and transitive dependents that may be affected by a change. | `symbol_name_or_id`, `max_depth` (default 3) |
| `refresh_index` | Rebuild the selected project's Relate graph from its Python files. | None |

The token count covers the task text and retrieved code sections. It does not
include the agent's system instructions or the rest of its conversation, so
leave room for those in the agent's total context window. If the highest-ranked
section alone is larger than `token_budget`, it is still returned and the
reported count will exceed the requested budget.

## Optional graph viewer

The viewer starts with a blank canvas when `--database` is omitted. Use **Scan
Python files** to build a graph in the browser, or pass a project's existing
index and source root to load it on startup:

```powershell
python "$codegraph\GraphViewer.py" `
  --database "$project\.codegraph\graph.rl" `
  --repo-root "$project"
```

Then open `http://127.0.0.1:8000`. The viewer is for people; MCP is the
interface for coding agents.

## Hackathon demo and evaluation

A short demo can show the same repository task through both the agent and the
graph viewer:

1. Index a Python project and show that its Relate database is local to it.
2. Ask the agent a repository question and show the `search_code` result: code
   snippets, selected symbols, graph hops, and token count.
3. Use `inspect_symbol` to show source and direct relationships, then
   `analyze_impact` to show the path to potentially affected code.
4. Show the same symbols and relationships in the Cytoscape viewer.

To validate retrieval quality, compare graph-guided context against a
whole-file baseline and a keyword-only baseline on the same set of tasks.
Record retrieved tokens, whether relevant symbols were found, answer quality,
and retrieval time. Treat these as measurements to collect; CodeGraph does not
claim a token reduction or accuracy improvement until that comparison is run.

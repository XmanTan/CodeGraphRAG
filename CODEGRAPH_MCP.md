# Use CodeGraph from local coding agents

CodeGraph can index separate Python repositories and expose each one to a
coding agent through a local MCP process. The Relate index and source files
remain on the machine. The process uses MCP's stdio transport, so it does not
listen on a network port.

## Prepare the environment

Activate the Conda environment that already contains CodeGraph's Python
dependencies, then install the MCP SDK and its development tools:

```powershell
conda activate neo4j
python -m pip install "mcp[cli]"
```

Before a demo, warm both download caches in this same environment. GloVe is the
optional embedding model; `tiktoken` supplies the token counter used by every
search, including lexical-only searches. The first warm-up needs network access:

```powershell
python -c "import tiktoken; tiktoken.get_encoding('cl100k_base'); import gensim.downloader as api; api.load('glove-wiki-gigaword-100'); print('CodeGraph models ready')"
```

The current extractor indexes Python files. It skips common generated and
dependency directories, including `.git`, `.venv`, `venv`, `node_modules`,
`build`, `dist`, and `__pycache__`.

## Index a repository

Build an index explicitly:

```powershell
python "C:\path\to\Neo4jHackathon2026\CodeGraphMCP.py" `
  --repo-root "C:\path\to\your\project" `
  --index-only
```

The default database is `C:\path\to\your\project\.codegraph\graph.rl`.
The `.codegraph` directory is ignored by Git. You can choose another database
location with `--database`.

When the agent starts the MCP process for a repository that has no index yet,
CodeGraph builds the initial index automatically. After code changes, the agent
can call `refresh_index` to rebuild it.

## Connect an MCP-capable agent

Configure the agent to launch the same Python interpreter and script, passing
the repository root. The host configuration format differs, but the command is:

```text
<neo4j-conda-python> <path-to-CodeGraphMCP.py> --repo-root <project-root>
```

For example, the server entry in an MCP configuration has this shape:

```json
{
  "mcpServers": {
    "codegraph-my-project": {
      "command": "C:\\path\\to\\conda\\envs\\neo4j\\python.exe",
      "args": [
        "C:\\path\\to\\Neo4jHackathon2026\\CodeGraphMCP.py",
        "--repo-root",
        "C:\\path\\to\\my-project"
      ]
    }
  }
}
```

Use a separate entry for each project, with its own repository root and local
index. The agent can then call these tools:

- `search_code`: retrieve relevant code and comments in score order, retaining
  the top-ranked section even if that section alone exceeds the token budget.
  If the returned context is not enough, call it again with the same query and
  options, passing all previously returned symbol IDs in `exclude_ids`. The
  next call returns only unseen sections, continuing down the same ranking;
  append its `context` to the context already collected. Each call's
  `token_budget` applies to that call's query prompt and returned context, not
  cumulatively across calls.
- `inspect_symbol`: retrieve matching symbol source, comments, and direct
  dependencies and dependents.
- `analyze_impact`: find known direct and transitive dependents of a symbol.
- `refresh_index`: rebuild the graph after source files change.

Tell the agent to use `search_code` before answering repository-specific
questions or proposing edits, and to call `refresh_index` when it needs a fresh
graph after edits. If `search_code` times out, it should retry once; if that
retry fails, it should report the error and stop.

## Set up Codex CLI on Windows

In PowerShell, activate the environment and set the CodeGraph script and demo
project paths. For this repository as the demo project:

```powershell
conda activate neo4j
$pythonExe = (Get-Command python).Source
$codegraph = "C:\path\to\Neo4jHackathon2026"
$project = $codegraph
```

Build the project's local graph, then register the stdio MCP server with Codex:

```powershell
& $pythonExe "$codegraph\CodeGraphMCP.py" --repo-root "$project" --index-only
codex mcp add codegraph -- $pythonExe "$codegraph\CodeGraphMCP.py" --repo-root "$project"
codex mcp list
```

If `codegraph` is already registered, remove that entry first with
`codex mcp remove codegraph`, then run the add command again.

For the first embedding search, give the MCP tool enough time to load its model.
Codex documents a 60-second default; the 300-second run override below keeps the
demo from timing out on a cold start:

```powershell
Set-Location $project
codex -c 'mcp_servers.codegraph.tool_timeout_sec=300'
```

In the Codex prompt, run `/mcp` and confirm `codegraph` is listed. Then try a
repository question such as: “Use CodeGraph to trace how the relationship
database is created. Search with embeddings, cite the relevant functions, and
continue with `exclude_ids` if you need more sections.”

## Options

```text
--repo-root PATH       Project to index and search; defaults to cwd
--database PATH        Relate index; defaults to <repo-root>/.codegraph/graph.rl
--index-only           Build the index and exit
--no-auto-index        Require an index to exist before starting the MCP process
```

The graph contains extracted structural relationships, so impact analysis is a
guide to likely affected code. The current Python parser focuses on top-level
classes and functions; additional Tree-sitter grammars and extraction rules
would be needed for other languages.

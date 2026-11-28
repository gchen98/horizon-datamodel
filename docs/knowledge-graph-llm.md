# Querying the catalog with a local LLM (Neo4j + llama.cpp + FastMCP)

This guide loads harvested ScienceBase items into a Neo4j knowledge graph built
from the horizon data models, then lets a local LLM answer questions about it,
either through the llama.cpp web UI (via an MCP server) or through a LangChain
agent on the command line. The same MCP server also works with Claude Code and
other MCP clients.

```
water_use/*.json ──► json2pydantic.py ──► load_neo4j.py ──► Neo4j
 (ScienceBase         (horizon models)     (graph load)        │
  harvest)                                                     ▼
                                                     graph_queries.py
                                                      │              │
                                               mcp_server.py   langchain_tools.py
                                                      │              │
                                     llama.cpp web UI / Claude    CLI agent ──► llama-server
```

## Contents

- [Prerequisites](#prerequisites)
- [1. Configure credentials](#1-configure-credentials)
- [2. Parse and load the graph](#2-parse-and-load-the-graph)
- [3. Start llama-server](#3-start-llama-server)
- [4. Start the MCP server](#4-start-the-mcp-server)
- [5. Connect the llama.cpp web UI](#5-connect-the-llamacpp-web-ui)
- [Alternative: command-line agent](#alternative-command-line-agent)
- [Alternative: Claude Code](#alternative-claude-code)
- [Tools](#tools)
- [Graph model](#graph-model)
- [Troubleshooting](#troubleshooting)

## Prerequisites

| Component | Tested with | Notes |
|---|---|---|
| Python | 3.12+ | `pip install -r requirements-graph.txt` |
| Neo4j | 2026.10 Community | Local install or Docker. APOC is **not** required. Queries use Cypher 25 (`SEARCH`, dynamic labels). |
| llama.cpp | b9775, Vulkan build | `llama-server` must support tool calls (`--jinja`, on by default) and `--webui-mcp-proxy` |
| Model | `gemma-4-E2B-it-Q4_K_M.gguf` | Any GGUF chat model with tool calling works. Small models do best with the compact tools here. |
| GPU | AMD RX 550, 4 GB | Context of 16K fits. 32K crashed the display driver. See [context size](#context-size). |

## 1. Configure credentials

Create a `.env` file in the repository root. It is listed in `.gitignore`;
never commit it.

```ini
NEO4J_URI=neo4j://127.0.0.1:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=<your password>
NEO4J_DATABASE=neo4j

# Optional, for scripts/langchain_tools.py (defaults shown)
LLM_BASE_URL=http://localhost:8080/v1
LLM_MODEL=local
```

Environment variables override values in `.env`.

## 2. Parse and load the graph

Harvested ScienceBase search pages (each with an `items` list) go in
`water_use/`.

```bash
# Optional: check parsing only. Prints model and asset type counts.
python scripts/json2pydantic.py

# Parse and load into Neo4j (idempotent MERGE; safe to re-run)
python scripts/load_neo4j.py
python scripts/load_neo4j.py --dry-run          # count rows, write nothing
python scripts/load_neo4j.py --glob 'other_harvest/*.json'
```

`json2pydantic.parse_catalog()` returns a `list[CatalogedResource]`. Items with
enough metadata become full `Dataset` objects; the rest (projects, folders,
citation-only publications) stay plain `CatalogedResource` objects, but the loader
still links their contacts, keywords and extents.

Defaults applied while parsing (ScienceBase JSON lacks these fields):

- `license`: CC0 1.0 (U.S. public domain)
- `publisher`: U.S. Geological Survey for USGS data releases with no Publisher
  contact
- `contactPoint`: Point of Contact, falling back to Metadata Contact, then the first
  creator
- `usgsAssetType`: Projects and folders map to `Data`, because the enum has no
  Project value
- `accessRights`: `Public`

People and organizations are merged across records by ScienceBase party id,
then by email or ORCID. A person is never merged with an organization.

To start over, run `MATCH (n) DETACH DELETE n` in Neo4j Browser, then load again.

## 3. Start llama-server

```bash
llama-server \
  -m ~/models/gemma-4-E2B-it-Q4_K_M.gguf \
  -ngl 99 -c 16384 -t 4 \
  --host 0.0.0.0 --port 8080 \
  --webui-mcp-proxy
```

- `--webui-mcp-proxy` lets the browser-based web UI reach MCP servers. Browsers
  block direct cross-origin calls (CORS).
- `--host 0.0.0.0` makes the web UI reachable from other machines on the LAN.
  Together with the proxy, anyone who can reach port 8080 can make llama-server
  open connections to services on this host. Use it only on a trusted network,
  and use `--host 127.0.0.1` otherwise.

### Context size

The conversation must fit in `-c`: system prompt, tool definitions (about 1,300
tokens for the 10 tools), every tool result, and the model's reasoning. At 8K,
multi-step questions can fail with `request (N tokens) exceeds the available
context size`. 16K handles them. On a 4 GB card, 32K exhausted video memory and
crashed the display.

To check video memory use on AMD:

```bash
watch -n1 'echo "$(( $(cat /sys/class/drm/card1/device/mem_info_vram_used)/1048576 )) MiB used"'
```

At startup, llama-server logs `KV buffer size`. That is the part that grows
with `-c`.

## 4. Start the MCP server

```bash
python scripts/mcp_server.py --http --port 8000
```

Wait for `Uvicorn running on http://127.0.0.1:8000`. Without `--http`, the server
runs in stdio mode, used by Claude Code. It then listens on no port, and the web
UI reports `proxy error: Could not establish connection`.

The server binds to `127.0.0.1` by default. LAN clients still work, because their
MCP traffic goes through llama-server's proxy on this machine.

Each tool result is capped at 3,500 characters. Longer lists are trimmed, with an
`omitted` note telling the model to narrow its query. With a larger context, raise
the cap:

```bash
HORIZON_MAX_RESULT_CHARS=6000 python scripts/mcp_server.py --http --port 8000
```

## 5. Connect the llama.cpp web UI

1. Open `http://<host>:8080`.
2. In the MCP settings, add a server with the URL **`http://127.0.0.1:8000/mcp`**.
   The server uses Streamable HTTP, so use the `/mcp` path, not an `/sse` URL
   and not the bare port.
3. Turn on **"use llama-server proxy"** for that server. The server flag and this
   toggle are both required.
4. Ask a question. The UI asks permission before each tool call. All tools are
   read-only.

Suggested system prompt (web UI settings). Small models otherwise sometimes
answer from memory instead of calling tools:

> You have tools that query a USGS ScienceBase water-use catalog knowledge graph
> (data releases, publications, people, science centers). For any question about
> datasets, publications, people, places or USGS, use the tools first and never
> answer from memory. Include titles and DOIs in answers.

Example questions:

- What has Amy Read from USGS published since 2024?
- Find data releases from the same geographical area as those published by Amy Read.
- Which science centers have the most thermoelectric water-use data?
- What CSV files are available for DOI 10.5066/P9NJJKR7?
- Who has Stephen Westenbroek collaborated with?

After changing the tools, restart the MCP server, then reconnect it in the web UI
so the UI fetches the new tool list.

## Alternative: command-line agent

`scripts/langchain_tools.py` runs a LangChain agent (`create_agent`) against
llama-server's OpenAI-compatible API, using the same query functions. It needs no
MCP server.

```bash
python scripts/langchain_tools.py                       # interactive chat
python scripts/langchain_tools.py -v "Who publishes the most irrigation data?"
```

`-v` prints each tool call and result preview. The chat keeps only the last three
question/answer pairs, to save context.

## Alternative: Claude Code

[Claude Code](https://docs.claude.com/en/docs/claude-code) can use the same MCP
server, so you can ask about the catalog from the terminal while working in this
repository. Claude Code launches the server itself over stdio, so you don't start
it by hand and no port is needed.

Register it once, from the repository root. Use absolute paths and the Python
from the environment where you installed `requirements-graph.txt`. That way the
server works whichever environment is active.

```bash
claude mcp add horizon -- "$(which python)" "$PWD/scripts/mcp_server.py"
claude mcp get horizon        # should show "Status: ✔ Connected"
```

Start a new Claude Code session; MCP servers load at startup. Run `/mcp` to
confirm `horizon` is listed with its 10 tools, then ask questions in plain
language:

```
> What has Amy Read published since 2024, and who did she work with?
> Which data releases cover the same area as 10.5066/P9NJJKR7?
```

Claude asks permission before the first call to each tool. All tools are
read-only. The server reads Neo4j credentials from the repository `.env`, as
the loader does.

Options:

- **Scope.** By default (`--scope local`) the server is registered for you, in
  this project only. To share it with your team, use `--scope project`. This
  writes a `.mcp.json` file at the repository root, which you can commit. Each
  person still needs their own `.env`, and the path to `python` in the file must
  work on their machine.
- **HTTP instead of stdio.** If the server is already running with `--http` (for
  the web UI), Claude Code can connect to that instead:
  `claude mcp add --transport http horizon http://127.0.0.1:8000/mcp`
- **Result size.** Claude has a much larger context than the local model. To get
  longer tool results, raise the cap when registering:
  `claude mcp add -e HORIZON_MAX_RESULT_CHARS=20000 horizon -- ...`
- **Remove:** `claude mcp remove horizon -s local`

After you change the tools, start a new Claude Code session to pick them up.

## Tools

The same 10 tools are exposed by `mcp_server.py` and `langchain_tools.py`. All
are read-only and backed by `scripts/graph_queries.py`.

| Tool | Purpose |
|---|---|
| `search_catalog` | Full-text search of titles, descriptions, citations; filter by type and year range |
| `get_resource` | Full record for one resource, by ScienceBase id or DOI |
| `find_by_person` | Resources linked to a person or organization (fuzzy name), with roles |
| `find_collaborators` | Co-authors of a person, ranked by shared resources |
| `find_by_keyword` | Resources tagged with controlled-vocabulary or place keywords |
| `find_by_area` | Resources whose bounding box overlaps a given box |
| `find_overlapping` | Resources overlapping the area of one resource, or of all of a person's work, in one call |
| `get_hierarchy` | Ancestors and children in the ScienceBase item tree |
| `list_files` | Downloadable files (optionally service links), filterable by type |
| `catalog_overview` | Counts by science center, mission area, type, keyword or year |

Spatial tools use bounding boxes. Many items have no box, only place keywords.
`find_overlapping` ignores extents over 100 square degrees by default, because
national datasets overlap everything.

## Graph model

```
(:Resource {usgsIdentifier, title, description, doi, issued, startDate, endDate,
            west, south, east, north, location, ...})
   extra labels: :Dataset :DataRelease :Publication :Project :Collection
(:Resource)-[:IS_PART_OF]->(:Resource)              parents outside the harvest: harvested=false
(:Resource)-[:CREATED_BY {position}]->(:Agent:Person|Organization)
(:Resource)-[:CONTRIBUTED_BY {role}]->(:Agent)
(:Resource)-[:HAS_CONTACT | HAS_METADATA_CONTACT | PUBLISHED_BY]->(:Agent)
(:Agent)-[:AFFILIATED_WITH]->(:Organization)
(:Resource)-[:MANAGED_BY]->(:ScienceCenter)
(:Resource)-[:IN_MISSION_AREA]->(:MissionArea)
(:Resource)-[:HAS_KEYWORD]->(:Keyword {concept, scheme, type})
(:Resource)-[:HAS_DISTRIBUTION]->(:Distribution {url, mediaType, byteSize, ...})
(:Resource)-[:RELATED_TO {type, primary}]->(:RelatedWork {identifier, doi})
```

Indexes: unique constraints on each node key; full-text indexes `resource_text`,
`keyword_text` and `agent_text`; a point index on `Resource.location`.

## Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Web UI: `proxy error: Could not establish connection` | MCP server is not listening on HTTP. Start it with `--http` and check the URL and port. |
| MCP server log shows `OPTIONS /mcp 405` | The browser is calling the server directly. Turn on "use llama-server proxy" for the server. |
| `GET /mcp 400` in the MCP server log | Someone opened the endpoint in a browser tab. This is harmless. |
| Model answers without calling tools | Add the system prompt above, or mention USGS or the catalog in the question. |
| `request (N tokens) exceeds the available context size` | Raise `-c` (16K on a 4 GB GPU), lower `HORIZON_MAX_RESULT_CHARS`, or ask for fewer results. |
| Display crash or reboot after raising `-c` | Out of video memory. Go back to a smaller context. |
| Web UI session errors after restarting the MCP server | Reconnect the server in MCP settings, or reload the page. |
| Same person listed twice | Reload with the current `load_neo4j.py`, which merges agents by party id, email and ORCID. |

# GraphRAG lab (web and TUI)

The lab is a workspace tab of the web workbench, and a TUI screen (`:lab`),
for trying retrieval-augmented
generation over the open database: pick a model, ask a question, compare
retrieval strategies side by side and see which nodes reached the model.

It is behind the `lab` cargo feature, which is off by default:

```sh
cargo run --features lab -- --web path/to/graph.db
cargo run --features lab -- path/to/graph.db     # TUI, then :lab
```

Without the feature the binary has no HTTP client, no MCP and no lab routes;
the tab stays hidden.

## Models

Providers are read from the environment when the server starts. Keys never go
through the browser and are never written to disk by NDBStudio.

| Provider | Enabled when | Base URL |
|---|---|---|
| Ollama | always | `OLLAMA_HOST` or `http://127.0.0.1:11434` |
| Anthropic | `ANTHROPIC_API_KEY` is set | `ANTHROPIC_BASE_URL` or the public API |
| OpenAI | `OPENAI_API_KEY` is set | `OPENAI_BASE_URL` or the public API |
| Custom (OpenAI-compatible) | `NDBSTUDIO_LLM_BASE_URL` is set | that URL, key in `NDBSTUDIO_LLM_API_KEY` |

Anything that is not on this machine counts as remote: the hosted APIs, a
non-loopback base URL, and Ollama cloud models (tags ending in `cloud`). The
first time a run, an embedding job or a report job would send data to a
remote model, the lab asks for confirmation; the answer lasts for the browser
session. Local models never ask.

## Preparing a database

The "Prepare data" card writes to the database; each action is recorded in the
timeline.

- **Embed nodes**: embeds the text of every node of a label (the chosen
  properties, or all text properties) with the embeddings model and stores the
  vectors under a model tag (by default the model name). Nodes that already
  have a vector for that tag are skipped.
- **Full-text index**: `create index on Label(prop) type fulltext`. The engine
  names indexes `<Label>_<property>`, so a property that already has a hash or
  btree index cannot also get a full-text one.
- **Communities**: hierarchical Leiden over the graph (lab nodes excluded),
  stored as `Community` nodes in the `ndbstudio_lab` partition. **Write
  reports** asks the chat model for a title, summary and rating per community
  and stores them as `Report` nodes; rebuilding with the same partition keeps
  fresh reports and marks changed communities as stale.

## Retrieval modes

| Mode | Seeds | Expansion | Needs |
|---|---|---|---|
| Vector | vector search | — | embeddings |
| Text | full-text search | — | full-text index |
| Hybrid | both, fused with RRF | — | either |
| Hybrid + BFS | hybrid | neighbourhood, breadth-first | either |
| Hybrid + PPR | hybrid | neighbourhood ranked by Personalized PageRank | either |
| Global | — | map-reduce over community reports | reports |
| Agentic | — | the model calls graph tools (and MCP tools) | a model with tool calling |

Each run records its steps and timings, the seeds with their ranks, the
context sent to the model, the answer, token usage and the number of model
calls. Answers cite nodes as `[n3]`; citations and seeds are clickable and
**Show in graph** highlights the run's context in the Graph tab. Runs are kept
per database in `~/.ndstudio/lab_runs/` (the newest 200) and appear in the
timeline as `lab: …` entries, which are not re-runnable as NQL.

While a run works, its card (and the TUI's Answer tab) shows each step as it
ends and the answer as the model writes it. Local modes stream the answer
token by token; global and the agent's tool rounds show their answer when it
is complete. Cancel stops the run and nothing is stored. Clients can use
`POST /api/lab/run/stream` (server-sent events `step`, `text`, then `done`
with the stored run) or `POST /api/lab/run` (one JSON reply).

Reasoning models (qwen3, deepseek-r1…) spend tokens thinking before they
answer; if a run reports that the model stopped at the token limit, raise
"max tokens". The default chat model avoids models whose name says they
reason.

Temperature is only sent to OpenAI-compatible providers (Ollama, OpenAI and
the custom one). Current Claude models do not accept it, so Anthropic
requests leave it out.

### Stored vectors

The engine cannot list embedding tags, so the lab probes a sample of up to 24
nodes with each local embedding model (and with the tag typed in "Vector tag in
the database"). With that:
- if you have not picked an embeddings model, the one with vectors in the
  database is used;
- if you pick one with no vectors, the lab warns that vector search will find
  nothing;
- under the modes it says which ones will fail with the current data (no
  vectors, no full-text index or no reports).

A comparison sends one request per mode, so each card fills in as soon as its
run is done. **Cancel** cuts the run in flight: the server drops it and it
is not stored in the history. Runs already done are kept.

Each card draws the run's context as a small graph: seeds are filled and
cited nodes ringed. Picking a node names it, with a link to open it in the
Graph tab, where "← Back to Lab" returns to the card. Steps are shown as a
waterfall with the time of each one.

With two or more runs, a table sums up time, model calls, tokens, seeds,
shared seeds, context nodes and cited nodes. The cards line up their sections
and each seed is marked "in all" (every mode picked it) or "only here" (only
that mode did).

While the Lab tab is active, the NQL editor and the schema sidebar are hidden
so the comparison gets the whole width; "Show editor & schema" brings them
back.

The types the lab writes (`Community`, `Report`, `IN_COMMUNITY`, `PARENT_OF`,
`SUMMARIZES`) are kept apart: the schema groups them under "GraphRAG
artifacts", suggested queries leave them out, and the graph hides them unless
"Show lab nodes" is ticked or they are part of a run's context.

## Evaluation sets

An evaluation set is a list of questions, each with the nodes a good retrieval
should reach (anchors) and, optionally, words a good answer contains. In the
editor, one line per question:

```
Which families married into the Medici? | anchors: Albizzi, Ridolfi | expect: Albizzi
```

Anchors are node names (as shown in the graph) or node ids; a name shared by
several nodes counts as reached when any of them is. A set is not saved while a
name matches no node. "Add to eval set" on a run card adds its question with
the nodes the answer cited (or the top three seeds) as anchors.

A run scores every question in the ticked modes:

| Score | Meaning |
|---|---|
| context | share of anchors in the context sent to the model (the cell's main number) |
| seeds | share of anchors among the seeds |
| cited | share of anchors the answer cited |
| words | share of expected words in the answer |

"Retrieval only" (the default) stops each run after building the context: no
model call, so it is fast and free, and global and agentic are left out
because they need the model to retrieve. Evaluation runs are not added to the
run history; each finished evaluation keeps a report (the newest 10 per set)
and a timeline entry. Reports point at questions by position, so editing,
reordering or removing a question drops them; adding questions at the end
keeps them. "Details" under the matrix lists, per question and mode, the
anchors and words that were missed. Sets are stored per database in
`~/.ndstudio/lab_evals/`.

## MCP

**This database as an MCP server.** The web server exposes the open database at
`/mcp` (streamable HTTP) with read-only tools: `schema_info`, `nql_query`,
`search`, `neighborhood`, `get_node` and `community_reports`. The URL and bearer
token are shown in the lab; the token is `NDBSTUDIO_MCP_TOKEN` (16+ chars) or a
random one generated at start-up. For Claude Code:

```sh
claude mcp add --transport http ndbstudio http://127.0.0.1:3737/mcp \
  --header "Authorization: Bearer <token>"
```

Each call uses the database currently open in the workbench.

**External MCP servers for the agentic mode.** Servers are declared by hand in
`~/.ndstudio/lab.json`; the web UI can only list, connect and disconnect them,
never add one.

```json
{
  "mcp_servers": {
    "files": { "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp/docs"] },
    "remote": { "url": "https://mcp.example.com/mcp", "bearer_token_env": "EXAMPLE_MCP_TOKEN" }
  }
}
```

Their tools are offered to the model as `mcp__<server>__<tool>` when the server
is ticked in the lab.

## TUI

`:lab` opens the lab full screen; `:lab <command>` opens it and runs the
command. It uses the same service as the web: the same stored runs,
providers and MCP `lab.json`. Writes (embeddings, indexes, communities,
reports) are recorded in the timeline and refresh the schema panel.

| Key | Action |
|---|---|
| `i` or `/` | type the question (Enter asks) |
| `r` / Enter | ask with the ticked modes |
| Tab | Question → Modes → Runs → Detail |
| space | tick or untick a mode |
| `m` / `e` | pick the chat / embeddings model |
| `1`–`5`, `h`/`l` | Answer, Trace, Context, Seeds, Tools |
| `g` | open the picked node in the Graph panel |
| `H` | stored runs of this database |
| `?` | help with every command |
| `q` / Esc | back to the editor (the lab keeps its state) |

Commands (`:` inside the lab): `ask`, `model`, `modes`, `set`,
`prep embed|fulltext|communities|reports`, `mcp`, `mcp serve [addr]`,
`mcp stop`, `eval [list]`, `eval run <set> [full]`, `eval show <set>`,
`eval add <set>`, `history`, `status`, `consent`. `eval run` is retrieval
only unless `full` is given; when it ends it shows the matrix (Esc closes).

`mcp serve` starts a read-only MCP server on loopback (`127.0.0.1:3738` by
default) with a fresh token and shows the Claude Code command. Before anything
goes to a remote model, the TUI asks once per session (y/n).

## Security notes

- `/api/lab/*` answers only to a loopback `Host` and to requests from the
  workbench's own origin.
- `/mcp` needs the bearer token; rmcp also rejects non-loopback `Host` headers.
- The `nql_query` tool parses the statement and runs only reads (fails closed
  on anything it cannot parse); `export … to` a path is refused.
- Closing the project (or opening or deleting one) stops the lab work that
  uses it, so the database can be opened again at once. Runs and evaluations
  are dropped and not stored; embeddings and reports stop between items and
  keep what they wrote. Building a full-text index or communities is one
  engine call: it finishes first. Nothing is added to the timeline of a
  project opened meanwhile.

## References

- Edge et al., *From Local to Global: A Graph RAG Approach to Query-Focused
  Summarization*, arXiv:2404.16130 (community reports and global map-reduce).
- Gutiérrez et al., *HippoRAG*, arXiv:2405.14831 (Personalized PageRank over a
  graph for retrieval).
- Traag, Waltman, van Eck, *From Louvain to Leiden*, Sci. Rep. 9, 5233 (2019),
  doi:10.1038/s41598-019-41695-z.
- The read-only tool set follows the design of `nopaldb-mcp` (MPL-2.0).

# Changelog

## [0.6.0] - Unreleased

### Changed
- Engine: `nopaldb` 0.5.2 → 0.11.10, with the `full` and `cypher` feature sets.
  Databases must be redb; sled databases (created by ndbstudio 0.5.x) no longer
  open. See the engine compatibility table in the README.
- NQL semantics follow the engine (result column names taken from the `find`
  clause, integer division, `degree(n)` aggregation…). Saved queries may return
  different results; see `docs/UPGRADING_0.10.md` in the engine repo.
- License: MPL-2.0. Versions up to and including 0.5.1 remain AGPL-3.0-only.

### Added
- GraphRAG lab in the web workbench, behind the `lab` cargo feature: local
  (Ollama) and hosted model providers, embedding ingest, full-text index
  creation, Leiden communities with LLM-written reports, seven retrieval modes
  compared side by side (vector, text, hybrid, hybrid + BFS, hybrid + PPR,
  global, agentic), run history, and MCP in both directions (the open database
  at `/mcp`, external MCP servers for the agentic mode). See
  `docs/en/graphrag_lab.md`.
- GraphRAG lab in the TUI (`:lab`, same `lab` feature): full-screen screen
  with mode comparison, per-run trace, context and seed lists that open nodes
  in the Graph panel, community and embedding preparation, MCP clients, and
  `mcp serve` to expose the open database over MCP (loopback, token). It
  shares runs and settings with the web lab.
- Lab: the stored vectors are detected and pick the embeddings model when none
  was chosen; a model with no vectors in the database gets a warning, and the
  modes that will fail with the current data are named before running.
- Write results show `edges_updated`, `nodes_unchanged` and `matched` (upsert).
- NQL highlighting knows `upsert`, `unique`, `distinct`, `taxonomy`, `hybrid`,
  `in_community` and `instanceof`; the TUI and the web editor share one list.
- `tests/engine_contract.rs`: the app's and documentation's NQL run against the
  real engine.
- Weekly CI job (`engine-latest.yml`) that builds against the newest allowed
  `nopaldb`.

### Fixed
- Lab: requests to Anthropic no longer send `temperature`, which current
  Claude models reject (HTTP 400). It is still sent to OpenAI-compatible
  providers.
- `upsert` was recorded as a read in the timeline and did not invalidate the
  result cache.
- `create unique index` was not treated as a schema change.
- An `update` that changed only edges did not invalidate the result cache.
- The sample-database snippet in the web reference used flags the generator no
  longer accepts (`--output`/`--force` → `--db`/`--reset`).
- Web: reloading the page at `/workbench` or `/launcher` returned 404.
- Web: the Cancel/Close buttons of the project, reference and finding dialogs
  did nothing (two conflicting modal helpers). There is now one helper; Escape
  closes the open dialog and focus moves into it.

- Web usability and accessibility review:
  - Lab: the question comes first; a comparison runs one mode at a time with
    progress and a Cancel button; failed runs are shown in red instead of an
    empty card; citations carry the node name; the MCP token is hidden until
    asked for; the default chat model avoids reasoning models.
  - Dialogs keep focus inside, return it on close and are labelled by their
    title.
  - Error toasts stay 10 s (or until closed) and are announced; status lines
    are live regions; every form control has a label.
  - Contrast: focus ring, active tab, error text, field borders and dark-theme
    secondary text reach WCAG AA; the dark theme no longer paints the lab's
    text buttons as primary buttons.
  - Narrow windows show the schema sidebar after the workspace.
  - Lab: the tab takes the whole width (editor and schema hidden, one click
    brings them back); comparisons get a summary table, aligned cards and
    seeds marked as shared by every mode or unique to one.
  - Lab cards draw the run's context as a small graph (seeds filled, cited
    nodes ringed; picking a node names it in place) and its steps as a
    waterfall. "Back to Lab" in the Graph tab returns to the card you left.
  - Workspace tabs follow the ARIA tabs pattern (one tab stop, arrow keys,
    Home/End); a "Skip to workspace" link comes first.
  - Parallel edges of one type between two nodes share one label ("×n").
  - The launcher list is redrawn when you go back to it (it showed "No
    projects yet" next to an open project); recent times read "just now" and
    "n min ago".
  - Creating a project at the path of the database already open registers it
    instead of failing on the database lock.
  - The lab's own node and edge types (communities, reports) are grouped
    apart in the schema, left out of suggested queries and hidden in the graph
    unless asked for or part of a run's context.
- Lab evaluation sets: questions with anchor nodes (by name or id) and
  optional expected words, scored per mode by anchor recall in the seeds, the
  context and the citations, and by expected words in the answer. "Retrieval
  only" runs the local modes without any model call. Reports are kept per set
  (newest 10; editing or removing a scored question drops them) and shown as a question × mode matrix with means. A run card can
  add its question to a set ("Add to eval set"). TUI: `eval list`,
  `eval run <set> [full]`, `eval show <set>`, `eval add <set>`.
- Lab answers stream: a run's card and the TUI's Answer tab show each step as
  it ends and the answer as the model writes it (OpenAI-compatible and
  Anthropic streaming). `POST /api/lab/run/stream` serves the run as
  server-sent events; Cancel still stores nothing.
- Closing, opening or deleting a project in the web workbench stops the lab
  work running on the previous one, so its database can be reopened at once:
  runs and evaluations are dropped (HTTP 409, or an `error` event when
  streamed), embeddings and reports stop between items. A lab action that
  ends after another project was opened is no longer recorded in that
  project's timeline. The lab page stops the rest of a comparison or an
  evaluation when the project changes, so its remaining modes or questions
  do not run on another project.

### Removed
- `sketch` and `commit` from editor highlighting (the engine rejects them).

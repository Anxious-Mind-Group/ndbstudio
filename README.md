# NDStudio 🌵

> **N**opal**D**B **Studio** - Interactive Terminal UI Explorer

A minimalist, keyboard-driven TUI for exploring NopalDB graph databases. Built for researchers, developers, and power users who prefer the terminal.

## Features ✨

### Core Capabilities
- 🔍 **Query Editor**: NQL syntax highlighting, multi-line editing, vim-style navigation
- 📊 **Results Viewer**: Scrollable tables, statistics, multiple view modes
- 📐 **Schema Browser**: Explore node types, edge types, properties, and database structure
- 🕐 **Query History**: Navigate and reuse previous queries (Ctrl+p/n)
- ⌨️ **Keyboard-First**: Complete vim-inspired keybinding system
- 🎨 **Minimalist Design**: Clean, distraction-free interface with gruvbox-inspired colors

### For Researchers
- Query plan visualization
- Data profiling and statistics
- Export to CSV/JSON/Arrow
- Reproducible query scripts

### For Developers
- Fast iteration on queries
- Schema introspection
- Error debugging
- Performance metrics

### For Users
- Intuitive navigation
- Clear visual feedback
- Helpful error messages
- Progressive disclosure of complexity

## Installation 🚀

```bash
git clone https://github.com/Anxious-Mind-Group/ndbstudio
cd ndbstudio
cargo install --path .        # installs the `ndbstudio` binary
# or: cargo build --release   # binary at ./target/release/ndbstudio
```

The `web` feature (local browser workbench) is on by default.

## Quick Start 📖

```bash
# Terminal UI
ndbstudio path/to/database.db

# Web workbench on http://127.0.0.1:3737
ndbstudio --web path/to/database.db
ndbstudio --web path/to/database.db --bind 127.0.0.1:4040
```

A small sample database (Florentine families) can be generated with the
engine's Python package: `pip install nopaldb`, then run
`nopaldb/examples/florentine_families_dataset.py --db /tmp/florentine_families.db --reset`
from the [`nopaldb`](https://github.com/sharop/nopaldb) repo.

More: [docs/quickstart.md](docs/quickstart.md) (TUI), [docs/web_quickstart.md](docs/web_quickstart.md) (web),
[docs/keybindings.md](docs/keybindings.md), [docs/commands.md](docs/commands.md).

## Usage Guide ⌨️

### Modes

NDStudio operates in different modes, similar to vim:

- **Normal** - Navigation and commands
- **Insert** - Editing queries
- **Command** - Execute commands (`:`)
- **Visual** - Select results (future)
- **Schema** - Browse database structure

### Keybindings

#### Normal Mode
```
Movement:
  j/k         Scroll down/up in results
  h/l         Switch between panes (editor ↔ results)
  gg/G        Jump to top/bottom
  Ctrl-d/u    Page down/up
  
Pane Focus:
  1           Focus query editor
  2           Focus results pane
  Tab         Cycle through panes
  
Actions:
  i           Enter insert mode (edit query)
  :           Enter command mode
  s           Open schema browser
  v           Visual mode (future: select rows)
  <Enter>     Execute query
  
History:
  Ctrl-p      Previous query
  Ctrl-n      Next query
  
Exit:
  q           Quit (from Normal mode)
  Ctrl-c      Force quit (any mode)
```

#### Insert Mode
```
<Esc>           Return to Normal mode
Ctrl-Enter      Execute query and return to Normal
Arrow keys      Move cursor
Backspace       Delete character
Enter           New line
```

#### Command Mode
```
:q, :quit       Exit NDStudio
:schema         Open schema browser
:history        Show query history
:export csv     Export results to CSV
:export json    Export results to JSON
:export arrow   Export results to Arrow
:help           Show help message
```

#### Schema Mode
```
j/k             Scroll through schema
q, Esc          Return to Normal mode
```

## Example Workflow 🎯

### 1. Start NDStudio
```bash
ndbstudio fraud_detection.db
```

### 2. Write a Query
Press `i` to enter insert mode, then type:

```nql
find n.name, pagerank(n) as score
from (n:Account)
where n.suspicious = true
order by score desc
limit 10
```

### 3. Execute
Press `Ctrl-Enter` (or `Esc` then `Enter`)

### 4. Explore Results
- Press `j/k` to scroll through results
- Press `2` to focus results pane
- Press `l` to move to results pane

### 5. Browse Schema
Press `s` to see database structure:
```
📦 Nodes (3 types)
  💼 Account (1.2M)
     • id: String (indexed)
     • balance: Float
     • suspicious: Bool
  🏢 Company (45K)
  👤 Person (890K)

🔗 Edges (2 types)
  💸 TRANSFER (3.8M)
  🏛️ OWNS (1.5M)
```

### 6. Export Results
```
:export csv
```

## Architecture 🏗️

```
src/
├── main.rs          # argument parsing; dispatches to the TUI or the web server (--web)
├── app.rs           # TUI state machine: modes, keybindings, :commands, panels
├── ui/              # ratatui widgets (editor, results, schema, graph, history, timeline…)
├── engine/mapper.rs # NqlResult -> table rows (shared by TUI and web)
├── session.rs       # persistent session: tabs, timeline, query DAG, saved queries
├── workbench.rs     # query runs, cache invalidation, project registry, graph snapshots
└── web_server.rs    # axum JSON API + embedded frontend (web/*.js, styles.css)
```

See [docs/architecture.md](docs/architecture.md) and [docs/ADR_REPL_WORKBENCH.md](docs/ADR_REPL_WORKBENCH.md).

## Design Philosophy 🎨

### Minimalist
- Show only essential information
- No visual clutter
- Clean borders and spacing
- Muted color palette

### Keyboard-First
- Every action accessible via keyboard
- Vim-inspired navigation
- No mouse required
- Fast for power users

### Progressive Disclosure
- Simple for basic tasks
- Advanced features available when needed
- Clear visual hierarchy
- Contextual help

### Performance
- Fast startup (<100ms)
- Responsive input (<16ms)
- Efficient rendering
- Handles large result sets

## Configuration 🔧

### Color Scheme
Edit `src/ui/mod.rs`:

```rust
pub const BG: Color = Color::Rgb(40, 40, 40);
pub const FG: Color = Color::Rgb(235, 219, 178);
pub const ACCENT: Color = Color::Rgb(184, 187, 38);
pub const ERROR: Color = Color::Rgb(251, 73, 52);
pub const SUCCESS: Color = Color::Rgb(142, 192, 124);
```

### Custom Keybindings
See `src/config/keybindings.rs` (coming soon)

## GraphRAG lab 🧪

Build with `--features lab` to get a **Lab** tab in the web workbench (and
`:lab` in the TUI): connect
Ollama, Anthropic, OpenAI or any OpenAI-compatible endpoint, embed nodes, build
community reports and compare retrieval strategies (vector, text, hybrid, BFS
and PPR expansion, global, agentic) on the open database. The same server
exposes the database to MCP clients at `/mcp`. See
[docs/en/graphrag_lab.md](docs/en/graphrag_lab.md) ·
[docs/graphrag_lab.md](docs/graphrag_lab.md) (es).

```sh
cargo run --features lab -- --web path/to/graph.db
cargo run --features lab -- path/to/graph.db   # TUI, then :lab
```

## Engine compatibility

| ndbstudio | `nopaldb` engine | Database format |
|---|---|---|
| 0.6.x | 0.11.x (0.11.10 or later) | redb |
| 0.5.x (tag `v0.5.1`) | 0.5.x | sled |

Since 0.6.0 ndbstudio does not open sled databases: the engine removed sled in 0.8.0.
To migrate one, follow `docs/MIGRATION_0.6.md` in the engine repo (`nopaldb migrate` with the 0.7 CLI).

NQL semantics changed between 0.5 and 0.11 (result column names, integer division,
`degree(n)` aggregation, `not` as a keyword…). Saved queries may return different
results; see `docs/UPGRADING_0.10.md` in the engine repo.

## Contributing 🤝

NDStudio is part of the NopalDB project. Contributions welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

### Development Setup

```bash
git clone https://github.com/Anxious-Mind-Group/ndbstudio
cd ndbstudio

cargo build --all-features
cargo run -- test.db          # TUI
cargo run -- --web test.db    # web
cargo test                    # unit + engine contract tests
```

### Code Style

```bash
# Format
cargo fmt

# Lint
cargo clippy --all-features -- -D warnings
```

## Troubleshooting 🔧

### Build Issues
```bash
# Clean and rebuild
cargo clean
cargo build --release
```

### Display Issues
```bash
# Check terminal support
echo $TERM

# Try different terminal
# Recommended: Alacritty, iTerm2, or modern terminal
```

### Performance Issues
```bash
# Build with optimizations
cargo build --release

# Profile with flamegraph
cargo install flamegraph
sudo cargo flamegraph -- test.db
```

## FAQ ❓

**Q: Why TUI instead of GUI?**  
A: Faster for power users, works over SSH, lightweight, and keyboard-driven workflow is more efficient for database exploration.

**Q: Can I use it with large databases?**  
A: Yes! NDStudio uses streaming and pagination. Results are loaded incrementally.

**Q: How does it compare to graph database browser?**
A: NDStudio is terminal-based, keyboard-first, and designed for NopalDB's unique features like versioning and MVCC.

## Resources 📚

- [NopalDB Documentation](https://github.com/sharop/nopaldb)
- NQL reference: `docs/en/NQL_REFERENCE.md` in the [nopaldb](https://github.com/sharop/nopaldb) repo
- [ratatui Documentation](https://docs.rs/ratatui/)

## License 📄

[MPL-2.0](LICENSE), the same license as the `nopaldb` library. Copyright © 2026 Sergio Haro.

Code up to and including version 0.5.1 was distributed under AGPL-3.0-only, and those versions keep that license.

NopalDB™ and the NopalDB logo are trademarks and are not licensed under MPL-2.0. See [TRADEMARKS.md](TRADEMARKS.md).

## Acknowledgments 🙏

- Built with [ratatui](https://github.com/ratatui-org/ratatui)
- Inspired by [lazygit](https://github.com/jesseduffield/lazygit) and [k9s](https://k9scli.io/)
- Part of the [NopalDB](https://github.com/sharop/nopaldb) ecosystem

---

**Built with**: Rust 🦀 • ratatui 🐀 • NopalDB 🌵

Maintained by the NopalDB community.

## Relación con el engine

Este repositorio nació del split de [sharop/nopaldb](https://github.com/sharop/nopaldb)
(historial git incluido). Depende del crate `nopaldb` publicado en crates.io, no de una
copia local del engine.

**Nota de acoplamiento**: NDStudio importa `nopaldb::query::nql::parser::ast` (API
profunda del parser NQL, p. ej. en `src/workbench.rs`). Un cambio breaking en el parser
del engine requiere un PR coordinado en este repo.

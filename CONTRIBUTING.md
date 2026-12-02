# Contributing to NDStudio

Thanks for your interest in contributing.

## Where to file issues

- **Engine issues** (storage, query language, indexes, transactions — anything in the
  `nopaldb` crate): file them in the engine repository,
  [sharop/nopaldb](https://github.com/sharop/nopaldb/issues).
- **App issues** (TUI, web workbench, keybindings, rendering, this repo's build/CI):
  file them here, in
  [Anxious-Mind-Group/ndbstudio](https://github.com/Anxious-Mind-Group/ndbstudio/issues).

## Development

```sh
cargo build
cargo test
cargo clippy --all-features -- -D warnings
```

The pinned toolchain lives in `rust-toolchain.toml`. NDStudio depends on the
`nopaldb` crate from crates.io; see the "Relación con el engine" section of the
README for the coupling notes.

Contributions are licensed under MPL-2.0 (see `LICENSE`). The NopalDB name and
logo are not covered by that license; see `TRADEMARKS.md`.

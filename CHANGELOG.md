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
- Write results show `edges_updated`, `nodes_unchanged` and `matched` (upsert).
- NQL highlighting knows `upsert`, `unique`, `distinct`, `taxonomy`, `hybrid`,
  `in_community` and `instanceof`; the TUI and the web editor share one list.
- `tests/engine_contract.rs`: the app's and documentation's NQL run against the
  real engine.
- Weekly CI job (`engine-latest.yml`) that builds against the newest allowed
  `nopaldb`.

### Fixed
- `upsert` was recorded as a read in the timeline and did not invalidate the
  result cache.
- `create unique index` was not treated as a schema change.
- An `update` that changed only edges did not invalidate the result cache.
- The sample-database snippet in the web reference used flags the generator no
  longer accepts (`--output`/`--force` → `--db`/`--reset`).

### Removed
- `sketch` and `commit` from editor highlighting (the engine rejects them).

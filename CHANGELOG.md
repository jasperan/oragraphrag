# Changelog

## 0.2.0

Data indexed with 0.1 has to be indexed again: run `./install.sh`, then `graphify`.

### Changed

- The database is `ghcr.io/gvenzl/oracle-free:23.26.4` (service `oracle`, container
  `oragraphrag-db`, volume `oragraphrag-db-data`). The 0.1 container and its volume are left alone.
- `install.sh` uses uv instead of conda, generates the passwords, and sets up the vector
  memory, user, embedding model and schema. The `ORAGRAPHRAG_SETUP_*` variables are gone.
- HNSW indexes fall back to IVF when the database lacks vector memory.
- The LLM also reads the passages behind the best facts.
- The default OCI model is `xai.grok-4.3`; the old id no longer exists.
- `oracleagentmemory` is an extra: `uv sync --extra memory`.

### Added

- `setup-db`, `query --explain`, `query --json`, `--version`.
- `oragraphrag_static`, a benchmark system that uses the graph without reweighting.

### Fixed

- Embedding inside the database failed because the model name was passed as a bind variable.
- Sections with long heading paths were dropped.
- `--reextract` cleared every folder instead of one.
- Entities and links shared by two folders were lost to queries scoped to the first.
- Evidence reached the LLM in database order instead of rank order.
- `graphify` counted an entity once per section instead of once.
- The 0.1 benchmark compared answer length with prompt length and gave full citation
  precision to answers without citations. Its results are withdrawn.

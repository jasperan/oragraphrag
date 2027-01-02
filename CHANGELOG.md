# Changelog

## Unreleased

### Added

- A website in `site/`, deployed to GitHub Pages.
- `llm.provider: muse_glimmer` for a local Muse-Glimmer server (OpenAI-compatible, text-only).
- Terminal UI: `ctrl+e` changes the connection, `esc` stops a run, the output scrolls, and
  `--explain` works with `--command query`.
- `query` says so when nothing is indexed, and shows that it is working.

### Changed

- `render_subgraph_html` labels entities by name instead of by id and colours the heaviest axis.
- The terminal UI run with `--command` exits with the status of that command.

### Fixed

- Terminal UI: quitting left the running command going, the last lines of output could be lost,
  long lines were cut, and the menu hid its last rows.
- Terminal UI: `r` after a rebuild asks again instead of deleting the data a second time.
- `bench --out` creates the folder before the run, not after it.

## 0.2.0

Data indexed with 0.1 has to be indexed again: run `./install.sh`, then `graphify`.

### Changed

- The database is `ghcr.io/gvenzl/oracle-free:23.26.4` (service `oracle`, container
  `oragraphrag-db`, volume `oragraphrag-db-data`). The 0.1 container and its volume are left alone.
- `install.sh` uses uv instead of conda, generates the passwords, and sets up the vector
  memory, user, embedding model and schema. The `ORAGRAPHRAG_SETUP_*` variables are gone.
- HNSW indexes fall back to IVF when the database lacks vector memory.
- The LLM also reads the passages behind the best facts.
- Link weights count when facts are ranked, links are walked both ways, and the graph ranking
  is merged with the vector ranking. Before, the weights changed the facts used for none
  of the 197 benchmark questions; now they do for 18.
- `graphify` replaces the facts of edited and deleted files, exits with 1 when a section
  fails, and keeps facts that fit none of the five axes.
- `sources` shows the folder, documents and facts after each id; `--ids` prints ids only.
- `~/.oci/config` is used before the instance principal. Unknown keys in `config.yaml` are errors.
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
- Choosing a command in the terminal UI menu quit the program.
- `install.sh` called a half-created schema ready.
- `export` gave many facts the same prompt; prompts now name the subject.
- One damaged PDF stopped the whole folder.
- `graphify` counted an entity once per section instead of once.
- The 0.1 benchmark compared answer length with prompt length and gave full citation
  precision to answers without citations. Its results are withdrawn.

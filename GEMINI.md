# OraGraphRAG

Graph RAG on Oracle AI Database 26ai: the query embedding is projected onto five ontology axes to reweight graph edges before personalized PageRank (`src/oragraphrag/`, Python 3.12, uv).
Tests: `uv run pytest` (offline). Lint: `uv run ruff check src tests scripts`.
Oracle AI Database (Property Graph + AI Vector Search) is the only store: do not add another database or vector index.
Most `oracle`-marked tests (`pytest -m oracle`) rebuild the ORAGRAPH schema (`init_db(rebuild=True)`) of whatever Oracle is at the configured DSN (default `localhost:1521`): run them only against a throwaway database.
Default database: `ghcr.io/gvenzl/oracle-free`, set up by `./install.sh` (it also gives HNSW its vector memory). Live tests need `OGR_TEST_PASSWORD`, see `tests/live.py`.

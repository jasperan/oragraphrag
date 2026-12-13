# OraGraphRAG

Oracle 23ai graph-augmented RAG: the query embedding is projected onto five ontology axes to reweight graph edges before personalized PageRank (`src/oragraphrag/`, Python 3.12, uv).
Tests: `uv run pytest` (offline). Lint: `uv run ruff check src tests`.
Oracle 23ai (Property Graph + AI Vector Search) is the only store: do not add another database or vector index.
Most `oracle`-marked tests (`pytest -m oracle`) rebuild the ORAGRAPH schema (`init_db(rebuild=True)`) of whatever Oracle is at the configured DSN (default `localhost:1521`): run them only against a throwaway database.

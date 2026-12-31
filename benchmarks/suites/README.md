# Bench suites

## oracle_docs_qa.jsonl

197 questions about the documents in `benchmarks/corpora/oracle_docs`. The questions and the
reference answers were generated and have not been checked by a person. Some multi-hop
answers draw a conclusion the documents do not state.

| Hops | Count |
|---|---|
| 1 | 80 |
| 2 | 77 |
| 3 | 30 |
| 0 (no answer in the documents) | 10 |

`oracle_docs_qa.smoke.jsonl` is a five-question version. `axis_intent.jsonl` holds 50 questions
labelled with the axis they ask about, for `scripts/eval_axes.py`.

The `graphrag` and `lightrag` systems are stubs: they need indexes built by those projects
and stop with instructions.

## Topical coverage

Eight topics:

- `vectors` — VECTOR datatype, format, precision
- `indexes` — HNSW, IVF, accuracy tuning
- `ann` — VECTOR_DISTANCE, approximate vs. exact search
- `plsql` — DBMS_VECTOR, embedding APIs, UTL_TO_CHUNKS
- `ai_vector_search` — pipeline, RAG, token accounting
- `json_duality` — views, schema, validation
- `property_graphs` — PGQL, CREATE PROPERTY GRAPH, vertex tables
- `errors` — ORA-21560, ORA-43853, ORA-51962

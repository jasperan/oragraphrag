# OraGraphRAG

Graph RAG that runs inside one Oracle AI Database. Point it at a folder of documents: it
extracts facts, links them into a property graph, and answers questions with citations. The
tables, the graph, the vector indexes and the embedding model all live in the same free
container.

![A question about why something fails gives causal links the highest weight in the graph](docs/ask-why.png)

It is for people who want to try graph retrieval on Oracle, read how it works, or measure it
against plain vector search. What makes it different is that the question sets the weight of
each link: ask *why* and causal links count more, ask *when* and temporal ones do.

## Quickstart

You need Docker, [uv](https://docs.astral.sh/uv/getting-started/installation/), about 5 GB of
disk, and an LLM: [OCI Generative AI](#llm) by default, or a local Ollama model.

```bash
git clone https://github.com/jasperan/oragraphrag && cd oragraphrag
./install.sh
uv run oragraphrag graphify benchmarks/corpora/oracle_docs
uv run oragraphrag query "Why does creating a VECTOR column in the SYSTEM tablespace fail?"
```

```text
Creating a VECTOR column in the SYSTEM tablespace fails with ORA-43853 because
that tablespace uses manual segment space management [P2, P4], but the VECTOR
storage layout requires automatic segment space management [P8].

Citations:
  [P2] errors.md#Common AI Vector Search Errors / ORA-43853
  [P4] errors.md#Common AI Vector Search Errors / ORA-43853
  [P8] errors.md#Common AI Vector Search Errors / ORA-43853
```

`install.sh` starts [`gvenzl/oracle-free`](https://github.com/gvenzl/oci-oracle-free)
(Oracle AI Database 26ai Free), gives HNSW indexes their vector memory, creates the
application user with a generated password in `.env`, loads the embedding model and creates
the schema. It takes under a minute once the image is downloaded, and it is safe to run
again. If port 1521 is taken: `ORACLE_PORT=1621 ./install.sh`.

## Commands

| Command | What it does |
|---|---|
| `graphify <folder>` | Index Markdown, text and PDF files. Sections already indexed are skipped; `--reextract` starts the folder over |
| `query "..."` | Answer with citations. `--explain` shows the weights and links used, `--source <folder>` searches one folder, `--json` prints everything |
| `sources` | List what is indexed |
| `export --out train.jsonl` | Write the graph as JSONL for fine-tuning |
| `bench` | Compare retrieval systems on a question suite |
| `setup-db`, `init-db` | Create the user and the schema (`install.sh` runs both) |

There is also a terminal UI (`cd gotui && go run .`) and a Claude Code command,
[`/graphify`](.claude/skills/graphify/README.md).

## How it works

1. **Ingest.** The LLM turns each section into short facts, each with
   subject-predicate-object links. Every link gets one of five axes: causal, taxonomic,
   temporal, definitional or exemplification. Facts, entities and vectors are written to
   tables, and `CREATE PROPERTY GRAPH` puts a graph over them.
2. **Weigh.** The question's vector is compared with one vector per axis, and each link is
   scaled by its axis:

   ```text
   amp(axis)    = sigmoid(alpha * cos(question, axis) + beta)
   weight(link) = base_weight(link) * amp(axis of link)
   ```
3. **Walk.** Vector search finds the starting entities and facts, a graph query collects
   their neighbourhood, and personalized PageRank ranks it with those weights.
4. **Answer.** The LLM reads the best facts and the passages they came from, and cites the
   facts. If they do not answer the question it says so.

`query --explain` prints steps 2 and 3 for your own question.

## Benchmark

Does weighting the graph by the question beat plain vector search? **Not on this corpus.**
All three systems score about the same.

| System | Correctness (0-4) | 1 hop | 2 hops | 3 hops | Evidence recall | Prompt tokens | Latency |
|---|---|---|---|---|---|---|---|
| Vector search only | 2.63 | 3.78 | 1.75 | 1.37 | 0.95 | 1334 | 5.5 s |
| Graph, fixed weights | 2.58 | 3.79 | 1.71 | 1.13 | 0.94 | 1285 | 5.4 s |
| Graph, weights set by the question (default) | 2.55 | 3.74 | 1.74 | 0.97 | 0.94 | 1285 | 5.5 s |

197 questions over 8 short documents on Oracle vector search: 80 one-hop, 77 two-hop, 30
three-hop and 10 that the documents cannot answer. All systems use the same facts, LLM
(Grok 4.3) and answer prompt, and the LLM also grades. Token counts are estimates (characters
divided by 4), and latency was measured with 8 questions in parallel. One run on the container
above.

What to take from it:

- The corpus is small enough that vector search already finds the right section 95% of the
  time, so the graph has little left to add. A larger corpus could turn out differently; it
  has not been measured.
- 49 of the 187 answerable questions are refused by all three systems, every one of them two-
  or three-hop. Many ask for a conclusion the documents do not state.
- The questions and reference answers were generated, not written by a person.

Per-question results are in [`benchmark_results.json`](benchmark_results.json). To repeat it:

```bash
uv run oragraphrag bench --suite benchmarks/suites/oracle_docs_qa.jsonl \
  --systems naive_rag,oragraphrag_static,oragraphrag --concurrency 8 --out results.json
```

## Configuration

`config.yaml` holds every setting, with comments, and `.env` holds the connection. Any
setting can be overridden from the environment, for example `OGR__RETRIEVAL__AMPLITUDE__ALPHA=4.0`.

### LLM

- **OCI Generative AI** (default, Grok 4.3): signs in with `~/.oci/config`. Export
  `OCI_COMPARTMENT_ID`.
- **Ollama**: `docker compose --profile ollama up -d`, pull a model, and set
  `OGR__LLM__PROVIDER=ollama`. Small models extract fewer facts.

### Your own Oracle database

Run `./install.sh --no-db`, set `OGR__ORACLE__*` in `.env`, then `uv run oragraphrag setup-db`
(with `ORACLE_ADMIN_PASSWORD`, and `--admin-user ADMIN` on Autonomous Database),
`./scripts/load-model.sh` and `uv run oragraphrag init-db`. It needs 23ai or later.

### Vector indexes

HNSW is the default. It lives in vector memory, which the container starts with at 0, so
`install.sh` sets `vector_memory_size` to 512 MB and restarts the database once. On a database
without enough of it, `init-db` builds IVF indexes instead and says so.

### Data

The database keeps its files in a Docker volume. `docker compose down` leaves it in place;
`docker compose down -v` deletes it.

## Upgrading from 0.1

The schema, the container and the default index changed, so 0.1 data has to be indexed again.
See [CHANGELOG.md](CHANGELOG.md).

## Development

```bash
uv run pytest                                # offline
uv run ruff check src tests scripts
(cd gotui && go test ./...)
OGR_TEST_PASSWORD=... uv run pytest -m "oracle or llm"   # rebuilds the schema of that user
```

The live tests need a throwaway database user; see [`tests/live.py`](tests/live.py).
`paper/` is an unfinished draft of a write-up, and `notebooks/` draws the graph and the
weights.

## License

MIT

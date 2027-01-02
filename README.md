# OraGraphRAG

Graph RAG that runs inside one Oracle AI Database. Point it at a folder of documents: it
extracts facts, links them into a property graph, and answers questions with citations. The
tables, the graph, the vector indexes and the embedding model all live in the same free
container.

[Website](https://jasperan.github.io/oragraphrag/) · [Quickstart](#quickstart) · [Benchmark](#benchmark)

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
that tablespace uses manual segment space management [P2, P3, P16], which the
VECTOR storage layout does not support [P3]. A USERS tablespace with SEGMENT
SPACE MANAGEMENT AUTO is required instead [P1].

Citations:
  [P1] errors.md#Common AI Vector Search Errors / ORA-43853
  [P2] errors.md#Common AI Vector Search Errors / ORA-43853
  [P3] errors.md#Common AI Vector Search Errors / ORA-43853
  [P16] errors.md#Common AI Vector Search Errors / ORA-43853
```

`install.sh` starts [`gvenzl/oracle-free`](https://github.com/gvenzl/oci-oracle-free)
(Oracle AI Database 26ai Free), gives HNSW indexes their vector memory, creates the
application user with a generated password in `.env`, loads the embedding model and creates
the schema. It takes about a minute once the image and the model are downloaded, and it is safe to run
again. If port 1521 is taken: `ORACLE_PORT=1621 ./install.sh`.

## Commands

| Command | What it does |
|---|---|
| `graphify <folder>` | Index Markdown, text and PDF files. Run it again after edits: new sections are added, changed and deleted ones are replaced, the rest is skipped |
| `query "..."` | Answer with citations. `--explain` shows the weights, links and facts used, `--source <folder>` searches one folder, `--json` prints everything |
| `sources` | List the indexed folders |
| `export --out train.jsonl` | Write the graph as JSONL for fine-tuning |
| `bench` | Compare retrieval systems on a question suite |
| `setup-db`, `init-db` | Create the user and the schema (`install.sh` runs both) |

There is also a terminal UI (`cd gotui && go run .`) and a Claude Code command,
[`/graphify`](.claude/skills/graphify/README.md).

## How it works

1. **Ingest.** The LLM turns each section into short facts, each with
   subject-predicate-object links where they apply. Every link gets one of five axes: causal, taxonomic,
   temporal, definitional or exemplification. Facts, entities and vectors are written to
   tables, and `CREATE PROPERTY GRAPH` puts a graph over them.
2. **Weigh.** The question's vector is compared with one vector per axis, and each link is
   scaled by its axis:

   ```text
   amp(axis)    = sigmoid(alpha * cos(question, axis) + beta)
   weight(link) = base_weight(link) * amp(axis of link)
   ```
3. **Walk.** Vector search finds the starting entities and facts, a graph query collects
   their neighbourhood, and personalized PageRank ranks it with those weights. That ranking
   is merged with the plain vector ranking.
4. **Answer.** The LLM reads the best facts and the passages they came from, and cites the
   facts. If they do not answer the question it says so.

`query --explain` prints steps 2 and 3 for your own question.

## Benchmark

Does weighting the graph by the question beat plain vector search? **Not on this corpus.**
The three systems are within noise of each other.

| System | Correctness (0-4) | 1 hop | 2 hops | 3 hops | Evidence recall | Prompt tokens | Latency |
|---|---|---|---|---|---|---|---|
| Vector search only | 2.53 | 3.75 | 1.66 | 1.53 | 0.94 | 1313 | 5.5 s |
| Graph, fixed weights | 2.57 | 3.75 | 1.78 | 1.43 | 0.94 | 1268 | 5.6 s |
| Graph, weights set by the question (default) | 2.49 | 3.81 | 1.56 | 1.37 | 0.94 | 1268 | 6.0 s |

The score is the mean over 187 questions about 8 short documents on Oracle vector search: 80
one-hop, 77 two-hop and 30 three-hop. Another 10 questions have no answer in the documents,
and every system declined all of them. All systems use the same facts, LLM (Grok 4.3) and
answer prompt, and the LLM also grades. Tokens are estimates (characters divided by 4), and
latency was measured with 8 questions in parallel on a machine that was also doing other
work, so read it as a rough figure. One run, on the container above.

What to take from it:

- Weighted minus vector-only is -0.04, with a 95% bootstrap interval of -0.17 to +0.08.
  Weighted minus fixed weights is -0.07 (-0.18 to +0.03).
- The corpus is too small to show much. Vector search already finds 94% of the right sections,
  and the weights change which facts reach the LLM for 18 of the 197 questions; for most of the
  others they only change the order. A larger corpus has not been measured.
- 52 answerable questions are refused by all three systems, every one of them two- or
  three-hop. Many ask for a conclusion the documents do not state.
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
  `OCI_COMPARTMENT_ID`. Without that file it uses the instance principal of an OCI machine.
- **Ollama**: `docker compose --profile ollama up -d`, pull a model, and set
  `OGR__LLM__PROVIDER=ollama`. Small models extract fewer facts.
- **Muse-Glimmer** (local, opt-in): set `OGR__LLM__PROVIDER=muse_glimmer` (or
  `llm.provider: muse_glimmer` in `config.yaml`). It talks to an OpenAI-compatible server
  at `http://127.0.0.1:8020/v1` with model `muse-glimmer` and no API key, a 600 s
  timeout, `max_tokens` 4096, `reasoning_effort: low` and the server's own sampling
  settings; change the URL with `OGR__LLM__MUSE_GLIMMER__BASE_URL`. The model is text-only
  and has no embeddings; it does not run in Ollama or llama.cpp, and needs its own server
  (ExLlamaV3 through TabbyAPI, about 8.7 GB of free GPU memory). Add `--served-model-name muse-glimmer --port 8020 --disable-auth true --max-seq-len 32768` to the model page's
  TabbyAPI start command, and keep it on `127.0.0.1`, because it has no login. It always thinks first,
  so keep `max_tokens` at 4096 or more: a smaller budget returns no answer. See
  [oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR](https://huggingface.co/oracomputing/Muse-Glimmer-1.5-30B-Ora-1.9bpw-OR).

### Your own Oracle database

Run `./install.sh --no-db`, set `OGR__ORACLE__*` and `ORACLE_ADMIN_PASSWORD` in `.env`, then run
`uv run oragraphrag setup-db` (with `--admin-user ADMIN` on Autonomous Database),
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

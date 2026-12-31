---
name: graphify
description: Ingest the current folder into the OraGraphRAG property graph on Oracle AI Database. Triggers when the user types /graphify or asks to graphify, ingest, or index a folder/codebase into the knowledge graph.
---

# /graphify: ingest the current folder into OraGraphRAG

`OGR_HOME` is the path of the oragraphrag clone. Its `.env` and `config.yaml` hold the
connection, so every command runs from there. If `OGR_HOME` is not set, ask for the path.

## Check first

```bash
docker inspect -f '{{.State.Health.Status}}' oragraphrag-db   # healthy, unless they use their own database
(cd "$OGR_HOME" && uv run oragraphrag sources)                 # connects and lists what is indexed
```

If the second command fails, show its message and stop. `./install.sh` in `$OGR_HOME` sets
up the database.

## Run

```bash
folder="$(pwd)"; (cd "$OGR_HOME" && uv run oragraphrag graphify "$folder")
```

It blocks until done and prints counts as JSON. Run it again after edits: changed and deleted
sections are replaced, the rest is skipped. Exit code 1 means some sections failed; running
it again retries them.

## Report

In one short paragraph: the `source_id`, how many propositions and relations were stored,
how many buffers failed (details in `$OGR_HOME/logs/extract-failures.jsonl`), and that
`oragraphrag query "..." --source "<folder>"` asks only this folder. If the command failed,
show the error.

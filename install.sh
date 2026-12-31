#!/usr/bin/env bash
# From a fresh clone to a ready database: Python env, .env, Oracle container, application
# user, embedding model, schema. Safe to run again.
#
#   ./install.sh               everything
#   ./install.sh --no-db       only the Python environment and .env (bring your own database)
#   ORACLE_PORT=1621 ./install.sh   when 1521 is taken (first run only: it is saved in .env)
set -euo pipefail
cd "$(dirname "$0")"

say()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

with_db=1
case "${1:-}" in
  "") ;;
  --no-db) with_db=0 ;;
  *) fail "unknown option $1 (only --no-db)" ;;
esac

command -v uv >/dev/null || fail "uv is required: https://docs.astral.sh/uv/getting-started/installation/"

say "Python environment"
uv sync --quiet

[ -f config.yaml ] || cp config.yaml.example config.yaml

if [ ! -f .env ]; then
  say "writing .env with generated passwords"
  password() { printf 'Og%sZ9' "$(od -An -N10 -tx1 /dev/urandom | tr -d ' \n')"; }
  port="${ORACLE_PORT:-1521}"
  (
    umask 077
    sed -e "s|^ORACLE_PORT=.*|ORACLE_PORT=$port|" \
        -e "s|^ORACLE_ADMIN_PASSWORD=.*|ORACLE_ADMIN_PASSWORD=$(password)|" \
        -e "s|^OGR__ORACLE__PASSWORD=.*|OGR__ORACLE__PASSWORD=$(password)|" \
        -e "s|^OGR__ORACLE__DSN=.*|OGR__ORACLE__DSN=localhost:$port/FREEPDB1|" \
        .env.example > .env
  )
fi

if [ "$with_db" = 0 ]; then
  say "done. Next: README, Your own Oracle database"
  exit 0
fi

command -v docker >/dev/null || fail "docker is required (or use --no-db)"
set -a; . ./.env; set +a

say "starting Oracle (first run downloads a 4 GB image)"
docker compose up -d oracle
wait_ready() {
  for _ in $(seq 1 200); do
    [ "$(docker inspect -f '{{.State.Health.Status}}' oragraphrag-db)" = healthy ] && return
    sleep 3
  done
  fail "not healthy after 10 minutes: docker logs oragraphrag-db"
}
sysdba() {
  printf 'whenever sqlerror exit failure\nset heading off feedback off pagesize 0\n%s\n' "$1" |
    docker exec -i oragraphrag-db sqlplus -s / as sysdba
}
say "waiting for the database"
wait_ready

# HNSW indexes live in vector memory. It is 0 in this image and only changes with a restart.
# 512M of the 1.5 GB SGA; above 1024M the database does not open.
pool="$(sysdba "select value from v\$parameter where name = 'vector_memory_size';" | tr -d '[:space:]')" ||
  fail "could not read vector_memory_size: docker logs oragraphrag-db"
if [ "$pool" = 0 ]; then
  say "vector memory for HNSW indexes (restarts the database)"
  sysdba 'alter system set vector_memory_size=512M scope=spfile;' || fail "could not set vector_memory_size"
  docker restart -t 120 oragraphrag-db >/dev/null
  wait_ready
fi

say "application user"
uv run oragraphrag setup-db
./scripts/load-model.sh

state="$(uv run python -c '
from oragraphrag.cli import _load_config
from oragraphrag.graph import GraphStore
s = GraphStore(_load_config(None)); s.connect()
print(s.schema_state())')" || fail "could not read the schema"
case "$state" in
  ready) say "schema already there, left as it is" ;;
  missing) say "schema, indexes and property graph"; uv run oragraphrag init-db ;;
  *) say "an earlier setup was interrupted, creating the schema again"
     uv run oragraphrag init-db --rebuild ;;
esac

say "ready. Try: uv run oragraphrag graphify benchmarks/corpora/oracle_docs"

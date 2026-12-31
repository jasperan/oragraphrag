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
  # 12-30 characters with upper, lower and digit, as Autonomous Database requires.
  password() { printf 'Og%sZ9' "$(od -An -N10 -tx1 /dev/urandom | tr -d ' \n')"; }
  port="${ORACLE_PORT:-1521}"
  (
    umask 077
    sed -e "s|^ORACLE_PORT=.*|ORACLE_PORT=$port|" \
        -e "s|^ADB_ADMIN_PASSWORD=.*|ADB_ADMIN_PASSWORD=$(password)|" \
        -e "s|^ADB_WALLET_PASSWORD=.*|ADB_WALLET_PASSWORD=$(password)|" \
        -e "s|^OGR__ORACLE__PASSWORD=.*|OGR__ORACLE__PASSWORD=$(password)|" \
        -e "s|^OGR__ORACLE__DSN=.*|OGR__ORACLE__DSN=localhost:$port/myatp|" \
        .env.example > .env
  )
fi

if [ "$with_db" = 0 ]; then
  say "done; set OGR__ORACLE__* in .env, then: uv run oragraphrag init-db"
  exit 0
fi

command -v docker >/dev/null || fail "docker is required (or use --no-db)"
set -a; . ./.env; set +a

say "starting Oracle (first run downloads a 12 GB image)"
docker compose up -d adb-free
say "waiting for the database"
for i in $(seq 1 120); do
  state="$(docker inspect -f '{{.State.Health.Status}}' oragraphrag-adb-free)"
  [ "$state" = healthy ] && break
  [ "$i" = 120 ] && fail "not healthy after 10 minutes: docker logs oragraphrag-adb-free"
  sleep 5
done

say "application user"
uv run oragraphrag setup-db
./scripts/load-model.sh

if uv run python -c '
import sys
from oragraphrag.cli import _load_config
from oragraphrag.graph import GraphStore
s = GraphStore(_load_config(None)); s.connect()
sys.exit(0 if "ENTITY" in s.list_tables() else 1)'; then
  say "schema already there, left as it is"
else
  say "schema, indexes and property graph"
  uv run oragraphrag init-db
fi

say "ready. Try: uv run oragraphrag graphify benchmarks/corpora/oracle_docs"

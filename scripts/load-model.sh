#!/usr/bin/env bash
# Load the embedding model into the database, so VECTOR_EMBEDDING runs next to the data.
# The database image ships without one. onnx2oracle builds the ONNX file from Hugging Face and
# checks the database's vectors against the original model.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && { set -a; . ./.env; set +a; }

: "${OGR__ORACLE__PASSWORD:?set it in .env}"
user="${OGR__ORACLE__USERNAME:-ORAGRAPH}"
# onnx2oracle reads the connection from the environment, which keeps it out of `ps`.
export ORACLE_DSN="$user/$OGR__ORACLE__PASSWORD@${OGR__ORACLE__DSN:-localhost:1521/FREEPDB1}"

if uv run python - <<'PY'
import sys
from oragraphrag.cli import _load_config
from oragraphrag.graph import GraphStore
s = GraphStore(_load_config(None)); s.connect()
sys.exit(0 if "ALL_MINILM_L12_V2" in s.embedding_models() else 1)
PY
then
  echo "ALL_MINILM_L12_V2 is already loaded"
  exit 0
fi
# onnxruntime-extensions has no wheel for Python 3.14 yet.
exec uvx --python 3.12 onnx2oracle@0.3.0 load all-MiniLM-L12-v2 --name ALL_MINILM_L12_V2

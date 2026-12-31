"""How often does the strongest axis match what a question asks for?

    uv run python scripts/eval_axes.py

Compares axis vectors built from descriptions (0.1) with the ones built from example
questions, on the 50 labelled questions in benchmarks/suites/axis_intent.jsonl. Needs the
configured embedding provider, no LLM.
"""

import asyncio
import json
from pathlib import Path

import numpy as np

from oragraphrag.axes import AXIS_DESCRIPTIONS, ONTOLOGY_AXIS_NAMES
from oragraphrag.cli import _load_config
from oragraphrag.embed import Embedder, build_axis_vectors
from oragraphrag.embed_backends import build_embed_backend
from oragraphrag.graph import GraphStore

SUITE = Path(__file__).parents[1] / "benchmarks/suites/axis_intent.jsonl"


async def main() -> None:
    cfg = _load_config(None)
    store = GraphStore(cfg)
    store.connect()
    emb = Embedder(cfg, build_embed_backend(cfg, store))
    items = [json.loads(line) for line in SUITE.read_text().splitlines()]
    questions = await emb.embed([i["question"] for i in items])
    truth = np.array([ONTOLOGY_AXIS_NAMES.index(i["axis"]) for i in items])
    built = await build_axis_vectors(emb)
    candidates = {
        "descriptions": await emb.embed([AXIS_DESCRIPTIONS[n] for n in ONTOLOGY_AXIS_NAMES]),
        "questions": np.stack([built[n] for n in ONTOLOGY_AXIS_NAMES]),
    }
    alpha, beta = cfg.retrieval.amplitude.alpha, cfg.retrieval.amplitude.beta
    for label, axes in candidates.items():
        weights = 1 / (1 + np.exp(-(alpha * questions @ axes.T + beta)))
        right = weights.argmax(axis=1) == truth
        own = weights[np.arange(len(truth)), truth]
        rest = (weights.sum(axis=1) - own) / (weights.shape[1] - 1)
        per_axis = ", ".join(
            f"{n} {right[truth == k].mean():.0%}" for k, n in enumerate(ONTOLOGY_AXIS_NAMES)
        )
        print(f"{label:13} right axis {right.mean():.0%}, margin {(own - rest).mean():.2f}")
        print(f"{'':13} {per_axis}")
    store.close()


asyncio.run(main())

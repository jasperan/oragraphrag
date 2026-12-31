"""OraGraphRAG in the bench harness, with and without query-conditioned reweighting."""

from __future__ import annotations

import time
from types import SimpleNamespace

from oragraphrag.config import Config


async def run(question: str, cfg: Config) -> dict:
    from oragraphrag.bench.record import result_record
    from oragraphrag.embed import Embedder, build_axis_vectors
    from oragraphrag.embed_backends import build_embed_backend
    from oragraphrag.graph import GraphStore
    from oragraphrag.llm import LLM
    from oragraphrag.pipeline_query import QueryPipeline

    store = GraphStore(cfg)
    store.connect()
    try:
        emb = Embedder(cfg, backend=build_embed_backend(cfg, store))
        axes = await build_axis_vectors(emb)
        async with LLM(cfg) as llm:
            pipeline = QueryPipeline(
                cfg=cfg, graph=store, embedder=emb, llm=llm, axis_vectors=axes
            )
            t0 = time.perf_counter()
            result = await pipeline.query(question)
            latency_ms = (time.perf_counter() - t0) * 1000
        return result_record(question, result.answer, result.evidence, latency_ms)
    finally:
        store.close()


async def _run_static(question: str, cfg: Config) -> dict:
    """Ablation: the same graph walk with every axis weighted equally."""
    static = cfg.model_copy(deep=True)
    static.retrieval.amplitude.alpha = 0.0
    static.retrieval.amplitude.beta = 0.0
    return await run(question, static)


static_weights = SimpleNamespace(run=_run_static)

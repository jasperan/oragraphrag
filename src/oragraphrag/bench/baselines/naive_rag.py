"""Vector-only baseline: the nearest propositions, no graph.

Same store, same number of propositions, same prompt and same LLM as OraGraphRAG, so the
only difference left is how the evidence was chosen.
"""

from __future__ import annotations

import time

from oragraphrag.config import Config


async def run(question: str, cfg: Config) -> dict:
    from oragraphrag.answer import Answerer
    from oragraphrag.bench.record import result_record
    from oragraphrag.embed import Embedder
    from oragraphrag.embed_backends import build_embed_backend
    from oragraphrag.graph import GraphStore
    from oragraphrag.llm import LLM

    store = GraphStore(cfg)
    store.connect()
    try:
        emb = Embedder(cfg, backend=build_embed_backend(cfg, store))
        async with LLM(cfg) as llm:
            answerer = Answerer(
                llm=llm,
                token_budget=cfg.answer.token_budget,
                max_passages=cfg.answer.max_passages,
            )
            t0 = time.perf_counter()
            q_vec = (await emb.embed([question]))[0]
            seeds = store.vector_search_propositions(
                query_vec=q_vec.tolist(), k=cfg.retrieval.pagerank.top_m_entities
            )
            evidence = store.fetch_propositions([s["id"] for s in seeds])
            answer = await answerer.answer(question=question, propositions=evidence)
            latency_ms = (time.perf_counter() - t0) * 1000
        return result_record(answer, evidence, latency_ms)
    finally:
        store.close()

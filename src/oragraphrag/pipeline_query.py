"""End-to-end query: embed -> seeds -> subgraph -> reweight -> ppr -> assemble -> answer.

The CLI calls `QueryPipeline.query(question)` per user query. The
pipeline reads the ontology axis vectors once at construction (loaded from
Oracle by the caller) so subsequent queries don't re-embed the canonical
axis descriptions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from oragraphrag.answer import Answerer, AnswerResult
from oragraphrag.config import Config
from oragraphrag.retrieve import (
    assemble_propositions,
    compute_amplitudes,
    reweight_edges,
    spreading_activation,
)


@dataclass(slots=True)
class QueryResult:
    answer: AnswerResult
    amplitudes: dict[str, float]
    edges_used: list[dict[str, Any]]
    latency_ms: dict[str, float]
    evidence: list[dict[str, Any]] = field(default_factory=list)

    def citation_lines(self) -> list[str]:
        """One line per cited proposition, labelled with the [P#] used in the answer."""
        cited = {c.proposition_id for c in self.answer.citations}
        return [
            f"[P{n}] {p['source_doc']}#{p['source_span']}"
            for n, p in enumerate(self.evidence, start=1)
            if bytes(p["id"]) in cited
        ]

    def as_dict(self) -> dict[str, Any]:
        cited = {c.proposition_id for c in self.answer.citations}
        return {
            "answer": self.answer.text,
            "amplitudes": self.amplitudes,
            "evidence": [
                {
                    "label": f"P{n}",
                    "id": bytes(p["id"]).hex(),
                    "text": p["text"],
                    "source": f"{p['source_doc']}#{p['source_span']}",
                    "cited": bytes(p["id"]) in cited,
                }
                for n, p in enumerate(self.evidence, start=1)
            ],
            "edges": [
                {
                    "subject": e.get("src_name"),
                    "predicate": e["predicate"],
                    "object": e.get("dst_name"),
                    "axis": e["ontology_axis"],
                    "base_weight": e["base_weight"],
                    "weight": e["weight"],
                }
                for e in sorted(self.edges_used, key=lambda e: -e["weight"])
            ],
            "latency_ms": self.latency_ms,
        }


class QueryPipeline:
    def __init__(
        self,
        *,
        cfg: Config,
        graph: Any,
        embedder: Any,
        llm: Any,
        axis_vectors: dict[str, np.ndarray],
        source_filter: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.graph = graph
        self.embedder = embedder
        self.llm = llm
        self.axis_vectors = {k: np.asarray(v, dtype=np.float32) for k, v in axis_vectors.items()}
        self.source_filter = source_filter
        self._answerer = Answerer(
            llm=llm,
            token_budget=cfg.answer.token_budget,
            max_passages=cfg.answer.max_passages,
        )

    async def query(self, question: str) -> QueryResult:
        t: dict[str, float] = {}

        t0 = time.perf_counter()
        q_emb = (await self.embedder.embed([question]))[0]
        t["embed_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        q_list = q_emb.tolist()
        ent_seeds = self.graph.vector_search_entities(
            query_vec=q_list,
            k=self.cfg.retrieval.seed_k_entities,
            source_filter=self.source_filter,
        )
        prop_seeds = self.graph.vector_search_propositions(
            query_vec=q_list,
            k=self.cfg.retrieval.seed_k_propositions,
            source_filter=self.source_filter,
        )
        t["seed_ms"] = (time.perf_counter() - t0) * 1000

        seed_ids = [s["id"] for s in ent_seeds]
        # Map proposition id -> similarity (1 - distance); used by assemble_propositions.
        seed_sims = {p["id"]: 1.0 - float(p["distance"]) for p in prop_seeds}

        t0 = time.perf_counter()
        edges = self.graph.pgql_subgraph(
            seed_ids=seed_ids,
            max_edges=self.cfg.retrieval.max_subgraph_edges,
            source_filter=self.source_filter,
        )
        if self.source_filter is not None:
            # An edge can be supported by several sources; only this one's evidence counts.
            in_scope = self.graph.propositions_in_source(self.source_filter)
            for e in edges:
                e["support_propositions"] = [
                    p for p in e["support_propositions"] if bytes.fromhex(p) in in_scope
                ]
        t["subgraph_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        amps = compute_amplitudes(
            q_emb,
            self.axis_vectors,
            alpha=self.cfg.retrieval.amplitude.alpha,
            beta=self.cfg.retrieval.amplitude.beta,
        )
        # Degenerate-amplitude fallback. If every axis amplitude is saturated at
        # one extreme, the query carries no differential signal across axes --
        # fall back to uniform 1.0 so PR runs on base weights alone.
        if all(a < 0.05 for a in amps.values()) or all(a > 0.95 for a in amps.values()):
            amps = dict.fromkeys(amps, 1.0)
        reweighted = reweight_edges(edges, amps)
        t["reweight_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        activations = spreading_activation(
            reweighted,
            seed_ids=seed_ids,
            damping=self.cfg.retrieval.pagerank.damping,
        )
        t["ppr_ms"] = (time.perf_counter() - t0) * 1000

        picked = assemble_propositions(
            reweighted,
            activations,
            seed_sims,
            top_m=self.cfg.retrieval.pagerank.top_m_entities,
        )
        # Union with vector-seed propositions so direct vector matches always
        # surface even when no graph activation reaches them. This rescues
        # questions whose entity names were canonicalized to verbose strings
        # by the extractor and therefore don't seed the graph walk.
        for pid in seed_sims:
            if pid not in picked:
                picked.append(pid)
        # Cap at a sensible limit so the answer prompt stays within budget.
        picked = picked[: self.cfg.retrieval.pagerank.top_m_entities]
        props = (
            self.graph.fetch_propositions(picked, source_filter=self.source_filter)
            if picked
            else []
        )

        t0 = time.perf_counter()
        ans = await self._answerer.answer(question=question, propositions=props)
        t["answer_ms"] = (time.perf_counter() - t0) * 1000

        return QueryResult(
            answer=ans,
            amplitudes=amps,
            edges_used=reweighted,
            latency_ms=t,
            evidence=props,
        )

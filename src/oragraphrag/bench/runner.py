"""Run a BenchSuite against one or more baseline systems and aggregate metrics.

Each per-question record carries: id, hops, correctness (0-4 judge score), citation P/R,
evidence recall, refused, latency_ms, tokens and the answer. Precision is None when an
answer cites nothing: a refusal is not a precise answer, and is counted as a refusal.
Each system aggregate carries means and medians over those records, plus the records.
"""

from __future__ import annotations

import asyncio
import json
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from oragraphrag.bench.baselines import REGISTRY
from oragraphrag.bench.metrics import citation_pr, judge_call
from oragraphrag.config import Config
from oragraphrag.llm import LLM, LLMError


@dataclass(slots=True)
class BenchSuite:
    items: list[dict]


def load_suite(path: str | Path) -> BenchSuite:
    """Load a JSONL bench suite. Blank lines are skipped."""
    raw = Path(path).read_text()
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return BenchSuite(items=items)


async def _run_one(system: str, question: str, cfg: Config) -> dict:
    """Dispatch one question to one baseline."""
    return await REGISTRY[system].run(question, cfg)


async def run_suite(
    cfg: Config,
    *,
    suite: str,
    systems: Iterable[str],
    limit: int | None,
    concurrency: int = 1,
) -> dict:
    """Run every baseline in `systems` over the suite; return per-system aggregates."""
    items = load_suite(suite).items
    if limit:
        items = items[:limit]
    gate = asyncio.Semaphore(concurrency)

    async with LLM(cfg) as judge_llm:

        async def ask(system: str, it: dict) -> dict:
            async with gate:
                try:
                    out = await _run_one(system, it["question"], cfg)
                    score = await judge_call(
                        it["question"], it["gold_answer"], out["answer"], judge_llm
                    )
                except LLMError as e:
                    return {"id": it.get("id"), "hops": it.get("hops", 1), "error": str(e)}
            gold, cited = it.get("gold_doc_ids", []), out.get("citations", [])
            precision, recall = citation_pr(gold=gold, pred=cited)
            _, evidence_recall = citation_pr(gold=gold, pred=out.get("retrieved", []))
            return {
                "id": it.get("id"),
                "hops": it.get("hops", 1),
                "correctness": score,
                "citation_precision": precision if cited else None,
                "citation_recall": recall if gold else None,
                "evidence_recall": evidence_recall if gold else None,
                "refused": out.get("refused", False),
                "latency_ms": out["latency_ms"],
                "tokens": out.get("tokens", 0),
                "answer": out["answer"],
            }

        results = {
            system: _aggregate(await asyncio.gather(*(ask(system, it) for it in items)))
            for system in systems
        }

    return {
        "suite": suite,
        "config": {
            "llm": cfg.llm.oci_grok.model
            if cfg.llm.provider == "oci_grok"
            else cfg.llm.muse_glimmer.model
            if cfg.llm.provider == "muse_glimmer"
            else cfg.llm.ollama.model,
            "embeddings": f"{cfg.embeddings.provider}, {cfg.embeddings.dim} dimensions",
            "evidence_per_question": cfg.retrieval.pagerank.top_m_entities,
            "concurrency": concurrency,
        },
        "systems": results,
    }


def _mean(values: Iterable[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(statistics.fmean(known), 4) if known else None


def _aggregate(per_q: list[dict]) -> dict:
    """Summarise a single system's per-question results. LLM failures are counted apart."""
    records = per_q
    per_q = [q for q in records if "error" not in q]
    errors = len(records) - len(per_q)
    if not per_q:
        return {"n": 0, "errors": errors, "per_question": records}
    answerable = [q for q in per_q if q["hops"] != 0]
    return {
        "n": len(per_q),
        "errors": errors,
        "mean_correctness": _mean(q["correctness"] for q in per_q),
        "median_correctness": statistics.median(q["correctness"] for q in per_q),
        "correctness_by_hops": {
            str(h): _mean(q["correctness"] for q in per_q if q["hops"] == h)
            for h in sorted({q["hops"] for q in per_q})
        },
        "wrong_refusals": sum(q["refused"] for q in answerable),
        "mean_citation_precision": _mean(q["citation_precision"] for q in per_q),
        "mean_citation_recall": _mean(q["citation_recall"] for q in per_q),
        "mean_evidence_recall": _mean(q["evidence_recall"] for q in per_q),
        "median_latency_ms": statistics.median(q["latency_ms"] for q in per_q),
        "median_tokens": statistics.median(q["tokens"] for q in per_q),
        "per_question": records,
    }

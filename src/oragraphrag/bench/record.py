"""The record every in-house baseline returns, so all systems are measured the same way."""

from __future__ import annotations

from oragraphrag.answer import NO_INFO, AnswerResult


def result_record(
    question: str, answer: AnswerResult, evidence: list[dict], latency_ms: float
) -> dict:
    evidence_chars = len(question) + sum(len(p["text"]) for p in evidence)
    return {
        "answer": answer.text,
        "citations": sorted({f"{c.source_doc}#{c.source_span}" for c in answer.citations}),
        "retrieved": [f"{p['source_doc']}#{p['source_span']}" for p in evidence],
        "refused": NO_INFO in answer.text,
        "latency_ms": latency_ms,
        # What the LLM reads: question plus evidence, at four characters per token.
        "tokens": evidence_chars // 4,
    }

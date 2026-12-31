"""Baseline registry used by the bench runner.

REGISTRY is keyed on the system name (CLI flag value) and maps to a module
that exposes `async def run(question: str, cfg: Config) -> dict`.

oragraphrag_static is the ablation with reweighting off. graphrag and lightrag need an index
built by those projects first and raise a clear error without one.
"""

from . import graphrag, lightrag, naive_rag, oragraphrag

REGISTRY = {
    "naive_rag": naive_rag,
    "graphrag": graphrag,
    "lightrag": lightrag,
    "oragraphrag": oragraphrag,
    "oragraphrag_static": oragraphrag.static_weights,
}

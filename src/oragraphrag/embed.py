"""Embedding adapter. Wraps Oracle 23ai VECTOR_EMBEDDING / Ollama / sentence-transformers.

Concrete backends live in `embed_backends.py`. Callers inject a backend that
exposes `dim: int` and `async embed(texts) -> np.ndarray`.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol

import numpy as np

from oragraphrag.axes import AXIS_QUESTIONS, ONTOLOGY_AXIS_NAMES
from oragraphrag.config import Config


class _EmbedBackend(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> np.ndarray: ...


class Embedder:
    """Normalizes shape, optionally L2-normalizes, asserts dim matches config."""

    def __init__(self, cfg: Config, backend: _EmbedBackend):
        self.cfg = cfg
        self._backend = backend
        if backend.dim != cfg.embeddings.dim:
            raise ValueError(
                f"backend dim {backend.dim} != config dim {cfg.embeddings.dim}; "
                f"run `oragraphrag init-db --rebuild`"
            )

    @property
    def dim(self) -> int:
        """Mirror the backend's dim so Embedder satisfies the _EmbedBackend Protocol.

        build_axis_vectors() accepts either a raw backend or a full Embedder
        and reads .dim; without this property, passing an Embedder raises
        AttributeError.
        """
        return self.cfg.embeddings.dim

    async def embed(self, texts: Iterable[str], *, normalize: bool = True) -> np.ndarray:
        text_list = list(texts)
        if not text_list:
            return np.empty((0, self.cfg.embeddings.dim), dtype=np.float32)
        out = await self._backend.embed(text_list)
        if normalize:
            out = self._l2_normalize(out)
        return out

    @staticmethod
    def _l2_normalize(a: np.ndarray) -> np.ndarray:
        """L2-normalize each row. Raises if any row has zero norm.

        Zero-norm rows are not a legitimate output of an embedding model on
        non-empty text — they indicate an upstream bug (e.g., empty string
        leaked past the buffer-tokenizer, or backend returned a sentinel).
        Surfacing the failure at the normalize boundary keeps the 8-way
        concurrent ingest pipeline from silently producing nonsense
        activations in the retrieval reweighting kernel.
        """
        n = np.linalg.norm(a, axis=1, keepdims=True)
        if np.any(n == 0):
            zero_rows = np.where(n.ravel() == 0)[0].tolist()
            raise ValueError(
                f"L2 normalize received {len(zero_rows)} zero-norm row(s) "
                f"at indices {zero_rows[:5]}; check the embedding backend output"
            )
        return a / n


async def build_axis_vectors(embedder: _EmbedBackend | Embedder) -> dict[str, np.ndarray]:
    """Build one vector per ontology axis from its example questions.

    Each axis is the mean of its question embeddings, minus the mean over all axes. What the
    axes share ("this is a question") says nothing about which one a query is on, so removing
    it widens the gap between the matching axis and the rest.

    Returns {axis_name: np.ndarray(dim,)} for the `Ontology_Axis` table at `init-db` time.
    Accepts either a raw backend or a full Embedder.
    """
    names = list(ONTOLOGY_AXIS_NAMES)
    questions = [q for n in names for q in AXIS_QUESTIONS[n]]
    mat = await embedder.embed(questions)
    expected_shape = (len(questions), embedder.dim)
    if mat.shape != expected_shape:
        raise ValueError(
            f"build_axis_vectors: backend returned shape {mat.shape}, expected {expected_shape}"
        )
    means = mat.reshape(len(names), -1, embedder.dim).mean(axis=1)
    centred = means - means.mean(axis=0)
    norms = np.linalg.norm(centred, axis=1, keepdims=True)
    unit = centred / np.maximum(norms, 1e-12)
    return {name: unit[i].astype(np.float32) for i, name in enumerate(names)}

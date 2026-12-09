"""Optional sentence-transformers similarity for near-duplicate detection.

Install with ``pip install ".[embeddings]"``. When the package is missing or
disabled (``USE_EMBEDDINGS=false``), ranking falls back to lexical similarity.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import structlog

from app.agents.ranking import SimilarityFn

log = structlog.get_logger(__name__)


@lru_cache(maxsize=2)
def _load_model(name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(name)


def load_similarity(enabled: bool, model_name: str) -> SimilarityFn | None:
    """Return a cosine-similarity function, or ``None`` if embeddings are unavailable."""
    if not enabled:
        return None
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        log.info("embeddings_unavailable", reason="sentence-transformers not installed")
        return None

    def similarity(texts: Sequence[str]) -> list[list[float]]:
        model = _load_model(model_name)
        vectors = model.encode(list(texts), normalize_embeddings=True)
        return [[float(x) for x in row] for row in (vectors @ vectors.T)]

    return similarity

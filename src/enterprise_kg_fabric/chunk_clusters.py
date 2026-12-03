"""
Chunk cluster layer: groups similar chunks using the vectors the KBs already hold and stores, per
cluster, a centroid, a reference to its most central chunk, references to its member chunks, a
label and a summary. No chunk text and no chunk vectors are copied.

No LLM is needed to build it (the optional summary is one call per cluster, never one per chunk)
and it runs on CPU, so it fits an ordinary batch job.
"""
from __future__ import annotations

import re
from collections import Counter
from typing import Any, Sequence

from pydantic import BaseModel, Field

from .models import utc_now_iso

MAX_CLUSTERS_PER_KB = 4096  # k-means cost grows with k; beyond this, clusters get larger instead

_STOPWORDS = frozenset(
    "a an and are as at be been but by can could did do does for from had has have he her his how i if in "
    "into is it its may more most must no not of on or our she should so some such than that the their them "
    "then there these they this those to was we were what when where which who will with would you your "
    "also about after all any because before between both each few many much one other over same too two "
    "up down out only own very just being during while through per via use used using new first".split()
)


class ChunkClusterRecord(BaseModel):
    """One cluster of similar chunks. `member_chunk_ids` are ordered nearest-to-centroid first."""

    cluster_id: str
    tenant_id: str
    kb_id: str
    embedding_model_id: str = ""
    embedding_dim: int = 0
    size: int = 0
    medoid_chunk_id: str = ""
    member_chunk_ids: list[str] = Field(default_factory=list)
    centroid: list[float] = Field(default_factory=list)
    label: str = ""
    summary: str = ""
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])
    neighbor_cluster_ids: list[str] = Field(default_factory=list)
    top_entity_ids: list[str] = Field(default_factory=list)
    changes_since_training: int = 0  # members added or removed since the centroids were trained
    updated_at: str = Field(default_factory=utc_now_iso)


class ChunkClusterBuildReport(BaseModel):
    tenant_id: str
    kbs_clustered: int = 0
    chunks_clustered: int = 0
    clusters_built: int = 0
    llm_summary_calls: int = 0
    seconds_training: float = 0.0
    seconds_assigning: float = 0.0
    seconds_labeling: float = 0.0
    seconds_total: float = 0.0
    chunks_added: int = 0
    chunks_removed: int = 0
    kbs_retrained: list[str] = Field(default_factory=list)
    per_kb: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _np() -> Any:
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "Chunk clustering needs numpy. Install with: pip install 'enterprise-kg-ontology-fabric[graph-analytics]'"
        ) from exc
    return np


def choose_k(n_chunks: int, target_cluster_size: int = 50) -> int:
    return max(1, min(MAX_CLUSTERS_PER_KB, round(n_chunks / max(1, target_cluster_size))))


def normalize_rows(matrix: Any) -> Any:
    np = _np()
    arr = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return arr / norms


def assign_to_centroids(vectors: Any, centroids: Any, block: int = 8192) -> tuple[Any, Any]:
    """Nearest centroid (cosine) for each row. Returns `(centroid_index, similarity)`."""
    np = _np()
    idx = np.empty(len(vectors), dtype=np.int32)
    sim = np.empty(len(vectors), dtype=np.float32)
    for start in range(0, len(vectors), block):
        scores = vectors[start : start + block] @ centroids.T
        idx[start : start + block] = scores.argmax(axis=1)
        sim[start : start + block] = scores.max(axis=1)
    return idx, sim


def train_centroids(sample: Any, k: int, iterations: int = 8, seed: int = 7) -> Any:
    """Spherical k-means on a sample of normalized vectors. Deterministic for a given seed."""
    np = _np()
    k = max(1, min(k, len(sample)))
    rng = np.random.default_rng(seed)
    centroids = sample[rng.choice(len(sample), size=k, replace=False)].copy()
    for _ in range(iterations):
        idx, _sim = assign_to_centroids(sample, centroids)
        sums = np.zeros_like(centroids)
        np.add.at(sums, idx, sample)
        counts = np.bincount(idx, minlength=k)
        empty = counts == 0
        if empty.any():  # re-seed empty clusters so k stays effective
            sums[empty] = sample[rng.choice(len(sample), size=int(empty.sum()), replace=False)]
        centroids = normalize_rows(sums)
    return centroids


def top_terms(texts: Sequence[str], limit: int = 6) -> list[str]:
    """Most frequent content words across `texts`, counted once per text."""
    counts: Counter[str] = Counter()
    for text in texts:
        counts.update({w for w in re.findall(r"[a-z][a-z0-9-]{2,}", text.lower()) if w not in _STOPWORDS})
    # ties broken alphabetically: set order varies between processes, labels must not
    return [w for w, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:limit]]


def nearest_neighbors(centroids: Any, top_n: int = 5) -> list[list[int]]:
    """Indices of the `top_n` most similar other centroids for each centroid."""
    np = _np()
    out: list[list[int]] = []
    n = len(centroids)
    top_n = min(top_n, max(0, n - 1))
    for start in range(0, n, 2048):
        scores = centroids[start : start + 2048] @ centroids.T
        for row, score in enumerate(scores):
            score[start + row] = -2.0
            out.append([int(i) for i in np.argsort(-score)[:top_n]] if top_n else [])
    return out

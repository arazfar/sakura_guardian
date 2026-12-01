"""Hybrid retrieval: vector and keyword search fused by reciprocal rank (brief.md, "Layer 1").

Both searches filter by role in SQL before they rank (see ``kb.store``), so a
chunk the role may not read is never a candidate here.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from kb.embedder import Embedder
from kb.store import GraphStore

TOP_K = 8  # how many chunks the LLM is given (brief.md, "Retrieval")
CANDIDATES = 30  # how deep each search is read before the two are fused
RRF_K = 60  # the usual reciprocal-rank-fusion constant; damps the gap between top ranks


@dataclass(frozen=True)
class Hit:
    node_id: str
    score: float  # fused score; comparable only within one result list
    vector_rank: int | None  # 1-based rank in each search, None if that search did not return it
    keyword_rank: int | None
    chunk: dict[str, Any]  # the Chunk node's props: text, offsets and its document's metadata


def fuse(rankings: Sequence[Sequence[str]], *, rrf_k: int = RRF_K) -> list[tuple[str, float]]:
    """Reciprocal rank fusion. Returns ``(id, score)``, best first, ties in id order.

    An id scores ``1 / (rrf_k + rank)`` in each ranking that holds it.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, node_id in enumerate(ranking, 1):
            scores[node_id] += 1.0 / (rrf_k + rank)
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def hybrid_search(
    store: GraphStore,
    query: str,
    role: str,
    embedder: Embedder,
    *,
    k: int = TOP_K,
    candidates: int = CANDIDATES,
) -> list[Hit]:
    """The ``k`` chunks that best answer ``query`` among those ``role`` may read.

    Raises ``ValueError`` if ``embedder`` is not the one the graph was built with.
    """
    depth = max(k, candidates)
    vector = {node_id: rank for rank, (node_id, _) in enumerate(store.vector_search(query, role, embedder, k=depth), 1)}
    keyword = {node_id: rank for rank, (node_id, _) in enumerate(store.keyword_search(query, role, k=depth), 1)}
    hits: list[Hit] = []
    for node_id, score in fuse([list(vector), list(keyword)])[:k]:
        node = store.get_node(node_id, role)
        if node is not None:  # always true: both searches already applied the role filter
            hits.append(Hit(node_id, score, vector.get(node_id), keyword.get(node_id), node.props))
    return hits

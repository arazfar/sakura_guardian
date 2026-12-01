"""Hybrid search: by meaning (vectors) and by words (keywords), fused by reciprocal rank.

Neither search alone is enough. Vectors find a passage that says the same thing
in other words, or in another language; keywords find the exact term, number or
name. Both filter by role in SQL before they rank (see ``kb.store``).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

from kb.embedder import Embedder
from kb.models import Passage
from kb.store import Store

TOP_K = 8  # how many passages a question gets (brief.md, "Retrieval")
CANDIDATES = 30  # how deep each search is read before the two are fused
RRF_K = 60  # the usual reciprocal-rank-fusion constant; damps the gap between top ranks


def fuse(rankings: Sequence[Sequence[str]]) -> list[str]:
    """Reciprocal rank fusion: one ranking out of several, best first, ties in id order.

    An id scores ``1 / (RRF_K + rank)`` in each ranking that holds it, so an id
    both searches rank well beats an id only one of them found.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, 1):
            scores[chunk_id] += 1.0 / (RRF_K + rank)
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))


def hybrid_search(store: Store, query: str, role: str, embedder: Embedder, *, k: int = TOP_K) -> list[Passage]:
    """The ``k`` passages that best answer ``query`` among those ``role`` may read.

    Raises ``ValueError`` if ``embedder`` is not the one the knowledge base was built with.
    """
    store.check_embedder(embedder.name)
    depth = max(k, CANDIDATES)
    by_meaning = store.vector_search(embedder.embed_query(query), role, depth)
    by_words = store.keyword_search(query, role, depth)
    passages = [store.passage(chunk_id, role) for chunk_id in fuse([by_meaning, by_words])[:k]]
    return [passage for passage in passages if passage is not None]  # none are: both searches filtered by role

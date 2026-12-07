"""Merge ranked passages by chunk ID."""

from collections import defaultdict
from collections.abc import Sequence

from clauseguard.api.schemas import SearchHit

RRF_CONSTANT = 60


def fuse(rankings: Sequence[Sequence[SearchHit]], top_k: int) -> list[SearchHit]:
    scores = defaultdict(float)
    passages = {}
    for ranking in rankings:
        seen = set()
        for rank, point in enumerate(ranking, start=1):
            chunk_id = point.chunk_id
            previous = passages.setdefault(chunk_id, point)
            if previous.model_dump(exclude={"score"}) != point.model_dump(exclude={"score"}):
                raise ValueError(f"conflicting citation data for chunk {chunk_id}")
            if chunk_id not in seen:
                scores[chunk_id] += 1 / (RRF_CONSTANT + rank)
                seen.add(chunk_id)
    ordered = sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
    return [passages[chunk_id].model_copy(update={"score": scores[chunk_id]}) for chunk_id in ordered[:top_k]]

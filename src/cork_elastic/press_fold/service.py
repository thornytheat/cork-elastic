"""Service facade for deterministic cork press shard folding and merging."""

from __future__ import annotations

from typing import Sequence

from cork_elastic.bark_batcher.contracts import MoldBatch
from cork_elastic.cell_normalizer.contracts import NormalizedMoldBatch
from cork_elastic.cell_normalizer.service import CellNormalizerService

from .bale_reduce import fold_normalized_batch, merge_fold_digests
from .contracts import PressFoldDigest


class PressFoldService:
    """Facade folding normalized cork batches into order-invariant press digests."""

    def __init__(self, normalizer: CellNormalizerService | None = None) -> None:
        self._normalizer = normalizer or CellNormalizerService()

    def fold_normalized(
        self,
        batch: NormalizedMoldBatch,
        weights: Sequence[float],
    ) -> PressFoldDigest:
        return fold_normalized_batch(batch=batch, weights=weights)

    def fold_raw_batch(
        self,
        batch: MoldBatch,
        profile: object,
        weights: Sequence[float],
    ) -> PressFoldDigest:
        normalized = self._normalizer.normalize_batch(batch, profile)
        return fold_normalized_batch(batch=normalized, weights=weights)

    def merge_shards(
        self,
        digests: Sequence[PressFoldDigest],
        merged_batch_id: str,
        press_line: str = "merged",
    ) -> PressFoldDigest:
        return merge_fold_digests(
            digests=digests,
            merged_batch_id=merged_batch_id,
            press_line=press_line,
        )

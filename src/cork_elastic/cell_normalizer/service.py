"""Service facade for cork feature normalization and calibration fitting."""

from __future__ import annotations

from typing import Sequence

from cork_elastic.bale_store.contracts import RuleProfile
from cork_elastic.bark_batcher.contracts import CorkBaleRecord, MoldBatch

from .contracts import ColumnScaleStats, NormalizedCorkSample, NormalizedMoldBatch
from .pore_scaler import (
    fit_shifted_column_stats,
    normalize_mold_batch,
    normalize_single_record,
)


class CellNormalizerService:
    """Facade applying version-bound cancellation-safe cork feature scaling."""

    def normalize_record(
        self,
        record: CorkBaleRecord,
        profile: RuleProfile,
    ) -> NormalizedCorkSample:
        return normalize_single_record(record, profile)

    def normalize_batch(
        self,
        batch: MoldBatch,
        profile: RuleProfile,
    ) -> NormalizedMoldBatch:
        return normalize_mold_batch(batch, profile)

    def calibrate_column_stats(
        self,
        records: Sequence[CorkBaleRecord],
        variance_eps: float = 1e-8,
    ) -> ColumnScaleStats:
        return fit_shifted_column_stats(records, variance_eps=variance_eps)

    def build_calibrated_profile(
        self,
        records: Sequence[CorkBaleRecord],
        rule_version: int,
        variance_eps: float = 1e-8,
        clamp_limit: float = 8.0,
    ) -> RuleProfile:
        stats = fit_shifted_column_stats(records, variance_eps=variance_eps)
        return RuleProfile(
            rule_version=rule_version,
            status="active",
            feature_means=stats.means,
            feature_scales=stats.stds,
            variance_eps=variance_eps,
            clamp_limit=clamp_limit,
        )

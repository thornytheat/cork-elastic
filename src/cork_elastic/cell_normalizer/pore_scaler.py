"""Cancellation-safe cork feature scaler, zero-variance guard, and sentinel filter."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from cork_elastic.bale_store.contracts import RuleProfile
from cork_elastic.bark_batcher.contracts import CorkBaleRecord, MoldBatch

from .contracts import (
    ColumnScaleStats,
    NormalizedCorkSample,
    NormalizedMoldBatch,
    NormalizationVersionMismatchError,
)


ZERO_FEATURES: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)
MIN_THICKNESS_MM = 0.0
MAX_THICKNESS_MM = 200.0


def extract_raw_features(rec: CorkBaleRecord) -> tuple[float, ...]:
    """Extract the five physical cork descriptors in canonical order."""
    return (
        rec.pore_density,
        rec.moisture_pct,
        rec.press_mpa,
        rec.cell_wall_um,
        rec.steam_min,
    )


def detect_sentinel_reason(rec: CorkBaleRecord) -> str:
    """Identify thickness gauge distortion sentinels or non-finite sensor readings."""
    if not math.isfinite(rec.thickness_raw_mm):
        return "non_finite_thickness"
    if rec.thickness_raw_mm <= MIN_THICKNESS_MM or rec.thickness_raw_mm > MAX_THICKNESS_MM:
        return "thickness_gauge_out_of_range"
    if not math.isfinite(rec.rebound_pct):
        return "non_finite_rebound"
    for idx, val in enumerate(extract_raw_features(rec)):
        if not math.isfinite(val):
            return f"non_finite_feature_{idx}"
    return ""


def normalize_single_record(
    rec: CorkBaleRecord,
    profile: RuleProfile,
) -> NormalizedCorkSample:
    """Normalize one cork bale with strict padding mask and sentinel isolation."""
    if rec.is_padding:
        return NormalizedCorkSample(
            bale_code="",
            press_line=rec.press_line,
            rule_version=profile.rule_version,
            features=ZERO_FEATURES,
            rebound_pct=0.0,
            steam_min=0.0,
            mask_weight=0.0,
            is_padding=True,
            sentinel_flagged=False,
            sentinel_reason="empty_mold_padding",
        )
    if rec.rule_version != profile.rule_version:
        raise NormalizationVersionMismatchError(
            f"Record {rec.bale_code} rule_version={rec.rule_version} "
            f"does not match profile rule_version={profile.rule_version}"
        )
    sentinel_reason = detect_sentinel_reason(rec)
    if sentinel_reason:
        return NormalizedCorkSample(
            bale_code=rec.bale_code,
            press_line=rec.press_line,
            rule_version=profile.rule_version,
            features=ZERO_FEATURES,
            rebound_pct=0.0,
            steam_min=0.0,
            mask_weight=0.0,
            is_padding=False,
            sentinel_flagged=True,
            sentinel_reason=sentinel_reason,
        )

    raw_vals = extract_raw_features(rec)
    scaled: list[float] = []
    limit = abs(profile.clamp_limit)
    eps = max(profile.variance_eps, 0.0)
    with localcontext() as ctx:
        ctx.prec = 34
        for idx, raw_val in enumerate(raw_vals):
            scale = profile.feature_scales[idx]
            if not math.isfinite(scale) or abs(scale) <= eps:
                scaled.append(0.0)
                continue
            shifted = Decimal(str(raw_val)) - Decimal(str(profile.feature_means[idx]))
            normed = float(shifted / Decimal(str(scale)))
            if normed > limit:
                normed = limit
            elif normed < -limit:
                normed = -limit
            scaled.append(normed)
    return NormalizedCorkSample(
        bale_code=rec.bale_code,
        press_line=rec.press_line,
        rule_version=profile.rule_version,
        features=tuple(scaled),
        rebound_pct=rec.rebound_pct,
        steam_min=rec.steam_min,
        mask_weight=1.0,
        is_padding=False,
        sentinel_flagged=False,
        sentinel_reason="",
    )


def fit_shifted_column_stats(
    records: Sequence[CorkBaleRecord],
    variance_eps: float = 1e-8,
) -> ColumnScaleStats:
    """Compute anchor-shifted feature means and stds immune to large-offset cancellation."""
    valid_rows = [
        extract_raw_features(r)
        for r in records
        if not r.is_padding and not detect_sentinel_reason(r)
    ]
    n = len(valid_rows)
    if n == 0:
        return ColumnScaleStats(
            valid_count=0,
            means=ZERO_FEATURES,
            stds=ZERO_FEATURES,
            zero_variance_dims=(0, 1, 2, 3, 4),
        )
    means: list[float] = []
    stds: list[float] = []
    zero_dims: list[int] = []
    with localcontext() as ctx:
        ctx.prec = 34
        dn = Decimal(n)
        for col in range(5):
            anchor = Decimal(str(valid_rows[0][col]))
            deltas = [Decimal(str(row[col])) - anchor for row in valid_rows]
            delta_mean = sum(deltas, Decimal(0)) / dn
            col_mean = anchor + delta_mean
            sq_sum = sum((d - delta_mean) * (d - delta_mean) for d in deltas)
            variance = sq_sum / dn
            std_val = float(variance.sqrt()) if variance > 0 else 0.0
            if std_val <= variance_eps:
                zero_dims.append(col)
                std_val = 0.0
            means.append(float(col_mean))
            stds.append(std_val)
    return ColumnScaleStats(
        valid_count=n,
        means=tuple(means),
        stds=tuple(stds),
        zero_variance_dims=tuple(zero_dims),
    )


def normalize_mold_batch(
    batch: MoldBatch,
    profile: RuleProfile,
) -> NormalizedMoldBatch:
    """Normalize an entire mold batch while tracking padding and sentinel counts."""
    samples: list[NormalizedCorkSample] = []
    valid_count = 0
    padded_count = 0
    sentinel_count = 0
    for rec in batch.records:
        sample = normalize_single_record(rec, profile)
        samples.append(sample)
        if sample.is_padding:
            padded_count += 1
        elif sample.sentinel_flagged:
            sentinel_count += 1
        else:
            valid_count += 1
    zero_dims = tuple(
        idx
        for idx, scale in enumerate(profile.feature_scales)
        if not math.isfinite(scale) or abs(scale) <= profile.variance_eps
    )
    return NormalizedMoldBatch(
        batch_id=batch.batch_id,
        press_line=batch.press_line,
        rule_version=profile.rule_version,
        samples=tuple(samples),
        valid_count=valid_count,
        padded_count=padded_count,
        sentinel_count=sentinel_count,
        zero_variance_dims=zero_dims,
    )

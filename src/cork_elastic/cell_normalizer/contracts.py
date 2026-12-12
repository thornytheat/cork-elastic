"""Data contracts for normalized cork bale features and sentinel masking."""

from __future__ import annotations

from dataclasses import dataclass


class NormalizationVersionMismatchError(ValueError):
    """Raised when a cork bale record's rule_version disagrees with active profile."""


@dataclass(frozen=True)
class NormalizedCorkSample:
    """Normalized 5D cork physical feature vector with explicit mask weight."""

    bale_code: str
    press_line: str
    rule_version: int
    features: tuple[float, ...]
    rebound_pct: float
    steam_min: float
    mask_weight: float
    is_padding: bool
    sentinel_flagged: bool
    sentinel_reason: str = ""


@dataclass(frozen=True)
class NormalizedMoldBatch:
    """Normalized mold batch retaining valid, padded, and sentinel isolation counts."""

    batch_id: str
    press_line: str
    rule_version: int
    samples: tuple[NormalizedCorkSample, ...]
    valid_count: int
    padded_count: int
    sentinel_count: int
    zero_variance_dims: tuple[int, ...] = ()


@dataclass(frozen=True)
class ColumnScaleStats:
    """Anchor-shifted mean and standard deviation per physical feature column."""

    valid_count: int
    means: tuple[float, ...]
    stds: tuple[float, ...]
    zero_variance_dims: tuple[int, ...]

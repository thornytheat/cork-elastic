"""Data contracts and domain exceptions for the cork bale WAL store."""

from __future__ import annotations

from dataclasses import dataclass, field


class BaleStoreError(Exception):
    """Base error raised by cork bale persistence operations."""


class IdempotencyConflictError(BaleStoreError):
    """Raised when a batch_id is replayed with a mismatched digest."""


class OptimisticLockError(BaleStoreError):
    """Raised when checkpoint update fails compare-and-swap on revision."""


class RuleVersionError(BaleStoreError):
    """Raised when a requested rule version is missing or inactive."""


class CheckpointNotFoundError(BaleStoreError):
    """Raised when a checkpoint scope cannot be found."""


@dataclass(frozen=True)
class RuleProfile:
    """Calibration profile governing feature scaling and drift gates."""

    rule_version: int
    status: str = "active"
    feature_means: tuple[float, ...] = (52.0, 14.5, 3.2, 1.95, 72.0)
    feature_scales: tuple[float, ...] = (14.0, 3.8, 1.1, 0.45, 18.0)
    variance_eps: float = 1e-8
    clamp_limit: float = 8.0
    max_drift_sigma: float = 3.2
    brittle_steam_min: float = 115.0
    brittle_rebound_floor: float = 62.0
    created_at: int = 0

    def to_payload(self) -> dict[str, object]:
        return {
            "rule_version": self.rule_version, "status": self.status,
            "feature_means": list(self.feature_means), "feature_scales": list(self.feature_scales),
            "variance_eps": self.variance_eps, "clamp_limit": self.clamp_limit,
            "max_drift_sigma": self.max_drift_sigma, "brittle_steam_min": self.brittle_steam_min,
            "brittle_rebound_floor": self.brittle_rebound_floor, "created_at": self.created_at,
        }


@dataclass(frozen=True)
class PressCheckpoint:
    """Versioned model parameters and rebound baseline for a press scope."""

    line_scope: str
    rule_version: int
    revision: int
    step_count: int
    weights: tuple[float, ...]
    rebound_baseline: float
    rebound_std: float
    digest_hash: str
    updated_at: int = 0

    def to_payload(self) -> dict[str, object]:
        return {
            "line_scope": self.line_scope, "rule_version": self.rule_version,
            "revision": self.revision, "step_count": self.step_count,
            "weights": list(self.weights), "rebound_baseline": self.rebound_baseline,
            "rebound_std": self.rebound_std, "digest_hash": self.digest_hash,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class BatchLedgerEntry:
    """Committed, quarantined, or retracted cork batch ledger row."""

    batch_id: str
    rule_version: int
    press_line: str
    valid_count: int
    rebound_mean: float
    digest_hash: str
    status: str
    committed_at: int = 0


@dataclass(frozen=True)
class BatchCommitResult:
    """Result returned by an idempotent batch ledger commit."""

    entry: BatchLedgerEntry
    already_committed: bool


@dataclass(frozen=True)
class QuarantineEvent:
    """Audit event recorded when an outlier shard or late batch is isolated."""

    event_id: str
    batch_id: str
    press_line: str
    reason: str
    drift_score: float
    rule_version: int
    created_at: int = 0
    metadata: dict[str, object] = field(default_factory=dict)


def default_rule_profile(rule_version: int = 1) -> RuleProfile:
    """Construct the baseline natural cork steaming calibration profile."""
    return RuleProfile(rule_version=rule_version, status="active")

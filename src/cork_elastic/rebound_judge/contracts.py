"""Data contracts for cork rebound drift gating and late re-test retraction."""

from __future__ import annotations

from dataclasses import dataclass

from cork_elastic.press_fold.contracts import PressFoldDigest


@dataclass(frozen=True)
class DriftVerdict:
    """Adjudication outcome for a folded cork press batch."""

    batch_id: str
    press_line: str
    rule_version: int
    accepted: bool
    quarantined: bool
    already_committed: bool
    applied_weight: float
    drift_sigma: float
    reason: str
    checkpoint_revision: int
    step_count: int

    def to_payload(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id,
            "press_line": self.press_line,
            "rule_version": self.rule_version,
            "accepted": self.accepted,
            "quarantined": self.quarantined,
            "already_committed": self.already_committed,
            "applied_weight": self.applied_weight,
            "drift_sigma": self.drift_sigma,
            "reason": self.reason,
            "checkpoint_revision": self.checkpoint_revision,
            "step_count": self.step_count,
        }


@dataclass(frozen=True)
class ShardFilterResult:
    """Partition of multi-press shards into clean accepted and isolated brittle shards."""

    clean_digests: tuple[PressFoldDigest, ...]
    quarantined_verdicts: tuple[DriftVerdict, ...]


@dataclass(frozen=True)
class RetractionOutcome:
    """Audit result after retracting a late re-inspected cork batch."""

    batch_id: str
    status: str
    active_batches_remaining: int
    recomputed_rebound_mean: float
    quarantine_event_id: str

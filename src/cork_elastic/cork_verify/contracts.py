"""Data contracts for cork reconciliation audits, equivalence replay, and benchmarks."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModeTrace:
    """Numerical trace captured from one execution topology."""

    mode: str
    valid_count: int
    padded_count: int
    rebound_mean: float
    rebound_variance: float
    mean_gradients: tuple[float, ...]
    updated_weights: tuple[float, ...]
    canonical_digest: str


@dataclass(frozen=True)
class FiveModeEquivalenceReport:
    """Comparison across single, microbatch, full-batch, shuffled, and padded-sharded runs."""

    all_equivalent: bool
    digests_identical: bool
    max_abs_diff: float
    tolerance: float
    reference_digest: str
    modes: tuple[ModeTrace, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "all_equivalent": self.all_equivalent, "digests_identical": self.digests_identical,
            "max_abs_diff": self.max_abs_diff, "tolerance": self.tolerance,
            "reference_digest": self.reference_digest,
            "modes": [
                {
                    "mode": m.mode, "valid_count": m.valid_count, "padded_count": m.padded_count,
                    "rebound_mean": m.rebound_mean, "rebound_variance": m.rebound_variance,
                    "canonical_digest": m.canonical_digest,
                }
                for m in self.modes
            ],
        }


@dataclass(frozen=True)
class PipelineBatchReport:
    """End-to-end reconciliation report for an ingested cork press batch."""

    batch_id: str
    active_rule_version: int
    total_input: int
    window_rejected: int
    valid_count: int
    padded_count: int
    sentinel_count: int
    quarantined_shards: int
    accepted: bool
    already_committed: bool
    drift_sigma: float
    reason: str
    rebound_mean: float
    rebound_variance: float
    canonical_digest: str
    checkpoint_revision: int

    def to_payload(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id, "active_rule_version": self.active_rule_version,
            "total_input": self.total_input, "window_rejected": self.window_rejected,
            "valid_count": self.valid_count, "padded_count": self.padded_count,
            "sentinel_count": self.sentinel_count, "quarantined_shards": self.quarantined_shards,
            "accepted": self.accepted, "already_committed": self.already_committed,
            "drift_sigma": self.drift_sigma, "reason": self.reason,
            "rebound_mean": self.rebound_mean, "rebound_variance": self.rebound_variance,
            "canonical_digest": self.canonical_digest, "checkpoint_revision": self.checkpoint_revision,
        }


@dataclass(frozen=True)
class VersionIsolationReport:
    """Replay outcome verifying dirty superseded batches cannot pollute rolled-back state."""

    active_version_after_rollback: int
    dirty_batch_rejected: bool
    dirty_batch_reason: str
    checkpoint_revision_before_dirty: int
    checkpoint_revision_after_dirty: int
    weights_preserved: bool

    def to_payload(self) -> dict[str, object]:
        return {
            "active_version_after_rollback": self.active_version_after_rollback,
            "dirty_batch_rejected": self.dirty_batch_rejected,
            "dirty_batch_reason": self.dirty_batch_reason,
            "checkpoint_revision_before_dirty": self.checkpoint_revision_before_dirty,
            "checkpoint_revision_after_dirty": self.checkpoint_revision_after_dirty,
            "weights_preserved": self.weights_preserved,
        }


@dataclass(frozen=True)
class LinearBenchmarkReport:
    """O(N) throughput, P95 latency, and tracemalloc peak memory benchmark output."""

    items: int
    batch_size: int
    batches_processed: int
    elapsed_ms: float
    throughput_items_per_s: float
    p95_batch_ms: float
    peak_memory_kb: float
    linear_scale_ratio: float

    def to_payload(self) -> dict[str, object]:
        return {
            "items": self.items, "batch_size": self.batch_size,
            "batches_processed": self.batches_processed, "elapsed_ms": self.elapsed_ms,
            "throughput_items_per_s": self.throughput_items_per_s, "p95_batch_ms": self.p95_batch_ms,
            "peak_memory_kb": self.peak_memory_kb, "linear_scale_ratio": self.linear_scale_ratio,
        }

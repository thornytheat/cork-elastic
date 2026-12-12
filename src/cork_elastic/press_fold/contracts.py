"""Data contracts for deterministic sharded cork rebound fold digests."""

from __future__ import annotations

from dataclasses import dataclass


class FoldVersionConflictError(ValueError):
    """Raised when merging fold digests with incompatible rule_version values."""


@dataclass(frozen=True)
class PressFoldDigest:
    """Order-invariant sufficient statistics and gradients for a cork bale fold."""

    batch_id: str
    press_line: str
    rule_version: int
    valid_count: int
    padded_count: int
    sentinel_count: int
    rebound_mean: float
    rebound_variance: float
    steam_mean: float
    loss_sum: float
    loss_mean: float
    grad_sums: tuple[float, ...]
    canonical_digest: str
    sorted_bale_codes: tuple[str, ...]
    exact_rebound_sum: str
    exact_rebound_m2: str
    exact_steam_sum: str
    exact_loss_sum: str
    exact_grad_sums: tuple[str, ...]

    def to_payload(self) -> dict[str, object]:
        return {
            "batch_id": self.batch_id,
            "press_line": self.press_line,
            "rule_version": self.rule_version,
            "valid_count": self.valid_count,
            "padded_count": self.padded_count,
            "sentinel_count": self.sentinel_count,
            "rebound_mean": self.rebound_mean,
            "rebound_variance": self.rebound_variance,
            "steam_mean": self.steam_mean,
            "loss_sum": self.loss_sum,
            "loss_mean": self.loss_mean,
            "grad_sums": list(self.grad_sums),
            "canonical_digest": self.canonical_digest,
        }

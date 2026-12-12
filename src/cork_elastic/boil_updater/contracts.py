"""Data contracts for cork microbatch gradient accumulation and step updates."""

from __future__ import annotations

from dataclasses import dataclass

from cork_elastic.press_fold.contracts import PressFoldDigest


class StaleVersionAccumulatorError(ValueError):
    """Raised when a fold digest violates active or buffered rule_version."""


@dataclass(frozen=True)
class BoilScheduleConfig:
    """Hyperparameters for microbatch accumulation, L2 clipping, and bath decay."""

    base_lr: float = 0.05
    bath_decay: float = 0.08
    min_lr: float = 0.002
    max_grad_norm: float = 12.0
    accum_steps: int = 1

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0 or self.min_lr <= 0.0:
            raise ValueError("Learning rates must be strictly positive")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be strictly positive")
        if self.accum_steps <= 0:
            raise ValueError("accum_steps must be positive")


@dataclass(frozen=True)
class AccumulationSnapshot:
    """Read-only view of currently buffered microbatch digests."""

    rule_version: int | None
    buffered_digests: int
    total_valid_count: int
    raw_grad_sums: tuple[float, ...]


@dataclass(frozen=True)
class OptimizerStepResult:
    """Result of flushing accumulated microbatches into a new weight vector."""

    step_count: int
    rule_version: int
    learning_rate: float
    grad_norm_before_clip: float
    grad_norm_after_clip: float
    clipped: bool
    mean_gradients: tuple[float, ...]
    updated_weights: tuple[float, ...]
    merged_digest: PressFoldDigest
    checkpoint_revision: int

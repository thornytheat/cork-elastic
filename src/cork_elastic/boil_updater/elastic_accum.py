"""Microbatch gradient accumulation, global L2 clipping, and bath-decay kernel."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Sequence

from cork_elastic.bale_store.contracts import PressCheckpoint
from cork_elastic.press_fold.contracts import PressFoldDigest

from .contracts import BoilScheduleConfig, OptimizerStepResult


def compute_bath_learning_rate(step_count: int, config: BoilScheduleConfig) -> float:
    """Compute deterministic water-bath inverse-decay learning rate for a step."""
    if step_count < 0:
        raise ValueError("step_count cannot be negative")
    with localcontext() as ctx:
        ctx.prec = 34
        base = Decimal(str(config.base_lr))
        decay = Decimal(str(config.bath_decay))
        floor = Decimal(str(config.min_lr))
        denom = Decimal(1) + decay * Decimal(step_count)
        lr = base / denom
        if lr < floor:
            lr = floor
        return float(lr)


def compute_mean_gradients(merged: PressFoldDigest) -> tuple[Decimal, ...]:
    """Divide raw accumulated gradient sums ONCE by total valid sample count."""
    if merged.valid_count <= 0:
        return tuple(Decimal(0) for _ in merged.exact_grad_sums)
    with localcontext() as ctx:
        ctx.prec = 34
        denom = Decimal(merged.valid_count)
        return tuple(Decimal(g) / denom for g in merged.exact_grad_sums)


def clip_global_l2_gradients(
    mean_grads: Sequence[Decimal],
    max_grad_norm: float,
) -> tuple[tuple[Decimal, ...], float, float, bool]:
    """Apply post-flush global L2 norm clipping with zero-norm protection."""
    with localcontext() as ctx:
        ctx.prec = 34
        sq_norm = sum((g * g for g in mean_grads), Decimal(0))
        norm = sq_norm.sqrt() if sq_norm > 0 else Decimal(0)
        cap = Decimal(str(max_grad_norm))
        if norm > cap and norm > 0:
            scale = cap / norm
            clipped_vec = tuple(g * scale for g in mean_grads)
            after_sq = sum((g * g for g in clipped_vec), Decimal(0))
            after_norm = after_sq.sqrt() if after_sq > 0 else Decimal(0)
            return clipped_vec, float(norm), float(after_norm), True
        return tuple(mean_grads), float(norm), float(norm), False


def compute_weight_step(
    merged_digest: PressFoldDigest,
    checkpoint: PressCheckpoint,
    config: BoilScheduleConfig,
    scale_weight: float = 1.0,
) -> OptimizerStepResult:
    """Compute updated cork rebound model weights from a merged fold digest."""
    if len(checkpoint.weights) != len(merged_digest.exact_grad_sums):
        raise ValueError("Checkpoint weights length does not match gradient dimension")
    lr = compute_bath_learning_rate(checkpoint.step_count, config)
    if merged_digest.valid_count <= 0 or scale_weight <= 0.0:
        return OptimizerStepResult(
            step_count=checkpoint.step_count,
            rule_version=checkpoint.rule_version,
            learning_rate=lr,
            grad_norm_before_clip=0.0,
            grad_norm_after_clip=0.0,
            clipped=False,
            mean_gradients=tuple(0.0 for _ in checkpoint.weights),
            updated_weights=checkpoint.weights,
            merged_digest=merged_digest,
            checkpoint_revision=checkpoint.revision,
        )

    with localcontext() as ctx:
        ctx.prec = 34
        mean_dec = compute_mean_gradients(merged_digest)
        clipped_dec, norm_before, norm_after, was_clipped = clip_global_l2_gradients(
            mean_dec, config.max_grad_norm
        )
        eff_lr = Decimal(str(lr)) * Decimal(str(scale_weight))
        new_weights = tuple(
            float(Decimal(str(w)) - eff_lr * g)
            for w, g in zip(checkpoint.weights, clipped_dec)
        )
        return OptimizerStepResult(
            step_count=checkpoint.step_count + 1,
            rule_version=checkpoint.rule_version,
            learning_rate=lr,
            grad_norm_before_clip=norm_before,
            grad_norm_after_clip=norm_after,
            clipped=was_clipped,
            mean_gradients=tuple(float(g) for g in clipped_dec),
            updated_weights=new_weights,
            merged_digest=merged_digest,
            checkpoint_revision=checkpoint.revision,
        )

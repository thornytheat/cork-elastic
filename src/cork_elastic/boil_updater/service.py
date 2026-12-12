"""Service facade for microbatch gradient accumulation and checkpoint stepping."""

from __future__ import annotations

from decimal import Decimal, localcontext
from typing import Sequence

from cork_elastic.bale_store.contracts import PressCheckpoint
from cork_elastic.bale_store.service import BaleStoreService
from cork_elastic.press_fold.contracts import PressFoldDigest
from cork_elastic.press_fold.service import PressFoldService

from .contracts import (
    AccumulationSnapshot,
    BoilScheduleConfig,
    OptimizerStepResult,
    StaleVersionAccumulatorError,
)
from .elastic_accum import compute_bath_learning_rate, compute_weight_step


class BoilUpdaterService:
    """Facade accumulating raw microbatch gradients and committing CAS checkpoints."""

    def __init__(
        self,
        store: BaleStoreService,
        fold_service: PressFoldService | None = None,
        config: BoilScheduleConfig | None = None,
    ) -> None:
        self._store = store
        self._fold_service = fold_service or PressFoldService()
        self._config = config or BoilScheduleConfig()
        self._buffer: list[PressFoldDigest] = []
        self._buffer_version: int | None = None

    @property
    def config(self) -> BoilScheduleConfig:
        return self._config

    def current_learning_rate(self, line_scope: str = "global") -> float:
        cp = self._store.get_checkpoint(line_scope)
        return compute_bath_learning_rate(cp.step_count, self._config)

    def snapshot(self) -> AccumulationSnapshot:
        if not self._buffer:
            return AccumulationSnapshot(
                rule_version=self._buffer_version,
                buffered_digests=0,
                total_valid_count=0,
                raw_grad_sums=(0.0,) * 6,
            )
        with localcontext() as ctx:
            ctx.prec = 34
            sums = [
                float(sum((Decimal(d.exact_grad_sums[i]) for d in self._buffer), Decimal(0)))
                for i in range(6)
            ]
        return AccumulationSnapshot(
            rule_version=self._buffer_version,
            buffered_digests=len(self._buffer),
            total_valid_count=sum(d.valid_count for d in self._buffer),
            raw_grad_sums=tuple(sums),
        )

    def reset_buffer(self) -> None:
        self._buffer.clear()
        self._buffer_version = None

    def push_microbatch(self, digest: PressFoldDigest) -> AccumulationSnapshot:
        """Buffer a microbatch fold digest after enforcing active rule_version parity."""
        active_rule = self._store.get_active_rule()
        if digest.rule_version != active_rule.rule_version:
            raise StaleVersionAccumulatorError(
                f"Rejected digest rule_version={digest.rule_version}; "
                f"active rule_version={active_rule.rule_version}"
            )
        if self._buffer_version is not None and self._buffer_version != digest.rule_version:
            raise StaleVersionAccumulatorError(
                f"Accumulator pinned to rule_version={self._buffer_version}; "
                f"cannot mix rule_version={digest.rule_version}"
            )
        self._buffer_version = digest.rule_version
        self._buffer.append(digest)
        return self.snapshot()

    def flush_accumulated(
        self,
        merged_batch_id: str,
        line_scope: str = "global",
        commit_checkpoint: bool = True,
        scale_weight: float = 1.0,
    ) -> OptimizerStepResult:
        """Merge buffered microbatches, apply post-flush clipping, and update checkpoint."""
        if not self._buffer:
            raise ValueError("Cannot flush an empty microbatch accumulator")
        active_rule = self._store.get_active_rule()
        if self._buffer_version != active_rule.rule_version:
            self.reset_buffer()
            raise StaleVersionAccumulatorError(
                f"Active rule changed to {active_rule.rule_version}; stale buffer discarded"
            )
        merged = self._fold_service.merge_shards(
            self._buffer,
            merged_batch_id=merged_batch_id,
            press_line=line_scope,
        )
        self.reset_buffer()
        return self.apply_merged_digest(
            merged_digest=merged,
            line_scope=line_scope,
            commit_checkpoint=commit_checkpoint,
            scale_weight=scale_weight,
        )

    def apply_merged_digest(
        self,
        merged_digest: PressFoldDigest,
        line_scope: str = "global",
        commit_checkpoint: bool = True,
        scale_weight: float = 1.0,
    ) -> OptimizerStepResult:
        """Apply a merged digest directly against the active checkpoint."""
        active_rule = self._store.get_active_rule()
        if merged_digest.rule_version != active_rule.rule_version:
            raise StaleVersionAccumulatorError(
                f"Stale digest rule_version={merged_digest.rule_version} != "
                f"active {active_rule.rule_version}"
            )
        cp = self._store.get_checkpoint(line_scope)
        if cp.rule_version != active_rule.rule_version:
            raise StaleVersionAccumulatorError(
                f"Checkpoint rule_version={cp.rule_version} != active {active_rule.rule_version}"
            )
        step_res = compute_weight_step(
            merged_digest=merged_digest,
            checkpoint=cp,
            config=self._config,
            scale_weight=scale_weight,
        )
        if commit_checkpoint and merged_digest.valid_count > 0 and scale_weight > 0.0:
            next_cp = PressCheckpoint(
                line_scope=cp.line_scope,
                rule_version=cp.rule_version,
                revision=cp.revision,
                step_count=step_res.step_count,
                weights=step_res.updated_weights,
                rebound_baseline=merged_digest.rebound_mean,
                rebound_std=max(merged_digest.rebound_variance ** 0.5, 0.5),
                digest_hash=merged_digest.canonical_digest,
            )
            saved = self._store.compare_and_swap_checkpoint(cp.revision, next_cp)
            return OptimizerStepResult(
                step_count=step_res.step_count,
                rule_version=step_res.rule_version,
                learning_rate=step_res.learning_rate,
                grad_norm_before_clip=step_res.grad_norm_before_clip,
                grad_norm_after_clip=step_res.grad_norm_after_clip,
                clipped=step_res.clipped,
                mean_gradients=step_res.mean_gradients,
                updated_weights=step_res.updated_weights,
                merged_digest=step_res.merged_digest,
                checkpoint_revision=saved.revision,
            )
        return step_res

    def accumulate_sequence(
        self,
        digests: Sequence[PressFoldDigest],
        merged_batch_id: str,
        line_scope: str = "global",
        commit_checkpoint: bool = True,
    ) -> OptimizerStepResult:
        """Convenience helper pushing a sequence of digests and flushing once."""
        self.reset_buffer()
        for item in digests:
            self.push_microbatch(item)
        return self.flush_accumulated(
            merged_batch_id=merged_batch_id,
            line_scope=line_scope,
            commit_checkpoint=commit_checkpoint,
        )

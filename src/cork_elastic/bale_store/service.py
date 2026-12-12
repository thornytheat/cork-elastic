"""High-level service facade for cork bale WAL persistence and version control."""

from __future__ import annotations

from .bale_wal import BaleWalEngine
from .contracts import (
    BatchCommitResult,
    BatchLedgerEntry,
    PressCheckpoint,
    QuarantineEvent,
    RuleProfile,
    default_rule_profile,
)

DEFAULT_WEIGHTS: tuple[float, ...] = (-0.18, 0.24, 0.31, 0.22, -0.14, 78.5)


class BaleStoreService:
    """Facade managing SQLite WAL rule versions, checkpoints, and batch ledgers."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._engine = BaleWalEngine(db_path=db_path)
        self.bootstrap_defaults()

    def bootstrap_defaults(self, line_scope: str = "global") -> tuple[RuleProfile, PressCheckpoint]:
        """Ensure initial rule version 1 and baseline checkpoint exist."""
        try:
            active = self._engine.fetch_rule_profile(None)
        except Exception:
            active = self._engine.save_rule_profile(default_rule_profile(1), activate=True)
        seed_cp = PressCheckpoint(
            line_scope, active.rule_version, 1, 0, DEFAULT_WEIGHTS, 78.5, 4.2, "seed-v1"
        )
        return active, self._engine.upsert_initial_checkpoint(seed_cp)

    def close(self) -> None:
        self._engine.close()

    def journal_mode(self) -> str:
        return self._engine.journal_mode()

    def register_rule_version(
        self, profile: RuleProfile, activate: bool = True, line_scope: str = "global"
    ) -> RuleProfile:
        saved = self._engine.save_rule_profile(profile, activate=activate)
        if activate:
            cur = self._engine.fetch_checkpoint(line_scope)
            promoted = PressCheckpoint(
                cur.line_scope, saved.rule_version, cur.revision, cur.step_count,
                cur.weights, cur.rebound_baseline, cur.rebound_std, f"activated-v{saved.rule_version}",
            )
            self._engine.update_checkpoint_cas(cur.revision, promoted)
        return saved

    def get_active_rule(self) -> RuleProfile:
        return self._engine.fetch_rule_profile(None)

    def get_rule(self, rule_version: int) -> RuleProfile:
        return self._engine.fetch_rule_profile(rule_version)

    def get_checkpoint(self, line_scope: str = "global") -> PressCheckpoint:
        return self._engine.fetch_checkpoint(line_scope)

    def compare_and_swap_checkpoint(
        self, expected_revision: int, checkpoint: PressCheckpoint
    ) -> PressCheckpoint:
        return self._engine.update_checkpoint_cas(expected_revision, checkpoint)

    def commit_batch(self, entry: BatchLedgerEntry) -> BatchCommitResult:
        return self._engine.commit_batch_idempotent(entry)

    def retract_batch_record(self, batch_id: str) -> BatchLedgerEntry:
        return self._engine.mark_batch_status(batch_id, "retracted")

    def list_batches(self, rule_version: int | None = None) -> list[BatchLedgerEntry]:
        return self._engine.list_batches(rule_version=rule_version)

    def record_quarantine(self, event: QuarantineEvent) -> QuarantineEvent:
        return self._engine.insert_quarantine(event)

    def list_quarantines(self) -> list[QuarantineEvent]:
        return self._engine.list_quarantines()

    def rollback_version(
        self, target_version: int, line_scope: str = "global"
    ) -> tuple[RuleProfile, PressCheckpoint]:
        return self._engine.rollback_rule_version(target_version, line_scope=line_scope)

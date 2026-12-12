"""Service facade for cork rebound drift gating, quarantine, and late retraction."""

from __future__ import annotations

from typing import Sequence

from cork_elastic.bale_store.contracts import BatchLedgerEntry, QuarantineEvent
from cork_elastic.bale_store.service import BaleStoreService
from cork_elastic.boil_updater.service import BoilUpdaterService
from cork_elastic.press_fold.contracts import PressFoldDigest

from .brittle_gate import evaluate_rebound_gate, make_quarantine_event_id
from .contracts import DriftVerdict, RetractionOutcome, ShardFilterResult


class ReboundJudgeService:
    """Facade enforcing version guards, brittle shard quarantine, and batch retraction."""

    def __init__(self, store: BaleStoreService, updater: BoilUpdaterService) -> None:
        self._store = store
        self._updater = updater

    def _log_quarantine(
        self, digest: PressFoldDigest, reason: str, drift_sigma: float, meta: dict[str, object]
    ) -> None:
        self._store.record_quarantine(
            QuarantineEvent(
                make_quarantine_event_id(digest.batch_id, reason, digest.rule_version),
                digest.batch_id, digest.press_line, reason, drift_sigma, digest.rule_version,
                metadata=meta,
            )
        )

    def adjudicate_and_commit(
        self, digest: PressFoldDigest, line_scope: str = "global"
    ) -> DriftVerdict:
        """Gate a folded cork batch, commit idempotently, and step checkpoint if clean."""
        active_rule = self._store.get_active_rule()
        cp = self._store.get_checkpoint(line_scope)
        gate = evaluate_rebound_gate(digest, active_rule, cp)

        if gate.reason == "stale_rule_version":
            self._log_quarantine(
                digest, gate.reason, gate.drift_sigma,
                {"active_rule_version": active_rule.rule_version},
            )
            return DriftVerdict(
                digest.batch_id, digest.press_line, digest.rule_version, False, True,
                False, 0.0, gate.drift_sigma, gate.reason, cp.revision, cp.step_count,
            )

        ledger_status = "quarantined" if gate.quarantined else "committed"
        commit_res = self._store.commit_batch(
            BatchLedgerEntry(
                digest.batch_id, digest.rule_version, digest.press_line, digest.valid_count,
                digest.rebound_mean, digest.canonical_digest, ledger_status,
            )
        )
        if commit_res.already_committed:
            return DriftVerdict(
                digest.batch_id, digest.press_line, digest.rule_version,
                commit_res.entry.status == "committed", commit_res.entry.status == "quarantined",
                True, 0.0, gate.drift_sigma, "idempotent_replay", cp.revision, cp.step_count,
            )

        if gate.quarantined:
            self._log_quarantine(
                digest, gate.reason, gate.drift_sigma,
                {"rebound_mean": digest.rebound_mean, "steam_mean": digest.steam_mean},
            )
            return DriftVerdict(
                digest.batch_id, digest.press_line, digest.rule_version, False, True,
                False, 0.0, gate.drift_sigma, gate.reason, cp.revision, cp.step_count,
            )

        step = self._updater.apply_merged_digest(
            digest, line_scope=line_scope, commit_checkpoint=True, scale_weight=gate.applied_weight
        )
        return DriftVerdict(
            digest.batch_id, digest.press_line, digest.rule_version, True, False, False,
            gate.applied_weight, gate.drift_sigma, gate.reason, step.checkpoint_revision, step.step_count,
        )

    def filter_brittle_shards(
        self, shard_digests: Sequence[PressFoldDigest], line_scope: str = "global"
    ) -> ShardFilterResult:
        """Isolate brittle or drifting press shards prior to cross-shard reduction."""
        active_rule = self._store.get_active_rule()
        cp = self._store.get_checkpoint(line_scope)
        clean: list[PressFoldDigest] = []
        isolated: list[DriftVerdict] = []
        for digest in shard_digests:
            gate = evaluate_rebound_gate(digest, active_rule, cp)
            if gate.quarantined:
                self._log_quarantine(
                    digest, gate.reason, gate.drift_sigma,
                    {"steam_mean": digest.steam_mean, "rebound_mean": digest.rebound_mean},
                )
                isolated.append(
                    DriftVerdict(
                        digest.batch_id, digest.press_line, digest.rule_version, False, True,
                        False, 0.0, gate.drift_sigma, gate.reason, cp.revision, cp.step_count,
                    )
                )
            else:
                clean.append(digest)
        return ShardFilterResult(tuple(clean), tuple(isolated))

    def retract_late_batch(
        self, batch_id: str, reason: str = "late_recompression_retest"
    ) -> RetractionOutcome:
        """Retract a previously committed batch after late compression re-inspection."""
        retracted = self._store.retract_batch_record(batch_id)
        event_id = make_quarantine_event_id(batch_id, reason, retracted.rule_version)
        self._store.record_quarantine(
            QuarantineEvent(
                event_id, batch_id, retracted.press_line, reason, 0.0, retracted.rule_version,
                metadata={"retracted_rebound_mean": retracted.rebound_mean},
            )
        )
        remaining = [
            e for e in self._store.list_batches(rule_version=retracted.rule_version)
            if e.status == "committed" and e.valid_count > 0
        ]
        total_valid = sum(e.valid_count for e in remaining)
        mean_val = (
            sum(e.rebound_mean * e.valid_count for e in remaining) / total_valid
            if total_valid > 0 else 0.0
        )
        return RetractionOutcome(batch_id, retracted.status, len(remaining), round(mean_val, 6), event_id)

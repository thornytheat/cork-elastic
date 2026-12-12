"""Independent unit tests for bale_store SQLite WAL ledger, CAS, and rollback."""

from __future__ import annotations

import os
import tempfile
import unittest

from cork_elastic.bale_store.contracts import (
    BatchLedgerEntry,
    IdempotencyConflictError,
    OptimisticLockError,
    PressCheckpoint,
    QuarantineEvent,
    RuleProfile,
    RuleVersionError,
)
from cork_elastic.bale_store.service import BaleStoreService


class TestBaleStore(unittest.TestCase):
    def setUp(self) -> None:
        self.store = BaleStoreService(db_path=":memory:")

    def tearDown(self) -> None:
        self.store.close()

    def test_file_backed_database_enables_wal_journal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = os.path.join(tmpdir, "cork_wal.db")
            file_store = BaleStoreService(db_path=db_file)
            try:
                self.assertEqual(file_store.journal_mode(), "wal")
                self.assertEqual(file_store.get_active_rule().rule_version, 1)
            finally:
                file_store.close()

    def test_idempotent_commit_replays_same_digest_and_rejects_conflict(self) -> None:
        entry = BatchLedgerEntry(
            batch_id="batch-100",
            rule_version=1,
            press_line="PL-01",
            valid_count=12,
            rebound_mean=79.1,
            digest_hash="abc123digest",
            status="committed",
        )
        first = self.store.commit_batch(entry)
        self.assertFalse(first.already_committed)
        second = self.store.commit_batch(entry)
        self.assertTrue(second.already_committed)
        self.assertEqual(second.entry.digest_hash, "abc123digest")

        conflicting = BatchLedgerEntry(
            batch_id="batch-100",
            rule_version=1,
            press_line="PL-01",
            valid_count=12,
            rebound_mean=81.0,
            digest_hash="different999",
            status="committed",
        )
        with self.assertRaises(IdempotencyConflictError):
            self.store.commit_batch(conflicting)

    def test_checkpoint_cas_detects_stale_revision_race(self) -> None:
        cp = self.store.get_checkpoint("global")
        next_cp = PressCheckpoint(
            line_scope="global",
            rule_version=cp.rule_version,
            revision=cp.revision,
            step_count=cp.step_count + 1,
            weights=(-0.15, 0.25, 0.30, 0.21, -0.12, 78.6),
            rebound_baseline=79.0,
            rebound_std=3.8,
            digest_hash="rev2-hash",
        )
        saved = self.store.compare_and_swap_checkpoint(cp.revision, next_cp)
        self.assertEqual(saved.revision, cp.revision + 1)

        with self.assertRaises(OptimisticLockError):
            self.store.compare_and_swap_checkpoint(cp.revision, next_cp)

    def test_atomic_rollback_restores_prior_rule_and_checkpoint_weights(self) -> None:
        cp_v1 = self.store.get_checkpoint("global")
        updated_v1 = self.store.compare_and_swap_checkpoint(
            cp_v1.revision,
            PressCheckpoint(
                line_scope="global",
                rule_version=1,
                revision=cp_v1.revision,
                step_count=1,
                weights=(-0.11, 0.21, 0.31, 0.22, -0.13, 79.1),
                rebound_baseline=79.1,
                rebound_std=3.9,
                digest_hash="v1-step1",
            ),
        )
        self.store.register_rule_version(RuleProfile(rule_version=2), activate=True)
        cp_v2 = self.store.get_checkpoint("global")
        self.store.compare_and_swap_checkpoint(
            cp_v2.revision,
            PressCheckpoint(
                line_scope="global",
                rule_version=2,
                revision=cp_v2.revision,
                step_count=2,
                weights=(0.99, 0.99, 0.99, 0.99, 0.99, 60.0),
                rebound_baseline=60.0,
                rebound_std=5.0,
                digest_hash="v2-step2",
            ),
        )
        restored_rule, restored_cp = self.store.rollback_version(1)
        self.assertEqual(restored_rule.rule_version, 1)
        self.assertEqual(restored_rule.status, "active")
        self.assertEqual(self.store.get_rule(2).status, "rolled_back")
        self.assertEqual(restored_cp.weights, updated_v1.weights)
        self.assertEqual(restored_cp.step_count, updated_v1.step_count)

    def test_rollback_unknown_version_raises_rule_version_error(self) -> None:
        with self.assertRaises(RuleVersionError):
            self.store.rollback_version(99)

    def test_quarantine_and_retraction_persistence(self) -> None:
        self.store.commit_batch(
            BatchLedgerEntry("b-ret-1", 1, "PL-02", 8, 78.4, "h1", "committed")
        )
        retracted = self.store.retract_batch_record("b-ret-1")
        self.assertEqual(retracted.status, "retracted")

        ev = self.store.record_quarantine(
            QuarantineEvent(
                event_id="qe-001",
                batch_id="b-ret-1",
                press_line="PL-02",
                reason="oversteamed_brittle_collapse",
                drift_score=4.5,
                rule_version=1,
                metadata={"steam_min": 136.0},
            )
        )
        listed = self.store.list_quarantines()
        self.assertEqual(len(listed), 1)
        self.assertEqual(listed[0].event_id, ev.event_id)
        self.assertEqual(listed[0].metadata["steam_min"], 136.0)


if __name__ == "__main__":
    unittest.main()

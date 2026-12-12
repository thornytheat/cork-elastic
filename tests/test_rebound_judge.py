"""Independent unit tests for rebound_judge drift gating, quarantine, and retraction."""

from __future__ import annotations

import unittest

from cork_elastic.bale_store.contracts import RuleProfile
from cork_elastic.bale_store.service import BaleStoreService
from cork_elastic.bark_batcher.contracts import CorkBaleRecord, MoldBatch
from cork_elastic.bark_batcher.service import BarkBatcherService
from cork_elastic.boil_updater.service import BoilUpdaterService
from cork_elastic.press_fold.service import PressFoldService
from cork_elastic.rebound_judge.service import ReboundJudgeService


class TestReboundJudge(unittest.TestCase):
    def setUp(self) -> None:
        self.store = BaleStoreService(db_path=":memory:")
        self.batcher = BarkBatcherService()
        self.folder = PressFoldService()
        self.updater = BoilUpdaterService(store=self.store, fold_service=self.folder)
        self.judge = ReboundJudgeService(store=self.store, updater=self.updater)

    def tearDown(self) -> None:
        self.store.close()

    def _fold(self, batch_id: str, records: list[CorkBaleRecord], press_line: str = "PL-01"):
        rule = self.store.get_rule(records[0].rule_version)
        weights = self.store.get_checkpoint().weights
        return self.folder.fold_raw_batch(
            MoldBatch(batch_id, press_line, tuple(records), len(records), 0),
            rule,
            weights,
        )

    def test_clean_batch_accepted_and_advances_checkpoint(self) -> None:
        before = self.store.get_checkpoint()
        records = self.batcher.synthesize_dataset(count=10, rule_version=1)
        digest = self._fold("judge-clean-1", records)
        verdict = self.judge.adjudicate_and_commit(digest)
        after = self.store.get_checkpoint()
        self.assertTrue(verdict.accepted)
        self.assertFalse(verdict.quarantined)
        self.assertEqual(verdict.reason, "within_elastic_envelope")
        self.assertEqual(after.step_count, before.step_count + 1)
        self.assertEqual(after.revision, before.revision + 1)

    def test_oversteamed_brittle_shard_quarantined_without_checkpoint_pollution(self) -> None:
        before = self.store.get_checkpoint()
        brittle = [
            CorkBaleRecord(
                bale_code=f"CB-BRIT-{i}",
                press_line="PL-03",
                steamed_at_s=1760000100 + i * 10,
                steam_min=135.0,
                press_mpa=4.5,
                pore_density=65.0,
                moisture_pct=22.0,
                cell_wall_um=1.3,
                thickness_raw_mm=22.5,
                rebound_pct=54.0,
                rule_version=1,
            )
            for i in range(5)
        ]
        digest = self._fold("judge-brittle-1", brittle, "PL-03")
        verdict = self.judge.adjudicate_and_commit(digest)
        after = self.store.get_checkpoint()
        self.assertFalse(verdict.accepted)
        self.assertTrue(verdict.quarantined)
        self.assertEqual(verdict.reason, "oversteamed_brittle_collapse")
        self.assertEqual(after.weights, before.weights)
        self.assertEqual(after.revision, before.revision)
        self.assertEqual(len(self.store.list_quarantines()), 1)

    def test_extreme_rebound_drift_exceeds_sigma_gate(self) -> None:
        before = self.store.get_checkpoint()
        drifted = [
            CorkBaleRecord(
                bale_code=f"CB-DRIFT-{i}",
                press_line="PL-02",
                steamed_at_s=1760000100 + i * 10,
                steam_min=70.0,
                press_mpa=3.2,
                pore_density=50.0,
                moisture_pct=14.0,
                cell_wall_um=1.9,
                thickness_raw_mm=24.0,
                rebound_pct=96.5,
                rule_version=1,
            )
            for i in range(4)
        ]
        digest = self._fold("judge-drift-1", drifted, "PL-02")
        verdict = self.judge.adjudicate_and_commit(digest)
        self.assertFalse(verdict.accepted)
        self.assertTrue(verdict.quarantined)
        self.assertEqual(verdict.reason, "rebound_drift_exceeded")
        self.assertEqual(self.store.get_checkpoint().revision, before.revision)

    def test_idempotent_replay_does_not_double_step_checkpoint(self) -> None:
        records = self.batcher.synthesize_dataset(count=8, rule_version=1)
        digest = self._fold("judge-idem-1", records)
        first = self.judge.adjudicate_and_commit(digest)
        cp_after_first = self.store.get_checkpoint()
        second = self.judge.adjudicate_and_commit(digest)
        cp_after_second = self.store.get_checkpoint()
        self.assertFalse(first.already_committed)
        self.assertTrue(second.already_committed)
        self.assertEqual(second.reason, "idempotent_replay")
        self.assertEqual(cp_after_first.step_count, cp_after_second.step_count)
        self.assertEqual(cp_after_first.weights, cp_after_second.weights)

    def test_late_reinspection_retraction_updates_ledger_and_clean_mean(self) -> None:
        r1 = self.batcher.synthesize_dataset(count=6, rule_version=1, base_ts=1760000100)
        r2 = self.batcher.synthesize_dataset(count=6, rule_version=1, base_ts=1760000500)
        d1 = self._fold("late-b1", r1)
        d2 = self._fold("late-b2", r2)
        self.judge.adjudicate_and_commit(d1)
        self.judge.adjudicate_and_commit(d2)
        outcome = self.judge.retract_late_batch("late-b2", reason="late_compression_recheck")
        self.assertEqual(outcome.status, "retracted")
        self.assertEqual(outcome.active_batches_remaining, 1)
        self.assertAlmostEqual(outcome.recomputed_rebound_mean, d1.rebound_mean, places=5)

    def test_post_rollback_stale_version_dirty_batch_is_rejected(self) -> None:
        v2 = RuleProfile(rule_version=2)
        self.store.register_rule_version(v2, activate=True)
        dirty_records = self.batcher.synthesize_dataset(count=6, rule_version=2)
        dirty_digest = self._fold("dirty-v2", dirty_records)

        _, restored_cp = self.store.rollback_version(1)
        verdict = self.judge.adjudicate_and_commit(dirty_digest)
        self.assertFalse(verdict.accepted)
        self.assertTrue(verdict.quarantined)
        self.assertEqual(verdict.reason, "stale_rule_version")
        self.assertEqual(self.store.get_checkpoint().revision, restored_cp.revision)

    def test_filter_brittle_shards_keeps_clean_press_lines_only(self) -> None:
        clean_recs = self.batcher.synthesize_dataset(count=6, rule_version=1)
        brittle_recs = [
            CorkBaleRecord(
                bale_code=f"CB-SHB-{i}",
                press_line="PL-03",
                steamed_at_s=1760000300 + i,
                steam_min=140.0,
                press_mpa=4.2,
                pore_density=70.0,
                moisture_pct=21.0,
                cell_wall_um=1.2,
                thickness_raw_mm=23.0,
                rebound_pct=52.0,
                rule_version=1,
            )
            for i in range(4)
        ]
        d_clean = self._fold("sh-clean", clean_recs, "PL-01")
        d_brittle = self._fold("sh-brittle", brittle_recs, "PL-03")
        filtered = self.judge.filter_brittle_shards([d_clean, d_brittle])
        self.assertEqual(len(filtered.clean_digests), 1)
        self.assertEqual(filtered.clean_digests[0].batch_id, "sh-clean")
        self.assertEqual(len(filtered.quarantined_verdicts), 1)


if __name__ == "__main__":
    unittest.main()

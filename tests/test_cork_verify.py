"""Independent unit tests for cork_verify reconciliation, five-mode parity, and benchmarks."""

from __future__ import annotations

import unittest

from cork_elastic.bale_store.service import BaleStoreService
from cork_elastic.bark_batcher.contracts import CorkBaleRecord, SteamingWindow
from cork_elastic.bark_batcher.service import BarkBatcherService
from cork_elastic.cork_verify.service import CorkVerifyService


class TestCorkVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.store = BaleStoreService(db_path=":memory:")
        self.batcher = BarkBatcherService()
        self.verify = CorkVerifyService(store=self.store, batcher=self.batcher)

    def tearDown(self) -> None:
        self.store.close()

    def test_five_mode_equivalence_matches_within_strict_tolerance(self) -> None:
        records = self.batcher.synthesize_dataset(count=23, rule_version=1)
        report = self.verify.verify_five_mode_equivalence(
            records=records,
            micro_size=5,
            tolerance=1e-12,
        )
        self.assertTrue(report.all_equivalent)
        self.assertTrue(report.digests_identical)
        self.assertLessEqual(report.max_abs_diff, 1e-12)
        self.assertEqual(len(report.modes), 5)
        self.assertEqual(
            [m.mode for m in report.modes],
            ["single", "microbatch", "full_batch", "shuffled", "padded_sharded"],
        )

    def test_five_mode_equivalence_holds_with_padding_and_sentinels(self) -> None:
        clean = self.batcher.synthesize_dataset(count=17, rule_version=1)
        mixed = list(clean) + [
            self.batcher.make_padding_slot("PL-01", 1, 0),
            CorkBaleRecord(
                bale_code="CB-SENT-EQ",
                press_line="PL-02",
                steamed_at_s=1760000150,
                steam_min=75.0,
                press_mpa=3.1,
                pore_density=50.0,
                moisture_pct=14.0,
                cell_wall_um=1.9,
                thickness_raw_mm=-999.0,
                rebound_pct=30.0,
                rule_version=1,
            ),
        ]
        report = self.verify.verify_five_mode_equivalence(mixed, micro_size=4)
        self.assertTrue(report.all_equivalent)
        self.assertTrue(all(m.valid_count == 17 for m in report.modes))

    def test_end_to_end_ingest_reconciles_window_sentinels_and_idempotency(self) -> None:
        bales = self.batcher.synthesize_dataset(count=18, rule_version=1, base_ts=1760001000)
        outside = CorkBaleRecord(
            bale_code="CB-OUT",
            press_line="PL-01",
            steamed_at_s=1760002000,
            steam_min=70.0,
            press_mpa=3.0,
            pore_density=50.0,
            moisture_pct=14.0,
            cell_wall_um=1.9,
            thickness_raw_mm=24.0,
            rebound_pct=79.0,
            rule_version=1,
        )
        sentinel = CorkBaleRecord(
            bale_code="CB-S1",
            press_line="PL-02",
            steamed_at_s=1760001050,
            steam_min=72.0,
            press_mpa=3.0,
            pore_density=50.0,
            moisture_pct=14.0,
            cell_wall_um=1.9,
            thickness_raw_mm=0.0,
            rebound_pct=79.0,
            rule_version=1,
        )
        window = SteamingWindow(window_start_s=1760001000, window_end_s=1760001500)
        r1 = self.verify.ingest_and_reconcile(
            records=[*bales, outside, sentinel],
            batch_id="e2e-batch-1",
            window=window,
        )
        self.assertTrue(r1.accepted)
        self.assertFalse(r1.already_committed)
        self.assertEqual(r1.window_rejected, 1)
        self.assertEqual(r1.sentinel_count, 1)
        self.assertEqual(r1.valid_count, 18)

        r2 = self.verify.ingest_and_reconcile(
            records=[*bales, outside, sentinel],
            batch_id="e2e-batch-1",
            window=window,
        )
        self.assertTrue(r2.already_committed)
        self.assertEqual(r2.checkpoint_revision, r1.checkpoint_revision)

    def test_ingest_isolates_oversteamed_brittle_press_shard(self) -> None:
        clean_pl1 = [
            rec
            for rec in self.batcher.synthesize_dataset(count=12, rule_version=1)
            if rec.press_line == "PL-01"
        ]
        brittle_pl3 = [
            CorkBaleRecord(
                bale_code=f"CB-BR-E2E-{i}",
                press_line="PL-03",
                steamed_at_s=1760000100 + i * 10,
                steam_min=135.0,
                press_mpa=4.6,
                pore_density=72.0,
                moisture_pct=23.0,
                cell_wall_um=1.3,
                thickness_raw_mm=22.0,
                rebound_pct=52.5,
                rule_version=1,
            )
            for i in range(4)
        ]
        report = self.verify.ingest_and_reconcile(
            records=[*clean_pl1, *brittle_pl3],
            batch_id="e2e-mixed-brittle",
        )
        self.assertTrue(report.accepted)
        self.assertEqual(report.quarantined_shards, 1)
        self.assertEqual(report.valid_count, len(clean_pl1))
        self.assertGreater(report.rebound_mean, 70.0)

    def test_version_isolation_replay_blocks_dirty_superseded_batch(self) -> None:
        iso = self.verify.replay_version_isolation()
        self.assertEqual(iso.active_version_after_rollback, 1)
        self.assertTrue(iso.dirty_batch_rejected)
        self.assertEqual(iso.dirty_batch_reason, "stale_rule_version")
        self.assertEqual(
            iso.checkpoint_revision_before_dirty,
            iso.checkpoint_revision_after_dirty,
        )
        self.assertTrue(iso.weights_preserved)

    def test_linear_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        bench = self.verify.run_linear_benchmark(items=200, batch_size=25)
        self.assertEqual(bench.items, 200)
        self.assertEqual(bench.batches_processed, 8)
        self.assertGreater(bench.throughput_items_per_s, 0.0)
        self.assertGreater(bench.peak_memory_kb, 0.0)
        self.assertLess(bench.linear_scale_ratio, 6.0)


if __name__ == "__main__":
    unittest.main()

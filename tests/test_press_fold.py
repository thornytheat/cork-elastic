"""Independent unit tests for press_fold deterministic sharded reduction."""

from __future__ import annotations

import random
import unittest

from cork_elastic.bale_store.contracts import default_rule_profile
from cork_elastic.bark_batcher.contracts import CorkBaleRecord, MoldBatch
from cork_elastic.bark_batcher.service import BarkBatcherService
from cork_elastic.press_fold.contracts import FoldVersionConflictError
from cork_elastic.press_fold.service import PressFoldService


class TestPressFold(unittest.TestCase):
    def setUp(self) -> None:
        self.batcher = BarkBatcherService()
        self.folder = PressFoldService()
        self.profile = default_rule_profile(1)
        self.weights = (-0.18, 0.24, 0.31, 0.22, -0.14, 78.5)

    def test_canonical_key_order_invariance_under_reverse_and_shuffle(self) -> None:
        records = self.batcher.synthesize_dataset(count=25, rule_version=1)
        reversed_records = list(reversed(records))
        shuffled = list(records)
        random.Random(42).shuffle(shuffled)

        d_orig = self.folder.fold_raw_batch(
            MoldBatch("orig", "PL-01", tuple(records), len(records), 0),
            self.profile,
            self.weights,
        )
        d_rev = self.folder.fold_raw_batch(
            MoldBatch("rev", "PL-01", tuple(reversed_records), len(records), 0),
            self.profile,
            self.weights,
        )
        d_shuf = self.folder.fold_raw_batch(
            MoldBatch("shuf", "PL-01", tuple(shuffled), len(records), 0),
            self.profile,
            self.weights,
        )
        self.assertEqual(d_orig.canonical_digest, d_rev.canonical_digest)
        self.assertEqual(d_orig.canonical_digest, d_shuf.canonical_digest)
        self.assertAlmostEqual(d_orig.rebound_mean, d_shuf.rebound_mean, places=13)
        self.assertAlmostEqual(d_orig.rebound_variance, d_shuf.rebound_variance, places=13)
        for a, b in zip(d_orig.grad_sums, d_shuf.grad_sums):
            self.assertAlmostEqual(a, b, places=12)

    def test_large_offset_variance_avoids_catastrophic_cancellation(self) -> None:
        offset = 1e11
        deltas = [1.0, 2.0, 3.0, 4.0]
        records = [
            CorkBaleRecord(
                bale_code=f"CB-CAN-{i}",
                press_line="PL-01",
                steamed_at_s=1760000100 + i,
                steam_min=70.0,
                press_mpa=3.2,
                pore_density=52.0,
                moisture_pct=14.5,
                cell_wall_um=1.95,
                thickness_raw_mm=24.0,
                rebound_pct=offset + val,
                rule_version=1,
            )
            for i, val in enumerate(deltas)
        ]
        digest = self.folder.fold_raw_batch(
            MoldBatch("can", "PL-01", tuple(records), len(records), 0),
            self.profile,
            self.weights,
        )
        self.assertAlmostEqual(digest.rebound_variance, 1.25, places=10)

    def test_padding_and_sentinels_contribute_exact_zero(self) -> None:
        clean = self.batcher.synthesize_dataset(count=12, rule_version=1)
        polluted = list(clean) + [
            self.batcher.make_padding_slot("PL-01", 1, slot_index=0),
            self.batcher.make_padding_slot("PL-02", 1, slot_index=1),
            CorkBaleRecord(
                bale_code="CB-BAD-THICK",
                press_line="PL-03",
                steamed_at_s=1760000200,
                steam_min=150.0,
                press_mpa=5.5,
                pore_density=90.0,
                moisture_pct=28.0,
                cell_wall_um=2.8,
                thickness_raw_mm=-999.0,
                rebound_pct=12.0,
                rule_version=1,
            ),
        ]
        d_clean = self.folder.fold_raw_batch(
            MoldBatch("c", "global", tuple(clean), len(clean), 0),
            self.profile,
            self.weights,
        )
        d_polluted = self.folder.fold_raw_batch(
            MoldBatch("p", "global", tuple(polluted), len(clean) + 1, 2),
            self.profile,
            self.weights,
        )
        self.assertEqual(d_clean.valid_count, d_polluted.valid_count)
        self.assertEqual(d_polluted.padded_count, 2)
        self.assertEqual(d_polluted.sentinel_count, 1)
        self.assertEqual(d_clean.canonical_digest, d_polluted.canonical_digest)
        self.assertAlmostEqual(d_clean.rebound_mean, d_polluted.rebound_mean, places=13)
        self.assertAlmostEqual(d_clean.rebound_variance, d_polluted.rebound_variance, places=13)

    def test_cross_shard_merge_matches_full_batch_exactly(self) -> None:
        records = self.batcher.synthesize_dataset(count=19, rule_version=1)
        full = self.folder.fold_raw_batch(
            MoldBatch("full", "global", tuple(records), len(records), 0),
            self.profile,
            self.weights,
        )
        plan = self.batcher.build_shard_plan(records, "sh", mold_capacity=6, pad_shards=True)
        shard_digests = [
            self.folder.fold_raw_batch(s, self.profile, self.weights) for s in plan.shards
        ]
        merged = self.folder.merge_shards(shard_digests, "merged-sh")
        self.assertEqual(merged.valid_count, full.valid_count)
        self.assertEqual(merged.canonical_digest, full.canonical_digest)
        self.assertAlmostEqual(merged.rebound_mean, full.rebound_mean, places=13)
        self.assertAlmostEqual(merged.rebound_variance, full.rebound_variance, places=13)
        for a, b in zip(merged.grad_sums, full.grad_sums):
            self.assertAlmostEqual(a, b, places=12)

    def test_merge_rejects_mismatched_rule_versions(self) -> None:
        r1 = self.batcher.synthesize_dataset(count=4, rule_version=1)
        r2 = self.batcher.synthesize_dataset(count=4, rule_version=2)
        d1 = self.folder.fold_raw_batch(
            MoldBatch("v1", "PL-01", tuple(r1), 4, 0),
            default_rule_profile(1),
            self.weights,
        )
        d2 = self.folder.fold_raw_batch(
            MoldBatch("v2", "PL-02", tuple(r2), 4, 0),
            default_rule_profile(2),
            self.weights,
        )
        with self.assertRaises(FoldVersionConflictError):
            self.folder.merge_shards([d1, d2], "bad-merge")

    def test_all_padded_batch_folds_safely_to_zero(self) -> None:
        slots = tuple(self.batcher.make_padding_slot("PL-01", 1, i) for i in range(3))
        digest = self.folder.fold_raw_batch(
            MoldBatch("empty", "PL-01", slots, 0, 3),
            self.profile,
            self.weights,
        )
        self.assertEqual(digest.valid_count, 0)
        self.assertEqual(digest.padded_count, 3)
        self.assertEqual(digest.rebound_mean, 0.0)
        self.assertEqual(digest.grad_sums, (0.0,) * 6)


if __name__ == "__main__":
    unittest.main()

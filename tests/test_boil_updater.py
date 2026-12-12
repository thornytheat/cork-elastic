"""Independent unit tests for boil_updater microbatch accumulation and LR scheduling."""

from __future__ import annotations

import unittest

from cork_elastic.bale_store.contracts import RuleProfile, default_rule_profile
from cork_elastic.bale_store.service import BaleStoreService
from cork_elastic.bark_batcher.contracts import MoldBatch
from cork_elastic.bark_batcher.service import BarkBatcherService
from cork_elastic.boil_updater.contracts import (
    BoilScheduleConfig,
    StaleVersionAccumulatorError,
)
from cork_elastic.boil_updater.service import BoilUpdaterService
from cork_elastic.press_fold.service import PressFoldService


class TestBoilUpdater(unittest.TestCase):
    def setUp(self) -> None:
        self.store = BaleStoreService(db_path=":memory:")
        self.batcher = BarkBatcherService()
        self.folder = PressFoldService()
        self.config = BoilScheduleConfig(
            base_lr=0.05,
            bath_decay=0.1,
            min_lr=0.005,
            max_grad_norm=2.5,
            accum_steps=4,
        )
        self.updater = BoilUpdaterService(
            store=self.store,
            fold_service=self.folder,
            config=self.config,
        )

    def tearDown(self) -> None:
        self.store.close()

    def test_unequal_padded_microbatches_match_full_batch_update_exactly(self) -> None:
        records = self.batcher.synthesize_dataset(count=15, rule_version=1)
        rule = self.store.get_active_rule()
        cp = self.store.get_checkpoint()

        full_digest = self.folder.fold_raw_batch(
            MoldBatch("full", "global", tuple(records), len(records), 0),
            rule,
            cp.weights,
        )
        full_step = self.updater.apply_merged_digest(full_digest, commit_checkpoint=False)

        micro_batches, _ = self.batcher.build_microbatches(
            records, "mb", micro_size=4, pad_to_capacity=True
        )
        micro_digests = [self.folder.fold_raw_batch(b, rule, cp.weights) for b in micro_batches]
        micro_step = self.updater.accumulate_sequence(
            micro_digests, "merged-mb", commit_checkpoint=False
        )

        self.assertEqual(full_step.clipped, micro_step.clipped)
        self.assertAlmostEqual(
            full_step.grad_norm_before_clip, micro_step.grad_norm_before_clip, places=12
        )
        for a, b in zip(full_step.mean_gradients, micro_step.mean_gradients):
            self.assertAlmostEqual(a, b, places=12)
        for a, b in zip(full_step.updated_weights, micro_step.updated_weights):
            self.assertAlmostEqual(a, b, places=12)

    def test_post_flush_global_l2_clipping_caps_gradient_norm(self) -> None:
        tight = BoilScheduleConfig(base_lr=0.05, max_grad_norm=0.25)
        updater = BoilUpdaterService(self.store, self.folder, tight)
        records = self.batcher.synthesize_dataset(count=10, rule_version=1)
        rule = self.store.get_active_rule()
        digest = self.folder.fold_raw_batch(
            MoldBatch("clip", "global", tuple(records), 10, 0),
            rule,
            (0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
        )
        step = updater.apply_merged_digest(digest, commit_checkpoint=False)
        self.assertTrue(step.clipped)
        self.assertGreater(step.grad_norm_before_clip, 0.25)
        self.assertAlmostEqual(step.grad_norm_after_clip, 0.25, places=10)

    def test_zero_valid_batch_skips_weight_mutation_safely(self) -> None:
        rule = self.store.get_active_rule()
        cp = self.store.get_checkpoint()
        pads = tuple(self.batcher.make_padding_slot("PL-01", 1, i) for i in range(4))
        empty_digest = self.folder.fold_raw_batch(
            MoldBatch("zero", "PL-01", pads, 0, 4), rule, cp.weights
        )
        step = self.updater.apply_merged_digest(empty_digest, commit_checkpoint=True)
        self.assertEqual(step.updated_weights, cp.weights)
        self.assertEqual(step.step_count, cp.step_count)
        self.assertEqual(step.grad_norm_after_clip, 0.0)

    def test_bath_decay_learning_rate_decreases_and_respects_floor(self) -> None:
        lr0 = self.updater.current_learning_rate()
        self.assertAlmostEqual(lr0, 0.05, places=10)
        rule = self.store.get_active_rule()
        records = self.batcher.synthesize_dataset(count=6, rule_version=1)
        for idx in range(3):
            cp = self.store.get_checkpoint()
            d = self.folder.fold_raw_batch(
                MoldBatch(f"s-{idx}", "global", tuple(records), 6, 0), rule, cp.weights
            )
            self.updater.apply_merged_digest(d, commit_checkpoint=True)
        lr3 = self.updater.current_learning_rate()
        self.assertAlmostEqual(lr3, 0.05 / 1.3, places=10)
        self.assertGreaterEqual(lr3, self.config.min_lr)

    def test_stale_rule_version_digest_rejected_and_buffer_isolated(self) -> None:
        records_v1 = self.batcher.synthesize_dataset(count=6, rule_version=1)
        rule_v1 = self.store.get_active_rule()
        d1 = self.folder.fold_raw_batch(
            MoldBatch("b1", "PL-01", tuple(records_v1), 6, 0),
            rule_v1,
            self.store.get_checkpoint().weights,
        )
        snap = self.updater.push_microbatch(d1)
        self.assertEqual(snap.buffered_digests, 1)

        self.store.register_rule_version(RuleProfile(rule_version=2), activate=True)
        with self.assertRaises(StaleVersionAccumulatorError):
            self.updater.flush_accumulated("flush-after-v2")
        self.assertEqual(self.updater.snapshot().buffered_digests, 0)

        with self.assertRaises(StaleVersionAccumulatorError):
            self.updater.push_microbatch(d1)

    def test_commit_updates_checkpoint_revision_and_step(self) -> None:
        before = self.store.get_checkpoint()
        records = self.batcher.synthesize_dataset(count=8, rule_version=1)
        d = self.folder.fold_raw_batch(
            MoldBatch("commit-1", "global", tuple(records), 8, 0),
            default_rule_profile(1),
            before.weights,
        )
        res = self.updater.apply_merged_digest(d, commit_checkpoint=True)
        after = self.store.get_checkpoint()
        self.assertEqual(res.checkpoint_revision, before.revision + 1)
        self.assertEqual(after.step_count, before.step_count + 1)
        self.assertEqual(after.weights, res.updated_weights)


if __name__ == "__main__":
    unittest.main()

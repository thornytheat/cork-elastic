"""Orchestration, reconciliation, five-mode equivalence, and linear benchmark service."""

from __future__ import annotations

import random
import time
import tracemalloc
from typing import Sequence

from cork_elastic.bale_store.contracts import RuleProfile
from cork_elastic.bale_store.service import BaleStoreService
from cork_elastic.bark_batcher.contracts import CorkBaleRecord, MoldBatch, SteamingWindow
from cork_elastic.bark_batcher.service import BarkBatcherService
from cork_elastic.boil_updater.contracts import BoilScheduleConfig
from cork_elastic.boil_updater.service import BoilUpdaterService
from cork_elastic.cell_normalizer.service import CellNormalizerService
from cork_elastic.press_fold.service import PressFoldService
from cork_elastic.rebound_judge.service import ReboundJudgeService

from .contracts import (
    FiveModeEquivalenceReport,
    LinearBenchmarkReport,
    ModeTrace,
    PipelineBatchReport,
    VersionIsolationReport,
)


class CorkVerifyService:
    """End-to-end cork press reconciliation, five-mode equivalence, and benchmark facade."""

    def __init__(
        self,
        store: BaleStoreService,
        batcher: BarkBatcherService | None = None,
        normalizer: CellNormalizerService | None = None,
        folder: PressFoldService | None = None,
        updater: BoilUpdaterService | None = None,
        judge: ReboundJudgeService | None = None,
    ) -> None:
        self._store = store
        self._batcher = batcher or BarkBatcherService()
        self._normalizer = normalizer or CellNormalizerService()
        self._folder = folder or PressFoldService(normalizer=self._normalizer)
        self._updater = updater or BoilUpdaterService(self._store, self._folder, BoilScheduleConfig())
        self._judge = judge or ReboundJudgeService(self._store, self._updater)

    def ingest_and_reconcile(
        self,
        records: Sequence[CorkBaleRecord],
        batch_id: str,
        window: SteamingWindow | None = None,
        line_scope: str = "global",
    ) -> PipelineBatchReport:
        """Run full cork intake -> shard fold -> brittle filter -> adjudicate -> commit."""
        active_rule = self._store.get_active_rule()
        cp = self._store.get_checkpoint(line_scope)
        plan = self._batcher.build_shard_plan(records, batch_id, pad_shards=True, window=window)
        if not plan.shards:
            return PipelineBatchReport(
                batch_id, active_rule.rule_version, plan.total_input, plan.window_rejected_count,
                0, 0, 0, 0, True, False, 0.0, "empty_after_window_filter", 0.0, 0.0, "empty", cp.revision,
            )

        shard_digests = [self._folder.fold_raw_batch(s, active_rule, cp.weights) for s in plan.shards]
        filtered = self._judge.filter_brittle_shards(shard_digests, line_scope=line_scope)
        if not filtered.clean_digests:
            first_q = filtered.quarantined_verdicts[0]
            return PipelineBatchReport(
                batch_id, active_rule.rule_version, plan.total_input, plan.window_rejected_count,
                0, sum(d.padded_count for d in shard_digests), sum(d.sentinel_count for d in shard_digests),
                len(filtered.quarantined_verdicts), False, False, first_q.drift_sigma, first_q.reason,
                0.0, 0.0, "all-shards-quarantined", cp.revision,
            )

        merged = self._folder.merge_shards(filtered.clean_digests, batch_id, press_line=line_scope)
        verdict = self._judge.adjudicate_and_commit(merged, line_scope=line_scope)
        return PipelineBatchReport(
            batch_id, active_rule.rule_version, plan.total_input, plan.window_rejected_count,
            merged.valid_count, merged.padded_count, merged.sentinel_count,
            len(filtered.quarantined_verdicts), verdict.accepted, verdict.already_committed,
            verdict.drift_sigma, verdict.reason, merged.rebound_mean, merged.rebound_variance,
            merged.canonical_digest, verdict.checkpoint_revision,
        )

    def verify_five_mode_equivalence(
        self,
        records: Sequence[CorkBaleRecord],
        micro_size: int = 4,
        tolerance: float = 1e-12,
        shuffle_seed: int = 1715,
    ) -> FiveModeEquivalenceReport:
        """Verify single, microbatch, full-batch, shuffled, and padded-sharded parity."""
        active_rule = self._store.get_active_rule()
        cp = self._store.get_checkpoint("global")

        def _trace(mode: str, batches: Sequence[MoldBatch]) -> ModeTrace:
            digests = [self._folder.fold_raw_batch(b, active_rule, cp.weights) for b in batches]
            step = self._updater.accumulate_sequence(digests, f"eq-{mode}", "global", False)
            md = step.merged_digest
            return ModeTrace(
                mode, md.valid_count, md.padded_count, md.rebound_mean,
                md.rebound_variance, step.mean_gradients, step.updated_weights, md.canonical_digest,
            )

        single_b, _ = self._batcher.build_microbatches(records, "single", 1, False)
        micro_b, _ = self._batcher.build_microbatches(records, "micro", micro_size, True)
        valid_n = sum(1 for r in records if not r.is_padding)
        pad_n = sum(1 for r in records if r.is_padding)
        full_b = [MoldBatch("full-0000", "global", tuple(records), valid_n, pad_n)]
        shuf_list = list(records)
        random.Random(shuffle_seed).shuffle(shuf_list)
        shuf_b = [MoldBatch("shuf-0000", "global", tuple(shuf_list), valid_n, pad_n)]
        plan = self._batcher.build_shard_plan(records, "shard", mold_capacity=max(micro_size, 3), pad_shards=True)

        traces = (
            _trace("single", single_b),
            _trace("microbatch", micro_b),
            _trace("full_batch", full_b),
            _trace("shuffled", shuf_b),
            _trace("padded_sharded", plan.shards),
        )
        ref = traces[2]
        max_diff = 0.0
        digests_same = True
        for tr in traces:
            max_diff = max(
                max_diff, abs(tr.rebound_mean - ref.rebound_mean),
                abs(tr.rebound_variance - ref.rebound_variance),
                *(abs(a - b) for a, b in zip(tr.mean_gradients, ref.mean_gradients)),
                *(abs(a - b) for a, b in zip(tr.updated_weights, ref.updated_weights)),
            )
            if tr.canonical_digest != ref.canonical_digest:
                digests_same = False
        return FiveModeEquivalenceReport(
            max_diff <= tolerance and digests_same, digests_same, max_diff,
            tolerance, ref.canonical_digest, traces,
        )

    def replay_version_isolation(self) -> VersionIsolationReport:
        """Verify rollback isolates in-flight dirty batches stamped with superseded version."""
        sim_store = BaleStoreService(db_path=":memory:")
        try:
            sim_folder = PressFoldService()
            sim_updater = BoilUpdaterService(store=sim_store, fold_service=sim_folder)
            sim_judge = ReboundJudgeService(store=sim_store, updater=sim_updater)
            v1_recs = self._batcher.synthesize_dataset(count=12, rule_version=1)
            v1_d = sim_folder.fold_raw_batch(
                MoldBatch("iso-v1", "PL-01", tuple(v1_recs), len(v1_recs), 0),
                sim_store.get_active_rule(), sim_store.get_checkpoint().weights,
            )
            sim_judge.adjudicate_and_commit(v1_d)

            v2_profile = RuleProfile(
                rule_version=2, feature_means=(50.0, 15.0, 3.0, 1.9, 70.0),
                feature_scales=(12.0, 3.5, 1.0, 0.4, 16.0),
            )
            sim_store.register_rule_version(v2_profile, activate=True)
            v2_recs = self._batcher.synthesize_dataset(count=10, rule_version=2, base_ts=1760005000)
            dirty_d = sim_folder.fold_raw_batch(
                MoldBatch("iso-v2-dirty", "PL-02", tuple(v2_recs), len(v2_recs), 0),
                v2_profile, sim_store.get_checkpoint().weights,
            )
            restored_rule, restored_cp = sim_store.rollback_version(1)
            dirty_verdict = sim_judge.adjudicate_and_commit(dirty_d)
            after_cp = sim_store.get_checkpoint()
            return VersionIsolationReport(
                restored_rule.rule_version,
                not dirty_verdict.accepted and dirty_verdict.quarantined,
                dirty_verdict.reason, restored_cp.revision, after_cp.revision,
                after_cp.weights == restored_cp.weights,
            )
        finally:
            sim_store.close()

    def run_linear_benchmark(self, items: int = 1000, batch_size: int = 32) -> LinearBenchmarkReport:
        """Measure O(N) scaling, P95 batch latency, throughput, and peak memory."""
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be positive")
        active_rule = self._store.get_active_rule()
        weights = self._store.get_checkpoint().weights

        def _measure_run(n_items: int) -> tuple[float, list[float]]:
            dataset = self._batcher.synthesize_dataset(count=n_items, rule_version=active_rule.rule_version)
            batches, _ = self._batcher.build_microbatches(dataset, "bench", batch_size, True)
            per_batch_ms: list[float] = []
            t0 = time.perf_counter()
            for mb in batches:
                bt0 = time.perf_counter()
                self._folder.fold_raw_batch(mb, active_rule, weights)
                per_batch_ms.append((time.perf_counter() - bt0) * 1000.0)
            return max(time.perf_counter() - t0, 1e-9), per_batch_ms

        half_s, _ = _measure_run(max(batch_size, items // 2))
        full_s, batch_latencies = _measure_run(items)

        tracemalloc.start()
        try:
            _measure_run(min(items, max(batch_size * 4, 128)))
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()

        sorted_lat = sorted(batch_latencies)
        p95_ms = sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))] if sorted_lat else 0.0
        return LinearBenchmarkReport(
            items, batch_size, len(batch_latencies), round(full_s * 1000.0, 3),
            round(items / full_s, 2), round(p95_ms, 4), round(peak_bytes / 1024.0, 2),
            round(full_s / half_s, 3),
        )

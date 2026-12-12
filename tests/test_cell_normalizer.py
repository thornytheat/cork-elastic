"""Independent unit tests for cell_normalizer scaling, zero-variance guard, and sentinels."""

from __future__ import annotations

import math
import unittest

from cork_elastic.bale_store.contracts import RuleProfile, default_rule_profile
from cork_elastic.bark_batcher.contracts import CorkBaleRecord, MoldBatch
from cork_elastic.cell_normalizer.contracts import NormalizationVersionMismatchError
from cork_elastic.cell_normalizer.service import CellNormalizerService


class TestCellNormalizer(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = CellNormalizerService()
        self.profile = default_rule_profile(1)

    def _bale(self, **overrides: object) -> CorkBaleRecord:
        base: dict[str, object] = {
            "bale_code": "CB-N-001",
            "press_line": "PL-01",
            "steamed_at_s": 1760000100,
            "steam_min": 72.0,
            "press_mpa": 3.2,
            "pore_density": 52.0,
            "moisture_pct": 14.5,
            "cell_wall_um": 1.95,
            "thickness_raw_mm": 24.5,
            "rebound_pct": 79.0,
            "rule_version": 1,
            "is_padding": False,
        }
        base.update(overrides)
        return CorkBaleRecord(**base)

    def test_padding_slot_emits_zero_features_and_zero_mask_weight(self) -> None:
        padded = self._bale(bale_code="", is_padding=True, pore_density=999.0, rebound_pct=5.0)
        sample = self.svc.normalize_record(padded, self.profile)
        self.assertTrue(sample.is_padding)
        self.assertEqual(sample.mask_weight, 0.0)
        self.assertEqual(sample.features, (0.0, 0.0, 0.0, 0.0, 0.0))
        self.assertEqual(sample.rebound_pct, 0.0)

    def test_thickness_gauge_distortion_sentinels_are_isolated(self) -> None:
        sentinels = [-999.0, 0.0, 250.0, math.nan, math.inf]
        for idx, bad_mm in enumerate(sentinels):
            rec = self._bale(bale_code=f"CB-S-{idx}", thickness_raw_mm=bad_mm)
            sample = self.svc.normalize_record(rec, self.profile)
            self.assertTrue(sample.sentinel_flagged)
            self.assertEqual(sample.mask_weight, 0.0)
            self.assertEqual(sample.features, (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_non_finite_feature_or_rebound_isolated(self) -> None:
        rec_feat = self._bale(bale_code="CB-NAN-F", moisture_pct=math.nan)
        rec_reb = self._bale(bale_code="CB-INF-R", rebound_pct=math.inf)
        s1 = self.svc.normalize_record(rec_feat, self.profile)
        s2 = self.svc.normalize_record(rec_reb, self.profile)
        self.assertTrue(s1.sentinel_flagged and s1.mask_weight == 0.0)
        self.assertTrue(s2.sentinel_flagged and s2.mask_weight == 0.0)

    def test_zero_variance_guard_avoids_nan_and_division_by_zero(self) -> None:
        constant_records = [
            self._bale(bale_code=f"CB-C-{i}", press_mpa=3.2, pore_density=50.0 + i)
            for i in range(6)
        ]
        profile = self.svc.build_calibrated_profile(constant_records, rule_version=1)
        self.assertEqual(profile.feature_scales[2], 0.0)
        sample = self.svc.normalize_record(constant_records[0], profile)
        self.assertEqual(sample.features[2], 0.0)
        self.assertTrue(all(math.isfinite(v) for v in sample.features))

    def test_shifted_column_stats_resist_large_offset_cancellation(self) -> None:
        offset = 1e11
        records = [
            self._bale(bale_code=f"CB-OFF-{i}", pore_density=offset + float(i))
            for i in (1, 2, 3, 4)
        ]
        stats = self.svc.calibrate_column_stats(records)
        expected_std = math.sqrt(1.25)
        self.assertAlmostEqual(stats.stds[0], expected_std, places=10)
        self.assertAlmostEqual(stats.means[0] - offset, 2.5, places=6)

    def test_clamping_and_version_mismatch_rejection(self) -> None:
        extreme = self._bale(bale_code="CB-EXT", pore_density=5000.0)
        sample = self.svc.normalize_record(extreme, self.profile)
        self.assertEqual(sample.features[0], self.profile.clamp_limit)

        stale = self._bale(bale_code="CB-V2", rule_version=2)
        with self.assertRaises(NormalizationVersionMismatchError):
            self.svc.normalize_record(stale, self.profile)

    def test_normalize_batch_counts_valid_padded_and_sentinels(self) -> None:
        batch = MoldBatch(
            batch_id="norm-b1",
            press_line="PL-01",
            records=(
                self._bale(bale_code="CB-1"),
                self._bale(bale_code="CB-2", thickness_raw_mm=-999.0),
                self._bale(bale_code="", is_padding=True),
            ),
            valid_slots=2,
            padded_slots=1,
        )
        norm = self.svc.normalize_batch(batch, self.profile)
        self.assertEqual(norm.valid_count, 1)
        self.assertEqual(norm.sentinel_count, 1)
        self.assertEqual(norm.padded_count, 1)
        self.assertEqual(norm.zero_variance_dims, ())


if __name__ == "__main__":
    unittest.main()

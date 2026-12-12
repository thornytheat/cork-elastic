"""Drift adjudication and over-steamed brittle cork shard quarantine kernel."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from cork_elastic.bale_store.contracts import PressCheckpoint, RuleProfile
from cork_elastic.press_fold.contracts import PressFoldDigest


@dataclass(frozen=True)
class GateEvaluation:
    """Pure decision output from comparing a fold digest to active baseline rules."""

    accepted: bool
    quarantined: bool
    applied_weight: float
    drift_sigma: float
    reason: str


def evaluate_rebound_gate(
    digest: PressFoldDigest,
    active_rule: RuleProfile,
    checkpoint: PressCheckpoint,
) -> GateEvaluation:
    """Evaluate version parity, over-steamed brittleness, and inter-batch rebound drift."""
    if digest.rule_version != active_rule.rule_version:
        return GateEvaluation(
            accepted=False,
            quarantined=True,
            applied_weight=0.0,
            drift_sigma=0.0,
            reason="stale_rule_version",
        )
    if digest.valid_count <= 0:
        return GateEvaluation(
            accepted=True,
            quarantined=False,
            applied_weight=0.0,
            drift_sigma=0.0,
            reason="empty_valid_batch",
        )
    scale_std = max(checkpoint.rebound_std, 1.0)
    drift_sigma = abs(digest.rebound_mean - checkpoint.rebound_baseline) / scale_std

    if (
        digest.steam_mean >= active_rule.brittle_steam_min
        and digest.rebound_mean <= active_rule.brittle_rebound_floor
    ):
        return GateEvaluation(
            accepted=False,
            quarantined=True,
            applied_weight=0.0,
            drift_sigma=round(drift_sigma, 6),
            reason="oversteamed_brittle_collapse",
        )

    if drift_sigma > active_rule.max_drift_sigma:
        return GateEvaluation(
            accepted=False,
            quarantined=True,
            applied_weight=0.0,
            drift_sigma=round(drift_sigma, 6),
            reason="rebound_drift_exceeded",
        )

    return GateEvaluation(
        accepted=True,
        quarantined=False,
        applied_weight=1.0,
        drift_sigma=round(drift_sigma, 6),
        reason="within_elastic_envelope",
    )


def make_quarantine_event_id(batch_id: str, reason: str, rule_version: int) -> str:
    """Create a deterministic quarantine event identifier for idempotent auditing."""
    raw = f"{batch_id}|{reason}|v{rule_version}".encode("utf-8")
    return "qe-" + hashlib.sha256(raw).hexdigest()[:16]

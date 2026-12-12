"""Canonical bale-code sorted pairwise tree reduction kernel for cork press shards."""

from __future__ import annotations

import hashlib
from decimal import Decimal, localcontext
from typing import Sequence

from cork_elastic.cell_normalizer.contracts import NormalizedCorkSample, NormalizedMoldBatch

from .contracts import FoldVersionConflictError, PressFoldDigest

GRAD_DIM = 6
ZERO_GRADS: tuple[float, ...] = (0.0,) * GRAD_DIM
ZERO_GRADS_STR: tuple[str, ...] = ("0",) * GRAD_DIM


def pairwise_tree_sum(values: Sequence[Decimal]) -> Decimal:
    """Balanced binary tree reduction over high-precision Decimal values."""
    if not values:
        return Decimal(0)
    layer = list(values)
    while len(layer) > 1:
        nxt = [layer[i] + layer[i + 1] for i in range(0, len(layer) - 1, 2)]
        if len(layer) % 2 == 1:
            nxt.append(layer[-1])
        layer = nxt
    return layer[0]


def _compute_canonical_digest(
    rule_version: int,
    valid_count: int,
    sorted_codes: Sequence[str],
    rebound_mean: Decimal,
    rebound_var: Decimal,
    steam_mean: Decimal,
) -> str:
    hasher = hashlib.sha256()
    hasher.update(f"rv={rule_version}|n={valid_count}|".encode("utf-8"))
    hasher.update(",".join(sorted_codes).encode("utf-8"))
    hasher.update(
        f"|rm={rebound_mean:.12f}|rv={rebound_var:.12f}|sm={steam_mean:.12f}".encode("utf-8")
    )
    return hasher.hexdigest()[:24]


def _sample_loss_and_grads(
    sample: NormalizedCorkSample,
    weights: Sequence[Decimal],
) -> tuple[Decimal, tuple[Decimal, ...]]:
    feats = [Decimal(str(v)) for v in sample.features]
    pred = weights[5] + sum((weights[i] * feats[i] for i in range(5)), Decimal(0))
    err = pred - Decimal(str(sample.rebound_pct))
    loss = Decimal("0.5") * err * err
    grads = tuple(err * feats[i] for i in range(5)) + (err,)
    return loss, grads


def _empty_digest(
    batch_id: str, press_line: str, rule_version: int, padded: int, sentinel: int
) -> PressFoldDigest:
    digest = _compute_canonical_digest(
        rule_version, 0, (), Decimal(0), Decimal(0), Decimal(0)
    )
    return PressFoldDigest(
        batch_id, press_line, rule_version, 0, padded, sentinel, 0.0, 0.0, 0.0,
        0.0, 0.0, ZERO_GRADS, digest, (), "0", "0", "0", "0", ZERO_GRADS_STR,
    )


def fold_normalized_batch(
    batch: NormalizedMoldBatch,
    weights: Sequence[float],
) -> PressFoldDigest:
    """Deterministically fold a normalized cork batch sorted by canonical bale_code."""
    if len(weights) != GRAD_DIM:
        raise ValueError(f"Expected {GRAD_DIM} weights, got {len(weights)}")
    valid_samples = sorted(
        (s for s in batch.samples if s.mask_weight > 0.0 and not s.is_padding and not s.sentinel_flagged),
        key=lambda s: s.bale_code,
    )
    valid_count = len(valid_samples)
    if valid_count == 0:
        return _empty_digest(
            batch.batch_id, batch.press_line, batch.rule_version, batch.padded_count, batch.sentinel_count
        )

    sorted_codes = tuple(s.bale_code for s in valid_samples)
    with localcontext() as ctx:
        ctx.prec = 34
        dec_weights = [Decimal(str(w)) for w in weights]
        dn = Decimal(valid_count)

        rebound_vals = [Decimal(str(s.rebound_pct)) for s in valid_samples]
        anchor = rebound_vals[0]
        shifted = [val - anchor for val in rebound_vals]
        shifted_sum = pairwise_tree_sum(shifted)
        rebound_sum = anchor * dn + shifted_sum
        shifted_mean = shifted_sum / dn
        rebound_mean = anchor + shifted_mean
        rebound_m2 = pairwise_tree_sum([(d - shifted_mean) * (d - shifted_mean) for d in shifted])
        rebound_var = rebound_m2 / dn

        steam_sum = pairwise_tree_sum([Decimal(str(s.steam_min)) for s in valid_samples])
        steam_mean = steam_sum / dn

        losses: list[Decimal] = []
        grad_cols: list[list[Decimal]] = [[] for _ in range(GRAD_DIM)]
        for sample in valid_samples:
            s_loss, s_grads = _sample_loss_and_grads(sample, dec_weights)
            losses.append(s_loss)
            for dim in range(GRAD_DIM):
                grad_cols[dim].append(s_grads[dim])

        loss_sum = pairwise_tree_sum(losses)
        grad_sums = [pairwise_tree_sum(col) for col in grad_cols]
        digest = _compute_canonical_digest(
            batch.rule_version, valid_count, sorted_codes, rebound_mean, rebound_var, steam_mean
        )
        return PressFoldDigest(
            batch.batch_id, batch.press_line, batch.rule_version, valid_count,
            batch.padded_count, batch.sentinel_count, float(rebound_mean), float(rebound_var),
            float(steam_mean), float(loss_sum), float(loss_sum / dn),
            tuple(float(g) for g in grad_sums), digest, sorted_codes,
            str(rebound_sum), str(rebound_m2), str(steam_sum), str(loss_sum),
            tuple(str(g) for g in grad_sums),
        )


def merge_fold_digests(
    digests: Sequence[PressFoldDigest],
    merged_batch_id: str,
    press_line: str = "merged",
) -> PressFoldDigest:
    """Merge multiple shard or microbatch fold digests with exact parallel moments."""
    if not digests:
        raise ValueError("Cannot merge an empty sequence of fold digests")
    rule_version = digests[0].rule_version
    for item in digests[1:]:
        if item.rule_version != rule_version:
            raise FoldVersionConflictError(
                f"Cannot merge rule_version={item.rule_version} with {rule_version}"
            )

    total_padded = sum(d.padded_count for d in digests)
    total_sentinel = sum(d.sentinel_count for d in digests)
    non_empty = [d for d in digests if d.valid_count > 0]
    if not non_empty:
        return _empty_digest(merged_batch_id, press_line, rule_version, total_padded, total_sentinel)

    ordered = sorted(non_empty, key=lambda d: d.sorted_bale_codes[0])
    all_codes = tuple(sorted(code for d in ordered for code in d.sorted_bale_codes))
    with localcontext() as ctx:
        ctx.prec = 34
        acc_n = Decimal(ordered[0].valid_count)
        acc_sum = Decimal(ordered[0].exact_rebound_sum)
        acc_m2 = Decimal(ordered[0].exact_rebound_m2)
        for part in ordered[1:]:
            part_n = Decimal(part.valid_count)
            part_sum = Decimal(part.exact_rebound_sum)
            delta = (part_sum / part_n) - (acc_sum / acc_n)
            new_n = acc_n + part_n
            acc_m2 = acc_m2 + Decimal(part.exact_rebound_m2) + (delta * delta) * (acc_n * part_n) / new_n
            acc_sum = acc_sum + part_sum
            acc_n = new_n

        rebound_mean = acc_sum / acc_n
        rebound_var = acc_m2 / acc_n
        steam_sum = pairwise_tree_sum([Decimal(d.exact_steam_sum) for d in ordered])
        steam_mean = steam_sum / acc_n
        loss_sum = pairwise_tree_sum([Decimal(d.exact_loss_sum) for d in ordered])
        grad_sums = [
            pairwise_tree_sum([Decimal(d.exact_grad_sums[dim]) for d in ordered])
            for dim in range(GRAD_DIM)
        ]
        digest = _compute_canonical_digest(
            rule_version, int(acc_n), all_codes, rebound_mean, rebound_var, steam_mean
        )
        return PressFoldDigest(
            merged_batch_id, press_line, rule_version, int(acc_n), total_padded, total_sentinel,
            float(rebound_mean), float(rebound_var), float(steam_mean), float(loss_sum),
            float(loss_sum / acc_n), tuple(float(g) for g in grad_sums), digest, all_codes,
            str(acc_sum), str(acc_m2), str(steam_sum), str(loss_sum),
            tuple(str(g) for g in grad_sums),
        )

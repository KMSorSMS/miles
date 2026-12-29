"""Sum Tinker losses over datums without server-side normalization.

Client loss inputs carry normalization; the trainer accumulates raw sums.
The SDK represents custom-loss gradients as `weights = -dL/dlogprob` with `cross_entropy`.
Per-datum outputs are gathered across the CP group; the loss stays a local-shard sum.
"""

import math
from argparse import Namespace
from collections.abc import Callable

import torch
import torch.distributed as dist

from miles.backends.training_utils.data.context_parallel import (
    get_local_response_loss_masks,
    iter_local_response_rows,
    slice_log_prob_with_cp,
)
from miles.backends.training_utils.loss.hub.logit_processors import get_log_probs_and_entropy
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.types import RolloutBatch

PPO_DEFAULTS = {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}
CISPO_DEFAULTS = {"clip_low_threshold": 0.0, "clip_high_threshold": 4.0}
DRO_DEFAULTS = {"beta": 0.05}
_MIS_CONFIG_KEYS = ("mis_seq_low", "mis_seq_high", "mis_veto_ratio", "mis_token_low", "mis_token_high")
_MIS_EXP_CLAMP = 20.0
_DEFAULT_LOGIT_STATS_CHUNK_SIZE = 256


def _has_mis_config(config: dict) -> bool:
    return any(config.get(key) is not None for key in _MIS_CONFIG_KEYS)


@torch.no_grad()
def _apply_mis_masks(
    args: Namespace,
    batch: RolloutBatch,
    log_probs: list[torch.Tensor],
    advantages: list,
    masks: list[torch.Tensor],
    config: dict,
    *,
    include_zero_adv: bool = False,
) -> tuple[list[torch.Tensor], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Apply opt-in Geo-Sequence MIS and/or Token-level ICEPOP masking (CP-safe, detached).

    For standard RL objectives (IS/PPO/CISPO), active tokens are ``(mask > 0) & (advantages != 0)``
    so prompt tokens (where clients place ``advantages == 0`` and ``sampling_logprobs == 0``)
    and DP-padding datums (``mask == 0``) never distort sequence ratios or masking stats.
    For objectives with a divergence penalty on zero-advantage tokens (DRO), ``include_zero_adv=True``
    checks every ``mask > 0`` token so outlier tokens cannot leak through the penalty term.
    """
    num_datums = len(log_probs)
    device = log_probs[0].device if num_datums > 0 else torch.device("cpu")
    parallel_state = get_parallel_state()

    mis_seq_low = config.get("mis_seq_low")
    mis_seq_high = config.get("mis_seq_high")
    mis_veto_ratio = config.get("mis_veto_ratio")
    mis_token_low = config.get("mis_token_low")
    mis_token_high = config.get("mis_token_high")
    log_seq_low = math.log(float(mis_seq_low)) if (mis_seq_low is not None and float(mis_seq_low) > 0.0) else None
    log_seq_high = math.log(float(mis_seq_high)) if (mis_seq_high is not None and float(mis_seq_high) > 0.0) else None
    veto_log_thresh = math.log(float(mis_veto_ratio)) if mis_veto_ratio is not None else None
    log_tok_low = math.log(float(mis_token_low)) if (mis_token_low is not None and float(mis_token_low) > 0.0) else None
    log_tok_high = math.log(float(mis_token_high)) if (mis_token_high is not None and float(mis_token_high) > 0.0) else None
    check_seq = mis_seq_low is not None or mis_seq_high is not None or veto_log_thresh is not None
    check_tok = mis_token_low is not None or mis_token_high is not None

    local_deltas: list[torch.Tensor] = []
    local_active_masks: list[torch.Tensor] = []
    seq_sum_deltas = torch.zeros(num_datums, dtype=torch.float64, device=device)
    seq_active_counts = torch.zeros(num_datums, dtype=torch.float64, device=device)
    seq_max_abs_deltas = torch.zeros(num_datums, dtype=torch.float64, device=device)

    for i, (log_prob, sampling_lp, adv, mask) in enumerate(
        zip(log_probs, batch["rollout_log_probs"], advantages, masks, strict=True)
    ):
        adv_t = _as_tensor_like(adv, log_prob)
        active = (mask > 0) if include_zero_adv else ((mask > 0) & (adv_t != 0))
        delta = log_prob.detach().to(torch.float64) - _as_tensor_like(sampling_lp, log_prob).to(torch.float64)
        local_deltas.append(delta)
        local_active_masks.append(active)
        if bool(active.any().item()):
            active_delta = delta[active]
            seq_sum_deltas[i] = active_delta.sum()
            seq_active_counts[i] = float(active_delta.numel())
            # Replace non-finite deltas with +inf so MAX all_reduce deterministically flags them across CP ranks.
            safe_abs = torch.where(
                torch.isfinite(active_delta),
                active_delta.abs(),
                torch.full_like(active_delta, float("inf")),
            )
            seq_max_abs_deltas[i] = safe_abs.amax()

    global_sum_deltas = seq_sum_deltas.clone()
    global_active_counts = seq_active_counts.clone()
    global_max_abs_deltas = seq_max_abs_deltas.clone()
    if parallel_state.cp.size > 1 and num_datums > 0:
        packed = torch.cat([global_sum_deltas, global_active_counts])
        dist.all_reduce(packed, op=dist.ReduceOp.SUM, group=parallel_state.cp.group)
        global_sum_deltas = packed[:num_datums]
        global_active_counts = packed[num_datums:]
        if check_seq:
            dist.all_reduce(global_max_abs_deltas, op=dist.ReduceOp.MAX, group=parallel_state.cp.group)

    effective_masks: list[torch.Tensor] = []
    # For seq-level counts (already global), place on cp.rank == 0 so _gather_per_datum_outputs'
    # single CP SUM all_reduce yields exact 0.0 or 1.0 on every rank.
    is_cp_root = parallel_state.cp.rank == 0
    mis_seq_active = torch.zeros(num_datums, dtype=torch.float32, device=device)
    mis_seq_masked = torch.zeros(num_datums, dtype=torch.float32, device=device)
    mis_token_active = torch.zeros(num_datums, dtype=torch.float32, device=device)
    mis_token_masked = torch.zeros(num_datums, dtype=torch.float32, device=device)

    for i, (delta, active, mask) in enumerate(zip(local_deltas, local_active_masks, masks, strict=True)):
        total_count = float(global_active_counts[i].item())
        seq_masked = False
        if total_count > 0.0:
            if is_cp_root:
                mis_seq_active[i] = 1.0
            if check_seq:
                mean_delta = float(global_sum_deltas[i].item()) / total_count
                max_abs = float(global_max_abs_deltas[i].item())
                if not (math.isfinite(mean_delta) and math.isfinite(max_abs)):
                    seq_masked = True
                else:
                    if log_seq_low is not None and mean_delta < log_seq_low:
                        seq_masked = True
                    if mis_seq_high is not None and (log_seq_high is None or mean_delta > log_seq_high):
                        seq_masked = True
                    if veto_log_thresh is not None and max_abs > veto_log_thresh:
                        seq_masked = True
            if seq_masked and is_cp_root:
                mis_seq_masked[i] = 1.0

        local_count = int(seq_active_counts[i].item())
        mis_token_active[i] = float(local_count)
        if seq_masked:
            eff_mask = torch.zeros_like(mask)
            mis_token_masked[i] = float(local_count)
        elif check_tok and local_count > 0:
            in_bounds = torch.isfinite(delta)
            if log_tok_low is not None:
                in_bounds = in_bounds & (delta >= log_tok_low)
            if mis_token_high is not None:
                in_bounds = in_bounds & (delta <= log_tok_high) if log_tok_high is not None else torch.zeros_like(active)
            eff_mask = torch.where(active, mask * in_bounds.to(mask.dtype), mask)
            mis_token_masked[i] = float((active & ~in_bounds).sum().item())
        else:
            eff_mask = mask
        effective_masks.append(eff_mask)

    return effective_masks, (mis_seq_active, mis_seq_masked, mis_token_active, mis_token_masked)


def _build_label_tokens(batch: RolloutBatch) -> list[torch.Tensor]:
    # Tinker targets are explicit labels: splice them over the response region of the gather sequence
    return [
        torch.cat([tokens[: len(tokens) - len(targets)], _as_tensor_like(targets, tokens)])
        for tokens, targets in zip(batch["unconcat_tokens"], batch["target_tokens"], strict=True)
    ]


def _target_logprobs(args: Namespace, batch: RolloutBatch, logits: torch.Tensor) -> list[torch.Tensor]:
    outputs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=_build_label_tokens(batch),
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=False,
        max_seq_lens=batch.get("max_seq_lens", None),
        lm_head=batch.get("lm_head"),
    )
    return outputs["log_probs"]


_DEFAULT_TARGET_LOGPROBS = _target_logprobs


def _target_logprobs_and_entropy(
    args: Namespace, batch: RolloutBatch, logits: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    # Preserve compatibility with unit tests that monkeypatch `_target_logprobs` directly.
    if _target_logprobs is not _DEFAULT_TARGET_LOGPROBS:
        return _target_logprobs(args, batch, logits), None
    outputs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=_build_label_tokens(batch),
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=True,
        entropy_requires_grad=False,
        max_seq_lens=batch.get("max_seq_lens", None),
        lm_head=batch.get("lm_head"),
    )
    return outputs["log_probs"], outputs.get("entropy")


_DEFAULT_TARGET_LOGPROBS_AND_ENTROPY = _target_logprobs_and_entropy


def _target_logprobs_entropy_and_stats(
    args: Namespace, batch: RolloutBatch, logits: torch.Tensor
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None, tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None]:
    # Preserve compatibility with unit tests that monkeypatch `_target_logprobs` or `_target_logprobs_and_entropy`.
    if _target_logprobs is not _DEFAULT_TARGET_LOGPROBS:
        return _target_logprobs(args, batch, logits), None, None
    if _target_logprobs_and_entropy is not _DEFAULT_TARGET_LOGPROBS_AND_ENTROPY:
        log_probs, entropies = _target_logprobs_and_entropy(args, batch, logits)
        return log_probs, entropies, None
    outputs = get_log_probs_and_entropy(
        logits,
        args=args,
        unconcat_tokens=_build_label_tokens(batch),
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        with_entropy=True,
        entropy_requires_grad=False,
        max_seq_lens=batch.get("max_seq_lens", None),
        lm_head=batch.get("lm_head"),
        with_logit_stats=True,
    )
    return outputs["log_probs"], outputs.get("entropy"), outputs.get("logit_stats")


@torch.no_grad()
def _compute_logit_stability_stats(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compute chunked, TP-aware per-datum (z_loss_sum, logit_tokens, logit_max_abs).

    Runs strictly under ``torch.no_grad()`` on detached logits without mutating them.
    Skips cleanly for ``fused``/``fused_lm_head``, empty logits, or synthetic non-3D test doubles.
    """
    log_probs_backend = getattr(
        args, "log_probs_backend", None
    )  # config-access-exempt: minimal unit-test Namespaces may omit log_probs_backend
    if log_probs_backend in ("fused", "fused_lm_head") or logits.numel() == 0 or logits.ndim != 3:
        return None
    if "unconcat_tokens" not in batch:
        return None

    parallel_state = get_parallel_state()
    detached = logits.detach()
    max_seq_lens = batch.get("max_seq_lens", None)
    if args.qkv_format == "thd":
        flat_logits = detached.squeeze(0)
    else:
        flat_logits = detached.reshape(-1, detached.size(-1))

    shard_size = flat_logits.size(-1)
    train_backend = getattr(
        args, "train_backend", None
    )  # config-access-exempt: minimal unit-test Namespaces may omit train_backend
    backend_cfg = getattr(
        args, "backend", None
    )  # config-access-exempt: minimal unit-test Namespaces may omit nested backend config
    vocab_size = (
        getattr(
            backend_cfg, "vocab_size", None
        )  # config-access-exempt: optional Megatron vocab_size used to exclude vocab padding columns
        if train_backend == "megatron" and backend_cfg is not None
        else None
    )
    start = parallel_state.tp.rank * shard_size
    n_unpadded = shard_size if vocab_size is None else min(max(int(vocab_size) - start, 0), shard_size)

    raw_chunk_size = getattr(
        args, "log_probs_chunk_size", None
    )  # config-access-exempt: minimal unit-test Namespaces may omit log_probs_chunk_size
    chunk_size = (
        int(raw_chunk_size) if raw_chunk_size is not None and int(raw_chunk_size) > 0 else _DEFAULT_LOGIT_STATS_CHUNK_SIZE
    )
    allgather_cp = bool(
        getattr(
            args, "allgather_cp", False
        )  # config-access-exempt: minimal unit-test Namespaces may omit allgather_cp
    )

    layout = iter_local_response_rows(
        flat_logits.size(0),
        qkv_format=args.qkv_format,
        allgather_cp=allgather_cp,
        unconcat_tokens=batch["unconcat_tokens"],
        total_lengths=batch["total_lengths"],
        response_lengths=batch["response_lengths"],
        max_seq_lens=max_seq_lens,
        include_response_indices=False,
    )

    num_datums = len(batch["total_lengths"])
    device = detached.device
    z_loss_sums = torch.zeros(num_datums, dtype=torch.float64, device=device)
    logit_tokens = torch.zeros(num_datums, dtype=torch.float32, device=device)
    logit_max_abs = torch.zeros(num_datums, dtype=torch.float32, device=device)

    for datum_idx, (row_ranges, _, _) in enumerate(layout):
        datum_z_sum = torch.zeros((), dtype=torch.float64, device=device)
        datum_max_abs = torch.zeros((), dtype=torch.float32, device=device)
        datum_count = 0
        for row_start, row_end in row_ranges:
            for chunk_start in range(row_start, row_end, chunk_size):
                chunk_end = min(chunk_start + chunk_size, row_end)
                rows_in_chunk = chunk_end - chunk_start
                datum_count += rows_in_chunk
                if n_unpadded > 0:
                    chunk = flat_logits[chunk_start:chunk_end]
                    if n_unpadded < shard_size:
                        chunk = chunk[..., :n_unpadded]
                    chunk_f = chunk.to(torch.float32)
                    datum_max_abs = torch.maximum(datum_max_abs, chunk_f.abs().amax())
                    local_lse = torch.logsumexp(chunk_f, dim=-1)
                else:
                    local_lse = torch.full((rows_in_chunk,), float("-inf"), dtype=torch.float32, device=device)

                if parallel_state.tp.size > 1:
                    max_lse = local_lse.clone()
                    dist.all_reduce(max_lse, op=dist.ReduceOp.MAX, group=parallel_state.tp.group)
                    sum_exp = torch.where(
                        torch.isfinite(local_lse),
                        torch.exp(local_lse - max_lse),
                        torch.zeros_like(local_lse),
                    )
                    dist.all_reduce(sum_exp, op=dist.ReduceOp.SUM, group=parallel_state.tp.group)
                    global_lse = max_lse + torch.log(sum_exp)
                else:
                    global_lse = local_lse

                datum_z_sum = datum_z_sum + global_lse.to(torch.float64).square().sum()

        z_loss_sums[datum_idx] = datum_z_sum
        logit_tokens[datum_idx] = float(datum_count)
        logit_max_abs[datum_idx] = datum_max_abs

    if parallel_state.tp.size > 1:
        dist.all_reduce(logit_max_abs, op=dist.ReduceOp.MAX, group=parallel_state.tp.group)

    return z_loss_sums, logit_tokens, logit_max_abs


def _as_tensor_like(values, reference: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(values, dtype=reference.dtype, device=reference.device)


def _local_response_values(args: Namespace, batch: RolloutBatch, values: list) -> list:
    """This rank's zigzag CP shard of each full-length client vector; `rollout_log_probs` arrives pre-sliced."""
    max_seq_lens = batch.get("max_seq_lens", None)
    return [
        slice_log_prob_with_cp(
            value,
            total_length,
            response_length,
            args.qkv_format,
            max_seq_lens[i] if max_seq_lens is not None else None,
        )
        for i, (value, total_length, response_length) in enumerate(
            zip(values, batch["total_lengths"], batch["response_lengths"], strict=True)
        )
    ]


def _local_response_masks(args: Namespace, batch: RolloutBatch, log_probs: list[torch.Tensor]) -> list[torch.Tensor]:
    """This CP rank's slice of each loss mask; a DP-padding datum is all zeros and must not reach the objective."""
    local_masks = get_local_response_loss_masks(
        batch["total_lengths"],
        batch["response_lengths"],
        batch["loss_masks"],
        args.qkv_format,
        batch.get("max_seq_lens", None),
    )
    return [_as_tensor_like(mask, log_prob) for mask, log_prob in zip(local_masks, log_probs, strict=True)]


def _gather_per_datum_outputs(
    args: Namespace,
    batch: RolloutBatch,
    log_probs: list[torch.Tensor],
    per_datum_losses: list[torch.Tensor],
    entropies: list[torch.Tensor] | None = None,
    logit_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    mis_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> list[dict]:
    """Per-datum outputs reported back to the client; identical on every CP rank."""
    if not per_datum_losses:
        return []
    parallel_state = get_parallel_state()
    logprobs = [log_prob.detach().reshape(-1) for log_prob in log_probs]
    detached_entropies = [entropy.detach().reshape(-1) for entropy in entropies] if entropies is not None else None
    if parallel_state.cp.size > 1:
        response_lengths = batch["response_lengths"]
        local_positions = _local_response_values(
            args, batch, [torch.arange(n, device=logprobs[0].device) for n in response_lengths]
        )
        logprobs = [
            logprob.new_zeros(n).index_copy_(0, positions, logprob)
            for logprob, positions, n in zip(logprobs, local_positions, response_lengths, strict=True)
        ]
        if detached_entropies is not None:
            detached_entropies = [
                entropy.new_zeros(n).index_copy_(0, positions, entropy)
                for entropy, positions, n in zip(detached_entropies, local_positions, response_lengths, strict=True)
            ]

    losses_tensor = torch.stack([local_loss.detach() for local_loss in per_datum_losses])
    # Accumulate and reduce telemetry in at least fp32 so bf16/fp16 losses never
    # truncate logit_tokens (>256 in bf16) or overflow z_loss_sums (>65504 in fp16).
    buf_dtype = torch.promote_types(losses_tensor.dtype, torch.float32)
    parts = [losses_tensor.to(dtype=buf_dtype), *[lp.to(dtype=buf_dtype) for lp in logprobs]]
    if detached_entropies is not None:
        parts.extend(ent.to(dtype=buf_dtype) for ent in detached_entropies)
    if logit_stats is not None:
        z_loss_sums, logit_tokens, logit_max_abs = logit_stats
        parts.append(z_loss_sums.detach().to(dtype=buf_dtype, device=losses_tensor.device))
        parts.append(logit_tokens.detach().to(dtype=buf_dtype, device=losses_tensor.device))
    else:
        logit_max_abs = None
    if mis_stats is not None:
        for stat_tensor in mis_stats:
            parts.append(stat_tensor.detach().to(dtype=buf_dtype, device=losses_tensor.device))

    packed_sum = torch.cat(parts)
    if parallel_state.cp.size > 1:
        dist.all_reduce(packed_sum, group=parallel_state.cp.group)
        if logit_max_abs is not None:
            logit_max_abs = logit_max_abs.detach().clone()
            dist.all_reduce(logit_max_abs, op=dist.ReduceOp.MAX, group=parallel_state.cp.group)

    packed_sum = packed_sum.cpu()
    num_datums = len(logprobs)
    offset = 0
    full_losses = [full_loss.clone() for full_loss in packed_sum[offset : offset + num_datums].unbind()]
    offset += num_datums

    lp_sizes = [logprob.numel() for logprob in logprobs]
    lp_total = sum(lp_sizes)
    full_logprobs = [logprob.clone() for logprob in packed_sum[offset : offset + lp_total].split(lp_sizes)]
    offset += lp_total

    full_entropies: list[torch.Tensor] | None = None
    if detached_entropies is not None:
        ent_sizes = [entropy.numel() for entropy in detached_entropies]
        ent_total = sum(ent_sizes)
        full_entropies = [entropy.clone() for entropy in packed_sum[offset : offset + ent_total].split(ent_sizes)]
        offset += ent_total

    full_z_loss_sums: torch.Tensor | None = None
    full_logit_tokens: torch.Tensor | None = None
    full_logit_max_abs: torch.Tensor | None = None
    if logit_max_abs is not None:
        full_z_loss_sums = packed_sum[offset : offset + num_datums]
        offset += num_datums
        full_logit_tokens = packed_sum[offset : offset + num_datums]
        offset += num_datums
        full_logit_max_abs = logit_max_abs.detach().cpu()

    full_mis_seq_active: torch.Tensor | None = None
    full_mis_seq_masked: torch.Tensor | None = None
    full_mis_token_active: torch.Tensor | None = None
    full_mis_token_masked: torch.Tensor | None = None
    if mis_stats is not None:
        full_mis_seq_active = packed_sum[offset : offset + num_datums]
        offset += num_datums
        full_mis_seq_masked = packed_sum[offset : offset + num_datums]
        offset += num_datums
        full_mis_token_active = packed_sum[offset : offset + num_datums]
        offset += num_datums
        full_mis_token_masked = packed_sum[offset : offset + num_datums]
        offset += num_datums

    outputs = []
    for i, (sample_index, full_logprob, full_loss) in enumerate(
        zip(batch["sample_indices"], full_logprobs, full_losses, strict=True)
    ):
        item = {"sample_index": sample_index, "logprobs": full_logprob, "loss": full_loss}
        if full_entropies is not None:
            item["entropy"] = full_entropies[i]
        if full_z_loss_sums is not None and full_logit_tokens is not None and full_logit_max_abs is not None:
            item["z_loss_sum"] = float(full_z_loss_sums[i].item())
            item["logit_tokens"] = int(round(float(full_logit_tokens[i].item())))
            item["logit_max_abs"] = float(full_logit_max_abs[i].item())
        if (
            full_mis_seq_active is not None
            and full_mis_seq_masked is not None
            and full_mis_token_active is not None
            and full_mis_token_masked is not None
        ):
            item["mis_seq_active"] = float(full_mis_seq_active[i].item())
            item["mis_seq_masked"] = float(full_mis_seq_masked[i].item())
            item["mis_token_active"] = float(full_mis_token_active[i].item())
            item["mis_token_masked"] = float(full_mis_token_masked[i].item())
        outputs.append(item)
    return outputs


def _sum_loss_and_outputs(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    log_probs: list[torch.Tensor],
    per_datum_losses: list[torch.Tensor],
    entropies: list[torch.Tensor] | None = None,
    mis_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    logit_stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict]:
    if any(log_prob.numel() for log_prob in log_probs):
        loss = torch.stack(per_datum_losses).sum()
    else:
        loss = logits[..., :0].sum(dtype=torch.float32)  # zero, but still connected to logits for backward
    if logit_stats is None and entropies is not None:
        logit_stats = _compute_logit_stability_stats(args, batch, logits)
    per_datum = _gather_per_datum_outputs(
        args, batch, log_probs, per_datum_losses, entropies=entropies, logit_stats=logit_stats, mis_stats=mis_stats
    )
    return loss, {"loss": loss.detach(), "per_datum": per_datum}


def cross_entropy_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    log_probs, entropies, logit_stats = _target_logprobs_entropy_and_stats(args, batch, logits)
    per_datum_losses = [
        -(_as_tensor_like(weights, log_prob) * log_prob * mask).sum()
        for log_prob, weights, mask in zip(
            log_probs,
            _local_response_values(args, batch, batch["loss_weights"]),
            _local_response_masks(args, batch, log_probs),
            strict=True,
        )
    ]
    return _sum_loss_and_outputs(
        args, batch, logits, log_probs, per_datum_losses, entropies=entropies, logit_stats=logit_stats
    )


def _safe_masked_delta(
    log_prob: torch.Tensor,
    sampling_log_prob,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Compute ``log_prob - sampling_log_prob`` with masked positions zeroed BEFORE exp/pow.

    Using ``torch.where`` before any exponential or square guarantees that masked-out
    outlier tokens (DP padding or MIS-vetoed tokens where ``exp(delta) == inf``) emit
    exact ``0.0`` in both forward and backward instead of ``inf * 0.0 = NaN``.
    """
    delta = log_prob - _as_tensor_like(sampling_log_prob, log_prob)
    return torch.where(mask > 0, delta, torch.zeros_like(delta))


def importance_sampling_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    tis_clip_low = config.get("tis_clip_low")
    tis_clip_high = config.get("tis_clip_high")
    log_tis_low = math.log(float(tis_clip_low)) if (tis_clip_low is not None and float(tis_clip_low) > 0.0) else None
    log_tis_high = math.log(float(tis_clip_high)) if tis_clip_high is not None else None
    log_probs, entropies, logit_stats = _target_logprobs_entropy_and_stats(args, batch, logits)
    local_advantages = _local_response_values(args, batch, batch["advantages"])
    local_masks = _local_response_masks(args, batch, log_probs)
    mis_stats = None
    if _has_mis_config(config):
        local_masks, mis_stats = _apply_mis_masks(args, batch, log_probs, local_advantages, local_masks, config)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        local_advantages,
        local_masks,
        strict=True,
    ):
        advantages = _as_tensor_like(advantage, log_prob)
        # Zero out prompt / zero-advantage positions before exp() so huge deltas never produce inf * 0 = NaN.
        active_mask = ((mask > 0) & (advantages != 0)).to(mask.dtype)
        safe_delta = _safe_masked_delta(log_prob, sampling_log_prob, active_mask)
        if log_tis_low is not None or log_tis_high is not None:
            # Clamp in log-space before exp so extreme positive deltas never hit
            # d/dx clamp(exp(x), max=c) = 0 * inf = NaN in autograd backward.
            safe_delta = torch.clamp(safe_delta, min=log_tis_low, max=log_tis_high)
        ratio = torch.exp(safe_delta)
        per_datum_losses.append(-(ratio * advantages * active_mask).sum())
    return _sum_loss_and_outputs(
        args, batch, logits, log_probs, per_datum_losses, entropies=entropies, mis_stats=mis_stats, logit_stats=logit_stats
    )


def ppo_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    clip_low = float(config.get("clip_low_threshold", PPO_DEFAULTS["clip_low_threshold"]))
    clip_high = float(config.get("clip_high_threshold", PPO_DEFAULTS["clip_high_threshold"]))
    log_clip_low = math.log(clip_low) if clip_low > 0.0 else None
    log_clip_high = math.log(clip_high) if clip_high > 0.0 else None
    log_probs, entropies, logit_stats = _target_logprobs_entropy_and_stats(args, batch, logits)
    local_advantages = _local_response_values(args, batch, batch["advantages"])
    local_masks = _local_response_masks(args, batch, log_probs)
    mis_stats = None
    if _has_mis_config(config):
        local_masks, mis_stats = _apply_mis_masks(args, batch, log_probs, local_advantages, local_masks, config)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        local_advantages,
        local_masks,
        strict=True,
    ):
        advantages = _as_tensor_like(advantage, log_prob)
        active_mask = ((mask > 0) & (advantages != 0)).to(mask.dtype)
        safe_delta = _safe_masked_delta(log_prob, sampling_log_prob, active_mask)
        # Algebraically identical to min(exp(d) * a, clamp(exp(d), c_lo, c_hi) * a)
        # while selecting and clamping in log-space BEFORE a single exp() so clipped
        # extreme deltas never compute 0 * inf = NaN in PyTorch autograd backward.
        pos_delta = torch.clamp(safe_delta, max=log_clip_high) if log_clip_high is not None else torch.zeros_like(safe_delta)
        neg_delta = torch.clamp(safe_delta, min=log_clip_low) if log_clip_low is not None else safe_delta
        effective_delta = torch.where(advantages >= 0, pos_delta, neg_delta)
        effective_ratio = torch.exp(effective_delta)
        if log_clip_high is None:
            effective_ratio = torch.where(advantages >= 0, torch.full_like(effective_ratio, clip_high), effective_ratio)
        objective = effective_ratio * advantages
        per_datum_losses.append(-(objective * active_mask).sum())
    return _sum_loss_and_outputs(
        args, batch, logits, log_probs, per_datum_losses, entropies=entropies, mis_stats=mis_stats, logit_stats=logit_stats
    )


def cispo_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    clip_low = float(config.get("clip_low_threshold", CISPO_DEFAULTS["clip_low_threshold"]))
    clip_high = float(config.get("clip_high_threshold", CISPO_DEFAULTS["clip_high_threshold"]))
    log_clip_low = math.log(clip_low) if clip_low > 0.0 else None
    max_log_cap = max(_MIS_EXP_CLAMP, math.log(max(clip_high, 1.0)) + 1.0)
    log_probs, entropies, logit_stats = _target_logprobs_entropy_and_stats(args, batch, logits)
    local_advantages = _local_response_values(args, batch, batch["advantages"])
    local_masks = _local_response_masks(args, batch, log_probs)
    mis_stats = None
    if _has_mis_config(config):
        local_masks, mis_stats = _apply_mis_masks(args, batch, log_probs, local_advantages, local_masks, config)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        local_advantages,
        local_masks,
        strict=True,
    ):
        advantages = _as_tensor_like(advantage, log_prob)
        active_mask = ((mask > 0) & (advantages != 0)).to(mask.dtype)
        safe_delta = _safe_masked_delta(log_prob, sampling_log_prob, active_mask)
        # Only floor negative log ratios when clip_low > 0 so clip_low == 0 preserves true exp(-large) -> 0.
        ratio = torch.exp(torch.clamp(safe_delta.detach(), min=log_clip_low, max=max_log_cap))
        coefficient = torch.clamp(ratio, clip_low, clip_high).detach()
        per_datum_losses.append(-(coefficient * log_prob * advantages * active_mask).sum())
    return _sum_loss_and_outputs(
        args, batch, logits, log_probs, per_datum_losses, entropies=entropies, mis_stats=mis_stats, logit_stats=logit_stats
    )


def dro_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    beta = config.get("beta", DRO_DEFAULTS["beta"])
    log_probs, entropies, logit_stats = _target_logprobs_entropy_and_stats(args, batch, logits)
    local_advantages = _local_response_values(args, batch, batch["advantages"])
    local_masks = _local_response_masks(args, batch, log_probs)
    mis_stats = None
    if _has_mis_config(config):
        local_masks, mis_stats = _apply_mis_masks(
            args, batch, log_probs, local_advantages, local_masks, config, include_zero_adv=True
        )
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        local_advantages,
        local_masks,
        strict=True,
    ):
        divergence = _safe_masked_delta(log_prob, sampling_log_prob, mask)
        objective = log_prob * _as_tensor_like(advantage, log_prob) - 0.5 * beta * divergence**2
        per_datum_losses.append(-(objective * mask).sum())
    return _sum_loss_and_outputs(
        args, batch, logits, log_probs, per_datum_losses, entropies=entropies, mis_stats=mis_stats, logit_stats=logit_stats
    )


TINKER_LOSS_FUNCTIONS = {
    "cross_entropy": cross_entropy_loss_function,
    "importance_sampling": importance_sampling_loss_function,
    "ppo": ppo_loss_function,
    "cispo": cispo_loss_function,
    "dro": dro_loss_function,
}

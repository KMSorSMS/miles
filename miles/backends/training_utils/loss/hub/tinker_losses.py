"""Sum Tinker losses over datums without server-side normalization.

Client loss inputs carry normalization; the trainer accumulates raw sums.
The SDK represents custom-loss gradients as `weights = -dL/dlogprob` with `cross_entropy`.
Per-datum outputs are gathered across the CP group; the loss stays a local-shard sum.
"""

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
_DEFAULT_LOGIT_STATS_CHUNK_SIZE = 256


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
    )
    return outputs["log_probs"], outputs.get("entropy")


@torch.no_grad()
def _compute_logit_stability_stats(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Compute chunked, TP-aware per-datum (z_loss_sum, logit_tokens, logit_max_abs).

    Runs strictly under ``torch.no_grad()`` on detached logits without mutating them.
    Skips cleanly for ``fused_lm_head``, empty logits, or synthetic non-3D test doubles.
    """
    log_probs_backend = getattr(
        args, "log_probs_backend", None
    )  # config-access-exempt: minimal unit-test Namespaces may omit log_probs_backend
    if log_probs_backend == "fused_lm_head" or logits.numel() == 0 or logits.ndim != 3:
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
    z_loss_sums = torch.zeros(num_datums, dtype=torch.float32, device=device)
    logit_tokens = torch.zeros(num_datums, dtype=torch.float32, device=device)
    logit_max_abs = torch.zeros(num_datums, dtype=torch.float32, device=device)

    for datum_idx, (row_ranges, _, _) in enumerate(layout):
        datum_z_sum = torch.zeros((), dtype=torch.float32, device=device)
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

                datum_z_sum = datum_z_sum + global_lse.square().sum()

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
        outputs.append(item)
    return outputs


def _sum_loss_and_outputs(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    log_probs: list[torch.Tensor],
    per_datum_losses: list[torch.Tensor],
    entropies: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict]:
    if any(log_prob.numel() for log_prob in log_probs):
        loss = torch.stack(per_datum_losses).sum()
    else:
        loss = logits[..., :0].sum(dtype=torch.float32)  # zero, but still connected to logits for backward
    logit_stats = _compute_logit_stability_stats(args, batch, logits) if entropies is not None else None
    per_datum = _gather_per_datum_outputs(
        args, batch, log_probs, per_datum_losses, entropies=entropies, logit_stats=logit_stats
    )
    return loss, {"loss": loss.detach(), "per_datum": per_datum}


def cross_entropy_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    log_probs, entropies = _target_logprobs_and_entropy(args, batch, logits)
    per_datum_losses = [
        -(_as_tensor_like(weights, log_prob) * log_prob * mask).sum()
        for log_prob, weights, mask in zip(
            log_probs,
            _local_response_values(args, batch, batch["loss_weights"]),
            _local_response_masks(args, batch, log_probs),
            strict=True,
        )
    ]
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses, entropies=entropies)


def importance_sampling_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    log_probs, entropies = _target_logprobs_and_entropy(args, batch, logits)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        _local_response_values(args, batch, batch["advantages"]),
        _local_response_masks(args, batch, log_probs),
        strict=True,
    ):
        ratio = torch.exp(log_prob - _as_tensor_like(sampling_log_prob, log_prob))
        per_datum_losses.append(-(ratio * _as_tensor_like(advantage, log_prob) * mask).sum())
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses, entropies=entropies)


def ppo_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    clip_low = config.get("clip_low_threshold", PPO_DEFAULTS["clip_low_threshold"])
    clip_high = config.get("clip_high_threshold", PPO_DEFAULTS["clip_high_threshold"])
    log_probs, entropies = _target_logprobs_and_entropy(args, batch, logits)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        _local_response_values(args, batch, batch["advantages"]),
        _local_response_masks(args, batch, log_probs),
        strict=True,
    ):
        ratio = torch.exp(log_prob - _as_tensor_like(sampling_log_prob, log_prob))
        advantages = _as_tensor_like(advantage, log_prob)
        objective = torch.minimum(ratio * advantages, torch.clamp(ratio, clip_low, clip_high) * advantages)
        per_datum_losses.append(-(objective * mask).sum())
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses, entropies=entropies)


def cispo_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    clip_low = config.get("clip_low_threshold", CISPO_DEFAULTS["clip_low_threshold"])
    clip_high = config.get("clip_high_threshold", CISPO_DEFAULTS["clip_high_threshold"])
    log_probs, entropies = _target_logprobs_and_entropy(args, batch, logits)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        _local_response_values(args, batch, batch["advantages"]),
        _local_response_masks(args, batch, log_probs),
        strict=True,
    ):
        ratio = torch.exp(log_prob - _as_tensor_like(sampling_log_prob, log_prob))
        coefficient = torch.clamp(ratio, clip_low, clip_high).detach()
        per_datum_losses.append(-(coefficient * log_prob * _as_tensor_like(advantage, log_prob) * mask).sum())
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses, entropies=entropies)


def dro_loss_function(
    args: Namespace,
    batch: RolloutBatch,
    logits: torch.Tensor,
    sum_of_sample_mean: Callable[[torch.Tensor], torch.Tensor],
) -> tuple[torch.Tensor, dict]:
    config = batch.get("loss_fn_config") or {}
    beta = config.get("beta", DRO_DEFAULTS["beta"])
    log_probs, entropies = _target_logprobs_and_entropy(args, batch, logits)
    per_datum_losses = []
    for log_prob, sampling_log_prob, advantage, mask in zip(
        log_probs,
        batch["rollout_log_probs"],
        _local_response_values(args, batch, batch["advantages"]),
        _local_response_masks(args, batch, log_probs),
        strict=True,
    ):
        divergence = log_prob - _as_tensor_like(sampling_log_prob, log_prob)
        objective = log_prob * _as_tensor_like(advantage, log_prob) - 0.5 * beta * divergence**2
        per_datum_losses.append(-(objective * mask).sum())
    return _sum_loss_and_outputs(args, batch, logits, log_probs, per_datum_losses, entropies=entropies)


TINKER_LOSS_FUNCTIONS = {
    "cross_entropy": cross_entropy_loss_function,
    "importance_sampling": importance_sampling_loss_function,
    "ppo": ppo_loss_function,
    "cispo": cispo_loss_function,
    "dro": dro_loss_function,
}

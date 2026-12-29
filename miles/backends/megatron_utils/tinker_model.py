"""Shared Tinker Megatron execution helpers for Multi-LoRA and Full Fine-Tuning."""

from __future__ import annotations

import math
import os
from argparse import Namespace
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext

from megatron.core.distributed import DistributedDataParallel as DDP
from megatron.core.distributed.finalize_model_grads import reset_model_temporary_tensors
from megatron.core.optimizer.clip_grads import clip_grad_by_total_norm_fp32
from megatron.core.optimizer.optimizer import MegatronOptimizer
from megatron.core.utils import get_model_config

from miles.backends.megatron_utils.lora.bridge_adapter_slots import BridgeAdapterSlots
from miles.backends.megatron_utils.lora.native.checkpoint import NativeAdapterSlots
from miles.backends.megatron_utils.model import (
    _zero_grads,
    finalize_model_grads_with_empty_cache,
    run_forward_backward_pass,
    setup_train_iteration_config,
)
from miles.backends.megatron_utils.optim_diagnostics import (
    all_leaf_optimizers,
    clip_metrics,
    compute_adam_state_diagnostics,
    compute_optimizer_param_norm,
    compute_pre_step_adam_g2v_ratio,
    next_diagnostic_step,
)
from miles.backends.megatron_utils.optimizer_utils import non_stub_optimizers
from miles.backends.training_utils.data.rollout import get_data_iterator
from miles.backends.training_utils.model_companion import ModelCompanionWeightVersionUtils
from miles.utils.args.runtime import TrainerConfig
from miles.utils.dumper_utils import DumperMegatronUtil, DumperPhase
from miles.utils.types import RolloutBatch


def _defer_finalize_model_grads(
    model_chunks: Sequence[DDP],
    num_tokens=None,
    pg_collection=None,
    force_all_reduce=False,
) -> None:
    """Keep gradients accumulated in DDP main_grad buffers across forward_backward calls.

    Megatron's pipeline schedules still require clearing deferred embedding wgrad tensors
    at the end of each pass so subsequent passes start from clean temporary state.
    """
    del num_tokens, pg_collection, force_all_reduce
    reset_model_temporary_tensors(get_model_config(model_chunks[0]), list(model_chunks))


def _reset_grad_added_flags(args: TrainerConfig | Namespace, model: Sequence[DDP]) -> None:
    """Allow DDP grad hooks to accumulate into existing main_grad without zeroing grad_data."""
    if args.backend.cuda_graph_impl == "transformer_engine":
        return
    for model_chunk in model:
        params_with_grad = getattr(
            model_chunk, "params_with_grad", ()
        )  # config-access-exempt: DDP chunks expose params_with_grad while raw test doubles may not
        for param in params_with_grad:
            param.grad_added_to_main_grad = False


def run_tinker_forward_backward(
    args: TrainerConfig | Namespace,
    batch_id: int,
    model: Sequence[DDP],
    rollout_data: RolloutBatch,
    *,
    forward_only: bool = False,
    adapter_slots: BridgeAdapterSlots | NativeAdapterSlots | None = None,
    optimizer: MegatronOptimizer | None = None,
    defer_grad_finalize: bool = False,
    grad_context: AbstractContextManager | None = None,
) -> dict:
    """Run one Tinker forward or forward/backward work unit and return per-datum outputs."""
    data_iterator, num_microbatches = get_data_iterator(args, model, rollout_data)
    assert len(num_microbatches) == 1, "a work unit is a single forward/backward pass"

    for iterator in data_iterator:
        iterator.reset()
    for model_chunk in model:
        model_chunk.train()

    disable_optimizer = optimizer is None
    config = setup_train_iteration_config(args, model, optimizer, disable_optimizer=disable_optimizer)
    if defer_grad_finalize and not forward_only:
        _reset_grad_added_flags(args, model)
        config.no_sync_func = None
        config.grad_sync_func = None
        config.finalize_model_grads_func = _defer_finalize_model_grads

    dumper_phase_util = DumperMegatronUtil(args, model, DumperPhase.FWD_BWD, rollout_id=batch_id)
    with grad_context if grad_context is not None else nullcontext():
        losses_reduced = run_forward_backward_pass(
            args,
            dumper_phase_util,
            data_iterator,
            model,
            num_microbatches[0],
            num_rollouts=None,
            forward_only=forward_only,
            adapter_slots=adapter_slots,
        )
    per_datum_outputs = [output for microbatch in losses_reduced for output in microbatch["per_datum"]]
    dumper_phase_util.finalize(model)

    return {"metrics": {}, "per_datum": per_datum_outputs}


def _apply_adam_params(optimizer: MegatronOptimizer, adam_params: dict) -> float:
    lr = float(adam_params["learning_rate"])
    betas = (float(adam_params["beta1"]), float(adam_params["beta2"]))
    eps = float(adam_params["eps"])
    weight_decay = float(adam_params["weight_decay"])
    grad_clip_norm = float(adam_params["grad_clip_norm"])

    for sub_opt in non_stub_optimizers(optimizer):
        for group in sub_opt.param_groups:
            lr_mult = group.get("lr_mult", 1.0)
            wd_mult = group.get("wd_mult", 1.0)
            group["lr"] = lr * lr_mult
            group["betas"] = betas
            group["eps"] = eps
            group["weight_decay"] = weight_decay * wd_mult
        inner = getattr(
            sub_opt, "optimizer", None
        )  # config-access-exempt: Megatron optimizer wrappers expose .optimizer
        sync_hdo = getattr(
            inner, "_sync_hdo_param_groups_to_sub_optimizers", None
        )  # config-access-exempt: HybridDeviceOptimizer syncs param_groups to CPU/GPU child optimizers
        if callable(sync_hdo):
            sync_hdo()
        elif (
            child_opts := getattr(
                inner, "sub_optimizers", None
            )  # config-access-exempt: HybridDeviceOptimizer exposes child sub_optimizers
        ) is not None:
            for child in child_opts:
                for cgroup in child.param_groups:
                    lr_mult = cgroup.get("lr_mult", 1.0)
                    wd_mult = cgroup.get("wd_mult", 1.0)
                    cgroup["lr"] = lr * lr_mult
                    cgroup["betas"] = betas
                    cgroup["eps"] = eps
                    cgroup["weight_decay"] = weight_decay * wd_mult

    return grad_clip_norm


def full_ft_optim_step(
    args: TrainerConfig | Namespace,
    model: Sequence[DDP],
    optimizer: MegatronOptimizer,
    adam_params: dict,
    *,
    has_accumulated_grads: bool,
) -> tuple[bool, dict[str, float]]:
    """Finalize deferred Full-FT grads, apply dynamic AdamParams, clip, and step.

    Returns ``(stepped, metrics)`` where ``metrics`` contains JSON-safe floats:
    ``grad_norm`` plus clipping/parameter/Adam diagnostics when stepped, or
    ``{"skipped_nonfinite": 1.0}`` when skipped.
    """
    if has_accumulated_grads:
        finalize_model_grads_with_empty_cache(model)

    grad_clip_norm = _apply_adam_params(optimizer, adam_params)

    found_inf = optimizer.prepare_grads()
    if found_inf:
        _zero_grads(model, optimizer, disable_optimizer=False)
        return False, {"skipped_nonfinite": 1.0}

    grad_norm = optimizer.get_grad_norm()
    grad_norm_val = 0.0 if grad_norm is None else float(grad_norm)
    if not math.isfinite(grad_norm_val):
        _zero_grads(model, optimizer, disable_optimizer=False)
        return False, {"skipped_nonfinite": 1.0}

    sub_opts = list(non_stub_optimizers(optimizer))
    if grad_clip_norm > 0.0:
        for sub_opt in sub_opts:
            parameters = sub_opt.get_parameters()
            if not parameters:
                continue
            use_fsdp_decoupled_grad = sub_opt.config.use_precision_aware_optimizer and getattr(
                parameters[0], "__fsdp_param__", False
            )  # config-access-exempt: Megatron-FSDP marks FSDP parameters with __fsdp_param__
            use_decoupled_grad = (
                sub_opt.config.use_precision_aware_optimizer_no_fp8_or_ds_fp8 or use_fsdp_decoupled_grad
            )
            clip_grad_by_total_norm_fp32(
                parameters,
                max_norm=grad_clip_norm,
                total_norm=grad_norm_val,
                use_decoupled_grad=use_decoupled_grad,
            )

    # Include stub sub-optimizers for collectives so every rank in a ChainedOptimizer
    # enters the exact same sequence of grad_stats_parallel_group all_reduces.
    diag_sub_opts = (
        list(all_leaf_optimizers(optimizer))
        if hasattr(
            optimizer, "chained_optimizers"
        )  # config-access-exempt: optimizer wrappers differ in chained_optimizers support
        else sub_opts
    )
    step = next_diagnostic_step(optimizer)
    diag_interval = int(os.environ.get("MILES_TINKER_ADAM_DIAG_INTERVAL", "10"))
    run_adam_diag = diag_interval > 0 and (step == 1 or step % diag_interval == 0)
    pre_step_g2v_ratio = compute_pre_step_adam_g2v_ratio(diag_sub_opts) if run_adam_diag else None

    update_successful = optimizer.step_with_ready_grads()
    assert update_successful, "Full-FT optimizer step_with_ready_grads returned False after finite grad check"

    if args.backend.overlap_param_gather:
        for model_chunk in model:
            model_chunk.start_param_sync(force_sync=True)

    metrics = clip_metrics(grad_norm_val, grad_clip_norm)
    param_norm = compute_optimizer_param_norm(diag_sub_opts)
    if param_norm is not None:
        metrics["param_norm"] = param_norm
    if run_adam_diag:
        metrics.update(
            compute_adam_state_diagnostics(
                diag_sub_opts,
                metrics["post_clip_grad_norm"],
                param_norm=param_norm,
                pre_step_g2v_ratio=pre_step_g2v_ratio,
            )
        )

    ModelCompanionWeightVersionUtils.bump_weight_version(model)
    _zero_grads(model, optimizer, disable_optimizer=False)
    return True, metrics

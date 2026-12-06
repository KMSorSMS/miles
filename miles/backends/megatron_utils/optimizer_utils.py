from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from megatron.core.optimizer.optimizer import MegatronOptimizer


def non_stub_optimizers(optimizer: MegatronOptimizer) -> Iterator[MegatronOptimizer]:
    """Yield each non-stub leaf sub-optimizer, flattening any ``ChainedOptimizer`` wrappers."""
    if hasattr(
        optimizer, "chained_optimizers"
    ):  # config-access-exempt: optimizer wrappers differ in chained_optimizers support
        for sub in optimizer.chained_optimizers:
            yield from non_stub_optimizers(sub)
    elif not getattr(
        optimizer, "is_stub_optimizer", False
    ):  # config-access-exempt: Megatron stub optimizers set is_stub_optimizer=True
        yield optimizer


def reset_optimizer_state(
    optimizer: MegatronOptimizer, *, stream_optimizer_state_to_disk: bool, chunked_optimizer_state_offload: bool
) -> None:
    # Lazy import so Megatron-free callers (e.g. lora/utils.py) can import non_stub_optimizers.
    from megatron.core.optimizer import USING_PYTORCH_OPTIMIZER
    from megatron.core.optimizer.optimizer import ChainedOptimizer

    assert isinstance(optimizer, ChainedOptimizer)
    assert not optimizer.config.offload_optimizer_states
    assert (
        not chunked_optimizer_state_offload
    ), "--chunked-optimizer-state-offload keeps the canonical moments outside the optimizer state this clears"
    assert not optimizer.config.fp16, (
        "an fp16 optimizer keeps a loss scaler with a scale and a growth tracker beside the state this clears, so "
        "the reset would leave the trainer with the scaler of the rollouts it just discarded"
    )
    assert not stream_optimizer_state_to_disk, (
        "--stream-optimizer-state-to-disk keeps the moments in its own store rather than in the master optimizer "
        "state this walks, so the reset would clear nothing and the self-check would pass on an empty walk"
    )

    for sub_opt in non_stub_optimizers(optimizer):
        inner = sub_opt.optimizer
        inner.state.clear()
        for param_group in inner.param_groups:
            param_group.pop("step", None)

        sub_optimizers = getattr(
            inner, "sub_optimizers", None
        )  # config-access-exempt: HybridDeviceOptimizer keeps canonical state in sub_optimizers
        if sub_optimizers is not None:
            for child in sub_optimizers:
                child.state.clear()
                for param_group in child.param_groups:
                    param_group.pop("step", None)
                child.zero_grad(set_to_none=True)
        elif sub_opt.init_state_fn is not None and not USING_PYTORCH_OPTIMIZER:
            sub_opt.init_state_fn(inner, sub_opt.config)

        sub_opt.zero_grad(set_to_none=True)

    _check_optimizer_state_empty(optimizer, using_pytorch_optimizer=USING_PYTORCH_OPTIMIZER)


def _check_optimizer_state_empty(optimizer: MegatronOptimizer, *, using_pytorch_optimizer: bool) -> None:
    checked_optimizers = 0
    checked_non_hybrid_optimizers = 0
    checked_params = 0
    checked_state_keys: set[str] = set()

    for sub_opt in non_stub_optimizers(optimizer):
        checked_optimizers += 1
        inner = sub_opt.optimizer
        sub_optimizers = getattr(
            inner, "sub_optimizers", None
        )  # config-access-exempt: HybridDeviceOptimizer keeps canonical state in sub_optimizers

        for param_group in inner.param_groups:
            assert "step" not in param_group
            for param in param_group["params"]:
                checked_params += 1
                assert param.grad is None
                assert (
                    getattr(param, "decoupled_grad", None) is None
                )  # config-access-exempt: precision-aware optimizers attach decoupled_grad to params

        if sub_optimizers is not None:
            assert not inner.state
            for child in sub_optimizers:
                assert not child.state
                for param_group in child.param_groups:
                    assert "step" not in param_group
                    for param in param_group["params"]:
                        assert param.grad is None
                        assert (
                            getattr(param, "decoupled_grad", None) is None
                        )  # config-access-exempt: precision-aware optimizers attach decoupled_grad to params
        else:
            checked_non_hybrid_optimizers += 1
            for state in inner.state.values():
                checked_state_keys |= set(state)
                for value in state.values():
                    if isinstance(value, torch.Tensor):
                        assert torch.count_nonzero(value) == 0
                    else:
                        assert value == 0

    assert checked_optimizers > 0
    assert checked_params > 0
    if checked_non_hybrid_optimizers > 0:
        # if you use a non-adam optimizer, add the asserts for its state keys here
        assert checked_state_keys == (set() if using_pytorch_optimizer else {"exp_avg", "exp_avg_sq"})


def ensure_hdo_state_initialized_on_cpu(optimizer: MegatronOptimizer) -> None:
    """Pre-allocate empty HybridDeviceOptimizer states on CPU before checkpoint load.

    Megatron's ``DistributedOptimizer.load_state_dict()`` allocates throwaway dummy
    state tensors on CUDA when ``len(inner.state) == 0`` (and ``low_memory_resume``
    is False), which spikes GPU HBM by ~54 GB on 27B TP=4 and OOMs even when
    ``--optimizer-cpu-offload`` is active. Pre-populating matching shapes/dtypes on
    CPU keeps the entire ``load_checkpoint`` path off GPU HBM while letting HDO's
    ``post_load_state_dict_hook`` restore CPU/GPU sub-optimizers cleanly.
    """
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    for sub_opt in non_stub_optimizers(optimizer):
        inner = sub_opt.optimizer
        if not isinstance(inner, HybridDeviceOptimizer) or len(inner.state) > 0:
            continue
        gbuf_ranges = getattr(
            sub_opt, "gbuf_ranges", None
        )  # config-access-exempt: DistributedOptimizer exposes gbuf_ranges while other wrappers may not
        param_group_index_map = getattr(
            sub_opt, "model_param_group_index_map", None
        )  # config-access-exempt: DistributedOptimizer exposes model_param_group_index_map
        if gbuf_ranges is None or param_group_index_map is None:
            continue

        cfg = sub_opt.config
        for gbuf_range_maps in gbuf_ranges:
            for gbuf_range_map_for_all_buckets in gbuf_range_maps.values():
                for gbuf_range_map in gbuf_range_map_for_all_buckets:
                    for model_param, param_range_map in gbuf_range_map["param_map"].items():
                        group_index, group_order = param_group_index_map[model_param]
                        sharded_param = inner.param_groups[group_index]["params"][group_order]
                        numel = len(param_range_map["gbuf_world"])
                        tensors = {
                            "exp_avg": torch.empty((numel,), dtype=cfg.exp_avg_dtype, device="cpu"),
                            "exp_avg_sq": torch.empty((numel,), dtype=cfg.exp_avg_sq_dtype, device="cpu"),
                        }
                        if cfg.use_precision_aware_optimizer_no_fp8_or_ds_fp8:
                            master_dtype = (
                                torch.int16 if (cfg.store_param_remainders and cfg.bf16) else cfg.main_params_dtype
                            )
                            tensors["master_param"] = torch.empty((numel,), dtype=master_dtype, device="cpu")
                        inner.state[sharded_param] = tensors

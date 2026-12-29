from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from megatron.core.optimizer.optimizer import MegatronOptimizer

    from miles.utils.args.runtime import TrainerConfig


def is_chunked_optimizer_state_offload_enabled(args: TrainerConfig) -> bool:
    """Return whether Megatron's chunked optimizer-state offloader is active."""
    backend = args.backend
    return bool(
        (backend.chunked_optimizer_state_offload or backend.offload_optimizer_states)
        and backend.optimizer_state_offload_fraction > 0.0
    )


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
            # Under --overlap-cpu-optimizer-d2h-h2d, synchronize CUDA before
            # releasing pinned CPU grad buffers or pending D2H events.
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            # HybridDeviceOptimizer._set_sub_optimizer_grads() only assigns
            # ``param.grad = self.cpu_copy_map_grad[param]`` on a cache miss;
            # detaching child grads above without clearing this map causes all
            # subsequent CPUAdam steps to see ``param.grad is None`` and no-op.
            cpu_copy_map_grad = getattr(
                inner, "cpu_copy_map_grad", None
            )  # config-access-exempt: HybridDeviceOptimizer caches pinned CPU grad buffers per child param
            if cpu_copy_map_grad is not None:
                cpu_copy_map_grad.clear()
            cpu_opt_events = getattr(
                inner, "_cpu_optimizer_map_data_event", None
            )  # config-access-exempt: HybridDeviceOptimizer caches pending D2H CUDA events per CPU sub-optimizer
            if cpu_opt_events is not None:
                cpu_opt_events.clear()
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
            cpu_copy_map_grad = getattr(
                inner, "cpu_copy_map_grad", None
            )  # config-access-exempt: HybridDeviceOptimizer caches pinned CPU grad buffers per child param
            if cpu_copy_map_grad is not None:
                assert not cpu_copy_map_grad
            cpu_opt_events = getattr(
                inner, "_cpu_optimizer_map_data_event", None
            )  # config-access-exempt: HybridDeviceOptimizer caches pending D2H CUDA events per CPU sub-optimizer
            if cpu_opt_events is not None:
                assert not cpu_opt_events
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
                for key, value in state.items():
                    if key == "master_param":
                        # Precision-aware GPU FusedAdam stores master weights here; non-zero by design.
                        continue
                    checked_state_keys.add(key)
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
    """Populate zeroed HybridDeviceOptimizer states before checkpoint load or save.

    Serves two safety invariants for ``HybridDeviceOptimizer``:
      1. Before ``load_checkpoint``, Megatron's ``DistributedOptimizer.load_state_dict()``
         allocates throwaway dummy state tensors on CUDA when ``len(inner.state) == 0``,
         which spikes GPU HBM by ~54 GB on 27B TP=4 and OOMs even with CPU offload.
      2. Before ``save_checkpoint``, if no ``optim_step`` has run yet (e.g. skipped step 0
         or post-reset save), Megatron raises ``KeyError: 'master_param'`` when
         ``inner.state`` is empty.

    Uses ``torch.zeros`` on each master parameter's native device, sets ``step=0``, and
    reuses ``inner.param_to_inner_param[param]`` as ``master_param`` when compatible so
    it avoids redundant +27 GB CPU allocations and preserves exact master weights.
    """
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer

    for sub_opt in non_stub_optimizers(optimizer):
        inner = sub_opt.optimizer
        if not isinstance(inner, HybridDeviceOptimizer) or len(inner.state) > 0:
            continue

        cfg = sub_opt.config
        param_to_inner = getattr(
            inner, "param_to_inner_param", None
        )  # config-access-exempt: HybridDeviceOptimizer maps orig params to inner CPU/GPU master params
        use_prec_aware = bool(
            getattr(
                cfg, "use_precision_aware_optimizer_no_fp8_or_ds_fp8", False
            )  # config-access-exempt: OptimizerConfig exposes precision-aware flag
        )
        store_rem = bool(
            getattr(cfg, "store_param_remainders", False)  # config-access-exempt: OptimizerConfig flag
        )
        is_bf16 = bool(
            getattr(cfg, "bf16", False)  # config-access-exempt: OptimizerConfig flag
        )
        main_params_dtype = getattr(
            cfg, "main_params_dtype", torch.float32
        )  # config-access-exempt: OptimizerConfig dtype
        exp_avg_dtype = getattr(
            cfg, "exp_avg_dtype", torch.float32
        )  # config-access-exempt: OptimizerConfig dtype
        exp_avg_sq_dtype = getattr(
            cfg, "exp_avg_sq_dtype", torch.float32
        )  # config-access-exempt: OptimizerConfig dtype

        for pgroup in inner.param_groups:
            for sharded_param in pgroup.get("params", ()):
                if not isinstance(sharded_param, torch.Tensor):
                    continue
                master = (
                    param_to_inner.get(sharded_param, sharded_param)
                    if isinstance(param_to_inner, dict)
                    else sharded_param
                )
                target_dev = master.device
                numel = master.numel()
                tensors: dict[str, torch.Tensor] = {
                    "step": torch.tensor(0.0),
                    "exp_avg": torch.zeros((numel,), dtype=exp_avg_dtype, device=target_dev),
                    "exp_avg_sq": torch.zeros((numel,), dtype=exp_avg_sq_dtype, device=target_dev),
                }
                if use_prec_aware:
                    master_dtype = torch.int16 if (store_rem and is_bf16) else main_params_dtype
                    if master.dtype == master_dtype:
                        tensors["master_param"] = master.detach().reshape(-1)
                    else:
                        tensors["master_param"] = torch.zeros((numel,), dtype=master_dtype, device=target_dev)
                inner.state[sharded_param] = tensors

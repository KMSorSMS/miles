"""Low-overhead, deterministic optimizer and LoRA diagnostics for Tinker training steps.

All functions run strictly inside ``torch.no_grad()``, invoke zero RNG operations,
and never mutate parameters, gradients, or optimizer state tensors.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist

# 4M elements in fp32 = 16 MiB scratch buffer per chunk during Adam state scans
_ADAM_STATE_CHUNK_ELEMS = 4_194_304
_MAX_SPECTRAL_EXPERTS_PER_PAIR = 8
_UNSET = object()
_STEP_COUNTERS: WeakKeyDictionary[object, int] = WeakKeyDictionary()
_FALLBACK_STEP_COUNTERS: dict[int, int] = {}


def next_diagnostic_step(owner: object) -> int:
    """Increment and return a 1-based step counter bound to ``owner``."""
    try:
        step = _STEP_COUNTERS.get(owner, 0) + 1
        _STEP_COUNTERS[owner] = step
        return step
    except TypeError:
        key = id(owner)
        step = _FALLBACK_STEP_COUNTERS.get(key, 0) + 1
        _FALLBACK_STEP_COUNTERS[key] = step
        return step


def reset_diagnostic_step(owner: object) -> None:
    """Reset the diagnostic step counter bound to ``owner``."""
    try:
        _STEP_COUNTERS.pop(owner, None)
    except TypeError:
        _FALLBACK_STEP_COUNTERS.pop(id(owner), None)


def set_diagnostic_step(owner: object, step: int) -> None:
    """Restore the diagnostic step counter bound to ``owner`` (e.g. after checkpoint load)."""
    val = max(0, int(step))
    try:
        _STEP_COUNTERS[owner] = val
    except TypeError:
        _FALLBACK_STEP_COUNTERS[id(owner)] = val


def clip_metrics(grad_norm: float, clip_grad: float) -> dict[str, float]:
    """Zero-FLOP gradient clipping diagnostics derived from pre-clip norm and threshold."""
    pre_norm = float(grad_norm)
    threshold = float(clip_grad)
    if threshold > 0.0 and pre_norm > threshold:
        return {
            "grad_norm": pre_norm,
            "post_clip_grad_norm": threshold,
            "grad_clipped": 1.0,
            "grad_clip_ratio": float(threshold / pre_norm),
        }
    return {
        "grad_norm": pre_norm,
        "post_clip_grad_norm": pre_norm,
        "grad_clipped": 0.0,
        "grad_clip_ratio": 1.0,
    }


def all_leaf_optimizers(optimizer: object) -> Iterator[object]:
    """Yield every leaf sub-optimizer, including Megatron stub optimizers.

    Unlike ``non_stub_optimizers``, this preserves ``is_stub_optimizer=True``
    children so every rank in a ``ChainedOptimizer`` participates in the exact
    same sequence of collectives over each child's ``grad_stats_parallel_group``.
    """
    chained = getattr(
        optimizer, "chained_optimizers", None
    )  # config-access-exempt: optimizer wrappers differ in chained_optimizers support
    if chained is not None:
        for sub in chained:
            yield from all_leaf_optimizers(sub)
    else:
        yield optimizer


def _resolve_grad_stats_group(sub_opt: object) -> dist.ProcessGroup | None:
    getter = getattr(
        sub_opt, "get_grad_stats_parallel_group", None
    )  # config-access-exempt: Megatron optimizers optionally expose get_grad_stats_parallel_group()
    if callable(getter):
        return getter()
    return getattr(
        sub_opt, "grad_stats_parallel_group", None
    )  # config-access-exempt: Megatron optimizers store grad_stats_parallel_group for norm collectives


def _collective_device(tensors: Sequence[torch.Tensor], group: dist.ProcessGroup | None) -> torch.device:
    if dist.is_available() and dist.is_initialized():
        backend = str(dist.get_backend(group) if group is not None else dist.get_backend()).lower()
        if backend == "gloo":
            return torch.device("cpu")
        if "nccl" in backend and torch.cuda.is_available():
            for tensor in tensors:
                if tensor.is_cuda:
                    return tensor.device
            return torch.device("cuda", torch.cuda.current_device())
    for tensor in tensors:
        if tensor.is_cuda:
            return tensor.device
    for tensor in tensors:
        return tensor.device
    return torch.device("cpu")


def _get_parallel_group_info(kind: str) -> tuple[int, int, dist.ProcessGroup | None]:
    """Safely query ``(rank, size, group)`` for ``'tp' | 'pp' | 'ep' | 'etp'``.

    Prefers Megatron's ``parallel_state`` when initialized, then falls back to
    Miles's ``ParallelState``, and finally returns ``(0, 1, None)`` in
    single-process unit tests.
    """
    try:
        from megatron.core import parallel_state as mpu

        is_init = getattr(
            mpu, "model_parallel_is_initialized", None
        )  # config-access-exempt: megatron parallel_state may be stubbed without model_parallel_is_initialized
        if not callable(is_init) or is_init():
            rank_attr, size_attr, group_attr = {
                "tp": (
                    "get_tensor_model_parallel_rank",
                    "get_tensor_model_parallel_world_size",
                    "get_tensor_model_parallel_group",
                ),
                "pp": (
                    "get_pipeline_model_parallel_rank",
                    "get_pipeline_model_parallel_world_size",
                    "get_pipeline_model_parallel_group",
                ),
                "ep": (
                    "get_expert_model_parallel_rank",
                    "get_expert_model_parallel_world_size",
                    "get_expert_model_parallel_group",
                ),
                "etp": (
                    "get_expert_tensor_parallel_rank",
                    "get_expert_tensor_parallel_world_size",
                    "get_expert_tensor_parallel_group",
                ),
            }[kind]
            get_rank = getattr(
                mpu, rank_attr, None
            )  # config-access-exempt: megatron parallel_state accessor selected by parallel domain
            get_size = getattr(
                mpu, size_attr, None
            )  # config-access-exempt: megatron parallel_state accessor selected by parallel domain
            get_group = getattr(
                mpu, group_attr, None
            )  # config-access-exempt: megatron parallel_state accessor selected by parallel domain
            if callable(get_rank) and callable(get_size):
                size = int(get_size())
                group = get_group() if callable(get_group) and size > 1 else None
                return int(get_rank()), size, group
    except Exception:
        pass

    try:
        from miles.backends.training_utils.parallel import get_parallel_state

        ps = get_parallel_state()
        group_info = getattr(
            ps, kind, None
        )  # config-access-exempt: select tp/pp/ep/etp GroupInfo on ParallelState by parallel domain
        if group_info is not None:
            return int(group_info.rank), int(group_info.size), group_info.group
    except Exception:
        pass

    return 0, 1, None


def build_param_to_model_param_map(sub_opt: object) -> dict[int, torch.Tensor]:
    """Map optimizer master/shard parameter ids back to their originating model parameters.

    Megatron's ``DistributedOptimizer`` and ``Float16OptimizerWithFloat16Params`` keep
    parallelism metadata (``shared``, ``tensor_model_parallel``, ``allreduce``) on the
    model parameters; shard or master tensors may not carry every attribute.
    """
    mapping: dict[int, torch.Tensor] = {}

    idx_map = getattr(
        sub_opt, "model_param_group_index_map", None
    )  # config-access-exempt: Megatron DistributedOptimizer exposes model_param_group_index_map
    inner = getattr(
        sub_opt, "optimizer", None
    )  # config-access-exempt: Megatron optimizer wrappers store inner optimizer on .optimizer
    inner_groups = (
        getattr(
            inner, "param_groups", None
        )  # config-access-exempt: inspect PyTorch/Apex inner optimizer param_groups
        if inner is not None
        else None
    )
    if isinstance(idx_map, dict) and isinstance(inner_groups, list):
        for model_param, loc in idx_map.items():
            if not isinstance(model_param, torch.Tensor) or not isinstance(loc, tuple) or len(loc) != 2:
                continue
            g_idx, p_idx = loc
            if 0 <= g_idx < len(inner_groups):
                group_entry = inner_groups[g_idx]
                group_params = group_entry.get("params") if isinstance(group_entry, dict) else None
                if isinstance(group_params, list) and 0 <= p_idx < len(group_params):
                    shard_param = group_params[p_idx]
                    if isinstance(shard_param, torch.Tensor):
                        mapping[id(shard_param)] = model_param

    for model_attr, opt_attr in (
        ("model_float16_groups", "shard_fp32_from_float16_groups"),
        ("model_float16_groups", "shard_float16_groups"),
        ("model_fp32_groups", "shard_fp32_groups"),
        ("float16_groups", "fp32_from_float16_groups"),
        ("fp32_from_fp32_groups", "fp32_from_fp32_groups"),
    ):
        model_groups = getattr(
            sub_opt, model_attr, None
        )  # config-access-exempt: Megatron optimizer wrappers optionally expose model/shard group lists
        opt_groups = getattr(
            sub_opt, opt_attr, None
        )  # config-access-exempt: Megatron optimizer wrappers optionally expose model/shard group lists
        if not isinstance(model_groups, (list, tuple)) or not isinstance(opt_groups, (list, tuple)):
            continue
        for m_group, o_group in zip(model_groups, opt_groups):
            if not isinstance(m_group, (list, tuple)) or not isinstance(o_group, (list, tuple)):
                continue
            for m_param, o_param in zip(m_group, o_group):
                if isinstance(m_param, torch.Tensor) and isinstance(o_param, torch.Tensor):
                    mapping.setdefault(id(o_param), m_param)

    return mapping


def _is_duplicate_param(
    param: object,
    model_param_map: dict[int, torch.Tensor] | None = None,
) -> bool:
    """Return True if ``param`` is a shared or TP/ETP/EP-replicated duplicate on this rank.

    Follows Megatron's ``param_is_not_shared`` and ``param_is_not_tensor_parallel_duplicate``
    rules (using ETP for routed expert parameters with ``allreduce=False``), consulting
    the mapped model parameter when ``param`` is an optimizer shard/master copy.
    """
    model_param = model_param_map.get(id(param)) if model_param_map is not None else None
    candidates = (param, model_param) if model_param is not None and model_param is not param else (param,)

    for p in candidates:
        if getattr(p, "shared", False):  # config-access-exempt: Megatron marks tied/shared parameters with .shared
            return True

    is_tp_sharded = any(
        bool(
            getattr(p, "tensor_model_parallel", False)
        )  # config-access-exempt: Megatron marks TP-partitioned params with .tensor_model_parallel
        for p in candidates
    )
    is_expert_param = any(
        getattr(
            p, "allreduce", True
        )  # config-access-exempt: Megatron marks routed expert params with allreduce=False
        is False
        for p in candidates
    )
    if not is_tp_sharded:
        tp_rank, tp_size, _ = _get_parallel_group_info("etp" if is_expert_param else "tp")
        if tp_size > 1 and tp_rank > 0:
            return True

    is_ep_replicated = any(
        getattr(
            p, "_lora_grad_sum_group", None
        )  # config-access-exempt: Miles-native LoRA tags EP-replicated factors with _lora_grad_sum_group
        == "ep"
        for p in candidates
    )
    if is_ep_replicated:
        ep_rank, ep_size, _ = _get_parallel_group_info("ep")
        if ep_size > 1 and ep_rank > 0:
            return True

    return False


def _local_params_sq_norm(
    params: Sequence[torch.Tensor],
    *,
    model_param_map: dict[int, torch.Tensor] | None = None,
) -> tuple[float, bool]:
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    seen_ids: set[int] = set()
    for param in params:
        if not isinstance(param, torch.Tensor) or id(param) in seen_ids or param.numel() == 0:
            continue
        if _is_duplicate_param(param, model_param_map):
            continue
        seen_ids.add(id(param))
        by_device.setdefault(param.device, []).append(param)

    local_sq = 0.0
    any_seen = False
    for dev_params in by_device.values():
        any_seen = True
        norms = torch.stack([torch.linalg.vector_norm(p.detach(), ord=2, dtype=torch.float32) for p in dev_params])
        local_sq += float(norms.to(torch.float64).square().sum().item())
    return local_sq, any_seen


@torch.no_grad()
def compute_params_norm(
    params: Sequence[torch.Tensor],
    *,
    group: dist.ProcessGroup | None = None,
    model_param_map: dict[int, torch.Tensor] | None = None,
) -> float | None:
    """Global FP32 L2 norm across ``params`` with a single collective over ``group``."""
    tensor_params = [p for p in params if isinstance(p, torch.Tensor)]
    local_sq, any_seen = _local_params_sq_norm(tensor_params, model_param_map=model_param_map)
    if dist.is_available() and dist.is_initialized():
        dev = _collective_device(tensor_params, group)
        buf = torch.tensor(local_sq, dtype=torch.float64, device=dev)
        dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
        local_sq = float(buf.item())
        any_seen = True
    if not any_seen:
        return None
    norm = math.sqrt(max(local_sq, 0.0))
    return norm if math.isfinite(norm) else None


@torch.no_grad()
def compute_optimizer_param_norm(sub_optimizers: Sequence[object]) -> float | None:
    """Global FP32 L2 norm across all sub-optimizers' owned trainable parameters.

    Each sub-optimizer's local squared norm is reduced over its own
    ``grad_stats_parallel_group`` so DP/TP/PP/EP parameter sharding is respected
    without double counting or allocating full-weight FP32 copies. Stub
    sub-optimizers contribute 0.0 and still join their group collective so ranks
    never deadlock.
    """
    total_norm_sq = 0.0
    any_seen = False
    dist_active = dist.is_available() and dist.is_initialized()

    for sub_opt in sub_optimizers:
        group = _resolve_grad_stats_group(sub_opt)
        is_stub = bool(
            getattr(
                sub_opt, "is_stub_optimizer", False
            )  # config-access-exempt: Megatron stub optimizers set is_stub_optimizer=True
        )
        get_params = (
            None
            if is_stub
            else getattr(
                sub_opt, "get_parameters", None
            )  # config-access-exempt: optimizer wrappers and unit-test doubles may omit get_parameters
        )
        params = [p for p in get_params() if isinstance(p, torch.Tensor)] if callable(get_params) else []
        model_param_map = {} if is_stub else build_param_to_model_param_map(sub_opt)
        local_sq, seen_here = _local_params_sq_norm(params, model_param_map=model_param_map)
        any_seen = any_seen or seen_here

        if dist_active:
            dev = _collective_device(params, group)
            buf = torch.tensor(local_sq, dtype=torch.float64, device=dev)
            dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
            local_sq = float(buf.item())
            any_seen = True

        total_norm_sq += local_sq

    if not any_seen:
        return None
    norm = math.sqrt(max(total_norm_sq, 0.0))
    return norm if math.isfinite(norm) else None


def _iter_inner_adam_optimizers(sub_opt: object) -> Iterator[object]:
    inner = getattr(
        sub_opt, "optimizer", None
    )  # config-access-exempt: Megatron optimizer wrappers store inner optimizer on .optimizer
    if inner is None:
        if (
            getattr(
                sub_opt, "state", None
            )  # config-access-exempt: support direct torch.optim.Optimizer instances in unit tests
            is not None
            and getattr(
                sub_opt, "param_groups", None
            )  # config-access-exempt: support direct torch.optim.Optimizer instances in unit tests
            is not None
        ):
            inner = sub_opt
        else:
            return
    nested = getattr(
        inner, "sub_optimizers", None
    )  # config-access-exempt: HybridDeviceOptimizer nests per-device sub_optimizers
    if nested:
        yield from nested
    else:
        yield inner


def _extract_step(state: dict, group: dict) -> int:
    raw = state.get("step", group.get("step", 0))
    if isinstance(raw, torch.Tensor):
        return int(raw.detach().item()) if raw.numel() == 1 else 0
    if raw is None:
        return 0
    return int(raw)


def _use_decoupled_grad(sub_opt: object, param: torch.Tensor) -> bool:
    cfg = getattr(
        sub_opt, "config", None
    )  # config-access-exempt: Megatron optimizer wrappers optionally expose OptimizerConfig on .config
    if cfg is None:
        return False
    if bool(
        getattr(
            cfg, "use_precision_aware_optimizer_no_fp8_or_ds_fp8", False
        )  # config-access-exempt: OptimizerConfig precision-aware flag differs across Megatron versions
    ):
        return True
    use_precision_aware = bool(
        getattr(
            cfg, "use_precision_aware_optimizer", False
        )  # config-access-exempt: OptimizerConfig precision-aware flag differs across Megatron versions
    )
    return use_precision_aware and bool(
        getattr(
            param, "__fsdp_param__", False
        )  # config-access-exempt: Megatron-FSDP marks FSDP parameters with __fsdp_param__
    )


def _get_param_grad(sub_opt: object, param: torch.Tensor) -> torch.Tensor | None:
    if _use_decoupled_grad(sub_opt, param):
        grad = getattr(
            param, "decoupled_grad", None
        )  # config-access-exempt: precision-aware optimizers attach decoupled_grad to params
        if isinstance(grad, torch.Tensor):
            return grad
    return param.grad if isinstance(param.grad, torch.Tensor) else None


@torch.no_grad()
def compute_pre_step_adam_g2v_ratio(sub_optimizers: Sequence[object]) -> float | None:
    """Compute pre-step coordinate-wise RMS ``g_t / (sqrt(v_hat_{t-1}) + eps)``.

    Must be invoked immediately after gradient clipping and before
    ``optimizer.step_with_ready_grads()`` so ``exp_avg_sq`` reflects the prior
    step's second moment ``v_{t-1}`` while gradients reflect the clipped ``g_t``.
    Returns ``None`` when no prior Adam second-moment state exists (``prev_step <= 0``,
    e.g. step 1 of a fresh run).
    """
    total_ratio_sq = 0.0
    total_numel = 0.0
    dist_active = dist.is_available() and dist.is_initialized()

    for sub_opt in sub_optimizers:
        group = _resolve_grad_stats_group(sub_opt)
        local_ratio_sq = 0.0
        local_numel = 0.0
        sample_tensors: list[torch.Tensor] = []

        is_stub = bool(
            getattr(
                sub_opt, "is_stub_optimizer", False
            )  # config-access-exempt: Megatron stub optimizers set is_stub_optimizer=True
        )
        model_param_map = {} if is_stub else build_param_to_model_param_map(sub_opt)
        outer_inner = getattr(
            sub_opt, "optimizer", None
        )  # config-access-exempt: Megatron optimizer wrappers expose .optimizer
        inner_to_orig = getattr(
            outer_inner, "inner_param_to_orig_param", None
        )  # config-access-exempt: HybridDeviceOptimizer maps CPU/GPU child params back to orig sharded params holding decoupled_grad
        seen_ids: set[int] = set()
        inner_opts = () if is_stub else _iter_inner_adam_optimizers(sub_opt)

        for opt in inner_opts:
            state_dict = getattr(
                opt, "state", None
            )  # config-access-exempt: inspect PyTorch/Apex optimizer state mapping
            param_groups = getattr(
                opt, "param_groups", None
            )  # config-access-exempt: inspect PyTorch/Apex optimizer param_groups
            if not isinstance(state_dict, dict) or not isinstance(param_groups, list):
                continue

            for pgroup in param_groups:
                if not isinstance(pgroup, dict):
                    continue
                betas = pgroup.get("betas")
                eps_raw = pgroup.get("eps")
                params = pgroup.get("params")
                if not isinstance(betas, (tuple, list)) or len(betas) != 2 or eps_raw is None or not params:
                    continue
                beta2 = float(betas[1])
                eps = float(eps_raw)

                for param in params:
                    if not isinstance(param, torch.Tensor) or id(param) in seen_ids:
                        continue
                    orig_param = (
                        inner_to_orig.get(param, param) if isinstance(inner_to_orig, dict) else param
                    )
                    if _is_duplicate_param(orig_param, model_param_map):
                        continue
                    st = state_dict.get(param)
                    if not isinstance(st, dict):
                        continue
                    prev_step = _extract_step(st, pgroup)
                    if prev_step <= 0:
                        continue
                    exp_avg_sq = st.get("exp_avg_sq")
                    if not isinstance(exp_avg_sq, torch.Tensor) or exp_avg_sq.numel() == 0:
                        continue
                    # Under HybridDeviceOptimizer, clipped GPU gradients live on orig_param.decoupled_grad
                    # while inner CPU master param.grad retains a persistent zeroed pinned buffer.
                    grad = _get_param_grad(sub_opt, orig_param) if orig_param is not param else None
                    if grad is None:
                        grad = _get_param_grad(sub_opt, param)
                    if grad is None or grad.numel() != exp_avg_sq.numel():
                        continue
                    seen_ids.add(id(param))
                    if not sample_tensors:
                        sample_tensors.append(exp_avg_sq)

                    bc2 = 1.0 - (beta2**prev_step) if 0.0 <= beta2 < 1.0 else 1.0
                    if bc2 <= 0.0:
                        bc2 = 1.0

                    flat_v = exp_avg_sq.detach().reshape(-1)
                    flat_g = grad.detach().reshape(-1)
                    n_elems = flat_v.numel()
                    for start in range(0, n_elems, _ADAM_STATE_CHUNK_ELEMS):
                        end = min(start + _ADAM_STATE_CHUNK_ELEMS, n_elems)
                        v_chunk = flat_v[start:end].to(torch.float32).clamp_min(0.0)
                        v_hat_prev = v_chunk / bc2 if bc2 != 1.0 else v_chunk
                        g_chunk = flat_g[start:end].to(device=v_chunk.device, dtype=torch.float32)
                        ratio_chunk = g_chunk / (torch.sqrt(v_hat_prev) + eps)
                        local_ratio_sq += float(ratio_chunk.square().sum(dtype=torch.float64).item())
                        local_numel += float(end - start)

        if dist_active:
            dev = _collective_device(sample_tensors, group)
            stats = torch.tensor([local_ratio_sq, local_numel], dtype=torch.float64, device=dev)
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=group)
            local_ratio_sq, local_numel = (float(x) for x in stats.tolist())

        total_ratio_sq += local_ratio_sq
        total_numel += local_numel

    if total_numel <= 0.0:
        return None
    ratio = math.sqrt(max(total_ratio_sq, 0.0) / total_numel)
    return float(ratio) if math.isfinite(ratio) else None


@torch.no_grad()
def compute_adam_state_diagnostics(
    sub_optimizers: Sequence[object],
    grad_norm: float,
    param_norm: float | None = None,
    pre_step_g2v_ratio: float | None | object = _UNSET,
) -> dict[str, float]:
    """Compute low-overhead AdamW second-moment and update-ratio diagnostics.

    Returns ``adam_g2v_ratio`` (pre-step coordinate-wise ``RMS(g_t / (sqrt(v_hat_{t-1}) + eps))``
    when ``pre_step_g2v_ratio`` is supplied, or legacy ``||g_t|| / ||sqrt(v_hat)||`` when
    omitted by direct callers), ``adam_rms_update`` (``RMS(m_hat / (sqrt(v_hat) + eps))``),
    ``adam_eps_dom_frac`` (fraction of elements with ``sqrt(v_hat) < eps``),
    ``update_norm`` (``||Δθ||_2``), and ``update_to_weight_ratio`` (``||Δθ||_2 / ||θ||_2``).
    Returns ``{}`` when no Adam moments exist.
    """
    total_v_hat_sum = 0.0
    total_u_sq = 0.0
    total_eps_dom = 0.0
    total_numel = 0.0
    total_delta_sq = 0.0
    total_param_sq = 0.0
    dist_active = dist.is_available() and dist.is_initialized()

    for sub_opt in sub_optimizers:
        group = _resolve_grad_stats_group(sub_opt)
        local_v_hat_sum = 0.0
        local_u_sq = 0.0
        local_eps_dom = 0.0
        local_numel = 0.0
        local_delta_sq = 0.0
        local_param_sq = 0.0
        sample_tensors: list[torch.Tensor] = []

        is_stub = bool(
            getattr(
                sub_opt, "is_stub_optimizer", False
            )  # config-access-exempt: Megatron stub optimizers set is_stub_optimizer=True
        )
        model_param_map = {} if is_stub else build_param_to_model_param_map(sub_opt)
        outer_inner = getattr(
            sub_opt, "optimizer", None
        )  # config-access-exempt: Megatron optimizer wrappers expose .optimizer
        inner_to_orig = getattr(
            outer_inner, "inner_param_to_orig_param", None
        )  # config-access-exempt: HybridDeviceOptimizer maps CPU/GPU child params back to orig sharded params holding TP/shared metadata
        seen_ids: set[int] = set()
        inner_opts = () if is_stub else _iter_inner_adam_optimizers(sub_opt)
        for opt in inner_opts:
            state_dict = getattr(
                opt, "state", None
            )  # config-access-exempt: inspect PyTorch/Apex optimizer state mapping
            param_groups = getattr(
                opt, "param_groups", None
            )  # config-access-exempt: inspect PyTorch/Apex optimizer param_groups
            if not isinstance(state_dict, dict) or not isinstance(param_groups, list):
                continue

            for pgroup in param_groups:
                if not isinstance(pgroup, dict):
                    continue
                betas = pgroup.get("betas")
                eps_raw = pgroup.get("eps")
                params = pgroup.get("params")
                if not isinstance(betas, (tuple, list)) or len(betas) != 2 or eps_raw is None or not params:
                    continue
                beta1 = float(betas[0])
                beta2 = float(betas[1])
                eps = float(eps_raw)
                lr = float(pgroup.get("lr", 0.0) or 0.0)
                wd = float(pgroup.get("weight_decay", 0.0) or 0.0)

                for param in params:
                    if not isinstance(param, torch.Tensor) or id(param) in seen_ids:
                        continue
                    orig_param = (
                        inner_to_orig.get(param, param) if isinstance(inner_to_orig, dict) else param
                    )
                    if _is_duplicate_param(orig_param, model_param_map):
                        continue
                    st = state_dict.get(param)
                    if not isinstance(st, dict):
                        continue
                    exp_avg = st.get("exp_avg")
                    exp_avg_sq = st.get("exp_avg_sq")
                    if not isinstance(exp_avg, torch.Tensor) or not isinstance(exp_avg_sq, torch.Tensor):
                        continue
                    if exp_avg.numel() == 0 or exp_avg.shape != exp_avg_sq.shape:
                        continue
                    seen_ids.add(id(param))
                    if not sample_tensors:
                        sample_tensors.append(exp_avg)

                    step = _extract_step(st, pgroup)
                    bc1 = 1.0 - (beta1**step) if step > 0 and 0.0 <= beta1 < 1.0 else 1.0
                    bc2 = 1.0 - (beta2**step) if step > 0 and 0.0 <= beta2 < 1.0 else 1.0
                    if bc1 <= 0.0:
                        bc1 = 1.0
                    if bc2 <= 0.0:
                        bc2 = 1.0

                    flat_m = exp_avg.detach().reshape(-1)
                    flat_v = exp_avg_sq.detach().reshape(-1)
                    flat_p = param.detach().reshape(-1) if param.numel() == flat_m.numel() else None
                    n_elems = flat_m.numel()
                    for start in range(0, n_elems, _ADAM_STATE_CHUNK_ELEMS):
                        end = min(start + _ADAM_STATE_CHUNK_ELEMS, n_elems)
                        # Out-of-place ops keep FP32 optimizer moments strictly immutable.
                        v_chunk = flat_v[start:end].to(torch.float32).clamp_min(0.0)
                        v_hat = v_chunk / bc2 if bc2 != 1.0 else v_chunk
                        sqrt_v = torch.sqrt(v_hat)
                        m_chunk = flat_m[start:end].to(device=v_chunk.device, dtype=torch.float32)
                        m_hat = m_chunk / bc1 if bc1 != 1.0 else m_chunk
                        update = m_hat / (sqrt_v + eps)

                        local_v_hat_sum += float(v_hat.sum(dtype=torch.float64).item())
                        local_u_sq += float(update.square().sum(dtype=torch.float64).item())
                        local_eps_dom += float((sqrt_v < eps).sum(dtype=torch.float64).item())
                        local_numel += float(end - start)

                        if flat_p is not None:
                            p_chunk = flat_p[start:end].to(device=v_chunk.device, dtype=torch.float32)
                            local_param_sq += float(p_chunk.square().sum(dtype=torch.float64).item())
                            step_delta = lr * (update + wd * p_chunk) if wd != 0.0 else lr * update
                        else:
                            step_delta = lr * update
                        local_delta_sq += float(step_delta.square().sum(dtype=torch.float64).item())

        if dist_active:
            dev = _collective_device(sample_tensors, group)
            stats = torch.tensor(
                [local_v_hat_sum, local_u_sq, local_eps_dom, local_numel, local_delta_sq, local_param_sq],
                dtype=torch.float64,
                device=dev,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=group)
            (
                local_v_hat_sum,
                local_u_sq,
                local_eps_dom,
                local_numel,
                local_delta_sq,
                local_param_sq,
            ) = (float(x) for x in stats.tolist())

        total_v_hat_sum += local_v_hat_sum
        total_u_sq += local_u_sq
        total_eps_dom += local_eps_dom
        total_numel += local_numel
        total_delta_sq += local_delta_sq
        total_param_sq += local_param_sq

    if total_numel <= 0.0:
        return {}

    rms_update = math.sqrt(max(total_u_sq, 0.0) / total_numel)
    eps_dom_frac = total_eps_dom / total_numel
    update_norm = math.sqrt(max(total_delta_sq, 0.0))
    denom_param_norm = (
        float(param_norm)
        if param_norm is not None and math.isfinite(param_norm) and param_norm > 0.0
        else math.sqrt(max(total_param_sq, 0.0))
    )
    result: dict[str, float] = {}
    if pre_step_g2v_ratio is _UNSET:
        legacy_g2v = float(grad_norm) / (math.sqrt(max(total_v_hat_sum, 0.0)) + 1e-12)
        if math.isfinite(legacy_g2v):
            result["adam_g2v_ratio"] = float(legacy_g2v)
    elif pre_step_g2v_ratio is not None:
        g2v_val = float(pre_step_g2v_ratio)
        if math.isfinite(g2v_val):
            result["adam_g2v_ratio"] = g2v_val
    if math.isfinite(rms_update):
        result["adam_rms_update"] = float(rms_update)
    if math.isfinite(eps_dom_frac):
        result["adam_eps_dom_frac"] = float(eps_dom_frac)
    if math.isfinite(update_norm):
        result["update_norm"] = float(update_norm)
        if denom_param_norm > 0.0:
            ratio = update_norm / (denom_param_norm + 1e-12)
            if math.isfinite(ratio):
                result["update_to_weight_ratio"] = float(ratio)
    return result


def _parse_lora_param_role(name: str) -> tuple[str, str] | None:
    """Classify a LoRA parameter name into ``(pair_key, 'A' | 'B')``."""
    if name.endswith("_A"):
        return name[:-2], "A"
    if name.endswith("_B"):
        return name[:-2], "B"
    for suffix, role in (
        (".linear_in.weight", "A"),
        (".linear_out.weight", "B"),
        (".lora_A.weight", "A"),
        (".lora_B.weight", "B"),
        (".lora_A", "A"),
        (".lora_B", "B"),
    ):
        if name.endswith(suffix):
            return name[: -len(suffix)], role
    if name in ("linear_in.weight", "lora_A.weight", "lora_A"):
        return "", "A"
    if name in ("linear_out.weight", "lora_B.weight", "lora_B"):
        return "", "B"
    return None


def extract_lora_ab_pairs(
    model_chunks: Sequence[object],
    slot_param_ids: set[int],
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Pair ``(A, B)`` tensors belonging to ``slot_param_ids`` across model chunks."""
    pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
    chunks = model_chunks if isinstance(model_chunks, (list, tuple)) else [model_chunks]
    for chunk_idx, chunk in enumerate(chunks):
        named_params = getattr(
            chunk, "named_parameters", None
        )  # config-access-exempt: unit-test model doubles may omit named_parameters
        if not callable(named_params):
            continue
        grouped: dict[str, dict[str, torch.Tensor]] = {}
        order: list[str] = []
        for name, param in named_params():
            if id(param) not in slot_param_ids:
                continue
            parsed = _parse_lora_param_role(name)
            if parsed is None:
                continue
            prefix, role = parsed
            key = f"{chunk_idx}:{prefix}"
            if key not in grouped:
                grouped[key] = {}
                order.append(key)
            grouped[key][role] = param
        for key in order:
            entry = grouped[key]
            if "A" in entry and "B" in entry:
                pairs.append((entry["A"], entry["B"]))
    return pairs


def _evenly_sampled(items: Sequence, max_samples: int) -> list:
    n = len(items)
    if n <= max_samples:
        return list(items)
    if max_samples <= 1:
        return [items[0]]
    return [items[(i * (n - 1)) // (max_samples - 1)] for i in range(max_samples)]


def _slice_lora_factor(
    tensor: torch.Tensor,
    *,
    role: str,
    nominal_rank: int | None,
) -> torch.Tensor:
    """Slice a LoRA ``A`` (dim -2) or ``B`` (dim -1) tensor down to ``nominal_rank`` if padded."""
    t = tensor.detach()
    if nominal_rank is None or nominal_rank <= 0 or t.ndim < 2:
        return t
    rank_dim = -2 if role == "A" else -1
    if nominal_rank < t.shape[rank_dim]:
        return t.narrow(rank_dim, 0, nominal_rank)
    return t


def _iter_2d_lora_slices(
    a_t: torch.Tensor,
    b_t: torch.Tensor,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Expand 2D or 3D MoE ``(A, B)`` tensors into a bounded list of 2D ``(A_e, B_e)`` slices."""
    if a_t.ndim == 2 and b_t.ndim == 2:
        return [(a_t, b_t)]
    if a_t.ndim == 3 and b_t.ndim == 3 and a_t.shape[0] == b_t.shape[0] and a_t.shape[0] > 0:
        indices = _evenly_sampled(range(a_t.shape[0]), _MAX_SPECTRAL_EXPERTS_PER_PAIR)
        return [(a_t[idx], b_t[idx]) for idx in indices]
    if a_t.ndim == 2 and b_t.ndim == 3 and b_t.shape[0] > 0:
        indices = _evenly_sampled(range(b_t.shape[0]), _MAX_SPECTRAL_EXPERTS_PER_PAIR)
        return [(a_t, b_t[idx]) for idx in indices]
    if a_t.ndim == 3 and b_t.ndim == 2 and a_t.shape[0] > 0:
        indices = _evenly_sampled(range(a_t.shape[0]), _MAX_SPECTRAL_EXPERTS_PER_PAIR)
        return [(a_t[idx], b_t) for idx in indices]
    return []


def _all_reduce_tensor(
    tensor: torch.Tensor,
    group: dist.ProcessGroup | None,
    sample_tensors: Sequence[torch.Tensor],
) -> torch.Tensor:
    dev = _collective_device(sample_tensors, group)
    if tensor.device == dev:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM, group=group)
        return tensor
    buf = tensor.to(device=dev)
    dist.all_reduce(buf, op=dist.ReduceOp.SUM, group=group)
    return buf.to(device=tensor.device)


def _singular_values_from_gram(g_a: torch.Tensor, g_b: torch.Tensor) -> torch.Tensor | None:
    """Exact singular values of ``B @ A`` from symmetric PSD ``r x r`` Gram matrices ``G_A = A A^T``, ``G_B = B^T B``."""
    if not (torch.isfinite(g_a).all() and torch.isfinite(g_b).all()):
        return None
    g_b_sym = 0.5 * (g_b + g_b.transpose(0, 1))
    g_a_sym = 0.5 * (g_a + g_a.transpose(0, 1))
    eigvals_b, eigvecs_b = torch.linalg.eigh(g_b_sym)
    sqrt_lam = torch.sqrt(eigvals_b.clamp_min(0.0))
    scaled_u = eigvecs_b * sqrt_lam.unsqueeze(0)
    m = scaled_u.transpose(0, 1) @ g_a_sym @ scaled_u
    m = 0.5 * (m + m.transpose(0, 1))
    eigvals_m = torch.linalg.eigvalsh(m)
    return torch.sqrt(eigvals_m.clamp_min(0.0)).flip(0)


def _lora_2d_spectral_stats(
    a_2d: torch.Tensor,
    b_2d: torch.Tensor,
    *,
    a_sharded: bool = False,
    b_sharded: bool = False,
    tp_group: dist.ProcessGroup | None = None,
    reduce_tp: bool = False,
    sample_tensors: Sequence[torch.Tensor] = (),
) -> tuple[float, float] | None:
    """TP-exact rank-r Gram-eigendecomposition spectral diagnostics for ``B @ A``."""
    if a_2d.ndim != 2 or b_2d.ndim != 2:
        return None
    if b_2d.shape[1] != a_2d.shape[0] or b_2d.shape[1] == 0 or a_2d.shape[1] == 0 or b_2d.shape[0] == 0:
        return None

    r = int(b_2d.shape[1])
    a_f = a_2d.to(torch.float64)
    b_f = b_2d.to(torch.float64)
    g_b = b_f.transpose(0, 1) @ b_f
    g_a = a_f @ a_f.transpose(0, 1)

    if reduce_tp:
        if b_sharded:
            g_b = _all_reduce_tensor(g_b, tp_group, sample_tensors)
        if a_sharded:
            g_a = _all_reduce_tensor(g_a, tp_group, sample_tensors)

    s = _singular_values_from_gram(g_a, g_b)
    if s is None or s.numel() == 0:
        return None
    s_max = float(s[0].item())
    s_sum = float(s.sum().item())
    if not (math.isfinite(s_max) and math.isfinite(s_sum)) or s_max <= 1e-12 or s_sum <= 1e-12:
        return None

    p = s / s_sum
    entropy = -torch.where(p > 0.0, p * torch.log(p.clamp_min(1e-30)), torch.zeros_like(p)).sum()
    erank = math.exp(float(entropy.item()))
    erank_util = erank / float(r)
    stable_rank = float((s.square().sum() / (s_max * s_max)).item())
    if not (math.isfinite(erank_util) and math.isfinite(stable_rank)):
        return None
    return erank_util, stable_rank


def _lora_pair_effective_and_stable_rank(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    nominal_rank: int | None = None,
    tp_group: dist.ProcessGroup | None = None,
    reduce_tp: bool = False,
) -> tuple[float, float] | None:
    """Exact rank-r Gram-SVD spectral diagnostics for effective update ``B @ A``."""
    a_t = _slice_lora_factor(a, role="A", nominal_rank=nominal_rank)
    b_t = _slice_lora_factor(b, role="B", nominal_rank=nominal_rank)
    slices = _iter_2d_lora_slices(a_t, b_t)
    if not slices:
        return None

    a_sharded = bool(
        getattr(
            a, "tensor_model_parallel", False
        )  # config-access-exempt: Megatron marks TP-partitioned params with .tensor_model_parallel
    )
    b_sharded = bool(
        getattr(
            b, "tensor_model_parallel", False
        )  # config-access-exempt: Megatron marks TP-partitioned params with .tensor_model_parallel
    )
    sample_tensors = (a, b)
    erank_vals: list[float] = []
    srank_vals: list[float] = []
    for a_2d, b_2d in slices:
        res = _lora_2d_spectral_stats(
            a_2d,
            b_2d,
            a_sharded=a_sharded,
            b_sharded=b_sharded,
            tp_group=tp_group,
            reduce_tp=reduce_tp,
            sample_tensors=sample_tensors,
        )
        if res is not None:
            erank_vals.append(res[0])
            srank_vals.append(res[1])
    if not erank_vals:
        return None
    return sum(erank_vals) / len(erank_vals), sum(srank_vals) / len(srank_vals)


@torch.no_grad()
def compute_lora_ab_diagnostics(
    ab_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    include_spectral: bool = False,
    max_spectral_pairs: int = 8,
    nominal_rank: int | None = None,
) -> dict[str, float]:
    """Compute TP/PP/EP-exact LoRA B/A norm ratio and optional periodic Gram-SVD rank utilization.

    Assumes ``allgather_params()`` has already synchronized DP/CP shards so every
    DP/CP replica holds the same model-parallel slice; collectives therefore run
    strictly over model-parallel groups (TP, ETP, EP, PP) and never over DP/CP.
    """
    dist_active = dist.is_available() and dist.is_initialized()
    _, tp_size, tp_group = _get_parallel_group_info("tp")
    _, pp_size, pp_group = _get_parallel_group_info("pp")
    ep_rank, ep_size, ep_group = _get_parallel_group_info("ep")
    _, etp_size, etp_group = _get_parallel_group_info("etp")

    reduce_tp = tp_size > 1 and (dist_active or tp_group is not None)
    reduce_pp = pp_size > 1 and (dist_active or pp_group is not None)
    reduce_ep = ep_size > 1 and (dist_active or ep_group is not None)
    reduce_etp = etp_size > 1 and (dist_active or etp_group is not None)
    any_mp_collective = reduce_tp or reduce_pp or reduce_ep or reduce_etp

    if not ab_pairs and not any_mp_collective:
        return {}

    dense_a_sq = 0.0
    dense_b_sq = 0.0
    expert_a_sq = 0.0
    expert_b_sq = 0.0
    seen_a_ids: set[int] = set()
    seen_b_ids: set[int] = set()
    sample_tensors: list[torch.Tensor] = []

    for a_param, b_param in ab_pairs:
        is_expert = (
            getattr(
                a_param, "allreduce", True
            )  # config-access-exempt: Megatron marks routed expert params with allreduce=False
            is False
            or getattr(
                b_param, "allreduce", True
            )  # config-access-exempt: Megatron marks routed expert params with allreduce=False
            is False
        )
        if not sample_tensors:
            if isinstance(a_param, torch.Tensor):
                sample_tensors.append(a_param)
            elif isinstance(b_param, torch.Tensor):
                sample_tensors.append(b_param)

        if a_param.numel() > 0 and id(a_param) not in seen_a_ids and not _is_duplicate_param(a_param):
            seen_a_ids.add(id(a_param))
            a_sliced = _slice_lora_factor(a_param, role="A", nominal_rank=nominal_rank)
            a_sq = float(torch.linalg.vector_norm(a_sliced, ord=2, dtype=torch.float32).item()) ** 2
            if is_expert:
                expert_a_sq += a_sq
            else:
                dense_a_sq += a_sq

        if b_param.numel() > 0 and id(b_param) not in seen_b_ids and not _is_duplicate_param(b_param):
            seen_b_ids.add(id(b_param))
            b_sliced = _slice_lora_factor(b_param, role="B", nominal_rank=nominal_rank)
            b_sq = float(torch.linalg.vector_norm(b_sliced, ord=2, dtype=torch.float32).item()) ** 2
            if is_expert:
                expert_b_sq += b_sq
            else:
                dense_b_sq += b_sq

    if reduce_tp:
        buf = torch.tensor([dense_a_sq, dense_b_sq], dtype=torch.float64)
        buf = _all_reduce_tensor(buf, tp_group, sample_tensors)
        dense_a_sq, dense_b_sq = float(buf[0].item()), float(buf[1].item())

    if reduce_etp:
        buf = torch.tensor([expert_a_sq, expert_b_sq], dtype=torch.float64)
        buf = _all_reduce_tensor(buf, etp_group, sample_tensors)
        expert_a_sq, expert_b_sq = float(buf[0].item()), float(buf[1].item())

    if reduce_ep:
        buf = torch.tensor([expert_a_sq, expert_b_sq], dtype=torch.float64)
        buf = _all_reduce_tensor(buf, ep_group, sample_tensors)
        expert_a_sq, expert_b_sq = float(buf[0].item()), float(buf[1].item())

    total_a_sq = dense_a_sq + expert_a_sq
    total_b_sq = dense_b_sq + expert_b_sq
    local_has_pairs = 1.0 if ab_pairs else 0.0
    if reduce_pp:
        buf = torch.tensor([total_a_sq, total_b_sq, local_has_pairs], dtype=torch.float64)
        buf = _all_reduce_tensor(buf, pp_group, sample_tensors)
        total_a_sq, total_b_sq, local_has_pairs = float(buf[0].item()), float(buf[1].item()), float(buf[2].item())

    metrics: dict[str, float] = {}
    if local_has_pairs > 0.0 or total_a_sq > 0.0 or total_b_sq > 0.0:
        b_over_a = math.sqrt(max(total_b_sq, 0.0)) / (math.sqrt(max(total_a_sq, 0.0)) + 1e-12)
        if math.isfinite(b_over_a):
            metrics["lora_b_over_a_norm_ratio"] = float(b_over_a)

    if include_spectral:
        dense_erank_sum = 0.0
        dense_srank_sum = 0.0
        dense_count = 0.0
        expert_erank_sum = 0.0
        expert_srank_sum = 0.0
        expert_count = 0.0

        for a_param, b_param in _evenly_sampled(ab_pairs, max_spectral_pairs):
            is_expert = (
                getattr(
                    a_param, "allreduce", True
                )  # config-access-exempt: Megatron marks routed expert params with allreduce=False
                is False
                or getattr(
                    b_param, "allreduce", True
                )  # config-access-exempt: Megatron marks routed expert params with allreduce=False
                is False
            )
            is_ep_replicated = (
                getattr(
                    a_param, "_lora_grad_sum_group", None
                )  # config-access-exempt: Miles-native LoRA tags EP-replicated factors with _lora_grad_sum_group
                == "ep"
                and getattr(
                    b_param, "_lora_grad_sum_group", None
                )  # config-access-exempt: Miles-native LoRA tags EP-replicated factors with _lora_grad_sum_group
                == "ep"
            )
            if is_expert and is_ep_replicated and ep_size > 1 and ep_rank > 0:
                continue
            spectral = _lora_pair_effective_and_stable_rank(
                a_param,
                b_param,
                nominal_rank=nominal_rank,
                tp_group=etp_group if is_expert else tp_group,
                reduce_tp=reduce_etp if is_expert else reduce_tp,
            )
            if spectral is not None:
                if is_expert:
                    # Each EP rank evaluates its local shard of experts; scale by 1/ep_size so
                    # the ep_group SUM gives every expert pair total weight 1.0 (matching dense pairs).
                    weight = 1.0 if is_ep_replicated or ep_size <= 1 else 1.0 / float(ep_size)
                    expert_erank_sum += spectral[0] * weight
                    expert_srank_sum += spectral[1] * weight
                    expert_count += weight
                else:
                    dense_erank_sum += spectral[0]
                    dense_srank_sum += spectral[1]
                    dense_count += 1.0

        if reduce_ep:
            buf = torch.tensor([expert_erank_sum, expert_srank_sum, expert_count], dtype=torch.float64)
            buf = _all_reduce_tensor(buf, ep_group, sample_tensors)
            expert_erank_sum, expert_srank_sum, expert_count = (float(x) for x in buf.tolist())

        total_erank_sum = dense_erank_sum + expert_erank_sum
        total_srank_sum = dense_srank_sum + expert_srank_sum
        total_count = dense_count + expert_count

        if reduce_pp:
            buf = torch.tensor([total_erank_sum, total_srank_sum, total_count], dtype=torch.float64)
            buf = _all_reduce_tensor(buf, pp_group, sample_tensors)
            total_erank_sum, total_srank_sum, total_count = (float(x) for x in buf.tolist())

        if total_count > 0.0:
            erank_mean = total_erank_sum / total_count
            srank_mean = total_srank_sum / total_count
            if math.isfinite(erank_mean) and math.isfinite(srank_mean):
                metrics["lora_effective_rank_util"] = float(erank_mean)
                metrics["lora_stable_rank"] = float(srank_mean)

    return metrics

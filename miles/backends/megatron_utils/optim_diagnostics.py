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


def _local_params_sq_norm(params: Sequence[torch.Tensor]) -> tuple[float, bool]:
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    seen_ids: set[int] = set()
    for param in params:
        if not isinstance(param, torch.Tensor) or id(param) in seen_ids or param.numel() == 0:
            continue
        if getattr(
            param, "shared", False
        ):  # config-access-exempt: Megatron marks tied/shared parameters with .shared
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
) -> float | None:
    """Global FP32 L2 norm across ``params`` with a single collective over ``group``."""
    tensor_params = [p for p in params if isinstance(p, torch.Tensor)]
    local_sq, any_seen = _local_params_sq_norm(tensor_params)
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
        local_sq, seen_here = _local_params_sq_norm(params)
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


@torch.no_grad()
def compute_adam_state_diagnostics(
    sub_optimizers: Sequence[object],
    grad_norm: float,
    param_norm: float | None = None,
) -> dict[str, float]:
    """Compute low-overhead AdamW second-moment and update-ratio diagnostics.

    Returns ``adam_g2v_ratio`` (``||g_t|| / ||sqrt(v_hat)||``), ``adam_rms_update``
    (``RMS(m_hat / (sqrt(v_hat) + eps))``), ``adam_eps_dom_frac`` (fraction of
    elements with ``sqrt(v_hat) < eps``), ``update_norm`` (``||Δθ||_2``), and
    ``update_to_weight_ratio`` (``||Δθ||_2 / ||θ||_2``). Returns ``{}`` when no
    Adam moments exist.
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
                    st = state_dict.get(param)
                    if not isinstance(st, dict):
                        continue
                    exp_avg = st.get("exp_avg")
                    exp_avg_sq = st.get("exp_avg_sq")
                    if not isinstance(exp_avg, torch.Tensor) or not isinstance(exp_avg_sq, torch.Tensor):
                        continue
                    if exp_avg.numel() == 0 or exp_avg.shape != exp_avg_sq.shape:
                        continue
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
                    flat_p = (
                        param.detach().reshape(-1)
                        if isinstance(param, torch.Tensor) and param.numel() == flat_m.numel()
                        else None
                    )
                    n_elems = flat_m.numel()
                    for start in range(0, n_elems, _ADAM_STATE_CHUNK_ELEMS):
                        end = min(start + _ADAM_STATE_CHUNK_ELEMS, n_elems)
                        # Out-of-place ops keep FP32 optimizer moments strictly immutable.
                        v_chunk = flat_v[start:end].to(torch.float32).clamp_min(0.0)
                        v_hat = v_chunk / bc2 if bc2 != 1.0 else v_chunk
                        sqrt_v = torch.sqrt(v_hat)
                        m_chunk = flat_m[start:end].to(torch.float32)
                        m_hat = m_chunk / bc1 if bc1 != 1.0 else m_chunk
                        update = m_hat / (sqrt_v + eps)

                        local_v_hat_sum += float(v_hat.sum(dtype=torch.float64).item())
                        local_u_sq += float(update.square().sum(dtype=torch.float64).item())
                        local_eps_dom += float((sqrt_v < eps).sum(dtype=torch.float64).item())
                        local_numel += float(end - start)

                        if flat_p is not None:
                            p_chunk = flat_p[start:end].to(torch.float32)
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

    g2v_ratio = float(grad_norm) / (math.sqrt(max(total_v_hat_sum, 0.0)) + 1e-12)
    rms_update = math.sqrt(max(total_u_sq, 0.0) / total_numel)
    eps_dom_frac = total_eps_dom / total_numel
    update_norm = math.sqrt(max(total_delta_sq, 0.0))
    denom_param_norm = (
        float(param_norm)
        if param_norm is not None and math.isfinite(param_norm) and param_norm > 0.0
        else math.sqrt(max(total_param_sq, 0.0))
    )
    result: dict[str, float] = {}
    if math.isfinite(g2v_ratio):
        result["adam_g2v_ratio"] = float(g2v_ratio)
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


def _lora_pair_effective_and_stable_rank(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float] | None:
    """Exact rank-r QR-SVD spectral diagnostics for effective update ``B @ A``."""
    a_t = a.detach()
    b_t = b.detach()
    if a_t.ndim == 3 and b_t.ndim == 3 and a_t.shape[0] == b_t.shape[0] and a_t.shape[0] > 0:
        a_t = a_t[0]
        b_t = b_t[0]
    if a_t.ndim != 2 or b_t.ndim != 2:
        return None
    if b_t.shape[1] != a_t.shape[0] or b_t.shape[1] == 0 or a_t.shape[1] == 0 or b_t.shape[0] == 0:
        return None

    r = int(b_t.shape[1])
    a_f = a_t.to(torch.float32)
    b_f = b_t.to(torch.float32)
    if not (torch.isfinite(a_f).all() and torch.isfinite(b_f).all()):
        return None

    # Reduced QR: B = Q_B R_B, A^T = Q_A R_A => singular values of B @ A equal those of R_B @ R_A^T (<= r x r).
    _, r_b = torch.linalg.qr(b_f, mode="reduced")
    _, r_a = torch.linalg.qr(a_f.transpose(0, 1), mode="reduced")
    core = r_b @ r_a.transpose(0, 1)
    s = torch.linalg.svdvals(core)
    if s.numel() == 0:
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


@torch.no_grad()
def compute_lora_ab_diagnostics(
    ab_pairs: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    include_spectral: bool = False,
    max_spectral_pairs: int = 8,
) -> dict[str, float]:
    """Compute LoRA B/A norm ratio and optional periodic r x r QR-SVD rank utilization."""
    if not ab_pairs:
        return {}

    a_sq = 0.0
    b_sq = 0.0
    for a_param, b_param in ab_pairs:
        if a_param.numel() > 0:
            a_n = torch.linalg.vector_norm(a_param.detach(), ord=2, dtype=torch.float32)
            a_sq += float(a_n.item()) ** 2
        if b_param.numel() > 0:
            b_n = torch.linalg.vector_norm(b_param.detach(), ord=2, dtype=torch.float32)
            b_sq += float(b_n.item()) ** 2

    metrics: dict[str, float] = {}
    b_over_a = math.sqrt(max(b_sq, 0.0)) / (math.sqrt(max(a_sq, 0.0)) + 1e-12)
    if math.isfinite(b_over_a):
        metrics["lora_b_over_a_norm_ratio"] = float(b_over_a)

    if include_spectral:
        erank_utils: list[float] = []
        stable_ranks: list[float] = []
        for a_param, b_param in _evenly_sampled(ab_pairs, max_spectral_pairs):
            spectral = _lora_pair_effective_and_stable_rank(a_param, b_param)
            if spectral is not None:
                erank_utils.append(spectral[0])
                stable_ranks.append(spectral[1])
        if erank_utils:
            metrics["lora_effective_rank_util"] = float(sum(erank_utils) / len(erank_utils))
            metrics["lora_stable_rank"] = float(sum(stable_ranks) / len(stable_ranks))

    return metrics

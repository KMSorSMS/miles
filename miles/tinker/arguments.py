import json
import sys
from argparse import Namespace
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any

from miles.utils.lora.hf_lora_targets import LORA_TARGET_GROUPS, parse_lora_targets
from miles.utils.lora.utils import is_lora_enabled


def _has_cli_flag(flag: str) -> bool:
    prefix = f"{flag}="
    return any(arg == flag or arg.startswith(prefix) for arg in sys.argv[1:])


def _tinker_training_mode(args) -> str:
    if isinstance(args, (Namespace, SimpleNamespace)):
        return vars(args).get("tinker_training_mode", "lora")
    return args.tinker_training_mode


def _tinker_deterministic(args) -> bool:
    if isinstance(args, (Namespace, SimpleNamespace)):
        return bool(vars(args).get("tinker_deterministic", False))
    return bool(args.tinker_deterministic)


def _megatron_base_args(args) -> Mapping[str, Any]:
    if isinstance(args, (Namespace, SimpleNamespace)):
        raw_megatron = vars(args).get("raw_megatron")
        return raw_megatron.base_args if raw_megatron is not None else vars(args)
    return args.raw_megatron.base_args


def _sglang_lora_backend(args) -> str | None:
    if isinstance(args, (Namespace, SimpleNamespace)):
        sglang = vars(args).get("sglang")
        if sglang is not None:
            return sglang.common_value("lora_backend")
        return vars(args).get("sglang_lora_backend")
    return args.sglang.common_value("lora_backend")


def _train_env_vars(args) -> Mapping[str, Any]:
    raw = (
        vars(args).get("train_env_vars", {})
        if isinstance(args, (Namespace, SimpleNamespace))
        else args.train_env_vars
    )
    if isinstance(raw, str):
        return json.loads(raw)
    return raw or {}


def configure_tinker_args(args):
    assert args.train_backend == "megatron", "Tinker requires the Megatron backend"
    mode = _tinker_training_mode(args)
    assert mode in ("lora", "full_ft"), f"unsupported --tinker-training-mode {mode!r}"
    if mode == "lora":
        assert (
            args.exclude_modules is None
        ), "Tinker selects complete training groups; --exclude-modules is not supported"
        groups = parse_lora_targets(args.target_modules)
        if groups is None:
            groups = list(LORA_TARGET_GROUPS)
        assert set(groups) <= set(LORA_TARGET_GROUPS), "Tinker --target-modules accepts only attn,mlp,unembed groups"
        args.tinker_lora_groups = groups
        args.target_modules = groups
    else:
        assert args.target_modules is None, "Full-FT Tinker does not support --target-modules"
        assert args.exclude_modules is None, "Full-FT Tinker does not support --exclude-modules"
        args.tinker_lora_groups = None
    # commands ship one work unit at a time; its size is the batch size
    args.use_dynamic_global_batch_size = True
    args.delay_split_train_data_by_dp = True
    if _tinker_deterministic(args):
        args.tinker_gateway_deterministic = True
        args.deterministic_mode = True
        args.sglang_enable_deterministic_inference = True
        args.sglang_disable_radix_cache = True
        args.sglang_disable_overlap_schedule = True
        if not _has_cli_flag("--attention-dropout"):
            args.attention_dropout = 0.0
        if not _has_cli_flag("--hidden-dropout"):
            args.hidden_dropout = 0.0
        if mode == "lora":
            current_backend = vars(args).get("sglang_lora_backend")
            if not _has_cli_flag("--sglang-lora-backend") and current_backend in (None, "csgmv"):
                args.sglang_lora_backend = "triton"


def validate_tinker_args(args):
    """Checks on the final arguments; preprocessing runs before --custom-config-path is merged."""
    # --save-interval and the other save-loop flags already require --save in miles_validate_args
    for flag, value in (("--save", args.save), ("--save-hf", args.save_hf)):
        assert value is None, f"Tinker does not support {flag}; checkpoints are saved through the Tinker API"
    assert args.tinker_checkpoint_root, "Tinker requires --tinker-checkpoint-root"
    # a command trains as one step over its datums (dynamic_global_batch_size = the datum count)
    assert args.dynamic_global_batch_steps == 1, (
        "Tinker trains each command as one optimizer step; "
        f"got --dynamic-global-batch-steps {args.dynamic_global_batch_steps}"
    )

    mode = _tinker_training_mode(args)
    assert mode in ("lora", "full_ft"), f"unsupported --tinker-training-mode {mode!r}"
    megatron_args = _megatron_base_args(args)
    if mode == "full_ft":
        assert args.multi_lora_n_adapters == 0, "Full-FT Tinker requires --multi-lora-n-adapters 0"
        assert not is_lora_enabled(args), "Full-FT Tinker cannot be combined with LoRA flags"
        assert args.use_dynamic_batch_size, "Full-FT Tinker requires --use-dynamic-batch-size"
        assert megatron_args.get("bf16", False) and not megatron_args.get(
            "fp16", False
        ), "Full-FT Tinker requires --bf16 (and not --fp16)"
        assert not megatron_args.get(
            "calculate_per_token_loss", False
        ), "Full-FT Tinker does not support --calculate-per-token-loss"
        assert not megatron_args.get(
            "overlap_grad_reduce", False
        ), "Full-FT Tinker does not support --overlap-grad-reduce"
        assert not megatron_args.get(
            "overlap_param_gather", False
        ), "Full-FT Tinker does not support --overlap-param-gather"
        assert not megatron_args.get(
            "chunked_optimizer_state_offload", False
        ), "Full-FT Tinker does not support --chunked-optimizer-state-offload"
        assert not megatron_args.get(
            "offload_optimizer_states", False
        ), "Full-FT Tinker does not support --offload-optimizer-states"
        assert args.pause_generation_mode != "in_place", (
            "Full-FT Tinker cannot use --pause-generation-mode in_place "
            "(KV cache must be invalidated after weight updates)"
        )
        assert args.tinker_sampler_drain_timeout_s > 0, "--tinker-sampler-drain-timeout-s must be positive"

    if _tinker_deterministic(args):
        assert not megatron_args.get(
            "overlap_grad_reduce", False
        ), "--tinker-deterministic cannot be combined with --overlap-grad-reduce"
        assert not megatron_args.get(
            "overlap_param_gather", False
        ), "--tinker-deterministic cannot be combined with --overlap-param-gather"
        assert not megatron_args.get(
            "tp_comm_overlap", False
        ), "--tinker-deterministic cannot be combined with --tp-comm-overlap"
        indep_dp = (
            vars(args).get("indep_dp", False) if isinstance(args, (Namespace, SimpleNamespace)) else args.indep_dp
        )
        assert not indep_dp, "--tinker-deterministic cannot be combined with --indep-dp"
        assert not megatron_args.get(
            "cross_entropy_loss_fusion", False
        ), "--tinker-deterministic cannot be combined with --cross-entropy-loss-fusion"
        assert (
            megatron_args.get("attention_dropout", 0.0) == 0.0
        ), "--tinker-deterministic requires --attention-dropout 0.0"
        assert (
            megatron_args.get("hidden_dropout", 0.0) == 0.0
        ), "--tinker-deterministic requires --hidden-dropout 0.0"
        if mode == "lora":
            lora_dropout = (
                vars(args).get("lora_dropout", 0.0)
                if isinstance(args, (Namespace, SimpleNamespace))
                else args.lora_dropout
            )
            assert lora_dropout == 0.0, "--tinker-deterministic requires --lora-dropout 0.0"
            lora_backend = _sglang_lora_backend(args)
            if lora_backend is not None:
                assert (
                    lora_backend == "triton"
                ), f"--tinker-deterministic requires --sglang-lora-backend triton, got {lora_backend!r}"
        train_env_vars = _train_env_vars(args)
        assert (
            str(train_env_vars.get("NCCL_NVLS_ENABLE", "")) != "1"
        ), "--tinker-deterministic conflicts with train_env_vars NCCL_NVLS_ENABLE=1"
        assert (
            str(train_env_vars.get("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "")) != "1"
        ), "--tinker-deterministic conflicts with train_env_vars NVTE_ALLOW_NONDETERMINISTIC_ALGO=1"
        nccl_algo = train_env_vars.get("NCCL_ALGO")
        if nccl_algo is not None:
            assert nccl_algo == "Ring", f"--tinker-deterministic requires train_env_vars NCCL_ALGO='Ring', got {nccl_algo!r}"
        hash_seed = train_env_vars.get("PYTHONHASHSEED")
        if hash_seed is not None:
            assert str(hash_seed) != "random", "--tinker-deterministic conflicts with train_env_vars PYTHONHASHSEED=random"
        cublas_cfg = train_env_vars.get("CUBLAS_WORKSPACE_CONFIG")
        if cublas_cfg is not None:
            assert cublas_cfg in (":4096:8", ":16:8"), (
                f"--tinker-deterministic requires CUBLAS_WORKSPACE_CONFIG in (':4096:8', ':16:8'), "
                f"got {cublas_cfg!r}"
            )

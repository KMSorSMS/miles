from argparse import Namespace
from collections.abc import Mapping
from typing import Any

from miles.utils.lora.hf_lora_targets import LORA_TARGET_GROUPS, parse_lora_targets
from miles.utils.lora.utils import is_lora_enabled


def _tinker_training_mode(args) -> str:
    if isinstance(args, Namespace):
        return vars(args).get("tinker_training_mode", "lora")
    return args.tinker_training_mode


def _megatron_base_args(args) -> Mapping[str, Any]:
    if isinstance(args, Namespace):
        raw_megatron = vars(args).get("raw_megatron")
        return raw_megatron.base_args if raw_megatron is not None else vars(args)
    return args.raw_megatron.base_args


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


def validate_tinker_args(args):
    """Checks on the final arguments; preprocessing runs before --custom-config-path is merged."""
    # --save-interval and the other save-loop flags already require --save in miles_validate_args
    for flag, value in (("--save", args.save), ("--save-hf", args.save_hf)):
        assert value is None, f"Tinker does not support {flag}; checkpoints are saved through the Tinker API"
    assert args.tinker_checkpoint_root, "Tinker requires --tinker-checkpoint-root"

    mode = _tinker_training_mode(args)
    assert mode in ("lora", "full_ft"), f"unsupported --tinker-training-mode {mode!r}"
    if mode == "full_ft":
        megatron_args = _megatron_base_args(args)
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
        assert args.pause_generation_mode != "in_place", (
            "Full-FT Tinker cannot use --pause-generation-mode in_place "
            "(KV cache must be invalidated after weight updates)"
        )
        assert args.tinker_sampler_drain_timeout_s > 0, "--tinker-sampler-drain-timeout-s must be positive"

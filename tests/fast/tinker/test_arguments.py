from argparse import Namespace

import pytest

from miles.tinker.arguments import configure_tinker_args, validate_tinker_args


def _tinker_args(**overrides) -> Namespace:
    args = Namespace(
        train_backend="megatron",
        exclude_modules=None,
        target_modules=["attn"],
        use_dynamic_global_batch_size=False,
        dynamic_global_batch_steps=1,
        delay_split_train_data_by_dp=False,
        save=None,
        save_hf=None,
        tinker_checkpoint_root="/checkpoints/tinker",
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


class TestTinkerBatchOwnership:
    def test_preprocessing_enables_command_sized_batches_before_config_slicing(self) -> None:
        """Tinker preprocessing enables dynamic command batches before immutable component configs are built."""
        args = _tinker_args()

        configure_tinker_args(args)

        assert args.use_dynamic_global_batch_size is True
        assert args.delay_split_train_data_by_dp is True
        assert args.tinker_lora_groups == ["attn"]
        assert args.target_modules == ["attn"]

    def test_more_than_one_step_per_command_is_rejected_instead_of_ignored(self) -> None:
        """A command trains as one step over its datums, so a larger step count would be ignored."""
        with pytest.raises(AssertionError, match="--dynamic-global-batch-steps 2"):
            validate_tinker_args(_tinker_args(dynamic_global_batch_steps=2))


class TestTinkerCheckpointOwnership:
    @pytest.mark.parametrize(
        "field,value,flag",
        [("save", "/ckpt", "--save"), ("save_hf", "/hf", "--save-hf")],
    )
    def test_trainer_driven_saves_are_rejected_instead_of_ignored(self, field: str, value, flag: str) -> None:
        """Trainer save flags are inert under the gateway, so accepting them would mislead."""
        with pytest.raises(AssertionError, match=flag):
            validate_tinker_args(_tinker_args(**{field: value}))

    def test_checkpoint_root_is_required(self) -> None:
        with pytest.raises(AssertionError, match="--tinker-checkpoint-root"):
            validate_tinker_args(_tinker_args(tinker_checkpoint_root=None))


class TestTinkerFullFTArguments:
    def _full_ft_args(self, **overrides) -> Namespace:
        base = {
            "bf16": True,
            "fp16": False,
            "calculate_per_token_loss": False,
            "overlap_grad_reduce": False,
            "overlap_param_gather": False,
        }
        for key in list(overrides):
            if key in base:
                base[key] = overrides.pop(key)
        args = Namespace(
            train_backend="megatron",
            tinker_training_mode="full_ft",
            tinker_lora_groups=None,
            tinker_checkpoint_root="/checkpoints/tinker",
            tinker_sampler_drain_timeout_s=300.0,
            exclude_modules=None,
            target_modules=None,
            multi_lora=False,
            multi_lora_n_adapters=0,
            lora_rank=0,
            lora_adapter_path=None,
            use_dynamic_batch_size=True,
            use_dynamic_global_batch_size=False,
            dynamic_global_batch_steps=1,
            delay_split_train_data_by_dp=False,
            pause_generation_mode="retract",
            save=None,
            save_hf=None,
            raw_megatron=Namespace(base_args=base),
        )
        for key, value in overrides.items():
            setattr(args, key, value)
        return args

    def test_full_ft_configure_and_validate_succeed(self) -> None:
        args = self._full_ft_args()
        configure_tinker_args(args)
        validate_tinker_args(args)
        assert args.use_dynamic_global_batch_size is True
        assert args.delay_split_train_data_by_dp is True
        assert args.tinker_lora_groups is None

    @pytest.mark.parametrize(
        "overrides,match",
        [
            ({"target_modules": ["attn"]}, "--target-modules"),
            ({"exclude_modules": ["lm_head"]}, "--exclude-modules"),
        ],
    )
    def test_full_ft_configure_rejects_lora_targets(self, overrides: dict, match: str) -> None:
        with pytest.raises(AssertionError, match=match):
            configure_tinker_args(self._full_ft_args(**overrides))

    @pytest.mark.parametrize(
        "overrides,match",
        [
            ({"multi_lora_n_adapters": 2}, "--multi-lora-n-adapters 0"),
            ({"lora_rank": 8}, "LoRA flags"),
            ({"use_dynamic_batch_size": False}, "--use-dynamic-batch-size"),
            ({"bf16": False}, "--bf16"),
            ({"fp16": True}, "--bf16"),
            ({"calculate_per_token_loss": True}, "--calculate-per-token-loss"),
            ({"overlap_grad_reduce": True}, "--overlap-grad-reduce"),
            ({"overlap_param_gather": True}, "--overlap-param-gather"),
            ({"chunked_optimizer_state_offload": True}, "--chunked-optimizer-state-offload"),
            ({"offload_optimizer_states": True}, "--offload-optimizer-states"),
            ({"pause_generation_mode": "in_place"}, "in_place"),
            ({"tinker_sampler_drain_timeout_s": 0.0}, "positive"),
            ({"offload_train": True, "colocate": False}, "--colocate"),
            ({"offload_rollout": True, "colocate": False}, "--colocate"),
            ({"debug_disable_optimizer": True}, "--debug-disable-optimizer"),
            ({"stream_optimizer_state_to_disk": True}, "--stream-optimizer-state-to-disk"),
            ({"optimizer": "sgd"}, "Adam"),
        ],
    )
    def test_full_ft_validate_rejects_incompatible_flags(self, overrides: dict, match: str) -> None:
        with pytest.raises(AssertionError, match=match):
            validate_tinker_args(self._full_ft_args(**overrides))

    def test_raw_multi_lora_rejects_routed_moe_mlp_and_allows_attn_unembed(self, tmp_path) -> None:
        import json

        hf_dir = tmp_path / "Qwen4-35B-A3B"
        hf_dir.mkdir()
        (hf_dir / "config.json").write_text(
            json.dumps({"model_type": "qwen4_moe", "num_experts": 256, "layer_types": ["linear_attention", "full_attention"]})
        )
        base_kwargs = dict(
            tinker_training_mode="lora",
            megatron_to_hf_mode="raw",
            hf_checkpoint=str(hf_dir),
            tinker_lora_groups=["attn", "mlp"],
            raw_megatron=Namespace(base_args={"context_parallel_size": 1}),
        )
        with pytest.raises(AssertionError, match="routed MoE experts"):
            validate_tinker_args(_tinker_args(**base_kwargs))

        # attn + unembed is supported cleanly for Qwen4-35B-A3B raw Multi-LoRA
        validate_tinker_args(_tinker_args(**{**base_kwargs, "tinker_lora_groups": ["attn", "unembed"]}))

        # linear_attention + CP > 1 fails fast
        with pytest.raises(AssertionError, match="--context-parallel-size 1"):
            validate_tinker_args(
                _tinker_args(
                    **{
                        **base_kwargs,
                        "tinker_lora_groups": ["attn"],
                        "raw_megatron": Namespace(base_args={"context_parallel_size": 2}),
                    }
                )
            )

    @pytest.mark.parametrize(
        "world_size,extra_cli",
        [
            ("4", ["--actor-num-gpus-per-node", "4", "--rollout-num-gpus", "4"]),
            ("8", ["--actor-num-gpus-per-node", "8", "--colocate", "--rollout-num-gpus-per-engine", "2"]),
        ],
    )
    def test_qwen3_8_27b_real_parse_and_validate(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path, world_size: str, extra_cli: list[str]
    ) -> None:
        import json
        from miles.utils.arguments import parse_args

        hf_dir = tmp_path / "Qwen3.8-27B"
        hf_dir.mkdir()
        (hf_dir / "config.json").write_text(
            json.dumps(
                {
                    "architectures": ["Qwen3_5ForConditionalGeneration"],
                    "model_type": "qwen3_5",
                    "text_config": {
                        "model_type": "qwen3_5_text",
                        "hidden_size": 5120,
                        "num_hidden_layers": 64,
                        "num_attention_heads": 24,
                        "num_key_value_heads": 4,
                        "head_dim": 256,
                        "intermediate_size": 17408,
                        "vocab_size": 248320,
                        "max_position_embeddings": 262144,
                    },
                }
            )
        )
        td_dir = tmp_path / "Qwen3.8-27B_torch_dist"
        td_dir.mkdir()

        monkeypatch.setenv("RANK", "0")
        monkeypatch.setenv("WORLD_SIZE", world_size)
        monkeypatch.setenv("LOCAL_RANK", "0")
        monkeypatch.setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1")
        monkeypatch.setenv("MILES_SCRIPT_ENV_REPORT", "")
        import torch

        if not torch.cuda.is_available():
            import megatron.training.arguments as megatron_args_mod

            monkeypatch.setattr(megatron_args_mod, "get_device_arch_version", lambda: 9, raising=False)
        monkeypatch.setattr(
            "sys.argv",
            [
                "serve_tinker.py",
                "--train-backend", "megatron",
                "--tinker-training-mode", "full_ft",
                "--tinker-checkpoint-root", str(tmp_path / "ckpt"),
                "--hf-checkpoint", str(hf_dir),
                "--ref-load", str(td_dir),
                "--megatron-to-hf-mode", "raw",
                "--num-layers", "64",
                "--hidden-size", "5120",
                "--num-attention-heads", "24",
                "--num-query-groups", "4",
                "--kv-channels", "256",
                "--ffn-hidden-size", "17408",
                "--group-query-attention",
                "--swiglu",
                "--disable-bias-linear",
                "--normalization", "RMSNorm",
                "--norm-epsilon", "1e-6",
                "--untie-embeddings-and-output-weights",
                "--vocab-size", "248320",
                "--tensor-model-parallel-size", "4",
                "--sequence-parallel",
                "--micro-batch-size", "1",
                "--use-dynamic-batch-size",
                "--max-tokens-per-gpu", "8192",
                "--optimizer", "adam",
                "--lr", "1e-6",
                "--optimizer-cpu-offload",
                "--overlap-cpu-optimizer-d2h-h2d",
                "--use-precision-aware-optimizer",
                "--recompute-granularity", "full",
                "--recompute-method", "uniform",
                "--recompute-num-layers", "1",
                "--rollout-batch-size", "2",
                "--num-rollout", "1",
                *extra_cli,
            ],
        )
        cfg = parse_args(entry="serve", preprocess_args=configure_tinker_args)
        validate_tinker_args(cfg)
        assert cfg.tinker_training_mode == "full_ft"
        assert cfg.raw_megatron.base_args["bf16"] is True
        assert cfg.raw_megatron.base_args["use_distributed_optimizer"] is True

"""Unit tests for Step 1 (always-on correctness) + Step 2 (--tinker-deterministic) L4 invariants."""

from __future__ import annotations

import asyncio
import io
import json
import os
from contextlib import redirect_stdout
from types import SimpleNamespace

import pytest
import torch
from tests.fast.ray.rollout.conftest import make_args
from tests.fast.tinker.core.test_full_ft_service import FakeFullFTRuntime
from tests.fast.tinker.harness import (
    FakeBackend,
    await_settled,
    created_model,
    datum,
    fb_payload,
    make_config,
    model_payload,
)

from miles.ray.specs.inference import compute_inference_engine_env_vars
from miles.ray.specs.train import compute_trainer_env_vars
from miles.tinker.arguments import configure_tinker_args, validate_tinker_args
from miles.tinker.core.full_ft_backend import FullFTGatewayBackend
from miles.tinker.core.lora_backend import MultiLoRAGatewayBackend
from miles.tinker.core.model_queue import ModelRequestQueue
from miles.tinker.core.scheduler import BatchUnit, RequestScheduler
from miles.tinker.core.service import TinkerService
from miles.tinker.core.future import DONE
from miles.tinker.core.types import Command, CommandOp, GatewayConfig, UserInputError
from miles.tinker.runtime import _SAMPLE_SEED_STRIDE, _with_sample_seed
from miles.utils.arguments import parse_args
from miles.utils.workers.worker_spec import WorkerLaunchContext


def _make_minimal_hf_dir(tmp_path):
    hf = tmp_path / "hf_model"
    hf.mkdir()
    (hf / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["Qwen3ForCausalLM"],
                "model_type": "qwen3",
                "hidden_size": 128,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "intermediate_size": 256,
                "vocab_size": 1000,
                "max_position_embeddings": 1024,
                "rms_norm_eps": 1e-6,
                "tie_word_embeddings": False,
            }
        )
    )
    return hf


def _parse_tinker_serve(monkeypatch: pytest.MonkeyPatch, tmp_path, extra_cli: list[str]):
    hf = _make_minimal_hf_dir(tmp_path)
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("MILES_SCRIPT_ENV_REPORT", "")
    argv = [
        "serve_tinker.py",
        "--train-backend",
        "megatron",
        "--actor-num-gpus-per-node",
        "1",
        "--rollout-num-gpus",
        "1",
        "--hf-checkpoint",
        str(hf),
        "--vocab-size",
        "1000",
        "--rollout-batch-size",
        "2",
        "--global-batch-size",
        "1",
        "--micro-batch-size",
        "1",
        "--num-layers",
        "1",
        "--hidden-size",
        "128",
        "--num-attention-heads",
        "2",
        "--ffn-hidden-size",
        "256",
        "--untie-embeddings-and-output-weights",
        "--norm-epsilon",
        "1e-6",
        "--use-dynamic-batch-size",
        "--max-tokens-per-gpu",
        "128",
        "--tinker-checkpoint-root",
        str(tmp_path / "ckpt"),
        *extra_cli,
    ]
    monkeypatch.setattr("sys.argv", argv)
    with redirect_stdout(io.StringIO()):
        return parse_args(entry="serve", preprocess_args=configure_tinker_args)


class TestTinkerDeterministicCLI:
    @pytest.fixture(autouse=True)
    def _restore_process_determinism_state(self, monkeypatch: pytest.MonkeyPatch):
        prev_det = torch.are_deterministic_algorithms_enabled()
        saved_env = {
            k: os.environ.get(k)
            for k in ("NCCL_ALGO", "NVTE_ALLOW_NONDETERMINISTIC_ALGO", "CUBLAS_WORKSPACE_CONFIG", "MAMBA_DETERMINISTIC")
        }
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(prev_det)
            for k, v in saved_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_lora_one_flag_auto_configures_and_validates(self, monkeypatch, tmp_path) -> None:
        cfg = _parse_tinker_serve(
            monkeypatch,
            tmp_path,
            ["--multi-lora-n-adapters", "2", "--lora-rank", "8", "--tinker-deterministic"],
        )
        validate_tinker_args(cfg)
        assert cfg.tinker_deterministic is True
        assert cfg.raw_megatron.base_args["deterministic_mode"] is True
        assert cfg.raw_megatron.base_args["attention_dropout"] == 0.0
        assert cfg.raw_megatron.base_args["hidden_dropout"] == 0.0
        assert cfg.sglang.common_value("enable_deterministic_inference") is True
        assert cfg.sglang.common_value("disable_radix_cache") is True
        assert cfg.sglang.common_value("disable_overlap_schedule") is True
        assert cfg.sglang.common_value("lora_backend") == "triton"

    def test_full_ft_one_flag_auto_configures_and_validates(self, monkeypatch, tmp_path) -> None:
        cfg = _parse_tinker_serve(
            monkeypatch,
            tmp_path,
            ["--tinker-training-mode", "full_ft", "--bf16", "--tinker-deterministic"],
        )
        validate_tinker_args(cfg)
        assert cfg.tinker_deterministic is True
        assert cfg.raw_megatron.base_args["deterministic_mode"] is True
        assert cfg.raw_megatron.base_args["attention_dropout"] == 0.0
        assert cfg.raw_megatron.base_args["hidden_dropout"] == 0.0
        assert cfg.sglang.common_value("enable_deterministic_inference") is True
        assert cfg.sglang.common_value("disable_radix_cache") is True
        assert cfg.sglang.common_value("disable_overlap_schedule") is True

    def test_explicit_csgmv_lora_backend_is_rejected(self, monkeypatch, tmp_path) -> None:
        cfg = _parse_tinker_serve(
            monkeypatch,
            tmp_path,
            [
                "--multi-lora-n-adapters",
                "2",
                "--lora-rank",
                "8",
                "--tinker-deterministic",
                "--sglang-lora-backend",
                "csgmv",
            ],
        )
        assert cfg.sglang.common_value("lora_backend") == "csgmv"
        with pytest.raises(AssertionError, match="sglang-lora-backend triton"):
            validate_tinker_args(cfg)

    @pytest.mark.parametrize(
        "bad_cli,match",
        [
            (["--attention-dropout", "0.1"], "attention-dropout 0.0"),
            (["--hidden-dropout", "0.1"], "hidden-dropout 0.0"),
            (["--lora-dropout", "0.05"], "lora-dropout 0.0"),
            (["--cross-entropy-loss-fusion"], "cross_entropy_loss_fusion|cross-entropy-loss-fusion"),
            (["--train-env-vars", json.dumps({"NCCL_NVLS_ENABLE": "1"})], "NCCL_NVLS_ENABLE=1"),
            (
                ["--train-env-vars", json.dumps({"NVTE_ALLOW_NONDETERMINISTIC_ALGO": "1"})],
                "NVTE_ALLOW_NONDETERMINISTIC_ALGO=1",
            ),
            (
                ["--train-env-vars", json.dumps({"CUBLAS_WORKSPACE_CONFIG": ":1024:2"})],
                "CUBLAS_WORKSPACE_CONFIG",
            ),
            (["--train-env-vars", json.dumps({"NCCL_ALGO": "Tree"})], "NCCL_ALGO"),
            (["--train-env-vars", json.dumps({"PYTHONHASHSEED": "random"})], "PYTHONHASHSEED"),
        ],
    )
    def test_conflicting_cli_flags_fail_fast(self, monkeypatch, tmp_path, bad_cli, match) -> None:
        with pytest.raises(AssertionError, match=match):
            cfg = _parse_tinker_serve(
                monkeypatch,
                tmp_path,
                ["--multi-lora-n-adapters", "2", "--lora-rank", "8", "--tinker-deterministic", *bad_cli],
            )
            validate_tinker_args(cfg)

    @pytest.mark.parametrize(
        "bad_field,value,match",
        [
            ("overlap_grad_reduce", True, "overlap-grad-reduce"),
            ("overlap_param_gather", True, "overlap-param-gather"),
            ("tp_comm_overlap", True, "tp-comm-overlap"),
            ("indep_dp", True, "indep-dp"),
            ("cross_entropy_loss_fusion", True, "cross-entropy-loss-fusion"),
            ("attention_dropout", 0.1, "attention-dropout"),
            ("hidden_dropout", 0.1, "hidden-dropout"),
            ("lora_dropout", 0.1, "lora-dropout"),
        ],
    )
    def test_validate_rejects_incompatible_fields_directly(self, bad_field, value, match) -> None:
        args = SimpleNamespace(
            save=None,
            save_hf=None,
            tinker_checkpoint_root="/tmp/ckpt",
            dynamic_global_batch_steps=1,
            tinker_training_mode="lora",
            tinker_deterministic=True,
            overlap_grad_reduce=False,
            overlap_param_gather=False,
            tp_comm_overlap=False,
            indep_dp=False,
            cross_entropy_loss_fusion=False,
            attention_dropout=0.0,
            hidden_dropout=0.0,
            lora_dropout=0.0,
            sglang_lora_backend="triton",
            train_env_vars={},
        )
        setattr(args, bad_field, value)
        with pytest.raises(AssertionError, match=match):
            validate_tinker_args(args)


class TestWorkerDeterministicEnvPropagation:
    def test_trainer_env_vars_inject_determinism_under_hostile_host_env(self, monkeypatch) -> None:
        monkeypatch.setenv("NCCL_NVLS_ENABLE", "1")
        monkeypatch.setenv("NVTE_ALLOW_NONDETERMINISTIC_ALGO", "1")
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "bad")
        monkeypatch.setenv("NCCL_ALGO", "Tree")
        monkeypatch.setenv("PYTHONHASHSEED", "random")

        args = SimpleNamespace(
            backend=SimpleNamespace(deterministic_mode=True),
            train_env_vars={},
            dumper_source_patcher_config_train=None,
            offload_train=False,
            train_backend="megatron",
        )
        ctx = WorkerLaunchContext(args=args, cell_index=0, worker_in_cell_index=0, num_workers_per_cell=1, gpu_ids=[0])
        env = compute_trainer_env_vars(args, ctx, fp8_scales="1")

        assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert env["NVTE_ALLOW_NONDETERMINISTIC_ALGO"] == "0"
        assert env["NCCL_ALGO"] == "Ring"
        assert env["NCCL_NVLS_ENABLE"] == "0"
        assert env["NCCL_MIN_NCHANNELS"] == "8"
        assert env["NCCL_MAX_NCHANNELS"] == "8"
        assert env["PYTHONHASHSEED"] == "0"

    def test_trainer_env_vars_omit_determinism_when_disabled(self) -> None:
        args = SimpleNamespace(
            backend=SimpleNamespace(deterministic_mode=False),
            train_env_vars={},
            dumper_source_patcher_config_train=None,
            offload_train=False,
            train_backend="megatron",
        )
        ctx = WorkerLaunchContext(args=args, cell_index=0, worker_in_cell_index=0, num_workers_per_cell=1, gpu_ids=[0])
        env = compute_trainer_env_vars(args, ctx, fp8_scales="1")
        assert "CUBLAS_WORKSPACE_CONFIG" not in env
        assert "NVTE_ALLOW_NONDETERMINISTIC_ALGO" not in env
        assert "NCCL_NVLS_ENABLE" not in env
        assert "NCCL_MIN_NCHANNELS" not in env
        assert "NCCL_MAX_NCHANNELS" not in env

    def test_inference_env_vars_override_hostile_host_env_and_leave_nccl_algo_unset(self, monkeypatch) -> None:
        monkeypatch.setenv("SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT", "true")
        monkeypatch.setenv("SGLANG_ENABLE_JIT_DEEPGEMM", "true")
        monkeypatch.setenv("NCCL_NVLS_ENABLE", "1")
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "bad")
        monkeypatch.setenv("PYTHONHASHSEED", "random")

        args = make_args()
        args.sglang = SimpleNamespace(common_value=lambda key: True if key == "enable_deterministic_inference" else None)

        env = compute_inference_engine_env_vars(args, tp_size=2, pp_size=1, health_check_timeout_seconds=60)
        assert env["SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT"] == "false"
        assert env["SGLANG_ENABLE_JIT_DEEPGEMM"] == "false"
        assert env["SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE"] == "8192"
        assert env["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert env["NCCL_NVLS_ENABLE"] == "0"
        assert env["NCCL_MIN_NCHANNELS"] == "8"
        assert env["NCCL_MAX_NCHANNELS"] == "8"
        assert env["PYTHONHASHSEED"] == "0"
        assert "NCCL_ALGO" not in env


class TestSchedulerDeterminism:
    @staticmethod
    def _fb_command(request_id: str, model_id: str, seq_id: int, arrival: int, token_id: int) -> Command:
        return Command(
            request_id=request_id,
            model_id=model_id,
            seq_id=seq_id,
            arrival=arrival,
            op=CommandOp.FORWARD_BACKWARD,
            payload={"loss_fn": "cross_entropy", "datums": [{"tokens": [token_id, token_id + 1]}]},
        )

    def test_out_of_order_http_arrival_preserves_seq_id_order_always(self) -> None:
        scheduler = RequestScheduler(batch_token_budget=1024, deterministic=False)
        q = ModelRequestQueue("m1", "t1", slot=0)
        scheduler.add_model_queue(q)

        # seq_id=2 arrives BEFORE seq_id=1 over HTTP
        q.submit(self._fb_command("req-2", "m1", seq_id=2, arrival=1, token_id=20))
        q.submit(self._fb_command("req-1", "m1", seq_id=1, arrival=2, token_id=10))

        unit = scheduler.schedule_next()
        assert isinstance(unit, BatchUnit)
        assert [(ref.request.command.seq_id, ref.datum["tokens"][0]) for ref in unit.datums] == [
            (1, 10),
            (2, 20),
        ]

    def test_out_of_order_arrival_uses_first_model_arrival_against_barriers(self) -> None:
        scheduler = RequestScheduler(batch_token_budget=1024, deterministic=False)
        q1 = ModelRequestQueue("m1", "t1", slot=0)
        q2 = ModelRequestQueue("m2", "t2", slot=1)
        scheduler.add_model_queue(q1)
        scheduler.add_model_queue(q2)

        # m1 seq_id=2 arrives first (arrival=1), then m2 barrier (arrival=2), then m1 seq_id=1 (arrival=3)
        q1.submit(self._fb_command("req-2", "m1", seq_id=2, arrival=1, token_id=20))
        q2.submit(
            Command(
                request_id="bar-1",
                model_id="m2",
                seq_id=1,
                arrival=2,
                op=CommandOp.OPTIM_STEP,
                payload={"adam_params": {}},
            )
        )
        q1.submit(self._fb_command("req-1", "m1", seq_id=1, arrival=3, token_id=10))

        unit = scheduler.schedule_next()
        assert isinstance(unit, BatchUnit), "m1 first arrival (1) precedes m2 barrier (2)"
        assert [ref.request.command.seq_id for ref in unit.datums] == [1, 2]

    def test_deterministic_mode_prevents_cross_request_and_cross_model_coalescing(self) -> None:
        scheduler = RequestScheduler(batch_token_budget=1024, deterministic=True)
        q1 = ModelRequestQueue("m1", "t1", slot=0)
        q2 = ModelRequestQueue("m2", "t2", slot=1)
        scheduler.add_model_queue(q1)
        scheduler.add_model_queue(q2)

        q1.submit(self._fb_command("m1-r1", "m1", seq_id=1, arrival=1, token_id=10))
        q1.submit(self._fb_command("m1-r2", "m1", seq_id=2, arrival=2, token_id=20))
        q2.submit(self._fb_command("m2-r1", "m2", seq_id=1, arrival=3, token_id=30))

        u1 = scheduler.schedule_next()
        u2 = scheduler.schedule_next()
        u3 = scheduler.schedule_next()
        assert isinstance(u1, BatchUnit) and [r.request.command.request_id for r in u1.datums] == ["m1-r1"]
        assert isinstance(u2, BatchUnit) and [r.request.command.request_id for r in u2.datums] == ["m1-r2"]
        assert isinstance(u3, BatchUnit) and [r.request.command.request_id for r in u3.datums] == ["m2-r1"]
        assert scheduler.schedule_next() is None


class TestGatewayDeterminism:
    def test_client_config_sets_parallel_fwdbwd_chunks_false_only_when_deterministic(self, tmp_path) -> None:
        lora_cfg_det = make_config(tmp_path, deterministic=True)
        lora_cfg_off = make_config(tmp_path, deterministic=False)
        assert MultiLoRAGatewayBackend(FakeBackend(), lora_cfg_det).client_config() == {
            "parallel_fwdbwd_chunks": False
        }
        assert MultiLoRAGatewayBackend(FakeBackend(), lora_cfg_off).client_config() == {}

        ft_cfg_det = GatewayConfig(
            base_model="base",
            n_slots=1,
            checkpoint_root=str(tmp_path),
            vocab_size=100,
            exports_tinker_names=False,
            training_mode="full_ft",
            deterministic=True,
        )
        ft_cfg_off = GatewayConfig(
            base_model="base",
            n_slots=1,
            checkpoint_root=str(tmp_path),
            vocab_size=100,
            exports_tinker_names=False,
            training_mode="full_ft",
            deterministic=False,
        )
        assert FullFTGatewayBackend(FakeFullFTRuntime(), ft_cfg_det).client_config() == {
            "create_model_via_load_weights": True,
            "parallel_fwdbwd_chunks": False,
        }
        assert FullFTGatewayBackend(FakeFullFTRuntime(), ft_cfg_off).client_config() == {
            "create_model_via_load_weights": True
        }

    async def test_lora_seed_forwarding_and_default_lora_seed_fallback(self, tmp_path) -> None:
        cfg = make_config(tmp_path, deterministic=True, default_lora_seed=1234)
        service = TinkerService(FakeBackend(), cfg)
        dispatcher = asyncio.create_task(service.run())
        try:
            # Explicit seed forwarded
            r1, _ = service.create_model("tenant", model_payload(service, lora_config={"rank": 8, "seed": 77}))
            assert (await await_settled(service, "tenant", r1)).state == DONE
            # Omitted seed falls back to default_lora_seed in deterministic mode
            r2, _ = service.create_model("tenant", model_payload(service, lora_config={"rank": 8}))
            assert (await await_settled(service, "tenant", r2)).state == DONE

            loads = service.backend.named("load_slot")
            assert [call["seed"] for call in loads] == [77, 1234]
        finally:
            dispatcher.cancel()
            try:
                await dispatcher
            except asyncio.CancelledError:
                pass

    async def test_submit_sample_seed_enforcement_in_deterministic_mode(self, tmp_path) -> None:
        cfg = make_config(tmp_path, deterministic=True)
        service = TinkerService(FakeBackend(), cfg)
        dispatcher = asyncio.create_task(service.run())
        try:
            def _payload(sampling_params: dict) -> dict:
                return {
                    "base_model": "base",
                    "prompt_tokens": [1, 2, 3],
                    "num_samples": 1,
                    "sampling_params": sampling_params,
                    "prompt_logprobs": False,
                    "topk_prompt_logprobs": 0,
                }

            # temperature > 0 without seed rejected
            with pytest.raises(UserInputError, match="sampling_params.seed"):
                service.submit_sample(
                    "t1", _payload({"max_tokens": 4, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": None, "stop": None})
                )
            # omitted temperature (defaults to > 0) without seed rejected
            with pytest.raises(UserInputError, match="sampling_params.seed"):
                service.submit_sample(
                    "t1", _payload({"max_tokens": 4, "top_p": 1.0, "top_k": -1, "seed": None, "stop": None})
                )
            # explicit temperature=None without seed rejected (must not raise TypeError)
            with pytest.raises(UserInputError, match="sampling_params.seed"):
                service.submit_sample(
                    "t1", _payload({"max_tokens": 4, "temperature": None, "top_p": 1.0, "top_k": -1, "seed": None, "stop": None})
                )
            # temperature == 0 without seed allowed
            r_greedy, _ = service.submit_sample(
                "t1", _payload({"max_tokens": 4, "temperature": 0.0, "top_p": 1.0, "top_k": -1, "seed": None, "stop": None})
            )
            assert (await await_settled(service, "t1", r_greedy)).state == DONE
            # temperature > 0 with explicit seed allowed
            r_seeded, _ = service.submit_sample(
                "t1", _payload({"max_tokens": 4, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": 42, "stop": None})
            )
            assert (await await_settled(service, "t1", r_seeded)).state == DONE
            # Tinker SDK compute_logprobs() probe (prompt_logprobs=True, num_samples=1, max_tokens=1, no seed) allowed
            probe = _payload({"max_tokens": 1, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": None, "stop": None})
            probe["prompt_logprobs"] = True
            r_probe, _ = service.submit_sample("t1", probe)
            assert (await await_settled(service, "t1", r_probe)).state == DONE
            # Real stochastic generation with prompt_logprobs=True (max_tokens > 1) still requires seed
            non_probe = _payload({"max_tokens": 4, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": None, "stop": None})
            non_probe["prompt_logprobs"] = True
            with pytest.raises(UserInputError, match="sampling_params.seed"):
                service.submit_sample("t1", non_probe)
        finally:
            dispatcher.cancel()
            try:
                await dispatcher
            except asyncio.CancelledError:
                pass


class TestSampleSeedStride:
    def test_no_adjacent_seed_collisions_and_u64_i64_safe_range(self) -> None:
        # Adjacent base seeds (0..9) across 16 samples must never collide and stay in [0, 2**63 - 1]
        seen: set[int] = set()
        for base_seed in range(10):
            for idx in range(16):
                req = _with_sample_seed({"sampling_params": {"sampling_seed": base_seed}}, idx)
                s = req["sampling_params"]["sampling_seed"]
                assert 0 <= s <= (1 << 63) - 1
                assert s not in seen, f"collision at base_seed={base_seed}, idx={idx}: {s}"
                seen.add(s)

        # Boundary wraparound near +/- 2**63 stays valid for both Rust sglang-router (u64) and Python i64
        for edge in ((1 << 63) - 1, (1 << 63) - 2, -(1 << 63), -1):
            for idx in range(4):
                req = _with_sample_seed({"sampling_params": {"sampling_seed": edge}}, idx)
                s = req["sampling_params"]["sampling_seed"]
                assert 0 <= s <= (1 << 63) - 1

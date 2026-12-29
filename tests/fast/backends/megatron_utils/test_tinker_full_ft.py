"""Fast CPU unit tests for Track 1 Megatron Full-FT Tinker helpers."""

import json
import math
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils.megatron_config import resolve_args_checkpoint_load
from miles.backends.training_utils.loss import objective as objective_mod
from miles.ray.specs.train import ACTOR_ROLE, CRITIC_ROLE, _resolve_trainer_worker_class


class TestObjectiveTinkerNormalizer:
    def test_loss_normalizer_is_one_for_tinker_loss_fn_without_multi_lora(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(
            objective_mod,
            "get_parallel_state",
            lambda: SimpleNamespace(
                cp=SimpleNamespace(size=1),
                intra_dp=SimpleNamespace(size=2),
                intra_dp_cp=SimpleNamespace(size=2),
                is_ulysses_cp=False,
            ),
        )
        monkeypatch.setattr(
            objective_mod,
            "get_loss_function",
            lambda args, loss_fn=None: (
                lambda _args, _batch, _logits, _reducer: (
                    torch.tensor(3.0, requires_grad=True),
                    {"loss": torch.tensor(3.0), "per_datum": [{"loss": 3.0}]},
                )
            ),
        )
        args = SimpleNamespace(
            multi_lora=False,
            multi_lora_n_adapters=0,
            allgather_cp=False,
            use_dynamic_global_batch_size=True,
            true_on_policy_mode=False,
            enable_mtp_training=False,
            loss_type="policy_loss",
            recompute_loss_function=False,
            backend=SimpleNamespace(global_batch_size=16, calculate_per_token_loss=False),
        )
        batch = {
            "loss_fn": "cross_entropy",
            "dynamic_global_batch_size": 8,
            "loss_masks": [torch.tensor([1, 1])],
            "response_lengths": [2],
        }
        loss, num_elems, out = objective_mod.loss_function(
            args, batch, num_microbatches=2, logits=torch.zeros(1, 4), apply_megatron_loss_scaling=True
        )
        # loss = 3.0 * num_microbatches(2) / normalizer(1) * intra_dp_cp(2) = 12.0 (NOT divided by 8!)
        assert float(loss) == pytest.approx(12.0)
        assert num_elems == 1
        assert out["per_datum"] == [{"loss": 3.0}]


class TestMegatronConfigRawServeFallback:
    @pytest.mark.parametrize(
        "entry,ref_load,expected_load",
        [
            ("serve", None, "/models/qwen"),
            ("serve", "/models/qwen_torch_dist", "/models/qwen_torch_dist"),
            ("train", None, None),
        ],
    )
    def test_raw_mode_serve_falls_back_to_hf_checkpoint_when_ref_load_absent(
        self, entry: str, ref_load: str | None, expected_load: str | None
    ) -> None:
        args = Namespace(
            entry=entry,
            megatron_to_hf_mode="raw",
            load=None,
            ref_load=ref_load,
            ref_ckpt_step=None,
            hf_checkpoint="/models/qwen",
            start_rollout_id=None,
            no_load_optim=False,
            no_load_rng=False,
            finetune=False,
            ckpt_step=None,
            exit_on_missing_checkpoint=False,
            adapter_no_load_optim=False,
        )
        resumed = resolve_args_checkpoint_load(args, role="actor")
        assert resumed is False
        assert args.load == expected_load


class TestWorkerClassResolution:
    @pytest.mark.parametrize(
        "role,multi_lora,mode,expected",
        [
            (ACTOR_ROLE, True, "lora", "miles.backends.megatron_utils.lora.actor.MultiLoRATrainRayActor"),
            (ACTOR_ROLE, False, "full_ft", "miles.backends.megatron_utils.tinker_actor.TinkerFullFTTrainRayActor"),
            (ACTOR_ROLE, False, "lora", "miles.backends.megatron_utils.actor.MegatronTrainRayActor"),
            (CRITIC_ROLE, False, "full_ft", "miles.backends.megatron_utils.actor.MegatronTrainRayActor"),
        ],
    )
    def test_resolve_trainer_worker_class(self, role: str, multi_lora: bool, mode: str, expected: str) -> None:
        cfg = SimpleNamespace(
            train_backend="megatron",
            trainer_role=role,
            multi_lora=multi_lora,
            tinker_training_mode=mode,
        )
        assert _resolve_trainer_worker_class(cfg) == expected


class TestHybridDeviceOptimizerReset:
    def test_reset_optimizer_state_clears_hybrid_sub_optimizers_and_decoupled_grad(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        megatron_opt_pkg = pytest.importorskip("megatron.core.optimizer")
        optimizer_module = pytest.importorskip("megatron.core.optimizer.optimizer")
        optimizer_utils = pytest.importorskip("miles.backends.megatron_utils.optimizer_utils")

        p_cpu = torch.nn.Parameter(torch.ones(2))
        p_cpu.grad = torch.ones(2)
        p_cpu.decoupled_grad = torch.ones(2)
        p_gpu = torch.nn.Parameter(torch.ones(2))
        p_gpu.grad = torch.ones(2)

        class _SubOpt:
            def __init__(self, param):
                self.param_groups = [{"step": 5, "params": [param]}]
                self.state = {param: {"exp_avg": torch.ones(2)}}

            def zero_grad(self, set_to_none: bool = True):
                for g in self.param_groups:
                    for p in g["params"]:
                        p.grad = None
                        p.decoupled_grad = None

        child_cpu = _SubOpt(p_cpu)
        child_gpu = _SubOpt(p_gpu)
        hybrid_inner = SimpleNamespace(
            param_groups=[{"step": 5, "params": [p_cpu, p_gpu]}],
            state={p_cpu: {"exp_avg": torch.ones(2)}},
            sub_optimizers=[child_cpu, child_gpu],
            cpu_copy_map_grad={p_cpu: torch.ones(2)},
            _cpu_optimizer_map_data_event={child_cpu: object()},
        )

        class _Member:
            is_stub_optimizer = False
            optimizer = hybrid_inner
            init_state_fn = None
            config = None

            def zero_grad(self, set_to_none: bool = True):
                for c in hybrid_inner.sub_optimizers:
                    c.zero_grad(set_to_none=set_to_none)

        chained = optimizer_module.ChainedOptimizer.__new__(optimizer_module.ChainedOptimizer)
        chained.chained_optimizers = [_Member()]
        chained.config = SimpleNamespace(offload_optimizer_states=False, fp16=False)

        monkeypatch.setattr(megatron_opt_pkg, "USING_PYTORCH_OPTIMIZER", False)
        optimizer_utils.reset_optimizer_state(
            chained, stream_optimizer_state_to_disk=False, chunked_optimizer_state_offload=False
        )
        assert not hybrid_inner.state
        assert not child_cpu.state and not child_gpu.state
        assert not hybrid_inner.cpu_copy_map_grad
        assert not hybrid_inner._cpu_optimizer_map_data_event
        assert p_cpu.grad is None and p_cpu.decoupled_grad is None

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="HybridDeviceOptimizer requires CUDA")
    def test_reset_optimizer_state_allows_subsequent_real_hdo_step_and_master_param(self) -> None:
        from megatron.core.optimizer import CPUAdam
        from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer
        from megatron.core.optimizer.optimizer import ChainedOptimizer
        from miles.backends.megatron_utils import optimizer_utils

        param = torch.nn.Parameter(torch.randn(8, dtype=torch.bfloat16, device="cuda"))
        hdo = HybridDeviceOptimizer(
            [{"params": [param]}],
            offload_fraction=1.0,
            cpu_optimizer_cls=CPUAdam,
            gpu_optimizer_cls=CPUAdam,
            param_update_in_fp32=True,
            lr=1e-2,
            weight_decay=0.0,
            betas=(0.9, 0.999),
            eps=1e-8,
            bias_correction=True,
            fused=True,
        )

        class _Member:
            is_stub_optimizer = False
            optimizer = hdo
            init_state_fn = None
            config = None

            def zero_grad(self, set_to_none: bool = True) -> None:
                hdo.zero_grad(set_to_none=set_to_none)

        chained = ChainedOptimizer.__new__(ChainedOptimizer)
        chained.chained_optimizers = [_Member()]
        chained.config = SimpleNamespace(offload_optimizer_states=False, fp16=False)

        # First step populates HDO cpu_copy_map_grad and state["master_param"].
        param.decoupled_grad = torch.ones(8, dtype=torch.float32, device="cuda")
        hdo.step()
        assert "master_param" in hdo.state[param]

        # Reset must clear cpu_copy_map_grad alongside child.zero_grad(set_to_none=True).
        optimizer_utils.reset_optimizer_state(
            chained, stream_optimizer_state_to_disk=False, chunked_optimizer_state_offload=False
        )
        assert not hdo.cpu_copy_map_grad
        assert not hdo.state

        # Second step after reset must still update weights and repopulate master_param.
        before = param.detach().clone()
        param.decoupled_grad = torch.ones(8, dtype=torch.float32, device="cuda")
        hdo.step()
        assert (param - before).abs().max().item() > 0.0
        assert "master_param" in hdo.state[param]
        assert "exp_avg" in hdo.state[param]
        assert "exp_avg_sq" in hdo.state[param]


class TestFullFTOptimStep:
    def _make_sub_opt(self, *, decoupled: bool = False):
        param = torch.nn.Parameter(torch.ones(2))
        return SimpleNamespace(
            is_stub_optimizer=False,
            param_groups=[
                {"lr": 0.0, "lr_mult": 2.0, "wd_mult": 0.5, "betas": (0.9, 0.99), "eps": 1e-8, "weight_decay": 0.0},
            ],
            config=SimpleNamespace(
                use_precision_aware_optimizer=decoupled,
                use_precision_aware_optimizer_no_fp8_or_ds_fp8=decoupled,
            ),
            get_parameters=lambda: [param],
        )

    def test_full_ft_optim_step_applies_adam_params_decoupled_clip_and_bumps_version(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        tinker_model = pytest.importorskip("miles.backends.megatron_utils.tinker_model")
        sub_opt = self._make_sub_opt(decoupled=True)
        events: list = []

        monkeypatch.setattr(tinker_model, "non_stub_optimizers", lambda _opt: [sub_opt])
        monkeypatch.setattr(tinker_model, "finalize_model_grads_with_empty_cache", lambda m: events.append("finalize"))
        monkeypatch.setattr(tinker_model, "_zero_grads", lambda m, o, disable_optimizer=False: events.append("zero"))
        monkeypatch.setattr(
            tinker_model.ModelCompanionWeightVersionUtils,
            "bump_weight_version",
            staticmethod(lambda m: events.append("bump")),
        )
        monkeypatch.setattr(
            tinker_model,
            "clip_grad_by_total_norm_fp32",
            lambda params, max_norm, total_norm, use_decoupled_grad: events.append(
                ("clip", max_norm, total_norm, use_decoupled_grad)
            ),
        )

        optimizer = SimpleNamespace(
            prepare_grads=lambda: False,
            get_grad_norm=lambda: torch.tensor(2.5),
            step_with_ready_grads=lambda: (events.append("step") or True),
        )
        args = SimpleNamespace(backend=SimpleNamespace(overlap_param_gather=False))
        adam = {"learning_rate": 1e-4, "beta1": 0.85, "beta2": 0.96, "eps": 1e-10, "weight_decay": 0.2, "grad_clip_norm": 1.0}

        stepped, metrics = tinker_model.full_ft_optim_step(
            args, [], optimizer, adam, has_accumulated_grads=True
        )
        assert stepped is True
        assert metrics == {
            "grad_norm": pytest.approx(2.5),
            "post_clip_grad_norm": pytest.approx(1.0),
            "grad_clipped": pytest.approx(1.0),
            "grad_clip_ratio": pytest.approx(0.4),
            "param_norm": pytest.approx(math.sqrt(2.0)),
        }
        assert json.dumps(metrics)
        g = sub_opt.param_groups[0]
        assert g["lr"] == pytest.approx(2e-4)
        assert g["weight_decay"] == pytest.approx(0.1)
        assert g["betas"] == (0.85, 0.96)
        assert g["eps"] == pytest.approx(1e-10)
        assert events == ["finalize", ("clip", 1.0, 2.5, True), "step", "bump", "zero"]

    @pytest.mark.parametrize("found_inf,grad_norm", [(True, 1.0), (False, math.nan), (False, math.inf)])
    def test_full_ft_optim_step_skips_nonfinite_with_json_safe_metrics(
        self, monkeypatch: pytest.MonkeyPatch, found_inf: bool, grad_norm: float
    ) -> None:
        tinker_model = pytest.importorskip("miles.backends.megatron_utils.tinker_model")
        sub_opt = self._make_sub_opt(decoupled=False)
        events: list = []

        monkeypatch.setattr(tinker_model, "non_stub_optimizers", lambda _opt: [sub_opt])
        monkeypatch.setattr(tinker_model, "finalize_model_grads_with_empty_cache", lambda m: events.append("finalize"))
        monkeypatch.setattr(tinker_model, "_zero_grads", lambda m, o, disable_optimizer=False: events.append("zero"))
        optimizer = SimpleNamespace(
            prepare_grads=lambda: found_inf,
            get_grad_norm=lambda: grad_norm,
            step_with_ready_grads=lambda: (_ for _ in ()).throw(AssertionError("must not step")),
        )
        args = SimpleNamespace(backend=SimpleNamespace(overlap_param_gather=False))
        adam = {"learning_rate": 1e-4, "beta1": 0.9, "beta2": 0.95, "eps": 1e-12, "weight_decay": 0.0, "grad_clip_norm": 0.0}

        stepped, metrics = tinker_model.full_ft_optim_step(
            args, [], optimizer, adam, has_accumulated_grads=False
        )
        assert stepped is False
        assert metrics == {"skipped_nonfinite": 1.0}
        assert json.dumps(metrics)
        assert events == ["zero"]


class TestValidateTinkerStateDir:
    def test_validation_matrix(self, tmp_path: Path) -> None:
        tinker_actor = pytest.importorskip("miles.backends.megatron_utils.tinker_actor")
        validate = tinker_actor._validate_tinker_state_dir

        # Missing manifest
        err, manifest = validate(str(tmp_path), {"base_model": "m"})
        assert "missing manifest.json" in err and manifest is None

        # Invalid JSON
        (tmp_path / "manifest.json").write_text("{bad")
        err, _ = validate(str(tmp_path), {})
        assert "unreadable manifest.json" in err

        # Unsupported format
        (tmp_path / "manifest.json").write_text(json.dumps({"format": "wrong", "version": 1}))
        err, _ = validate(str(tmp_path), {})
        assert "unsupported format" in err

        # Unsupported version
        (tmp_path / "manifest.json").write_text(json.dumps({"format": "miles_full_ft_torch_dist", "version": 99}))
        err, _ = validate(str(tmp_path), {})
        assert "unsupported manifest version" in err

        # Missing torch_dist dir
        (tmp_path / "manifest.json").write_text(
            json.dumps({"format": "miles_full_ft_torch_dist", "version": 1, "metadata": {"base_model": "m"}})
        )
        err, _ = validate(str(tmp_path), {"base_model": "m"})
        assert "missing torch_dist" in err

        # Metadata mismatch
        (tmp_path / "torch_dist").mkdir()
        err, _ = validate(str(tmp_path), {"base_model": "other"})
        assert "metadata mismatch" in err

        # Valid
        err, manifest = validate(str(tmp_path), {"base_model": "m", "optional_none": None})
        assert err is None and manifest["format"] == "miles_full_ft_torch_dist"


def test_trainer_config_preserves_tinker_training_mode_without_gateway_fields() -> None:
    from miles.utils.args.runtime import AllConfig, OrchestratorConfig, TrainerConfig

    for cfg_cls in (AllConfig, OrchestratorConfig, TrainerConfig):
        assert "tinker_training_mode" in cfg_cls.model_fields

    gateway_only = {
        "tinker_server_host",
        "tinker_server_port",
        "tinker_base_model",
        "tinker_checkpoint_root",
        "tinker_public_url",
        "tinker_sampler_drain_timeout_s",
        "tinker_lora_groups",
    }
    assert gateway_only.issubset(AllConfig.model_fields)
    assert gateway_only.isdisjoint(TrainerConfig.model_fields)
    assert gateway_only.isdisjoint(OrchestratorConfig.model_fields)


def test_megatron_args_namespace_allows_checkpoint_save_fields_only_under_mutable() -> None:
    from miles.backends.megatron_utils.megatron_config import MegatronArgsNamespace

    ns = MegatronArgsNamespace(save=None, no_save_optim=True, no_save_rng=False, async_save=True)
    with pytest.raises(AttributeError, match="immutable"):
        ns.save = "/tmp/ckpt"

    with ns.mutable():
        ns.save = "/tmp/ckpt"
        ns.no_save_optim = False
        ns.no_save_rng = True
        ns.async_save = False

    assert ns.save == "/tmp/ckpt"
    assert ns.no_save_optim is False
    assert ns.no_save_rng is True
    assert ns.async_save is False


def test_ensure_hdo_state_initialized_on_cpu() -> None:
    from types import SimpleNamespace
    import torch
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer
    from miles.backends.megatron_utils.optimizer_utils import ensure_hdo_state_initialized_on_cpu

    p_shard = torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16))
    master_cpu = torch.zeros(8, dtype=torch.float32)

    class _FakeHDO(HybridDeviceOptimizer):
        def __init__(self):
            self.state = {}
            self.param_groups = [{"params": [p_shard]}]
            self.cpu_optimizers = [SimpleNamespace(param_groups=[{"params": [master_cpu]}])]
            self.gpu_optimizer = None
            self.inner_param_to_orig_param = {master_cpu: p_shard}

    inner = _FakeHDO()
    sub_opt = SimpleNamespace(optimizer=inner, is_stub_optimizer=False)
    chained = SimpleNamespace(chained_optimizers=[sub_opt])

    initialized = ensure_hdo_state_initialized_on_cpu(chained)

    assert initialized == [inner]
    assert p_shard in inner.state
    assert inner.state[p_shard]["exp_avg"].device.type == "cpu"
    assert inner.state[p_shard]["exp_avg"].shape == (8,)
    assert inner.state[p_shard]["exp_avg_sq"].device.type == "cpu"
    assert inner.state[p_shard]["master_param"] is master_cpu
    assert "step" not in inner.state[p_shard]


def test_merge_unexported_base_shards_pure_and_mixed(tmp_path: Path) -> None:
    safetensors_torch = pytest.importorskip("safetensors.torch")
    from miles.backends.megatron_utils.tinker_actor import _merge_unexported_base_shards

    base_dir = tmp_path / "base_hf"
    staging_dir = tmp_path / "staging"
    base_dir.mkdir()
    staging_dir.mkdir()

    # Pure frozen shard (e.g., Qwen4 PLE / visual) + mixed shard (one exported weight + one frozen weight)
    safetensors_torch.save_file({"ple.weight": torch.ones(4)}, base_dir / "model-00001.safetensors")
    safetensors_torch.save_file(
        {"model.w": torch.zeros(4), "visual.w": torch.full((4,), 2.0)}, base_dir / "model-00002.safetensors"
    )
    (base_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 48},
                "weight_map": {
                    "ple.weight": "model-00001.safetensors",
                    "model.w": "model-00002.safetensors",
                    "visual.w": "model-00002.safetensors",
                },
            }
        )
    )

    # Megatron export only wrote trained "model.w" into staging_dir/model-00001.safetensors (colliding name!)
    safetensors_torch.save_file({"model.w": torch.full((4,), 7.0)}, staging_dir / "model-00001.safetensors")
    (staging_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 16}, "weight_map": {"model.w": "model-00001.safetensors"}})
    )

    _merge_unexported_base_shards(staging_dir, str(base_dir))

    merged_index = json.loads((staging_dir / "model.safetensors.index.json").read_text())
    wmap = merged_index["weight_map"]
    assert set(wmap) == {"model.w", "ple.weight", "visual.w"}
    assert wmap["model.w"] == "model-00001.safetensors"
    assert wmap["ple.weight"] == "base-model-00001.safetensors"
    assert wmap["visual.w"] == "model-base-extra-00001.safetensors"
    assert torch.equal(safetensors_torch.load_file(staging_dir / wmap["model.w"])["model.w"], torch.full((4,), 7.0))
    assert torch.equal(safetensors_torch.load_file(staging_dir / wmap["ple.weight"])["ple.weight"], torch.ones(4))
    assert torch.equal(
        safetensors_torch.load_file(staging_dir / wmap["visual.w"])["visual.w"], torch.full((4,), 2.0)
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="HybridDeviceOptimizer requires CUDA")
def test_hdo_pre_step_adam_g2v_ratio_and_never_stepped_state_init() -> None:
    """Verify real CUDA HybridDeviceOptimizer fixes:
    1. ensure_hdo_state_initialized_on_cpu populates zeroed states + exact master_param before step 0
       so never-stepped save_tinker_state has master_param and zeroed moments (no KeyError).
    2. compute_pre_step_adam_g2v_ratio resolves gradients via inner_param_to_orig_param and returns
       a finite positive float (instead of None) on CPU-offloaded HDO parameters.
    3. set_diagnostic_step restores exact cadence across checkpoint resume.
    """
    from megatron.core.optimizer import CPUAdam
    from megatron.core.optimizer.cpu_offloading.hybrid_optimizer import HybridDeviceOptimizer
    from megatron.core.optimizer.optimizer import ChainedOptimizer
    from miles.backends.megatron_utils.optim_diagnostics import (
        compute_pre_step_adam_g2v_ratio,
        next_diagnostic_step,
        set_diagnostic_step,
    )
    from miles.backends.megatron_utils.optimizer_utils import ensure_hdo_state_initialized_on_cpu

    param = torch.nn.Parameter(torch.randn(16, dtype=torch.bfloat16, device="cuda"))
    hdo = HybridDeviceOptimizer(
        [{"params": [param]}],
        offload_fraction=1.0,
        cpu_optimizer_cls=CPUAdam,
        gpu_optimizer_cls=CPUAdam,
        param_update_in_fp32=True,
        lr=1e-2,
        weight_decay=0.0,
        betas=(0.9, 0.999),
        eps=1e-8,
        bias_correction=True,
        fused=True,
    )

    sub_opt = SimpleNamespace(
        is_stub_optimizer=False,
        optimizer=hdo,
        config=SimpleNamespace(
            exp_avg_dtype=torch.float32,
            exp_avg_sq_dtype=torch.float32,
            use_precision_aware_optimizer_no_fp8_or_ds_fp8=True,
            store_param_remainders=False,
            bf16=True,
            main_params_dtype=torch.float32,
        ),
        use_decoupled_grad=True,
        grad_stats_parallel_group=None,
    )
    chained = ChainedOptimizer.__new__(ChainedOptimizer)
    chained.chained_optimizers = [sub_opt]

    # 1. Never-stepped HDO state init must populate master_param & zero moments on CPU without KeyError.
    assert len(hdo.state) == 0
    ensure_hdo_state_initialized_on_cpu(chained)
    assert param in hdo.state
    assert "master_param" in hdo.state[param]
    assert hdo.state[param]["master_param"].device.type == "cpu"
    assert torch.count_nonzero(hdo.state[param]["exp_avg"]) == 0
    assert torch.count_nonzero(hdo.state[param]["exp_avg_sq"]) == 0

    # 2. Take one real HDO step so child CPUAdam has prev_step=1 & exp_avg_sq > 0;
    #    then set new decoupled_grad on GPU param WITHOUT calling step() and check pre-step g2v ratio.
    hdo.state.clear()
    param.decoupled_grad = torch.full((16,), 0.5, dtype=torch.float32, device="cuda")
    hdo.step()

    param.decoupled_grad = torch.full((16,), 1.0, dtype=torch.float32, device="cuda")
    # Ensure child CPU param has no stale grad copied yet (true pre-step condition)
    for child in hdo.sub_optimizers:
        child.zero_grad(set_to_none=True)
    g2v = compute_pre_step_adam_g2v_ratio([sub_opt])
    assert g2v is not None and g2v > 0.0, f"Expected finite positive g2v under HDO, got {g2v!r}"
    # With v_hat_{t-1} = 0.5^2 = 0.25 -> sqrt(v_hat) = 0.5, g_t = 1.0 -> g/sqrt(v_hat) ≈ 2.0
    assert abs(g2v - 2.0) < 0.05, f"Expected g2v ≈ 2.0, got {g2v}"

    # 3. set_diagnostic_step restores exact 10-step cadence across checkpoint resume
    set_diagnostic_step(chained, 9)
    assert next_diagnostic_step(chained) == 10

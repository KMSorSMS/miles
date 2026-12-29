"""Fast unit tests for independently opt-in MIS/TIS/ICEPOP guardrails, modular gateway determinism, and audit reports."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pytest
import torch
from tinker.proto import tinker_public_pb2 as public_pb

from miles.backends.training_utils import parallel as training_parallel
from miles.backends.training_utils.loss.hub import tinker_losses
from miles.tinker.arguments import configure_tinker_args, validate_tinker_args
from miles.tinker.core.input_validation import validate_batch_payload
from miles.tinker.core.types import CommandOp, GatewayConfig, UserInputError
from miles.tinker.runtime import SERVER_FINGERPRINT_FILENAME, _unpack_train_outputs, write_tinker_audit_report
from miles.tinker.server.encoding import render_result
from miles.tinker.server.proto_codec import encode_forward_backward_output


def _single_rank_parallel_state():
    rank_info = SimpleNamespace(rank=0, size=1, group=None)
    return SimpleNamespace(cp=rank_info, tp=rank_info, dp=rank_info)


def _make_rl_batch(
    *,
    rollout_log_probs: list[list[float]],
    advantages: list[list[float]],
    loss_fn_config: dict | None = None,
    loss_masks: list[list[int]] | None = None,
) -> tuple[SimpleNamespace, dict, list[torch.Tensor]]:
    num_datums = len(rollout_log_probs)
    response_lengths = [len(r) for r in rollout_log_probs]
    if loss_masks is None:
        loss_masks = [[1] * n for n in response_lengths]
    args = SimpleNamespace(qkv_format="thd", log_probs_backend="fused_lm_head")
    batch = {
        "sample_indices": list(range(num_datums)),
        "total_lengths": [n + 1 for n in response_lengths],
        "response_lengths": response_lengths,
        "loss_masks": loss_masks,
        "rollout_log_probs": [torch.tensor(r, dtype=torch.float32) for r in rollout_log_probs],
        "advantages": advantages,
        "loss_fn_config": loss_fn_config or {},
    }
    return args, batch, [torch.zeros(n, dtype=torch.float32, requires_grad=True) for n in response_lengths]


def _set_single_rank_parallel(monkeypatch) -> None:
    state = _single_rank_parallel_state()
    monkeypatch.setattr(training_parallel, "_parallel_state", state)
    monkeypatch.setattr(tinker_losses, "get_parallel_state", lambda: state)


class TestTinkerLossMISTIS:
    def test_geo_seq_mis_masks_toxic_sequence_and_ignores_prompt_tokens(self, monkeypatch) -> None:
        _set_single_rank_parallel(monkeypatch)

        # Datum 0: 2 prompt tokens (adv=0, rollout_lp=0) + 2 action tokens with tiny delta (+0.02) -> geo ratio ~1.02 (KEEP)
        # Datum 1: 2 prompt tokens (adv=0, rollout_lp=0) + 2 action tokens with huge delta (+0.50) -> geo ratio ~1.65 (MASK)
        # Datum 2: 2 prompt tokens (adv=0, rollout_lp=0) + 2 action tokens with low delta (-0.50) -> geo ratio ~0.61 (MASK)
        t_lps = [
            torch.tensor([-4.0, -3.5, -1.00, -1.00], dtype=torch.float32, requires_grad=True),
            torch.tensor([-4.0, -3.5, -0.50, -0.50], dtype=torch.float32, requires_grad=True),
            torch.tensor([-4.0, -3.5, -1.50, -1.50], dtype=torch.float32, requires_grad=True),
        ]
        monkeypatch.setattr(tinker_losses, "_target_logprobs_and_entropy", lambda args, batch, logits: (t_lps, None))

        args, batch, _ = _make_rl_batch(
            rollout_log_probs=[
                [0.0, 0.0, -1.02, -1.02],
                [0.0, 0.0, -1.00, -1.00],
                [0.0, 0.0, -1.00, -1.00],
            ],
            advantages=[
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 0.0, -1.0, -1.0],
            ],
            loss_fn_config={"mis_seq_low": 0.90, "mis_seq_high": 1.10},
        )
        dummy_logits = torch.zeros((1, 1, 1), dtype=torch.float32)
        loss, out = tinker_losses.importance_sampling_loss_function(args, batch, dummy_logits, lambda x: x)
        loss.backward()

        # Datum 0 kept, Datum 1 & 2 zeroed cleanly (both loss and gradients!)
        expected_d0 = -(math.exp(0.02) * 1.0 + math.exp(0.02) * 1.0)
        assert out["per_datum"][0]["loss"].item() == pytest.approx(expected_d0, rel=1e-5)
        assert out["per_datum"][1]["loss"].item() == pytest.approx(0.0, abs=1e-7)
        assert out["per_datum"][2]["loss"].item() == pytest.approx(0.0, abs=1e-7)
        assert t_lps[0].grad[2:].abs().sum().item() > 0.0
        assert t_lps[1].grad.abs().sum().item() == 0.0
        assert t_lps[2].grad.abs().sum().item() == 0.0

        # Telemetry counts: 3 active seqs, 2 masked; 6 active tokens, 4 masked
        assert [d["mis_seq_active"] for d in out["per_datum"]] == [1.0, 1.0, 1.0]
        assert [d["mis_seq_masked"] for d in out["per_datum"]] == [0.0, 1.0, 1.0]
        assert [d["mis_token_active"] for d in out["per_datum"]] == [2.0, 2.0, 2.0]
        assert [d["mis_token_masked"] for d in out["per_datum"]] == [0.0, 2.0, 2.0]

    def test_mis_veto_ratio_masks_sequence_even_when_mean_cancels_out(self, monkeypatch) -> None:
        _set_single_rank_parallel(monkeypatch)

        # Positive +3.0 and negative -3.0 cancel to mean delta = 0.0 (seq_geo_ratio = 1.0!),
        # but single token ratio exp(3.0) ~= 20.1 exceeds mis_veto_ratio = 10.0 -> whole sequence vetoed!
        t_lps = [torch.tensor([0.0, -3.0], dtype=torch.float32, requires_grad=True)]
        monkeypatch.setattr(tinker_losses, "_target_logprobs_and_entropy", lambda args, batch, logits: (t_lps, None))

        args, batch, _ = _make_rl_batch(
            rollout_log_probs=[[-3.0, 0.0]],
            advantages=[[1.0, 1.0]],
            loss_fn_config={"mis_seq_low": 0.9, "mis_seq_high": 1.1, "mis_veto_ratio": 10.0},
        )
        loss, out = tinker_losses.ppo_loss_function(args, batch, torch.zeros((1, 1, 1)), lambda x: x)
        loss.backward()

        assert loss.item() == pytest.approx(0.0, abs=1e-7)
        assert t_lps[0].grad.abs().sum().item() == 0.0
        assert out["per_datum"][0]["mis_seq_masked"] == 1.0
        assert out["per_datum"][0]["mis_token_masked"] == 2.0

    def test_token_icepop_masks_only_out_of_band_tokens(self, monkeypatch) -> None:
        _set_single_rank_parallel(monkeypatch)

        # Token 0: ratio = exp(0.0) = 1.0 (KEEP); Token 1: ratio = exp(2.0) ~= 7.39 (MASK)
        t_lps = [torch.tensor([-1.0, 1.0], dtype=torch.float32, requires_grad=True)]
        monkeypatch.setattr(tinker_losses, "_target_logprobs_and_entropy", lambda args, batch, logits: (t_lps, None))

        args, batch, _ = _make_rl_batch(
            rollout_log_probs=[[-1.0, -1.0]],
            advantages=[[1.0, 1.0]],
            loss_fn_config={"mis_token_low": 0.5, "mis_token_high": 2.0},
        )
        loss, out = tinker_losses.cispo_loss_function(args, batch, torch.zeros((1, 1, 1)), lambda x: x)
        loss.backward()

        assert t_lps[0].grad[0].item() != 0.0
        assert t_lps[0].grad[1].item() == 0.0
        assert out["per_datum"][0]["mis_seq_masked"] == 0.0
        assert out["per_datum"][0]["mis_token_active"] == 2.0
        assert out["per_datum"][0]["mis_token_masked"] == 1.0

    def test_tis_clip_clamps_importance_sampling_ratio(self, monkeypatch) -> None:
        _set_single_rank_parallel(monkeypatch)

        # Unclamped ratio = exp(3.0) ~= 20.085, clamped to tis_clip_high = 2.0
        t_lps = [torch.tensor([0.0], dtype=torch.float32, requires_grad=True)]
        monkeypatch.setattr(tinker_losses, "_target_logprobs_and_entropy", lambda args, batch, logits: (t_lps, None))

        args, batch, _ = _make_rl_batch(
            rollout_log_probs=[[-3.0]],
            advantages=[[1.5]],
            loss_fn_config={"tis_clip_low": 0.0, "tis_clip_high": 2.0},
        )
        loss, out = tinker_losses.importance_sampling_loss_function(args, batch, torch.zeros((1, 1, 1)), lambda x: x)
        assert loss.item() == pytest.approx(-3.0, rel=1e-5)
        assert "mis_seq_masked" not in out["per_datum"][0]

    def test_default_loss_without_mis_omits_mis_telemetry(self, monkeypatch) -> None:
        _set_single_rank_parallel(monkeypatch)
        t_lps = [torch.tensor([-1.0], dtype=torch.float32, requires_grad=True)]
        monkeypatch.setattr(tinker_losses, "_target_logprobs_and_entropy", lambda args, batch, logits: (t_lps, None))

        args, batch, _ = _make_rl_batch(rollout_log_probs=[[-1.0]], advantages=[[1.0]])
        _, out = tinker_losses.dro_loss_function(args, batch, torch.zeros((1, 1, 1)), lambda x: x)
        assert "mis_seq_active" not in out["per_datum"][0]


class TestMISWireTelemetryAndValidation:
    def test_unpack_and_render_json_and_proto_mis_metrics(self) -> None:
        worker_results = [
            {
                "per_datum": [
                    {
                        "sample_index": 0,
                        "loss": torch.tensor(1.0),
                        "logprobs": torch.tensor([-0.5, -0.5]),
                        "mis_seq_active": 1.0,
                        "mis_seq_masked": 0.0,
                        "mis_token_active": 4.0,
                        "mis_token_masked": 1.0,
                    },
                    {
                        "sample_index": 1,
                        "loss": torch.tensor(0.0),
                        "logprobs": torch.tensor([-0.2, -0.2]),
                        "mis_seq_active": 1.0,
                        "mis_seq_masked": 1.0,
                        "mis_token_active": 4.0,
                        "mis_token_masked": 4.0,
                    },
                ]
            }
        ]
        outputs = _unpack_train_outputs(worker_results, num_datums=2)
        result = {"op": "forward_backward", "outputs": outputs}

        rendered = render_result(result)
        assert rendered["metrics"]["mis_seq_masked_frac:mean"] == pytest.approx(0.5)
        assert rendered["metrics"]["mis_token_masked_frac:mean"] == pytest.approx(5.0 / 8.0)

        proto = public_pb.ForwardBackwardOutput()
        proto.ParseFromString(encode_forward_backward_output(result))
        assert proto.metrics["mis_seq_masked_frac:mean"] == pytest.approx(0.5)
        assert proto.metrics["mis_token_masked_frac:mean"] == pytest.approx(5.0 / 8.0)

    @pytest.mark.parametrize(
        "loss_fn,cfg,match",
        [
            ("cross_entropy", {"mis_seq_high": 1.1}, "does not support MIS/TIS"),
            ("ppo", {"tis_clip_high": 2.0}, "does not support TIS"),
            ("importance_sampling", {"mis_seq_low": 0.0}, "must be > 0"),
            ("importance_sampling", {"mis_veto_ratio": 1.0}, "must be > 1.0"),
            ("importance_sampling", {"mis_seq_low": 1.2, "mis_seq_high": 1.1}, "must be <="),
            ("importance_sampling", {"mis_token_low": -0.1}, "must be >= 0"),
            ("importance_sampling", {"tis_clip_high": float("inf")}, "finite number"),
        ],
    )
    def test_invalid_mis_tis_config_rejected(self, loss_fn: str, cfg: dict, match: str) -> None:
        gw_cfg = GatewayConfig(
            base_model="test/model",
            n_slots=2,
            checkpoint_root="/tmp",
            vocab_size=100,
            exports_tinker_names=False,
        )
        datum = {
            "tokens": [1, 2, 3],
            "target_tokens": [2, 3],
            "target_len": 2,
            **({"weights": [1.0, 1.0]} if loss_fn == "cross_entropy" else {"sampling_logprobs": [-1.0, -1.0], "advantages": [1.0, 1.0]}),
        }
        payload = {"datums": [datum], "loss_fn": loss_fn, "loss_fn_config": cfg}
        with pytest.raises(UserInputError, match=match):
            validate_batch_payload(CommandOp.FORWARD_BACKWARD, payload, gw_cfg)


class TestIndependentModularDeterminismAndAudit:
    def test_gateway_deterministic_is_independent_of_sglang_and_megatron(self, monkeypatch, tmp_path) -> None:
        monkeypatch.setattr("sys.argv", ["serve_tinker.py"])
        args = SimpleNamespace(
            train_backend="megatron",
            tinker_training_mode="lora",
            tinker_deterministic=False,
            tinker_gateway_deterministic=True,
            tinker_save_audit_report=True,
            tinker_checkpoint_root=str(tmp_path),
            dynamic_global_batch_steps=1,
            exclude_modules=None,
            target_modules=None,
            save=None,
            save_hf=None,
            deterministic_mode=False,
            sglang_enable_deterministic_inference=False,
            raw_megatron=SimpleNamespace(base_args={"attention_dropout": 0.1, "hidden_dropout": 0.1}),
        )
        configure_tinker_args(args)
        validate_tinker_args(args)
        assert args.tinker_gateway_deterministic is True
        assert args.deterministic_mode is False
        assert args.sglang_enable_deterministic_inference is False

    def test_write_tinker_audit_report_writes_valid_json(self, tmp_path) -> None:
        args = SimpleNamespace(
            tinker_training_mode="full_ft",
            tinker_deterministic=False,
            tinker_gateway_deterministic=True,
            tinker_save_audit_report=True,
            debug_deterministic_collective=False,
            seed=42,
            rollout_num_gpus_per_engine=2,
            env_report="",
            raw_megatron=SimpleNamespace(
                base_args={
                    "deterministic_mode": False,
                    "tensor_model_parallel_size": 2,
                    "pipeline_model_parallel_size": 1,
                    "context_parallel_size": 1,
                }
            ),
            sglang=SimpleNamespace(common_value=lambda key: False),
        )
        out_path = write_tinker_audit_report(
            args,
            checkpoint_root=str(tmp_path),
            dp_size=2,
            base_model="Qwen/Qwen3-1.7B",
            base_model_fingerprint_value="abc123",
        )
        assert out_path == tmp_path / SERVER_FINGERPRINT_FILENAME
        data = json.loads(out_path.read_text(encoding="utf-8"))
        assert data["schema_version"] == 1
        assert data["tinker"]["training_mode"] == "full_ft"
        assert data["tinker"]["tinker_gateway_deterministic"] is True
        assert data["tinker"]["tinker_deterministic"] is False
        assert data["tinker"]["topology"] == {
            "dp_size": 2,
            "tp_size": 2,
            "pp_size": 1,
            "cp_size": 1,
            "sglang_tp_size": 2,
        }
        assert "env_report" in data and "key_versions" in data["env_report"]


class TestExtremeOutlierAutogradSafety:
    @pytest.mark.parametrize(
        ("loss_fn_name", "cfg"),
        [
            ("importance_sampling", {"mis_veto_ratio": 100.0}),
            ("importance_sampling", {"mis_seq_low": 0.5, "mis_seq_high": 2.0}),
            ("importance_sampling", {"mis_token_low": 0.5, "mis_token_high": 2.0}),
            ("importance_sampling", {"tis_clip_low": 0.0, "tis_clip_high": 2.0}),
            ("ppo", {"mis_veto_ratio": 100.0}),
            ("ppo", {"clip_low_threshold": 0.8, "clip_high_threshold": 1.2}),
            ("cispo", {"mis_veto_ratio": 100.0}),
            ("dro", {"beta": 0.05, "mis_veto_ratio": 100.0}),
        ],
    )
    def test_exp_overflow_outlier_never_produces_nan_loss_or_grad(
        self, monkeypatch, loss_fn_name: str, cfg: dict
    ) -> None:
        _set_single_rank_parallel(monkeypatch)
        # Token 1 has delta = -0.1 - (-100.0) = +99.9 -> exp(99.9) == +inf in float32.
        t_lps = [
            torch.tensor([-1.0, -0.1, -1.0], dtype=torch.float32, requires_grad=True),
            torch.tensor([-1.0, -1.0, -1.0], dtype=torch.float32, requires_grad=True),
        ]
        monkeypatch.setattr(tinker_losses, "_target_logprobs_and_entropy", lambda args, batch, logits: (t_lps, None))
        args, batch, _ = _make_rl_batch(
            rollout_log_probs=[[-1.0, -100.0, -1.0], [-1.0, -1.0, -1.0]],
            advantages=[[0.0, 1.0, 1.0], [0.0, -1.0, -1.0]],
            loss_fn_config=cfg,
        )
        loss_fn = tinker_losses.TINKER_LOSS_FUNCTIONS[loss_fn_name]
        loss, _ = loss_fn(args, batch, torch.zeros(1, 1, 1), lambda x: x.sum())
        assert math.isfinite(float(loss.item()))
        loss.backward()
        for t in t_lps:
            assert t.grad is not None and bool(torch.isfinite(t.grad).all().item())

    def test_100_percent_masked_batch_emits_exact_zero_loss_and_grad(self, monkeypatch) -> None:
        _set_single_rank_parallel(monkeypatch)
        t_lps = [torch.tensor([-0.1, -0.1], dtype=torch.float32, requires_grad=True)]
        monkeypatch.setattr(tinker_losses, "_target_logprobs_and_entropy", lambda args, batch, logits: (t_lps, None))
        args, batch, _ = _make_rl_batch(
            rollout_log_probs=[[-100.0, -100.0]],
            advantages=[[1.0, 1.0]],
            loss_fn_config={"mis_veto_ratio": 10.0},
        )
        loss, out = tinker_losses.importance_sampling_loss_function(args, batch, torch.zeros(1, 1, 1), lambda x: x.sum())
        assert float(loss.item()) == 0.0
        loss.backward()
        assert t_lps[0].grad is not None and torch.equal(t_lps[0].grad, torch.zeros_like(t_lps[0]))
        assert out["per_datum"][0]["mis_seq_masked"] == 1.0

    def test_log_space_ppo_and_tis_match_naive_forward_and_backward(self, monkeypatch) -> None:
        _set_single_rank_parallel(monkeypatch)
        # Covers all 4 PPO quadrants: (adv>0, adv<0) x (ratio<0.8, in-bounds, ratio>1.2)
        base_t = torch.tensor([-1.5, -1.0, -0.5, -1.5, -1.0, -0.5], dtype=torch.float32)
        samp = torch.tensor([-1.0, -1.0, -1.0, -1.0, -1.0, -1.0], dtype=torch.float32)
        adv = torch.tensor([1.0, 1.0, 1.0, -1.0, -1.0, -1.0], dtype=torch.float32)

        # PPO check
        t_new = base_t.clone().requires_grad_(True)
        monkeypatch.setattr(tinker_losses, "_target_logprobs_and_entropy", lambda args, batch, logits: ([t_new], None))
        args, batch, _ = _make_rl_batch(
            rollout_log_probs=[samp.tolist()],
            advantages=[adv.tolist()],
            loss_fn_config={"clip_low_threshold": 0.8, "clip_high_threshold": 1.2},
        )
        loss_new, _ = tinker_losses.ppo_loss_function(args, batch, torch.zeros(1, 1, 1), lambda x: x.sum())
        loss_new.backward()

        t_ref = base_t.clone().requires_grad_(True)
        r_ref = torch.exp(t_ref - samp)
        loss_ref = -torch.minimum(r_ref * adv, torch.clamp(r_ref, 0.8, 1.2) * adv).sum()
        loss_ref.backward()
        assert torch.allclose(loss_new, loss_ref, atol=1e-6)
        assert t_new.grad is not None and t_ref.grad is not None
        assert torch.allclose(t_new.grad, t_ref.grad, atol=1e-6)

        # TIS check
        t_tis = base_t.clone().requires_grad_(True)
        monkeypatch.setattr(tinker_losses, "_target_logprobs_and_entropy", lambda args, batch, logits: ([t_tis], None))
        args, batch, _ = _make_rl_batch(
            rollout_log_probs=[samp.tolist()],
            advantages=[adv.tolist()],
            loss_fn_config={"tis_clip_low": 0.7, "tis_clip_high": 1.3},
        )
        loss_tis, _ = tinker_losses.importance_sampling_loss_function(
            args, batch, torch.zeros(1, 1, 1), lambda x: x.sum()
        )
        loss_tis.backward()

        t_tis_ref = base_t.clone().requires_grad_(True)
        loss_tis_ref = -(torch.clamp(torch.exp(t_tis_ref - samp), 0.7, 1.3) * adv).sum()
        loss_tis_ref.backward()
        assert torch.allclose(loss_tis, loss_tis_ref, atol=1e-6)
        assert t_tis.grad is not None and t_tis_ref.grad is not None
        assert torch.allclose(t_tis.grad, t_tis_ref.grad, atol=1e-6)

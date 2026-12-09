"""Unit tests for Phase 2/3 RL & reproducibility metrics telemetry in Miles.

Covers:
- Exact full-vocab Shannon entropy, z_loss, and logit_max_abs in ``tinker_losses.py``
  (TP=1, simulated TP=2, chunking, vocab padding, fused_lm_head skip, determinism/RNG).
- Forwarding in ``runtime._unpack_train_outputs`` and JSON/Protobuf encoding in
  ``encoding.py`` / ``proto_codec.py`` (backward compat + ``tinker==0.36.0`` roundtrip).
- Full-FT and Multi-LoRA optimizer diagnostics in ``optim_diagnostics.py``,
  ``tinker_model.full_ft_optim_step``, and ``SlotOptimizer.clip_and_step``.
"""

from __future__ import annotations

import base64
import importlib
import importlib.util
import json
import math
import sys
import types
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils import optim_diagnostics
from miles.tinker.server.encoding import render_result
from miles.tinker.server.proto_codec import encode_forward_backward_output


def _install_optional_stubs() -> None:
    """Install minimal module stubs only when heavyweight optional deps are absent.

    In full CI/GPU environments where megatron/sglang/omegaconf/pybase64 are installed,
    this is a no-op and all tests execute directly against real packages.
    """
    if importlib.util.find_spec("sglang") is None or importlib.util.find_spec("omegaconf") is None:
        if "miles.utils.dp_schedule" not in sys.modules:
            dp_mod = types.ModuleType("miles.utils.dp_schedule")
            dp_mod.TrainParallelConfig = object
            sys.modules["miles.utils.dp_schedule"] = dp_mod
        if "miles.ray.rollout.train_data_conversion" not in sys.modules:
            tdc_mod = types.ModuleType("miles.ray.rollout.train_data_conversion")
            tdc_mod.ROLLOUT_DATA_VALUE_SPEC = object()
            sys.modules["miles.ray.rollout.train_data_conversion"] = tdc_mod
    if importlib.util.find_spec("pybase64") is None:
        sys.modules.setdefault("pybase64", base64)
    if importlib.util.find_spec("ray") is None:
        ray_mod = types.ModuleType("ray")
        ray_mod.ObjectRef = object  # type: ignore[attr-defined]
        sys.modules.setdefault("ray", ray_mod)
    if importlib.util.find_spec("megatron") is None:
        _stub_megatron_packages()


def _stub_megatron_packages() -> None:
    pkg_names = [
        "megatron",
        "megatron.core",
        "megatron.core.distributed",
        "megatron.core.distributed.finalize_model_grads",
        "megatron.core.optimizer",
        "megatron.core.optimizer.clip_grads",
        "megatron.core.optimizer.layer_wise_optimizer",
        "megatron.core.optimizer.optimizer",
        "megatron.core.optimizer.optimizer_config",
        "megatron.core.process_groups_config",
        "megatron.core.utils",
    ]
    for name in pkg_names:
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = []  # type: ignore[attr-defined]
            sys.modules[name] = mod

    sys.modules["megatron.core.distributed"].DistributedDataParallel = object
    sys.modules["megatron.core.distributed.finalize_model_grads"].reset_model_temporary_tensors = lambda *a, **k: None
    sys.modules["megatron.core.optimizer"].get_megatron_optimizer = lambda *a, **k: None
    sys.modules["megatron.core.optimizer.clip_grads"].clip_grad_by_total_norm_fp32 = lambda *a, **k: None
    sys.modules["megatron.core.optimizer.clip_grads"].get_grad_norm_fp32 = lambda *a, **k: 0.0
    sys.modules["megatron.core.optimizer.layer_wise_optimizer"].LayerWiseDistributedOptimizer = object
    sys.modules["megatron.core.optimizer.optimizer"].MegatronOptimizer = object
    sys.modules["megatron.core.optimizer.optimizer_config"].OptimizerConfig = object
    sys.modules["megatron.core.process_groups_config"].ProcessGroupCollection = object
    sys.modules["megatron.core.utils"].get_model_config = lambda *a, **k: None

    # Stub heavyweight megatron_utils modules imported by tinker_model.py when megatron is absent
    stub_miles = {
        "miles.backends.megatron_utils.lora.bridge_adapter_slots": {"BridgeAdapterSlots": object},
        "miles.backends.megatron_utils.model": {
            "_zero_grads": lambda *a, **k: None,
            "finalize_model_grads_with_empty_cache": lambda *a, **k: None,
            "run_forward_backward_pass": lambda *a, **k: [],
            "setup_train_iteration_config": lambda *a, **k: SimpleNamespace(),
        },
        "miles.backends.megatron_utils.optimizer_utils": {"non_stub_optimizers": lambda opt: [opt]},
        "miles.backends.training_utils.data.rollout": {"get_data_iterator": lambda *a, **k: ([], [1])},
        "miles.backends.training_utils.model_companion": {
            "ModelCompanionWeightVersionUtils": SimpleNamespace(bump_weight_version=staticmethod(lambda m: None))
        },
        "miles.utils.args.runtime": {"TrainerConfig": object},
        "miles.utils.dumper_utils": {"DumperMegatronUtil": object, "DumperPhase": SimpleNamespace(FWD_BWD="fwd_bwd")},
    }
    for name, attrs in stub_miles.items():
        if name not in sys.modules:
            mod = types.ModuleType(name)
            for attr, val in attrs.items():
                setattr(mod, attr, val)
            sys.modules[name] = mod


_install_optional_stubs()

from miles.backends.training_utils.loss.hub import tinker_losses  # noqa: E402
from miles.backends.training_utils.parallel import GroupInfo, ParallelState, set_parallel_state  # noqa: E402
from miles.tinker import runtime as tinker_runtime  # noqa: E402


def _set_trivial_parallel_state(*, tp_rank: int = 0, tp_size: int = 1, tp_group=None) -> None:
    trivial = GroupInfo(rank=0, size=1, group=None)
    set_parallel_state(
        ParallelState(
            intra_dp=trivial,
            intra_dp_cp=trivial,
            cp=trivial,
            tp=GroupInfo(rank=tp_rank, size=tp_size, group=tp_group),
            pp=trivial,
            ep=trivial,
            etp=trivial,
            indep_dp=trivial,
            is_pp_last_stage=True,
        )
    )


def _make_loss_args(
    *,
    log_probs_backend: str = "torch",
    log_probs_chunk_size: int = 64,
    vocab_size: int | None = None,
    train_backend: str = "fsdp",
) -> Namespace:
    return Namespace(
        qkv_format="thd",
        allgather_cp=False,
        true_on_policy_mode=True,
        rollout_temperature=1.0,
        log_probs_backend=log_probs_backend,
        log_probs_chunk_size=log_probs_chunk_size,
        loss_type="policy_loss",
        train_backend=train_backend,
        debug_unified_grad_fused_logprob=False,
        backend=Namespace(bf16=False, fp16=False, vocab_size=vocab_size),
    )


def _make_two_datum_batch(vocab: int = 17) -> tuple[dict, torch.Tensor]:
    gen = torch.Generator().manual_seed(42)
    seq0 = torch.randint(0, vocab, (5,), generator=gen)
    seq1 = torch.randint(0, vocab, (4,), generator=gen)
    tgt0 = [1, 3, 5]
    tgt1 = [2, 4]
    logits = torch.randn((1, 9, vocab), generator=gen, dtype=torch.float32) * 2.5
    batch = {
        "unconcat_tokens": [seq0, seq1],
        "target_tokens": [tgt0, tgt1],
        "total_lengths": [5, 4],
        "response_lengths": [3, 2],
        "loss_weights": [[1.0, 2.0, 0.5], [1.5, 0.25]],
        "advantages": [[1.0, -0.5, 0.25], [-1.0, 0.75]],
        "rollout_log_probs": [torch.full((3,), -2.0), torch.full((2,), -2.0)],
        "loss_masks": [torch.ones(3), torch.ones(2)],
        "sample_indices": [10, 20],
    }
    return batch, logits


# ---------------------------------------------------------------------------
# 1. tinker_losses: exact entropy, z_loss, logit_max_abs, TP=2, determinism
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("loss_fn_name", sorted(tinker_losses.TINKER_LOSS_FUNCTIONS))
def test_tinker_losses_exact_entropy_z_loss_and_logit_max_abs(loss_fn_name: str) -> None:
    _set_trivial_parallel_state()
    batch, base_logits = _make_two_datum_batch(vocab=17)
    logits = base_logits.clone().requires_grad_(True)
    args = _make_loss_args()

    loss, log = tinker_losses.TINKER_LOSS_FUNCTIONS[loss_fn_name](args, batch, logits, lambda x: x)
    assert torch.equal(logits.detach(), base_logits), "loss function must never mutate logits"

    per_datum = log["per_datum"]
    assert [d["sample_index"] for d in per_datum] == [10, 20]

    # Response logits slices for thd:
    # datum 0 (total=5, resp=3): rows [1, 4) -> indices 1, 2, 3
    # datum 1 (total=4, resp=2): offset=5, rows [6, 8) -> indices 6, 7
    resp_slices = [base_logits[0, 1:4], base_logits[0, 6:8]]
    for datum_out, resp_logits in zip(per_datum, resp_slices, strict=True):
        log_probs_full = torch.log_softmax(resp_logits, dim=-1)
        probs = log_probs_full.exp()
        expected_entropy = -(probs * log_probs_full).sum(dim=-1)
        expected_z_loss_sum = float(torch.logsumexp(resp_logits, dim=-1).square().sum().item())
        expected_max_abs = float(resp_logits.abs().amax().item())

        assert not datum_out["entropy"].requires_grad
        torch.testing.assert_close(datum_out["entropy"], expected_entropy, rtol=1e-5, atol=1e-5)
        assert datum_out["z_loss_sum"] == pytest.approx(expected_z_loss_sum, rel=1e-5, abs=1e-5)
        assert datum_out["logit_tokens"] == resp_logits.size(0)
        assert datum_out["logit_max_abs"] == pytest.approx(expected_max_abs, rel=1e-6, abs=1e-6)

    loss.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all()


def test_tinker_losses_determinism_no_rng_and_bit_identical_grads() -> None:
    _set_trivial_parallel_state()
    batch, base_logits = _make_two_datum_batch(vocab=19)
    args = _make_loss_args()

    # Pure reference gradient without entropy/logit telemetry
    ref_logits = base_logits.clone().requires_grad_(True)
    ref_log_probs = tinker_losses._target_logprobs(args, batch, ref_logits)
    ref_loss = sum(
        -(torch.as_tensor(w, dtype=lp.dtype) * lp).sum()
        for lp, w in zip(ref_log_probs, batch["loss_weights"], strict=True)
    )
    ref_loss.backward()

    # Run twice with fixed RNG state to confirm zero RNG draws & bit-identical gradients
    torch.manual_seed(12345)
    rng_before = torch.get_rng_state()
    logits_a = base_logits.clone().requires_grad_(True)
    loss_a, log_a = tinker_losses.cross_entropy_loss_function(args, batch, logits_a, lambda x: x)
    loss_a.backward()
    rng_after = torch.get_rng_state()

    logits_b = base_logits.clone().requires_grad_(True)
    loss_b, log_b = tinker_losses.cross_entropy_loss_function(args, batch, logits_b, lambda x: x)
    loss_b.backward()

    assert torch.equal(rng_before, rng_after), "loss & metrics must invoke zero RNG ops"
    assert torch.equal(loss_a.detach(), loss_b.detach())
    assert torch.equal(logits_a.grad, logits_b.grad)
    assert torch.equal(logits_a.grad, ref_logits.grad), "telemetry must not alter gradients bit-for-bit"
    for a, b in zip(log_a["per_datum"], log_b["per_datum"], strict=True):
        assert torch.equal(a["entropy"], b["entropy"])
        assert a["z_loss_sum"] == b["z_loss_sum"]
        assert a["logit_max_abs"] == b["logit_max_abs"]


def test_logit_stability_stats_chunking_vocab_padding_and_fused_lm_head_skip() -> None:
    _set_trivial_parallel_state()
    batch, base_logits = _make_two_datum_batch(vocab=11)

    # Chunked (chunk_size=1) matches unchunked (chunk_size=64)
    z_a, n_a, m_a = tinker_losses._compute_logit_stability_stats(_make_loss_args(log_probs_chunk_size=64), batch, base_logits)
    z_b, n_b, m_b = tinker_losses._compute_logit_stability_stats(_make_loss_args(log_probs_chunk_size=1), batch, base_logits)
    torch.testing.assert_close(z_a, z_b, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(n_a, n_b, rtol=0, atol=0)
    torch.testing.assert_close(m_a, m_b, rtol=0, atol=0)

    # Vocab padding beyond args.backend.vocab_size must be ignored
    padded = torch.cat([base_logits, torch.full((1, 9, 5), 1e4)], dim=-1)
    args_padded = _make_loss_args(vocab_size=11, train_backend="megatron")
    z_p, n_p, m_p = tinker_losses._compute_logit_stability_stats(args_padded, batch, padded)
    torch.testing.assert_close(z_p, z_a, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(n_p, n_a, rtol=0, atol=0)
    torch.testing.assert_close(m_p, m_a, rtol=0, atol=0)

    # fused_lm_head and empty logits skip cleanly
    assert tinker_losses._compute_logit_stability_stats(_make_loss_args(log_probs_backend="fused_lm_head"), batch, base_logits) is None
    assert tinker_losses._compute_logit_stability_stats(_make_loss_args(), batch, base_logits[:, :0, :]) is None


def test_logit_stability_stats_tp2_exact_matches_tp1(monkeypatch: pytest.MonkeyPatch) -> None:
    batch, full_logits = _make_two_datum_batch(vocab=12)
    # Reference TP=1 stats over true vocab_size=10 (last 2 columns are vocab padding)
    _set_trivial_parallel_state(tp_rank=0, tp_size=1)
    ref_z, ref_n, ref_m = tinker_losses._compute_logit_stability_stats(
        _make_loss_args(vocab_size=10, train_backend="megatron", log_probs_chunk_size=2),
        batch,
        full_logits,
    )

    # Simulate TP=2 lockstep collectives across shard 0 (cols 0..5) and shard 1 (cols 6..11, 2 padded cols)
    shards = [full_logits[..., :6].clone(), full_logits[..., 6:].clone()]
    # Poison padded cols [10, 11] on rank 1 to prove vocab_size slicing works on rank 1
    shards[1][..., 4:] = 9999.0

    # Run a genuine lockstep two-thread simulation so both TP ranks execute collectives concurrently
    import threading

    barrier = threading.Barrier(2)
    lock = threading.Lock()
    shared_slots: dict[int, list[torch.Tensor]] = {}
    step_counter = [0, 0]

    def _lockstep_all_reduce(tensor: torch.Tensor, op=torch.distributed.ReduceOp.SUM, group=None) -> None:
        rank = group  # pass rank tag via tp_group
        step = step_counter[rank]
        step_counter[rank] += 1
        with lock:
            shared_slots.setdefault(step, []).append(tensor.clone())
        barrier.wait()
        vals = shared_slots[step]
        reduced = torch.maximum(vals[0], vals[1]) if op == torch.distributed.ReduceOp.MAX else vals[0] + vals[1]
        tensor.copy_(reduced)
        barrier.wait()

    monkeypatch.setattr(tinker_losses.dist, "all_reduce", _lockstep_all_reduce)

    # Use thread-local parallel state so both threads see their own TP rank
    local_state = threading.local()
    monkeypatch.setattr(tinker_losses, "get_parallel_state", lambda: local_state.ps)
    monkeypatch.setattr(
        "miles.backends.training_utils.data.context_parallel.get_parallel_state", lambda: local_state.ps
    )

    outputs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None] = [None, None]
    errors: list[BaseException] = []

    def worker(rank: int) -> None:
        try:
            trivial = SimpleNamespace(rank=0, size=1, group=None)
            local_state.ps = SimpleNamespace(
                intra_dp=trivial,
                intra_dp_cp=trivial,
                cp=trivial,
                tp=SimpleNamespace(rank=rank, size=2, group=rank),
                pp=trivial,
                ep=trivial,
                etp=trivial,
                indep_dp=trivial,
                is_pp_last_stage=True,
            )
            outputs[rank] = tinker_losses._compute_logit_stability_stats(
                _make_loss_args(vocab_size=10, train_backend="megatron", log_probs_chunk_size=2),
                batch,
                shards[rank],
            )
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"TP worker errors: {errors}"

    for rank in range(2):
        z, n, m = outputs[rank]
        torch.testing.assert_close(z, ref_z, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(n, ref_n, rtol=0, atol=0)
        torch.testing.assert_close(m, ref_m, rtol=0, atol=0)


def test_tinker_losses_cp2_gather_matches_cp1(monkeypatch: pytest.MonkeyPatch) -> None:
    """CP=2 zigzag gather produces identical per-datum loss/logprobs/entropy/z_loss/max_abs as CP=1."""
    import threading

    from miles.backends.training_utils.data.context_parallel import slice_with_cp

    vocab = 13
    gen = torch.Generator().manual_seed(77)
    # Datum 0: (total=12, resp=8) spans both CP ranks; Datum 1: (total=9, resp=1) leaves rank 0 empty
    shapes = [(12, 8), (9, 1)]
    seqs = [torch.randint(0, vocab, (total,), generator=gen) for total, _ in shapes]
    targets = [torch.randint(0, vocab, (resp,), generator=gen).tolist() for _, resp in shapes]
    weights = [(torch.randn(resp, generator=gen).abs() + 0.5).tolist() for _, resp in shapes]
    logits_per_datum = [torch.randn((total, vocab), generator=gen) * 2.0 for total, _ in shapes]
    full_logits = torch.cat(logits_per_datum, dim=0).unsqueeze(0)

    batch = {
        "unconcat_tokens": seqs,
        "target_tokens": targets,
        "total_lengths": [total for total, _ in shapes],
        "response_lengths": [resp for _, resp in shapes],
        "loss_weights": weights,
        "loss_masks": [torch.ones(resp) for _, resp in shapes],
        "sample_indices": [0, 1],
    }
    args = _make_loss_args(log_probs_chunk_size=4)

    # CP=1 reference
    _set_trivial_parallel_state()
    _, ref_log = tinker_losses.cross_entropy_loss_function(args, batch, full_logits.clone(), lambda x: x)
    ref_per_datum = ref_log["per_datum"]

    # CP=2 lockstep simulation across 2 threads
    barrier = threading.Barrier(2)
    lock = threading.Lock()
    shared_slots: dict[int, list[torch.Tensor]] = {}
    step_counter = [0, 0]
    ops_per_rank: list[list[object]] = [[], []]

    def _cp_all_reduce(tensor: torch.Tensor, op=torch.distributed.ReduceOp.SUM, group=None) -> None:
        rank = group
        step = step_counter[rank]
        step_counter[rank] += 1
        ops_per_rank[rank].append(op)
        with lock:
            shared_slots.setdefault(step, []).append(tensor.clone())
        barrier.wait()
        vals = shared_slots[step]
        reduced = torch.maximum(vals[0], vals[1]) if op == torch.distributed.ReduceOp.MAX else vals[0] + vals[1]
        tensor.copy_(reduced)
        barrier.wait()

    monkeypatch.setattr(tinker_losses.dist, "all_reduce", _cp_all_reduce)
    local_state = threading.local()
    monkeypatch.setattr(tinker_losses, "get_parallel_state", lambda: local_state.ps)
    monkeypatch.setattr(
        "miles.backends.training_utils.data.context_parallel.get_parallel_state", lambda: local_state.ps
    )
    monkeypatch.setattr(
        "miles.backends.training_utils.loss.hub.logit_processors.get_parallel_state", lambda: local_state.ps
    )

    cp_outputs: list[list[dict] | None] = [None, None]
    errors: list[BaseException] = []

    def worker(rank: int) -> None:
        try:
            trivial = SimpleNamespace(rank=0, size=1, group=None)
            local_state.ps = SimpleNamespace(
                intra_dp=trivial,
                intra_dp_cp=trivial,
                cp=SimpleNamespace(rank=rank, size=2, group=rank),
                tp=trivial,
                pp=trivial,
                ep=trivial,
                etp=trivial,
                indep_dp=trivial,
                is_pp_last_stage=True,
            )
            local_logits = torch.cat([slice_with_cp(x, 0.0, "thd") for x in logits_per_datum], dim=0).unsqueeze(0)
            _, cp_log = tinker_losses.cross_entropy_loss_function(args, batch, local_logits, lambda x: x)
            cp_outputs[rank] = cp_log["per_datum"]
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, f"CP worker errors: {errors}"

    # Exactly 1 SUM all-reduce (losses + logprobs + entropies + z_loss_sum + logit_tokens) + 1 MAX all-reduce
    assert ops_per_rank[0] == [torch.distributed.ReduceOp.SUM, torch.distributed.ReduceOp.MAX]
    assert ops_per_rank[1] == [torch.distributed.ReduceOp.SUM, torch.distributed.ReduceOp.MAX]

    for rank in range(2):
        for cp_out, ref_out in zip(cp_outputs[rank], ref_per_datum, strict=True):
            assert cp_out["sample_index"] == ref_out["sample_index"]
            torch.testing.assert_close(cp_out["loss"], ref_out["loss"], rtol=1e-5, atol=1e-5)
            torch.testing.assert_close(cp_out["logprobs"], ref_out["logprobs"], rtol=0, atol=0)
            torch.testing.assert_close(cp_out["entropy"], ref_out["entropy"], rtol=1e-5, atol=1e-5)
            assert cp_out["z_loss_sum"] == pytest.approx(ref_out["z_loss_sum"], rel=1e-5, abs=1e-5)
            assert cp_out["logit_tokens"] == ref_out["logit_tokens"]
            assert cp_out["logit_max_abs"] == pytest.approx(ref_out["logit_max_abs"], rel=1e-6, abs=1e-6)


def test_tinker_losses_backward_compat_with_monkeypatched_target_logprobs(monkeypatch: pytest.MonkeyPatch) -> None:
    _set_trivial_parallel_state()
    monkeypatch.setattr(tinker_losses, "_target_logprobs", lambda _args, _batch, logits: [logits])
    logprobs = torch.tensor([-0.5, -0.25], requires_grad=True)
    batch = {
        "loss_weights": [[2.0, 3.0]],
        "loss_masks": [torch.ones(2)],
        "total_lengths": [3],
        "response_lengths": [2],
        "sample_indices": [7],
    }
    loss, log = tinker_losses.cross_entropy_loss_function(Namespace(qkv_format="thd"), batch, logprobs, None)
    loss.backward()
    assert logprobs.grad.tolist() == [-2.0, -3.0]
    assert list(log["per_datum"][0].keys()) == ["sample_index", "logprobs", "loss"]


# ---------------------------------------------------------------------------
# 2. runtime._unpack_train_outputs, encoding.py, proto_codec.py + tinker 0.36.0
# ---------------------------------------------------------------------------


def test_unpack_train_outputs_legacy_and_with_telemetry() -> None:
    legacy = tinker_runtime._unpack_train_outputs(
        [{"per_datum": [{"sample_index": 0, "loss": torch.tensor(1.5), "logprobs": torch.tensor([-0.2, -0.3])}]}],
        num_datums=1,
    )
    assert legacy == [{"loss": 1.5, "logprobs": pytest.approx([-0.2, -0.3])}]

    full = tinker_runtime._unpack_train_outputs(
        [
            {
                "per_datum": [
                    {
                        "sample_index": 0,
                        "loss": torch.tensor(1.5),
                        "logprobs": torch.tensor([-0.2, -0.3]),
                        "entropy": torch.tensor([0.4, 0.8]),
                        "z_loss_sum": 6.0,
                        "logit_tokens": 2,
                        "logit_max_abs": 9.25,
                    }
                ]
            }
        ],
        num_datums=1,
    )
    assert full == [
        {
            "loss": 1.5,
            "logprobs": pytest.approx([-0.2, -0.3]),
            "entropy": pytest.approx([0.4, 0.8]),
            "z_loss_sum": 6.0,
            "logit_tokens": 2,
            "logit_max_abs": 9.25,
        }
    ]


def test_encoding_and_proto_codec_backward_compat_and_tinker_sdk_roundtrip() -> None:
    from tinker.lib.chunked_fwdbwd_helpers import combine_fwd_bwd_output_results
    from tinker.proto.response_conv import deserialize_forward_backward_output

    # 1. Backward compatibility when optional keys are absent
    legacy_result = {
        "op": "forward_backward",
        "outputs": [{"loss": 2.0, "logprobs": [-0.1, -0.2]}, {"loss": 1.0, "logprobs": [-0.3]}],
    }
    rendered_legacy = render_result(legacy_result)
    assert rendered_legacy["metrics"] == {"loss:sum": 3.0}
    assert all("entropy" not in rec for rec in rendered_legacy["loss_fn_outputs"])

    parsed_legacy = deserialize_forward_backward_output(encode_forward_backward_output(legacy_result))
    assert dict(parsed_legacy.metrics) == {"loss:sum": pytest.approx(3.0)}
    assert all("entropy" not in rec for rec in parsed_legacy.loss_fn_outputs)

    # 2. Full telemetry roundtrip (JSON + Protobuf + Tinker SDK chunk combiner)
    rich_result_1 = {
        "op": "forward_backward",
        "outputs": [
            {
                "loss": 2.5,
                "logprobs": [-0.1, -0.2],
                "entropy": [0.3, 0.5],
                "z_loss_sum": 10.0,
                "logit_tokens": 2,
                "logit_max_abs": 11.5,
            },
            {
                "loss": 1.0,
                "logprobs": [-0.3, -0.4, -0.5],
                "entropy": [0.6, 0.7, 0.8],
                "z_loss_sum": 20.0,
                "logit_tokens": 3,
                "logit_max_abs": 14.25,
            },
        ],
    }
    rendered = render_result(rich_result_1)
    assert rendered["metrics"]["loss:sum"] == pytest.approx(3.5)
    assert rendered["metrics"]["z_loss:mean"] == pytest.approx(30.0 / 5.0)
    assert rendered["metrics"]["logit_max_abs:max"] == pytest.approx(14.25)
    assert rendered["loss_fn_outputs"][0]["entropy"] == {
        "dtype": "float32",
        "shape": [2],
        "data": [0.3, 0.5],
    }

    parsed_1 = deserialize_forward_backward_output(encode_forward_backward_output(rich_result_1))
    assert parsed_1.metrics["loss:sum"] == pytest.approx(3.5)
    assert parsed_1.metrics["z_loss:mean"] == pytest.approx(6.0)
    assert parsed_1.metrics["logit_max_abs:max"] == pytest.approx(14.25)
    assert list(parsed_1.loss_fn_outputs[0]["entropy"].data) == pytest.approx([0.3, 0.5])
    assert list(parsed_1.loss_fn_outputs[1]["entropy"].data) == pytest.approx([0.6, 0.7, 0.8])

    # Chunk combiner compatibility with Tinker SDK 0.36.0
    rich_result_2 = {
        "op": "forward_only",
        "outputs": [
            {
                "loss": 0.5,
                "logprobs": [-0.2],
                "entropy": [0.9],
                "z_loss_sum": 12.0,
                "logit_tokens": 1,
                "logit_max_abs": 18.0,
            }
        ],
    }
    parsed_2 = deserialize_forward_backward_output(encode_forward_backward_output(rich_result_2))
    combined = combine_fwd_bwd_output_results([parsed_1, parsed_2])
    assert combined.metrics["loss:sum"] == pytest.approx(4.0)
    assert combined.metrics["logit_max_abs:max"] == pytest.approx(18.0)
    assert combined.metrics["z_loss:mean"] == pytest.approx((6.0 * 2 + 12.0 * 1) / 3.0)
    assert len(combined.loss_fn_outputs) == 3

    # 3. Zero logit_tokens cleanly omits z_loss:mean and logit_max_abs:max
    zero_tok = {
        "op": "forward_backward",
        "outputs": [{"loss": 0.0, "logprobs": [], "entropy": [], "z_loss_sum": 0.0, "logit_tokens": 0, "logit_max_abs": 0.0}],
    }
    rendered_zero = render_result(zero_tok)
    assert "z_loss:mean" not in rendered_zero["metrics"]
    assert "logit_max_abs:max" not in rendered_zero["metrics"]
    parsed_zero = deserialize_forward_backward_output(encode_forward_backward_output(zero_tok))
    assert "z_loss:mean" not in parsed_zero.metrics
    assert "logit_max_abs:max" not in parsed_zero.metrics

    # 4. Non-finite z_loss / logit_max_abs are omitted so strict JSON (allow_nan=False) never crashes
    nonfinite = {
        "op": "forward_backward",
        "outputs": [
            {
                "loss": 1.0,
                "logprobs": [-0.5],
                "entropy": [0.2],
                "z_loss_sum": float("inf"),
                "logit_tokens": 1,
                "logit_max_abs": float("nan"),
            }
        ],
    }
    rendered_nf = render_result(nonfinite)
    assert "z_loss:mean" not in rendered_nf["metrics"]
    assert "logit_max_abs:max" not in rendered_nf["metrics"]
    json.dumps(rendered_nf, allow_nan=False)
    parsed_nf = deserialize_forward_backward_output(encode_forward_backward_output(nonfinite))
    assert "z_loss:mean" not in parsed_nf.metrics
    assert "logit_max_abs:max" not in parsed_nf.metrics


# ---------------------------------------------------------------------------
# 3. Optimizer & LoRA Diagnostics (optim_diagnostics, full_ft, SlotOptimizer)
# ---------------------------------------------------------------------------


def test_clip_metrics_all_regimes() -> None:
    assert optim_diagnostics.clip_metrics(2.5, 1.0) == {
        "grad_norm": 2.5,
        "post_clip_grad_norm": 1.0,
        "grad_clipped": 1.0,
        "grad_clip_ratio": pytest.approx(0.4),
    }
    assert optim_diagnostics.clip_metrics(0.5, 1.0) == {
        "grad_norm": 0.5,
        "post_clip_grad_norm": 0.5,
        "grad_clipped": 0.0,
        "grad_clip_ratio": 1.0,
    }
    assert optim_diagnostics.clip_metrics(3.0, 0.0) == {
        "grad_norm": 3.0,
        "post_clip_grad_norm": 3.0,
        "grad_clipped": 0.0,
        "grad_clip_ratio": 1.0,
    }
    assert optim_diagnostics.clip_metrics(0.0, 1.0) == {
        "grad_norm": 0.0,
        "post_clip_grad_norm": 0.0,
        "grad_clipped": 0.0,
        "grad_clip_ratio": 1.0,
    }


def test_adam_state_diagnostics_analytical_and_immutable() -> None:
    p = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5, 0.25], dtype=torch.float32))
    opt = torch.optim.AdamW([p], lr=1e-3, betas=(0.9, 0.95), eps=1e-2)
    # 2 large grads (sqrt(v_hat) > eps) and 2 tiny grads (sqrt(v_hat) < eps)
    g = torch.tensor([2.0, -2.0, 1e-4, 0.0], dtype=torch.float32)
    p.grad = g.clone()
    opt.step()

    exp_avg_before = opt.state[p]["exp_avg"].clone()
    exp_avg_sq_before = opt.state[p]["exp_avg_sq"].clone()

    # On step 1: m_hat = g, v_hat = g^2, sqrt(v_hat) = |g|
    # ||g|| = sqrt(4 + 4 + 1e-8) = sqrt(8 + 1e-8)
    # ||sqrt(v_hat)|| = ||g|| => g2v_ratio ~= 1.0
    # sqrt(v_hat) < 1e-2 holds for indices 2 and 3 => eps_dom_frac == 0.5
    grad_norm = float(torch.linalg.vector_norm(g).item())
    diag = optim_diagnostics.compute_adam_state_diagnostics([opt], grad_norm)

    assert torch.equal(opt.state[p]["exp_avg"], exp_avg_before), "exp_avg must remain bit-for-bit immutable"
    assert torch.equal(opt.state[p]["exp_avg_sq"], exp_avg_sq_before), "exp_avg_sq must remain bit-for-bit immutable"
    assert diag["adam_g2v_ratio"] == pytest.approx(1.0, rel=1e-5)
    assert diag["adam_eps_dom_frac"] == pytest.approx(0.5, abs=1e-6)
    expected_u = g / (g.abs() + 1e-2)
    expected_rms = float(torch.sqrt(expected_u.square().mean()).item())
    assert diag["adam_rms_update"] == pytest.approx(expected_rms, rel=1e-5)
    expected_delta = 1e-3 * (expected_u + 0.01 * p.detach())
    expected_update_norm = float(torch.linalg.vector_norm(expected_delta).item())
    expected_param_norm = float(torch.linalg.vector_norm(p.detach()).item())
    assert diag["update_norm"] == pytest.approx(expected_update_norm, rel=1e-4)
    assert diag["update_to_weight_ratio"] == pytest.approx(expected_update_norm / expected_param_norm, rel=1e-4)

    # Non-Adam optimizer (SGD) returns {} cleanly
    sgd = torch.optim.SGD([p], lr=1e-3)
    assert optim_diagnostics.compute_adam_state_diagnostics([sgd], 1.0) == {}


def test_lora_ab_diagnostics_rank1_vs_full_rank_and_guards() -> None:
    torch.manual_seed(99)
    rng_before = torch.get_rng_state()

    # 1. Rank-1 matrix B @ A with nominal rank r = 4
    r, d_in, d_out = 4, 16, 20
    u = torch.randn(d_out, 1)
    v = torch.randn(1, d_in)
    # B has rank 1 along its 4 columns; A has rank 1 along its 4 rows
    a_rank1 = torch.cat([v, 2.0 * v, -1.0 * v, 0.5 * v], dim=0)  # [4, 16]
    b_rank1 = torch.cat([u, -0.5 * u, 1.5 * u, 0.25 * u], dim=1)  # [20, 4]
    diag_r1 = optim_diagnostics.compute_lora_ab_diagnostics([(a_rank1, b_rank1)], include_spectral=True)
    expected_ratio = float(torch.linalg.vector_norm(b_rank1).item()) / (
        float(torch.linalg.vector_norm(a_rank1).item()) + 1e-12
    )
    assert diag_r1["lora_b_over_a_norm_ratio"] == pytest.approx(expected_ratio, rel=1e-5)
    assert diag_r1["lora_effective_rank_util"] == pytest.approx(1.0 / r, rel=1e-4)
    assert diag_r1["lora_stable_rank"] == pytest.approx(1.0, rel=1e-4)

    # 2. Full-rank isotropic B @ A with r = 4 equal singular values
    q_b, _ = torch.linalg.qr(torch.randn(d_out, r), mode="reduced")
    q_a, _ = torch.linalg.qr(torch.randn(d_in, r), mode="reduced")
    a_full = (2.0 * q_a.T).contiguous()  # [4, 16]
    b_full = (3.0 * q_b).contiguous()  # [20, 4]
    diag_full = optim_diagnostics.compute_lora_ab_diagnostics([(a_full, b_full)], include_spectral=True)
    assert diag_full["lora_effective_rank_util"] == pytest.approx(1.0, rel=1e-4)
    assert diag_full["lora_stable_rank"] == pytest.approx(float(r), rel=1e-4)

    # 3. Zero B -> b_over_a == 0.0, spectral cleanly omitted (no NaN)
    diag_zero = optim_diagnostics.compute_lora_ab_diagnostics([(a_full, torch.zeros_like(b_full))], include_spectral=True)
    assert diag_zero == {"lora_b_over_a_norm_ratio": 0.0}

    # 4. 1D mock tensors -> never crash, still compute B/A norm ratio
    diag_1d = optim_diagnostics.compute_lora_ab_diagnostics(
        [(torch.tensor([3.0, 4.0]), torch.tensor([6.0, 8.0]))], include_spectral=True
    )
    assert diag_1d == {"lora_b_over_a_norm_ratio": pytest.approx(2.0, rel=1e-6)}

    # 5. More than 8 pairs -> deterministic sampling without consuming RNG
    rng_mid = torch.get_rng_state()
    many_pairs = [(a_full, b_full)] * 16
    diag_many = optim_diagnostics.compute_lora_ab_diagnostics(many_pairs, include_spectral=True, max_spectral_pairs=8)
    assert diag_many["lora_effective_rank_util"] == pytest.approx(1.0, rel=1e-4)
    assert torch.equal(rng_mid, torch.get_rng_state()), "LoRA diagnostics must invoke zero RNG ops"
    assert not torch.equal(rng_before, rng_mid)  # sanity check test setup used RNG before


def test_full_ft_optim_step_diagnostics_cadence_and_nonfinite_skip(monkeypatch: pytest.MonkeyPatch) -> None:
    tinker_model = importlib.import_module("miles.backends.megatron_utils.tinker_model")

    param = torch.nn.Parameter(torch.tensor([3.0, 4.0], dtype=torch.float32))
    adam_opt = torch.optim.AdamW([param], lr=1e-3, betas=(0.9, 0.95), eps=1e-8)

    def _step():
        param.grad = torch.tensor([0.6, 0.8], dtype=torch.float32)
        adam_opt.step()
        return True

    sub_opt = SimpleNamespace(
        optimizer=adam_opt,
        param_groups=adam_opt.param_groups,
        config=SimpleNamespace(
            use_precision_aware_optimizer=False,
            use_precision_aware_optimizer_no_fp8_or_ds_fp8=False,
        ),
        get_parameters=lambda: [param],
    )
    monkeypatch.setattr(tinker_model, "non_stub_optimizers", lambda _opt: [sub_opt])
    monkeypatch.setattr(tinker_model, "finalize_model_grads_with_empty_cache", lambda m: None)
    monkeypatch.setattr(tinker_model, "_zero_grads", lambda m, o, disable_optimizer=False: None)
    monkeypatch.setattr(tinker_model, "clip_grad_by_total_norm_fp32", lambda *a, **k: None)

    optimizer = SimpleNamespace(
        prepare_grads=lambda: False,
        get_grad_norm=lambda: 2.0,
        step_with_ready_grads=_step,
    )
    args = SimpleNamespace(backend=SimpleNamespace(overlap_param_gather=False))
    adam_params = {
        "learning_rate": 1e-3,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.0,
        "grad_clip_norm": 1.0,
    }

    # Step 1: emits clip + param_norm + Adam state diagnostics
    stepped, m1 = tinker_model.full_ft_optim_step(args, [], optimizer, adam_params, has_accumulated_grads=False)
    assert stepped is True
    assert json.dumps(m1)
    assert m1["grad_norm"] == pytest.approx(2.0)
    assert m1["post_clip_grad_norm"] == pytest.approx(1.0)
    assert m1["grad_clipped"] == 1.0
    assert m1["grad_clip_ratio"] == pytest.approx(0.5)
    assert m1["param_norm"] == pytest.approx(float(torch.linalg.vector_norm(param.detach()).item()))
    assert {"adam_g2v_ratio", "adam_rms_update", "adam_eps_dom_frac", "update_norm", "update_to_weight_ratio"} <= set(
        m1
    )

    # Step 2: skips periodic Adam state diagnostics
    stepped, m2 = tinker_model.full_ft_optim_step(args, [], optimizer, adam_params, has_accumulated_grads=False)
    assert stepped is True
    assert "param_norm" in m2
    assert "adam_g2v_ratio" not in m2

    # Advance to step 10: Adam state diagnostics fire again
    for _ in range(7):
        tinker_model.full_ft_optim_step(args, [], optimizer, adam_params, has_accumulated_grads=False)
    stepped, m10 = tinker_model.full_ft_optim_step(args, [], optimizer, adam_params, has_accumulated_grads=False)
    assert stepped is True
    assert {"adam_g2v_ratio", "adam_rms_update", "adam_eps_dom_frac", "update_norm", "update_to_weight_ratio"} <= set(
        m10
    )

    # Non-finite grad preserves exact {"skipped_nonfinite": 1.0}
    bad_opt = SimpleNamespace(
        prepare_grads=lambda: False,
        get_grad_norm=lambda: math.nan,
        step_with_ready_grads=lambda: (_ for _ in ()).throw(AssertionError("must not step")),
    )
    stepped, m_bad = tinker_model.full_ft_optim_step(args, [], bad_opt, adam_params, has_accumulated_grads=False)
    assert stepped is False
    assert m_bad == {"skipped_nonfinite": 1.0}


def test_slot_optimizer_clip_and_step_emits_lora_diagnostics(monkeypatch: pytest.MonkeyPatch) -> None:
    lora_opt_mod = importlib.import_module("miles.backends.megatron_utils.lora.optimizer")

    class _FakeAdapter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            q_b, _ = torch.linalg.qr(torch.randn(12, 4), mode="reduced")
            q_a, _ = torch.linalg.qr(torch.randn(10, 4), mode="reduced")
            self.qkv_A = torch.nn.Parameter(q_a.T.contiguous())
            self.qkv_B = torch.nn.Parameter((2.0 * q_b).contiguous())

    adapter = _FakeAdapter()
    slot_params = list(adapter.parameters())
    ab_pairs = optim_diagnostics.extract_lora_ab_pairs([adapter], {id(p) for p in slot_params})
    assert len(ab_pairs) == 1

    fake_child = SimpleNamespace(
        get_grads_for_grad_norm=lambda: [torch.ones_like(p) for p in slot_params],
        get_parameters=lambda: slot_params,
        step_with_ready_grads=lambda: None,
        optimizer=SimpleNamespace(state={}, param_groups=[]),
        grad_stats_parallel_group=None,
    )
    slot_opt = lora_opt_mod.SlotOptimizer.__new__(lora_opt_mod.SlotOptimizer)
    slot_opt.slot = 0
    slot_opt._slot_params = slot_params
    slot_opt._lora_ab_pairs = ab_pairs
    slot_opt._inner = SimpleNamespace(chained_optimizers=[fake_child])

    norm_val = [3.0]
    monkeypatch.setattr(lora_opt_mod, "get_grad_norm_fp32", lambda _g, grad_stats_parallel_group=None: norm_val[0])
    monkeypatch.setattr(lora_opt_mod, "clip_grad_by_total_norm_fp32", lambda *a, **k: None)

    # Step 1: emits clip + param_norm + B/A ratio + periodic spectral metrics
    m1 = slot_opt.clip_and_step(clip_grad=1.5)
    assert json.dumps(m1)
    assert m1["grad_norm"] == pytest.approx(3.0)
    assert m1["post_clip_grad_norm"] == pytest.approx(1.5)
    assert m1["grad_clipped"] == 1.0
    assert m1["grad_clip_ratio"] == pytest.approx(0.5)
    expected_pnorm = math.sqrt(sum(float(p.detach().float().pow(2).sum().item()) for p in slot_params))
    assert m1["param_norm"] == pytest.approx(expected_pnorm, rel=1e-5)
    assert m1["lora_b_over_a_norm_ratio"] == pytest.approx(2.0, rel=1e-5)
    assert m1["lora_effective_rank_util"] == pytest.approx(1.0, rel=1e-4)
    assert m1["lora_stable_rank"] == pytest.approx(4.0, rel=1e-4)

    # Step 2: skips periodic spectral metrics, keeps B/A ratio
    m2 = slot_opt.clip_and_step(clip_grad=5.0)
    assert m2["grad_clipped"] == 0.0
    assert m2["grad_clip_ratio"] == 1.0
    assert "lora_b_over_a_norm_ratio" in m2
    assert "lora_effective_rank_util" not in m2

    # reset_adam_state resets diagnostic cadence so next step runs spectral again
    slot_opt.reset_adam_state()
    m_reset = slot_opt.clip_and_step(clip_grad=0.0)
    assert "lora_effective_rank_util" in m_reset

    # Non-finite grad preserves exact {"skipped_nonfinite": 1.0}
    norm_val[0] = float("inf")
    assert slot_opt.clip_and_step(clip_grad=1.0) == {"skipped_nonfinite": 1.0}


def test_tinker_losses_bf16_and_fp16_preserve_exact_logit_tokens_and_finite_z_loss() -> None:
    """Regression: bf16/fp16 losses must not truncate logit_tokens (>256) or overflow z_loss_sum."""
    _set_trivial_parallel_state()
    resp = 301
    total = 305
    vocab = 16
    gen = torch.Generator().manual_seed(11)
    seq = torch.randint(0, vocab, (total,), generator=gen)
    tgt = torch.randint(0, vocab, (resp,), generator=gen).tolist()
    logits = torch.randn((1, total, vocab), generator=gen, dtype=torch.float32) * 30.0
    batch = {
        "unconcat_tokens": [seq],
        "target_tokens": [tgt],
        "total_lengths": [total],
        "response_lengths": [resp],
        "loss_weights": [[1.0] * resp],
        "loss_masks": [torch.ones(resp)],
        "sample_indices": [0],
    }

    for bf16, fp16 in ((True, False), (False, True)):
        args = _make_loss_args()
        args.backend = Namespace(bf16=bf16, fp16=fp16, vocab_size=None)
        _, log = tinker_losses.cross_entropy_loss_function(args, batch, logits.clone(), lambda x: x)
        out = log["per_datum"][0]
        assert out["logit_tokens"] == resp
        assert math.isfinite(out["z_loss_sum"]) and out["z_loss_sum"] > 0.0
        assert math.isfinite(out["logit_max_abs"]) and out["logit_max_abs"] > 0.0


def test_collective_device_respects_backend_for_gloo_and_hdo_nccl(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: _collective_device must pick CPU for gloo and CUDA for nccl/hybrid even with CPU HDO tensors."""
    monkeypatch.setattr(optim_diagnostics.dist, "is_available", lambda: True)
    monkeypatch.setattr(optim_diagnostics.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(optim_diagnostics.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(optim_diagnostics.torch.cuda, "current_device", lambda: 2)

    fake_cuda_tensor = SimpleNamespace(is_cuda=True, device=torch.device("meta"))
    cpu_tensor = torch.zeros(2, dtype=torch.float32)

    # Gloo group with CUDA params MUST use CPU (not CUDA)
    monkeypatch.setattr(optim_diagnostics.dist, "get_backend", lambda group=None: "gloo")
    assert optim_diagnostics._collective_device([fake_cuda_tensor], group="gloo_pg") == torch.device("cpu")

    # NCCL and hybrid cpu:gloo,cuda:nccl groups with CPU-offloaded HDO tensors or empty [] MUST use CUDA
    for backend_name in ("nccl", "cpu:gloo,cuda:nccl"):
        monkeypatch.setattr(optim_diagnostics.dist, "get_backend", lambda group=None, b=backend_name: b)
        assert optim_diagnostics._collective_device([cpu_tensor], group="nccl_pg") == torch.device("cuda", 2)
        assert optim_diagnostics._collective_device([], group="nccl_pg") == torch.device("cuda", 2)


def test_full_ft_chained_optimizer_with_stub_rank_no_deadlock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression: ChainedOptimizer with StubOptimizer on rank 0 and real optimizer on rank 1 must not deadlock."""
    import threading

    tinker_model = importlib.import_module("miles.backends.megatron_utils.tinker_model")
    monkeypatch.setattr(optim_diagnostics.dist, "is_available", lambda: True)
    monkeypatch.setattr(optim_diagnostics.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(optim_diagnostics.dist, "get_backend", lambda group=None: "gloo")

    barrier = threading.Barrier(2, timeout=5.0)
    lock = threading.Lock()
    slots: dict[tuple[object, int], list[torch.Tensor]] = {}
    counts: dict[tuple[int, object], int] = {}

    def _all_reduce(tensor: torch.Tensor, op=torch.distributed.ReduceOp.SUM, group=None) -> None:
        rank = threading.current_thread().rank_id  # type: ignore[attr-defined]
        key_c = (rank, group)
        idx = counts.get(key_c, 0)
        counts[key_c] = idx + 1
        with lock:
            slots.setdefault((group, idx), []).append(tensor.clone())
        barrier.wait()
        vals = slots[(group, idx)]
        tensor.copy_(vals[0] + vals[1])
        barrier.wait()

    monkeypatch.setattr(optim_diagnostics.dist, "all_reduce", _all_reduce)
    monkeypatch.setattr(
        tinker_model,
        "non_stub_optimizers",
        lambda opt: [c for c in opt.chained_optimizers if not getattr(c, "is_stub_optimizer", False)],
    )
    monkeypatch.setattr(tinker_model, "finalize_model_grads_with_empty_cache", lambda m: None)
    monkeypatch.setattr(tinker_model, "_zero_grads", lambda m, o, disable_optimizer=False: None)
    monkeypatch.setattr(tinker_model, "clip_grad_by_total_norm_fp32", lambda *a, **k: None)

    p_dense_0 = torch.nn.Parameter(torch.tensor([3.0, 0.0]))
    p_dense_1 = torch.nn.Parameter(torch.tensor([0.0, 4.0]))
    p_moe_1 = torch.nn.Parameter(torch.tensor([12.0]))  # global param norm = sqrt(9 + 16 + 144) = 13.0

    opt_dense_0 = torch.optim.AdamW([p_dense_0], lr=1e-3)
    opt_dense_1 = torch.optim.AdamW([p_dense_1], lr=1e-3)
    opt_moe_1 = torch.optim.AdamW([p_moe_1], lr=1e-3)

    def _make_sub(adam_opt, p, group_tag):
        return SimpleNamespace(
            is_stub_optimizer=False,
            optimizer=adam_opt,
            param_groups=adam_opt.param_groups,
            grad_stats_parallel_group=group_tag,
            config=SimpleNamespace(
                use_precision_aware_optimizer=False,
                use_precision_aware_optimizer_no_fp8_or_ds_fp8=False,
            ),
            get_parameters=lambda: [p],
        )

    # Rank 0 has a StubOptimizer (no get_parameters!) for MoE; Rank 1 has a real MoE optimizer
    stub_moe_0 = SimpleNamespace(is_stub_optimizer=True, grad_stats_parallel_group="moe_pg")
    chain_0 = SimpleNamespace(
        chained_optimizers=[_make_sub(opt_dense_0, p_dense_0, "dense_pg"), stub_moe_0],
        prepare_grads=lambda: False,
        get_grad_norm=lambda: 2.0,
        step_with_ready_grads=lambda: (
            setattr(p_dense_0, "grad", torch.tensor([1.0, 0.0])),
            opt_dense_0.step(),
            True,
        )[-1],
    )
    chain_1 = SimpleNamespace(
        chained_optimizers=[_make_sub(opt_dense_1, p_dense_1, "dense_pg"), _make_sub(opt_moe_1, p_moe_1, "moe_pg")],
        prepare_grads=lambda: False,
        get_grad_norm=lambda: 2.0,
        step_with_ready_grads=lambda: (
            setattr(p_dense_1, "grad", torch.tensor([0.0, 1.0])),
            setattr(p_moe_1, "grad", torch.tensor([2.0])),
            opt_dense_1.step(),
            opt_moe_1.step(),
            True,
        )[-1],
    )
    args = SimpleNamespace(backend=SimpleNamespace(overlap_param_gather=False))
    adam_params = {
        "learning_rate": 1e-3,
        "beta1": 0.9,
        "beta2": 0.95,
        "eps": 1e-8,
        "weight_decay": 0.0,
        "grad_clip_norm": 1.0,
    }

    results: list[dict[str, float] | None] = [None, None]
    errors: list[BaseException] = []

    def worker(rank: int, opt_obj: object) -> None:
        try:
            threading.current_thread().rank_id = rank  # type: ignore[attr-defined]
            stepped, m = tinker_model.full_ft_optim_step(args, [], opt_obj, adam_params, has_accumulated_grads=False)
            assert stepped is True
            results[rank] = m
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=worker, args=(0, chain_0))
    t1 = threading.Thread(target=worker, args=(1, chain_1))
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    assert not errors, f"Full-FT stub-rank collective errors: {errors}"
    assert results[0] is not None and results[1] is not None
    assert results[0]["param_norm"] == pytest.approx(results[1]["param_norm"], rel=1e-6)
    assert results[0]["adam_g2v_ratio"] == pytest.approx(results[1]["adam_g2v_ratio"], rel=1e-6)
    assert results[0]["adam_rms_update"] == pytest.approx(results[1]["adam_rms_update"], rel=1e-6)


def test_slot_optimizer_uneven_chained_len_no_deadlock_and_post_allgather_lora_diag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Regression: SlotOptimizer uses 1 world all_reduce (no deadlock if len(chained_optimizers) differs)
    and step_slot_optimizers measures LoRA A/B diagnostics strictly after allgather_params()."""
    import threading

    lora_opt_mod = importlib.import_module("miles.backends.megatron_utils.lora.optimizer")
    monkeypatch.setattr(optim_diagnostics.dist, "is_available", lambda: True)
    monkeypatch.setattr(optim_diagnostics.dist, "is_initialized", lambda: True)
    monkeypatch.setattr(optim_diagnostics.dist, "get_backend", lambda group=None: "gloo")

    barrier = threading.Barrier(2, timeout=5.0)
    lock = threading.Lock()
    slots: dict[int, list[torch.Tensor]] = {}
    calls_per_rank = [0, 0]

    def _world_all_reduce(tensor: torch.Tensor, op=torch.distributed.ReduceOp.SUM, group=None) -> None:
        assert group is None
        rank = threading.current_thread().rank_id  # type: ignore[attr-defined]
        idx = calls_per_rank[rank]
        calls_per_rank[rank] += 1
        with lock:
            slots.setdefault(idx, []).append(tensor.clone())
        barrier.wait()
        vals = slots[idx]
        tensor.copy_(vals[0] + vals[1])
        barrier.wait()

    monkeypatch.setattr(optim_diagnostics.dist, "all_reduce", _world_all_reduce)
    monkeypatch.setattr(lora_opt_mod, "get_grad_norm_fp32", lambda _g, grad_stats_parallel_group=None: 2.0)
    monkeypatch.setattr(lora_opt_mod, "clip_grad_by_total_norm_fp32", lambda *a, **k: None)

    q_b, _ = torch.linalg.qr(torch.randn(8, 2), mode="reduced")
    q_a, _ = torch.linalg.qr(torch.randn(6, 2), mode="reduced")

    def _make_slot_opt(num_children: int, local_vals: list[float]):
        a_param = torch.nn.Parameter(q_a.T.contiguous().clone())
        # Start B at zero before allgather_params() to prove diagnostics run AFTER allgather_params()
        b_param = torch.nn.Parameter(torch.zeros_like(q_b))
        children = [
            SimpleNamespace(
                param_groups=[{}],
                prepare_grads=lambda: None,
                get_grads_for_grad_norm=lambda: [],
                get_parameters=lambda v=val: [torch.tensor([v], dtype=torch.float32)],
                step_with_ready_grads=lambda: None,
                grad_stats_parallel_group=None,
            )
            for val in local_vals[:num_children]
        ]

        def _allgather():
            with torch.no_grad():
                b_param.copy_(2.0 * q_b)

        slot_opt = lora_opt_mod.SlotOptimizer.__new__(lora_opt_mod.SlotOptimizer)
        slot_opt.slot = 0
        slot_opt._slot_params = [a_param, b_param]
        slot_opt._lora_ab_pairs = [(a_param, b_param)]
        slot_opt._inner = SimpleNamespace(chained_optimizers=children, allgather_params=_allgather)
        return slot_opt

    # Rank 0 has 1 child ([3.0]); Rank 1 has 2 children ([4.0], [12.0]) -> global norm = 13.0
    opt_0 = _make_slot_opt(1, [3.0])
    opt_1 = _make_slot_opt(2, [4.0, 12.0])
    adam = {
        0: {
            "learning_rate": 1e-3,
            "beta1": 0.9,
            "beta2": 0.95,
            "eps": 1e-8,
            "weight_decay": 0.0,
            "grad_clip_norm": 1.0,
        }
    }

    outcomes: list[dict | None] = [None, None]
    errors: list[BaseException] = []

    def worker(rank: int, slot_opt: object) -> None:
        try:
            threading.current_thread().rank_id = rank  # type: ignore[attr-defined]
            outcomes[rank] = lora_opt_mod.step_slot_optimizers({0: slot_opt}, adam)[0]
        except BaseException as exc:
            errors.append(exc)

    t0 = threading.Thread(target=worker, args=(0, opt_0))
    t1 = threading.Thread(target=worker, args=(1, opt_1))
    t0.start()
    t1.start()
    t0.join()
    t1.join()
    assert not errors, f"SlotOptimizer collective errors: {errors}"
    assert calls_per_rank == [1, 1]
    for rank in range(2):
        out = outcomes[rank]
        assert out is not None
        assert out["param_norm"] == pytest.approx(13.0, rel=1e-6)
        # B was zero before allgather_params and 2.0 * q_b after -> proves post-allgather measurement
        assert out["lora_b_over_a_norm_ratio"] == pytest.approx(2.0, rel=1e-5)
        assert out["lora_effective_rank_util"] == pytest.approx(1.0, rel=1e-4)
        assert out["lora_stable_rank"] == pytest.approx(2.0, rel=1e-4)

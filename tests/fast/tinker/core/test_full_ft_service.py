"""Full-FT TinkerService, FullFTGatewayBackend, and SamplerGate unit tests."""

import asyncio
import json
from contextlib import suppress
from pathlib import Path

import pytest

from miles.tinker.core.full_ft_backend import FullFTGatewayBackend
from miles.tinker.core.future import DONE, FAILED
from miles.tinker.core.sampler_gate import SamplerGate
from miles.tinker.core.service import TinkerService
from miles.tinker.core.types import GatewayConfig, UserInputError
from miles.tinker.runtime import (
    commit_metadata_checkpoint,
    commit_staged_checkpoint,
    delete_adapter,
    delete_retired_adapters,
    resolve_checkpoint_files,
    resolve_full_ft_checkpoint,
)

ADAM = {
    "learning_rate": 1e-5,
    "beta1": 0.9,
    "beta2": 0.95,
    "eps": 1e-12,
    "weight_decay": 0.0,
    "grad_clip_norm": 1.0,
}


class FakeFullFTRuntime:
    """Deterministic in-memory fake for MilesFullFTRuntime with real atomic checkpoint dirs."""

    def __init__(self, *, colocate: bool = False, offload_train: bool | None = None) -> None:
        self.colocate = colocate
        self.offload_train = colocate if offload_train is None else offload_train
        self.gpu_owner = "sampling"
        self.calls: list[tuple[str, dict]] = []
        self.dead = False
        self.optim_outcome: dict = {"grad_norm": 0.5}
        self.load_error: dict | None = None
        self.reset_error: dict | None = None
        self.sample_gate: asyncio.Event | None = None
        self.sample_started: asyncio.Event | None = None
        self.aborted = 0

    def named(self, name: str) -> list[dict]:
        return [kwargs for called, kwargs in self.calls if called == name]

    async def trainer_dead(self) -> bool:
        return self.dead

    async def ensure_gpu_owner(self, target: str) -> None:
        self.calls.append(("ensure_gpu_owner", {"target": target, "from": self.gpu_owner}))
        if self.colocate:
            self.gpu_owner = target

    async def sync_weights_to_sampler(self, *, weight_version: int) -> None:
        self.calls.append(("sync_weights_to_sampler", {"weight_version": weight_version}))
        self.gpu_owner = "sampling"

    async def abort_inflight_samples(self) -> None:
        self.aborted += 1
        self.calls.append(("abort_inflight_samples", {}))
        if self.sample_gate is not None:
            self.sample_gate.set()

    async def reset_to_base(self) -> dict | None:
        self.calls.append(("reset_to_base", {}))
        return self.reset_error

    async def forward_backward(self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict):
        self.calls.append(("forward_backward", {"batch_id": batch_id, "n": len(slot_datums), "loss_fn": loss_fn}))
        return [{"loss": 1.0, "logprobs": [0.0] * datum["target_len"]} for _, datum in slot_datums]

    async def forward_only(self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict):
        self.calls.append(("forward_only", {"batch_id": batch_id, "n": len(slot_datums), "loss_fn": loss_fn}))
        return [{"loss": 0.5, "logprobs": [0.0] * datum["target_len"]} for _, datum in slot_datums]

    async def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        self.calls.append(("optim_step", {"adam_params_by_slot": adam_params_by_slot}))
        return {slot: dict(self.optim_outcome) for slot in adam_params_by_slot}

    async def save_tinker_state(self, *, root: str, name: str, tenant_digest: str, metadata: dict) -> dict:
        self.calls.append(("save_tinker_state", {"root": root, "name": name, "metadata": metadata}))
        staging = Path(root) / f".tmp-state-{name}"
        (staging / "torch_dist").mkdir(parents=True, exist_ok=True)
        (staging / "torch_dist" / "weights.bin").write_bytes(b"full-ft-state")
        manifest = {
            "format": "miles_full_ft_torch_dist",
            "version": 1,
            "tenant_digest": tenant_digest,
            "name": name,
            "step": metadata.get("optim_step", 0),
            "metadata": dict(metadata),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest))
        return {"staging_dir": str(staging), "size_bytes": 13, "manifest": manifest}

    async def load_tinker_state(self, *, path: str, load_optimizer: bool, expected_metadata: dict) -> dict | None:
        self.calls.append(
            ("load_tinker_state", {"path": path, "load_optimizer": load_optimizer, "expected_metadata": expected_metadata})
        )
        if self.load_error is not None:
            return dict(self.load_error)
        return {"format": "miles_full_ft_torch_dist", "version": 1}

    async def export_tinker_hf(self, *, root: str, name: str, tenant_digest: str, metadata: dict) -> dict:
        self.calls.append(("export_tinker_hf", {"root": root, "name": name}))
        staging = Path(root) / f".tmp-hf-{name}"
        staging.mkdir(parents=True, exist_ok=True)
        (staging / "model.safetensors").write_bytes(b"hf-weights")
        manifest = {
            "format": "miles_full_ft_hf",
            "version": 1,
            "tenant_digest": tenant_digest,
            "name": name,
            "step": metadata.get("optim_step", 0),
            "metadata": dict(metadata),
        }
        (staging / "manifest.json").write_text(json.dumps(manifest))
        return {"staging_dir": str(staging), "size_bytes": 10, "manifest": manifest}

    async def sample(self, payload: dict, lora_name: str | None = None, lora_path: str | None = None) -> dict:
        self.calls.append(("sample", {"lora_name": lora_name, "lora_path": lora_path, "gpu_owner": self.gpu_owner}))
        if self.sample_started is not None:
            self.sample_started.set()
        if self.sample_gate is not None:
            await self.sample_gate.wait()
        return {"sequences": [{"tokens": [1], "logprobs": [-0.1], "stop_reason": "stop"}]}

    commit_staged_checkpoint = staticmethod(commit_staged_checkpoint)
    commit_metadata_checkpoint = staticmethod(commit_metadata_checkpoint)
    resolve_checkpoint = staticmethod(resolve_full_ft_checkpoint)
    resolve_checkpoint_files = staticmethod(resolve_checkpoint_files)
    delete_checkpoint = staticmethod(delete_adapter)
    delete_retired = staticmethod(delete_retired_adapters)


def _make_full_ft_service(
    tmp_path: Path, *, colocate: bool = False, drain_timeout_s: float = 5.0
) -> tuple[TinkerService, FullFTGatewayBackend, FakeFullFTRuntime]:
    config = GatewayConfig(
        base_model="Qwen/Qwen3.8-27B",
        n_slots=1,
        checkpoint_root=str(tmp_path / "ckpts"),
        vocab_size=256,
        exports_tinker_names=False,
        training_mode="full_ft",
        sampler_drain_timeout_s=drain_timeout_s,
        max_tokens_per_datum=128,
        max_tokens_per_sample=128,
        base_model_fingerprint="fp-qwen38-27b",
        max_lora_rank=0,
        trains_attn=True,
        trains_mlp=True,
        trains_unembed=True,
    )
    runtime = FakeFullFTRuntime(colocate=colocate)
    backend = FullFTGatewayBackend(runtime, config)
    return TinkerService(backend, config), backend, runtime


async def _wait(service: TinkerService, tenant: str, request_id: str, timeout: float = 2.0):
    future = service.retrieve_future(tenant, request_id)
    assert future is not None
    await asyncio.wait_for(future.settled.wait(), timeout=timeout)
    return future


def _sample_payload(**extra) -> dict:
    return {
        "prompt_tokens": [1, 2, 3],
        "num_samples": 1,
        "sampling_params": {"max_tokens": 4, "temperature": 1.0, "top_p": 1.0, "top_k": -1, "seed": None, "stop": None},
        "prompt_logprobs": False,
        "topk_prompt_logprobs": 0,
        **extra,
    }


def _fb_payload(model_id: str, seq_id: int) -> dict:
    return {
        "model_id": model_id,
        "seq_id": seq_id,
        "loss_fn": "cross_entropy",
        "loss_fn_config": {},
        "datums": [{"tokens": [1, 2, 3], "target_tokens": [2, 3, 4], "target_len": 3, "weights": [1.0, 1.0, 1.0]}],
    }


@pytest.fixture
async def full_ft_env(tmp_path: Path):
    service, backend, runtime = _make_full_ft_service(tmp_path)
    run_task = asyncio.create_task(service.run())
    try:
        yield service, backend, runtime
    finally:
        run_task.cancel()
        with suppress(asyncio.CancelledError):
            await run_task


@pytest.fixture
async def colocate_env(tmp_path: Path):
    service, backend, runtime = _make_full_ft_service(tmp_path, colocate=True)
    run_task = asyncio.create_task(service.run())
    try:
        yield service, backend, runtime
    finally:
        run_task.cancel()
        with suppress(asyncio.CancelledError):
            await run_task


class TestFullFTModelAdmission:
    async def test_single_slot_exclusivity_and_lora_config_validation(self, full_ft_env) -> None:
        service, _, _ = full_ft_env
        s1 = service.create_session("t1")

        # rank > 0 rejected
        with pytest.raises(UserInputError, match="full_ft mode"):
            service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0, "lora_config": {"rank": 32}})
        # train_attn=False rejected
        with pytest.raises(UserInputError, match="train_attn=False"):
            service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0, "lora_config": {"rank": 0, "train_attn": False}})

        # lora_config=None accepted
        req_id, model_id = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0, "lora_config": None})
        assert (await _wait(service, "t1", req_id)).state == DONE

        # n_slots=1 blocks second concurrent model
        with pytest.raises(UserInputError, match="no free adapter slots"):
            service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 1, "lora_config": {"rank": 0}})

        # unload frees the single slot, then rank==0 alias succeeds and calls reset_to_base
        unload_req = service.unload_model("t1", model_id)
        unload_fut = await _wait(service, "t1", unload_req)
        assert unload_fut.state == DONE and unload_fut.result["op"] == "unload_model"

        req_id2, _ = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 2, "lora_config": {"rank": 0}})
        assert (await _wait(service, "t1", req_id2)).state == DONE

    async def test_unload_marks_dirty_and_next_create_resets_to_base(self, full_ft_env) -> None:
        service, backend, runtime = full_ft_env
        s1 = service.create_session("t1")
        req1, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
        await _wait(service, "t1", req1)
        assert runtime.named("reset_to_base") == []

        v_before = backend.live_weight_version
        await _wait(service, "t1", service.unload_model("t1", m1))
        assert backend.live_weight_version == v_before + 1

        req2, _ = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 1})
        await _wait(service, "t1", req2)
        assert len(runtime.named("reset_to_base")) == 1


class TestFullFTSyncAndStaleRejection:
    async def test_step0_sampler_dedup_and_optim_step_bump(self, full_ft_env) -> None:
        service, backend, runtime = full_ft_env
        s1 = service.create_session("t1")
        req, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
        await _wait(service, "t1", req)

        # Base model sampling works at v0
        base_ss = service.create_sampling_session("t1", {"session_id": s1, "sampling_session_seq_id": 0, "model_path": None})
        s_req, _ = service.submit_sample("t1", _sample_payload(sampling_session_id=base_ss, seq_id=0))
        assert (await _wait(service, "t1", s_req)).state == DONE

        # Step 0 save_weights_for_sampler skips redundant NCCL sync
        pub0 = service.submit("t1", "save_weights_for_sampler", {"model_id": m1, "seq_id": 1, "sampler_path": None, "ttl_seconds": None})
        pub0_fut = await _wait(service, "t1", pub0)
        assert pub0_fut.state == DONE
        assert runtime.named("sync_weights_to_sampler") == []
        assert backend.live_weight_version == 0
        ss_v0 = pub0_fut.result["sampling_session_id"]

        # Skipped non-finite optim_step does NOT dirty weights or trigger sync
        runtime.optim_outcome = {"skipped_nonfinite": 1.0}
        opt_skip = service.submit("t1", "optim_step", {"model_id": m1, "seq_id": 2, "adam_params": dict(ADAM)})
        assert (await _wait(service, "t1", opt_skip)).state == DONE
        pub_skip = service.submit("t1", "save_weights_for_sampler", {"model_id": m1, "seq_id": 3, "sampler_path": "still-v0", "ttl_seconds": None})
        assert (await _wait(service, "t1", pub_skip)).state == DONE
        assert runtime.named("sync_weights_to_sampler") == []

        # Real optim_step dirties weights; next save_weights_for_sampler syncs & advances version to 1
        runtime.optim_outcome = {"grad_norm": 1.25}
        fb = service.submit("t1", "forward_backward", _fb_payload(m1, 4))
        opt = service.submit("t1", "optim_step", {"model_id": m1, "seq_id": 5, "adam_params": dict(ADAM)})
        pub1 = service.submit("t1", "save_weights_for_sampler", {"model_id": m1, "seq_id": 6, "sampler_path": None, "ttl_seconds": None})
        await _wait(service, "t1", fb)
        await _wait(service, "t1", opt)
        pub1_fut = await _wait(service, "t1", pub1)
        assert pub1_fut.state == DONE
        assert runtime.named("sync_weights_to_sampler") == [{"weight_version": 1}]
        assert backend.live_weight_version == 1

        # Base model sampling & old v0 sampling session now rejected fast with UserInputError
        with pytest.raises(UserInputError, match="base model sampling is unavailable"):
            service.create_sampling_session("t1", {"session_id": s1, "sampling_session_seq_id": 1, "model_path": None})
        with pytest.raises(UserInputError, match="superseded"):
            service.submit_sample("t1", _sample_payload(sampling_session_id=ss_v0, seq_id=0))
        with pytest.raises(UserInputError, match="stale full-FT weights"):
            service.create_sampling_session("t1", {"session_id": s1, "sampling_session_seq_id": 2, "model_path": pub0_fut.result["path"]})

        # New v1 sampling session works
        ss_v1 = pub1_fut.result["sampling_session_id"]
        s_req1, _ = service.submit_sample("t1", _sample_payload(sampling_session_id=ss_v1, seq_id=0))
        assert (await _wait(service, "t1", s_req1)).state == DONE

    async def test_waiting_sample_rejected_when_sync_advances_version(self, full_ft_env) -> None:
        service, backend, runtime = full_ft_env
        s1 = service.create_session("t1")
        req, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
        await _wait(service, "t1", req)

        # Hold one active reader so the writer (publish_sampler_weights) waits to drain
        runtime.sample_started = asyncio.Event()
        runtime.sample_gate = asyncio.Event()
        ss0 = service.create_sampling_session("t1", {"session_id": s1, "sampling_session_seq_id": 0, "model_path": None})
        inflight_req, _ = service.submit_sample("t1", _sample_payload(sampling_session_id=ss0, seq_id=0))
        await asyncio.wait_for(runtime.sample_started.wait(), timeout=2.0)

        # Trigger optim_step + save_weights_for_sampler (writer will queue on SamplerGate)
        opt = service.submit("t1", "optim_step", {"model_id": m1, "seq_id": 1, "adam_params": dict(ADAM)})
        await _wait(service, "t1", opt)
        pub = service.submit("t1", "save_weights_for_sampler", {"model_id": m1, "seq_id": 2, "sampler_path": None, "ttl_seconds": None})
        for _ in range(50):
            if backend.sampler_gate.writer_active:
                break
            await asyncio.sleep(0.005)
        assert backend.sampler_gate.writer_active

        # Enqueue a second sample against ss0 (v0) while writer is draining; passes submit_sample (still v0!)
        # then blocks behind SamplerGate until sync completes and bumps to v1
        waiting_req, _ = service.submit_sample("t1", _sample_payload(sampling_session_id=ss0, seq_id=1))
        await asyncio.sleep(0.02)

        # Release the in-flight sample -> sync advances v0 -> v1 -> waiting sample wakes and MUST fail as stale
        runtime.sample_gate.set()
        assert (await _wait(service, "t1", inflight_req)).state == DONE
        assert (await _wait(service, "t1", pub)).state == DONE
        waiting_fut = await _wait(service, "t1", waiting_req)
        assert waiting_fut.state == FAILED
        assert waiting_fut.error_category == "user"
        assert "superseded" in waiting_fut.error


class TestSamplerGateAndColocate:
    async def test_writer_preference_and_cancellation_leak_free(self) -> None:
        gate = SamplerGate()
        events: list[str] = []
        r1_entered = asyncio.Event()
        r1_release = asyncio.Event()

        async def reader1():
            async with gate.reader():
                events.append("r1-in")
                r1_entered.set()
                await r1_release.wait()
                events.append("r1-out")

        async def writer():
            async with gate.exclusive():
                events.append("w-in")
                await asyncio.sleep(0.01)
                events.append("w-out")

        async def reader2():
            async with gate.reader():
                events.append("r2-in")

        t_r1 = asyncio.create_task(reader1())
        await r1_entered.wait()
        t_w = asyncio.create_task(writer())
        await asyncio.sleep(0.01)
        assert gate.writer_active

        # Reader2 and a cancelled reader3 queue behind writer
        t_r2 = asyncio.create_task(reader2())
        t_r3 = asyncio.create_task(reader2())
        await asyncio.sleep(0.01)
        t_r3.cancel()
        with suppress(asyncio.CancelledError):
            await t_r3

        r1_release.set()
        await asyncio.gather(t_r1, t_w, t_r2)
        assert events.index("w-out") < events.index("r2-in")
        assert gate.active_readers == 0 and not gate.writer_active and gate.waiting_writers == 0

    async def test_drain_timeout_triggers_abort_callback(self, tmp_path: Path) -> None:
        service, _, runtime = _make_full_ft_service(tmp_path, drain_timeout_s=0.05)
        run_task = asyncio.create_task(service.run())
        try:
            s1 = service.create_session("t1")
            req, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
            await _wait(service, "t1", req)

            runtime.sample_started = asyncio.Event()
            runtime.sample_gate = asyncio.Event()
            ss0 = service.create_sampling_session("t1", {"session_id": s1, "sampling_session_seq_id": 0, "model_path": None})
            stuck_req, _ = service.submit_sample("t1", _sample_payload(sampling_session_id=ss0, seq_id=0))
            await asyncio.wait_for(runtime.sample_started.wait(), timeout=2.0)

            await _wait(service, "t1", service.submit("t1", "optim_step", {"model_id": m1, "seq_id": 1, "adam_params": dict(ADAM)}))
            pub = service.submit("t1", "save_weights_for_sampler", {"model_id": m1, "seq_id": 2, "sampler_path": None, "ttl_seconds": None})
            pub_fut = await _wait(service, "t1", pub)
            assert pub_fut.state == DONE
            assert runtime.aborted == 1
            stuck_fut = await _wait(service, "t1", stuck_req)
            assert stuck_fut.state == FAILED
        finally:
            run_task.cancel()
            with suppress(asyncio.CancelledError):
                await run_task

    async def test_colocate_transitions_between_training_and_sampling_without_deadlock(self, colocate_env) -> None:
        service, _, runtime = colocate_env
        s1 = service.create_session("t1")
        assert runtime.gpu_owner == "sampling"

        # create_model -> training
        req, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
        await _wait(service, "t1", req)
        assert runtime.gpu_owner == "training"

        # sample while GPU is in training -> SamplerGate triggers ensure_sampling_owner -> sampling
        ss0 = service.create_sampling_session("t1", {"session_id": s1, "sampling_session_seq_id": 0, "model_path": None})
        s_req, _ = service.submit_sample("t1", _sample_payload(sampling_session_id=ss0, seq_id=0))
        assert (await _wait(service, "t1", s_req)).state == DONE
        assert runtime.gpu_owner == "sampling"

        # forward_backward -> back to training
        fb = service.submit("t1", "forward_backward", _fb_payload(m1, 1))
        await _wait(service, "t1", fb)
        assert runtime.gpu_owner == "training"

        # optim_step + save_weights_for_sampler -> sync leaves GPU in sampling
        opt = service.submit("t1", "optim_step", {"model_id": m1, "seq_id": 2, "adam_params": dict(ADAM)})
        pub = service.submit("t1", "save_weights_for_sampler", {"model_id": m1, "seq_id": 3, "sampler_path": None, "ttl_seconds": None})
        await _wait(service, "t1", opt)
        assert (await _wait(service, "t1", pub)).state == DONE
        assert runtime.gpu_owner == "sampling"


class TestFullFTCheckpointsAndResume:
    async def test_save_and_create_model_from_state_with_and_without_optimizer(self, full_ft_env) -> None:
        service, _, runtime = full_ft_env
        s1 = service.create_session("t1")
        req, m1 = service.create_model(
            "t1",
            {
                "base_model": "Qwen/Qwen3.8-27B",
                "session_id": s1,
                "model_seq_id": 0,
                "user_metadata": {"renderer_name": "qwen3_5_disable_thinking"},
            },
        )
        await _wait(service, "t1", req)
        await _wait(service, "t1", service.submit("t1", "optim_step", {"model_id": m1, "seq_id": 1, "adam_params": dict(ADAM)}))

        save_req = service.submit("t1", "save_state", {"model_id": m1, "seq_id": 2, "name": "ckpt-1", "overwrite": False, "ttl_seconds": None})
        save_fut = await _wait(service, "t1", save_req)
        assert save_fut.state == DONE
        state_path = save_fut.result["path"]
        assert state_path == f"tinker://{m1}/weights/ckpt-1"

        # weights_info returns is_lora=False, lora_rank=None
        info = service.weights_info("t1", state_path)
        assert info["is_lora"] is False and info["lora_rank"] is None and info["base_model"] == "Qwen/Qwen3.8-27B"

        # Unload m1, then resume via create_model_from_state (idempotent on session_id + model_seq_id)
        await _wait(service, "t1", service.unload_model("t1", m1))

        resume_payload = {
            "session_id": s1,
            "model_seq_id": 7,
            "base_model": "Qwen/Qwen3.8-27B",
            "user_metadata": {"renderer_name": "qwen3_5_disable_thinking"},
            "path": state_path,
            "optimizer": True,
            "weights_access_token": None,
        }
        r_req1, r_model1 = service.create_model_from_state("t1", resume_payload)
        r_req2, r_model2 = service.create_model_from_state("t1", resume_payload)
        assert r_model1 == f"{s1}:train:7"
        assert r_model2 == r_model1
        assert r_req2 == r_req1

        r_fut = await _wait(service, "t1", r_req1)
        assert r_fut.state == DONE
        assert r_fut.result == {"op": "load_state", "path": state_path, "model_id": f"{s1}:train:7"}
        assert runtime.named("load_tinker_state")[-1]["load_optimizer"] is True

        # Unload and resume with optimizer=False
        await _wait(service, "t1", service.unload_model("t1", r_model1))
        r_req3, r_model3 = service.create_model_from_state("t1", {**resume_payload, "model_seq_id": 8, "optimizer": False})
        assert (await _wait(service, "t1", r_req3)).state == DONE
        assert runtime.named("load_tinker_state")[-1]["load_optimizer"] is False

        # Save from resumed model (model_id has colons!) and verify parse_tinker_path & weights_info work
        save2 = service.submit("t1", "save_state", {"model_id": r_model3, "seq_id": 1, "name": "ckpt-2", "overwrite": False, "ttl_seconds": None})
        save2_fut = await _wait(service, "t1", save2)
        assert save2_fut.state == DONE
        assert save2_fut.result["path"] == f"tinker://{s1}:train:8/weights/ckpt-2"
        assert service.weights_info("t1", save2_fut.result["path"])["is_lora"] is False

    async def test_create_model_from_state_rejects_mismatched_and_corrupt_checkpoints_cleanly(self, full_ft_env, tmp_path: Path) -> None:
        service, backend, runtime = full_ft_env
        s1 = service.create_session("t1")

        # 1. Missing checkpoint -> fails future as user error & frees slot without bumping live_weight_version
        v0 = backend.live_weight_version
        bad_req, _ = service.create_model_from_state(
            "t1",
            {"session_id": s1, "model_seq_id": 0, "base_model": None, "path": "tinker://missing/weights/x", "optimizer": False},
        )
        bad_fut = await _wait(service, "t1", bad_req)
        assert bad_fut.state == FAILED and bad_fut.error_category == "user"
        assert service.free_slots == {0}
        assert backend.live_weight_version == v0

        # 2. Mismatched base_model in manifest (regression test for manifest.get("base_model") quoting bug!)
        bad_root = Path(service.config.checkpoint_root) / "other-model" / "weights"
        commit_metadata_checkpoint(
            str(bad_root),
            "wrong-base",
            "8b1a9953c4611296a827abf8c47804d7",  # will be overwritten with real digest below
            {"metadata": {"is_lora": False, "base_model": "Qwen/Other-7B"}},
            overwrite=True,
        )
        # Re-commit with tenant t1 digest
        from miles.tinker.core.utils import tenant_digest
        commit_metadata_checkpoint(
            str(bad_root),
            "wrong-base",
            tenant_digest("t1"),
            {"metadata": {"is_lora": False, "base_model": "Qwen/Other-7B"}},
            overwrite=True,
        )
        mm_req, _ = service.create_model_from_state(
            "t1",
            {"session_id": s1, "model_seq_id": 1, "base_model": None, "path": "tinker://other-model/weights/wrong-base", "optimizer": False},
        )
        mm_fut = await _wait(service, "t1", mm_req)
        assert mm_fut.state == FAILED and mm_fut.error_category == "user"
        assert "Qwen/Other-7B" in mm_fut.error
        assert service.free_slots == {0}

        # 3. Trainer-side validation failure (returns {"error": ..., "error_category": "user"})
        commit_metadata_checkpoint(
            str(bad_root),
            "corrupt",
            tenant_digest("t1"),
            {"metadata": {"is_lora": False, "base_model": "Qwen/Qwen3.8-27B", "base_model_fingerprint": "fp-qwen38-27b"}},
            overwrite=True,
        )
        runtime.load_error = {"error": "checkpoint missing torch_dist", "error_category": "user"}
        c_req, _ = service.create_model_from_state(
            "t1",
            {"session_id": s1, "model_seq_id": 2, "base_model": None, "path": "tinker://other-model/weights/corrupt", "optimizer": False},
        )
        c_fut = await _wait(service, "t1", c_req)
        assert c_fut.state == FAILED and c_fut.error_category == "user"
        assert "missing torch_dist" in c_fut.error
        assert service.free_slots == {0}

    async def test_save_weights_external_rejects_age_encryption_and_exports_hf(self, full_ft_env) -> None:
        service, _, _ = full_ft_env
        s1 = service.create_session("t1")
        req, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
        await _wait(service, "t1", req)

        # age encryption rejected
        bad_ext = service.submit(
            "t1",
            "save_weights_external",
            {"model_id": m1, "seq_id": 1, "name": "enc", "ttl_seconds": None, "age_encryption_recipients": ["age1abc"]},
        )
        bad_fut = await _wait(service, "t1", bad_ext)
        assert bad_fut.state == FAILED and bad_fut.error_category == "user"

        # plain HF export succeeds
        ok_ext = service.submit(
            "t1",
            "save_weights_external",
            {"model_id": m1, "seq_id": 2, "name": "hf-v1", "ttl_seconds": None, "age_encryption_recipients": []},
        )
        ok_fut = await _wait(service, "t1", ok_ext)
        assert ok_fut.state == DONE
        assert ok_fut.result["path"] == f"tinker://{m1}/external_weights/hf-v1"
        assert ok_fut.result["size_bytes"] == 10


class TestFullFTResetToBaseSync:
    async def test_reset_to_base_syncs_base_weights_to_sampler_and_rejects_old_base_session(self, full_ft_env) -> None:
        service, backend, runtime = full_ft_env
        s1 = service.create_session("t1")

        # v0: initial base_model sampling works
        base_sess_v0 = service.create_sampling_session(
            "t1", {"session_id": s1, "sampling_session_seq_id": 0, "model_path": None}
        )
        r0_id, _ = service.submit_sample("t1", _sample_payload(sampling_session_id=base_sess_v0, seq_id=0))
        assert (await _wait(service, "t1", r0_id)).state == DONE

        # Model A trains & publishes weights (v1), then unloads (v2)
        req_a, m_a = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
        await _wait(service, "t1", req_a)
        await _wait(service, "t1", service.submit("t1", "optim_step", {"model_id": m_a, "seq_id": 1, "adam_params": dict(ADAM)}))
        await _wait(
            service,
            "t1",
            service.submit(
                "t1",
                "save_weights_for_sampler",
                {"model_id": m_a, "seq_id": 2, "name": "a-step1", "sampler_path": None, "ttl_seconds": None},
            ),
        )
        assert runtime.named("sync_weights_to_sampler") == [{"weight_version": 1}]
        assert backend.live_weight_version == 1

        u_req = service.unload_model("t1", m_a)
        assert (await _wait(service, "t1", u_req)).state == DONE
        assert backend.live_weight_version == 2
        assert backend._engine_is_base is False

        # Model B triggers reset_to_base AND pushes restored base weights to SGLang (v3)
        req_b, m_b = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 1})
        assert (await _wait(service, "t1", req_b)).state == DONE
        assert len(runtime.named("reset_to_base")) == 1
        assert runtime.named("sync_weights_to_sampler") == [{"weight_version": 1}, {"weight_version": 3}]
        assert backend.live_weight_version == 3
        assert backend._engine_is_base is True

        # Old v0 base_model sampling session must remain rejected (0 != 3)
        with pytest.raises(UserInputError, match="superseded"):
            service.submit_sample("t1", _sample_payload(sampling_session_id=base_sess_v0, seq_id=1))

        # Fresh v3 base_model sampling session works immediately
        base_sess_v3 = service.create_sampling_session(
            "t1", {"session_id": s1, "sampling_session_seq_id": 1, "model_path": None}
        )
        r3_id, _ = service.submit_sample("t1", _sample_payload(sampling_session_id=base_sess_v3, seq_id=0))
        assert (await _wait(service, "t1", r3_id)).state == DONE

        # Model B Step-0 save_weights_for_sampler skips redundant sync
        sw_b = await _wait(
            service,
            "t1",
            service.submit(
                "t1",
                "save_weights_for_sampler",
                {"model_id": m_b, "seq_id": 1, "name": "b-step0", "sampler_path": None, "ttl_seconds": None},
            ),
        )
        assert sw_b.state == DONE
        assert runtime.named("sync_weights_to_sampler") == [{"weight_version": 1}, {"weight_version": 3}]

    async def test_reset_to_base_sync_failure_does_not_mark_engine_as_base(self, full_ft_env) -> None:
        _, backend, runtime = full_ft_env
        backend._weights_dirty = True
        backend._engine_is_base = False
        backend._trainer_matches_engine = False

        async def _boom(weight_version: int) -> None:
            raise RuntimeError(f"nccl timeout at v{weight_version}")

        runtime.sync_weights_to_sampler = _boom
        from miles.tinker.core.types import ModelRecord

        rec = ModelRecord(model_id="m-fail", base_model="Qwen/Qwen3.8-27B", tenant="t1", session_id="s1", slot=0, lora_rank=None, lora_alpha=None, create_request_id="r1", is_lora=False)
        with pytest.raises(RuntimeError, match="nccl timeout"):
            await backend.init_model(rec)

        assert backend._weights_dirty is False
        assert backend._engine_is_base is False
        assert backend._trainer_matches_engine is False

    async def test_full_ft_rejects_inflight_sampler_save_without_mutating_state(self, full_ft_env) -> None:
        service, backend, runtime = full_ft_env
        s1 = service.create_session("t1")
        req, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
        assert (await _wait(service, "t1", req)).state == DONE

        # Even if GatewayConfig.supports_inflight defaults to True, FullFTGatewayBackend rejects kind='inflight'.
        pub_req = service.submit(
            "t1",
            "save_weights_for_sampler",
            {"model_id": m1, "seq_id": 1, "sampler_path": None, "kind": "inflight", "ttl_seconds": None},
        )
        fut = await _wait(service, "t1", pub_req)
        assert fut.state == FAILED
        assert fut.error_category == "user"
        assert "inflight" in fut.error
        assert backend.live_weight_version == 0
        assert runtime.named("sync_weights_to_sampler") == []

    async def test_adversarial_p0_p1_gateway_invariants(self, tmp_path: Path) -> None:
        # 1. Explicit model_path override alongside sampling_session_id must be validated/rejected
        service, backend, runtime = _make_full_ft_service(tmp_path)
        run_task = asyncio.create_task(service.run())
        try:
            s1 = service.create_session("t1")
            req, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
            assert (await _wait(service, "t1", req)).state == DONE
            sess = service.create_sampling_session("t1", {"session_id": s1, "sampling_session_seq_id": 0, "model_path": None})
            with pytest.raises(UserInputError, match="unknown checkpoint"):
                service.submit_sample(
                    "t1",
                    _sample_payload(
                        sampling_session_id=sess,
                        seq_id=0,
                        model_path=f"tinker://{m1}/sampler_weights/never-published",
                    ),
                )

            # 2. Deleting the live sampler checkpoint evicts it from _live_sampler_paths
            pub_req = service.submit(
                "t1",
                "save_weights_for_sampler",
                {"model_id": m1, "seq_id": 1, "sampler_path": "s1", "ttl_seconds": None},
            )
            pub_fut = await _wait(service, "t1", pub_req)
            assert pub_fut.state == DONE
            live_path = pub_fut.result["path"]
            assert live_path in backend._live_sampler_paths
            await service.delete_checkpoint("t1", m1, "sampler_weights/s1")
            assert live_path not in backend._live_sampler_paths
            with pytest.raises(UserInputError, match="unknown checkpoint"):
                service.submit_sample("t1", _sample_payload(model_path=live_path))

            # 3. Draining rejects new creates and samples cleanly
            service.request_drain()
            with pytest.raises(UserInputError, match="draining"):
                service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 9})
            with pytest.raises(UserInputError, match="draining"):
                service.submit_sample("t1", _sample_payload(sampling_session_id=sess, seq_id=1))
        finally:
            run_task.cancel()
            with suppress(asyncio.CancelledError):
                await run_task

    async def test_colocate_offload_train_rejects_sampling_with_uncommitted_grads(self, colocate_env) -> None:
        service, _, _ = colocate_env
        s1 = service.create_session("t1")
        req, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
        assert (await _wait(service, "t1", req)).state == DONE

        # Accumulate grads without calling optim_step
        fb_req = service.submit("t1", "forward_backward", _fb_payload(m1, seq_id=1))
        assert (await _wait(service, "t1", fb_req)).state == DONE

        # Publishing sampler weights while grads are uncommitted must fail cleanly instead of dropping grads
        pub_req = service.submit(
            "t1",
            "save_weights_for_sampler",
            {"model_id": m1, "seq_id": 2, "sampler_path": "dirty", "ttl_seconds": None},
        )
        pub_fut = await _wait(service, "t1", pub_req)
        assert pub_fut.state == FAILED and pub_fut.error_category == "user"
        assert "uncommitted gradients" in pub_fut.error

        # Once optim_step commits grads, save_weights_for_sampler succeeds
        opt_req = service.submit("t1", "optim_step", {"model_id": m1, "seq_id": 3, "adam_params": dict(ADAM)})
        assert (await _wait(service, "t1", opt_req)).state == DONE
        pub_req2 = service.submit(
            "t1",
            "save_weights_for_sampler",
            {"model_id": m1, "seq_id": 4, "sampler_path": "clean", "ttl_seconds": None},
        )
        assert (await _wait(service, "t1", pub_req2)).state == DONE

    async def test_create_model_init_blocks_premature_commands_and_cancel_fails_synchronously(self, tmp_path: Path) -> None:
        service, backend, runtime = _make_full_ft_service(tmp_path)
        init_started = asyncio.Event()
        release_init = asyncio.Event()
        orig_init = backend.init_model

        async def _slow_init(record):
            init_started.set()
            await release_init.wait()
            await orig_init(record)

        backend.init_model = _slow_init
        run_task = asyncio.create_task(service.run())
        try:
            s1 = service.create_session("t1")
            create_req, m1 = service.create_model("t1", {"base_model": "Qwen/Qwen3.8-27B", "session_id": s1, "model_seq_id": 0})
            await asyncio.wait_for(init_started.wait(), timeout=2.0)

            # Submit optim_step while init_model is still running; scheduler must NOT execute it early
            opt_req = service.submit("t1", "optim_step", {"model_id": m1, "seq_id": 1, "adam_params": dict(ADAM)})
            await asyncio.sleep(0.02)
            assert runtime.named("optim_step") == []
            assert service.retrieve_future("t1", opt_req).state != DONE

            release_init.set()
            assert (await _wait(service, "t1", create_req)).state == DONE
            assert (await _wait(service, "t1", opt_req)).state == DONE

            # Pre-start cancel() must settle the future synchronously
            runtime.sample_gate = asyncio.Event()
            sess = service.create_sampling_session("t1", {"session_id": s1, "sampling_session_seq_id": 0, "model_path": None})
            sample_req, _ = service.submit_sample("t1", _sample_payload(sampling_session_id=sess, seq_id=0))
            service.cancel("t1", sample_req)
            fut = service.retrieve_future("t1", sample_req)
            assert fut.state == FAILED and fut.settled.is_set()
        finally:
            if runtime.sample_gate is not None:
                runtime.sample_gate.set()
            run_task.cancel()
            with suppress(asyncio.CancelledError):
                await run_task

    async def test_sampler_gate_bounds_post_abort_wait(self) -> None:
        gate = SamplerGate()
        aborted = False

        async def _on_timeout() -> None:
            nonlocal aborted
            aborted = True

        async with gate.reader():
            with pytest.raises(TimeoutError, match="did not finish after abort"):
                async with gate.exclusive(drain_timeout_s=0.05, on_drain_timeout=_on_timeout):
                    pass
        assert aborted is True

"""Unit tests for MilesFullFTRuntime and atomic Full-FT checkpoint helpers."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from miles.tinker import runtime as tinker_runtime
from miles.tinker.core.types import OwnershipError, UserInputError
from miles.tinker.core.utils import tenant_digest
from miles.tinker.runtime import (
    MilesFullFTRuntime,
    commit_metadata_checkpoint,
    commit_staged_checkpoint,
    resolve_full_ft_checkpoint,
)
from miles.utils import object_store


class _FakeTrainer:
    def __init__(self, *, fail_update: bool = False) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.fail_update = fail_update
        self.load_results: list = [{"format": "miles_full_ft_torch_dist", "version": 1}, None]

    async def has_errored_cell(self) -> bool:
        return False

    async def onload(self) -> None:
        self.calls.append(("trainer.onload", {}))

    async def offload(self) -> None:
        self.calls.append(("trainer.offload", {}))

    async def clear_memory(self) -> None:
        self.calls.append(("trainer.clear_memory", {}))

    async def update_weights(self, *, info, rollout_id: int):
        self.calls.append(("trainer.update_weights", {"rollout_id": rollout_id}))
        if self.fail_update:
            raise RuntimeError("nccl failure")
        return SimpleNamespace(weight_version=rollout_id, failed_cell_ids=())

    async def forward_backward(self, *, batch_id: int, data_ref):
        self.calls.append(("trainer.forward_backward", {"batch_id": batch_id, "data_ref": data_ref}))
        return [{"per_datum": [{"sample_index": 0, "loss": 1.25, "logprobs": torch.tensor([-0.5, -0.25])}]}]

    async def save_tinker_state(self, **kwargs):
        self.calls.append(("trainer.save_tinker_state", kwargs))
        return [{"staging_dir": "/tmp/stage", "size_bytes": 42, "manifest": {"version": 1}}, None]

    async def load_tinker_state(self, **kwargs):
        self.calls.append(("trainer.load_tinker_state", kwargs))
        return list(self.load_results)

    async def reset_to_base(self):
        self.calls.append(("trainer.reset_to_base", {}))
        return [None, None]

    async def export_tinker_hf(self, **kwargs):
        self.calls.append(("trainer.export_tinker_hf", kwargs))
        return [{"staging_dir": "/tmp/hf-stage", "size_bytes": 99, "manifest": {"version": 1}}, None]


class _FakeInferenceController:
    def __init__(self, log: list) -> None:
        self.log = log

    async def start_update_weights(self):
        self.log.append(("ic.start_update_weights", {}))
        return SimpleNamespace(snapshot_cell_id_to_hashes={"cell-0": "hash-0"})

    async def end_update_weights(self, **kwargs):
        self.log.append(("ic.end_update_weights", kwargs))
        return []

    async def abort_update_weights(self):
        self.log.append(("ic.abort_update_weights", {}))

    async def onload_weights(self):
        self.log.append(("ic.onload_weights", {}))

    async def onload_kv(self):
        self.log.append(("ic.onload_kv", {}))

    async def offload_kv(self):
        self.log.append(("ic.offload_kv", {}))

    async def offload_weights(self):
        self.log.append(("ic.offload_weights", {}))

    async def offload(self, *, tags):
        self.log.append(("ic.offload", {"tags": tags}))

    async def flush_cache(self):
        self.log.append(("ic.flush_cache", {}))

    async def pause_generation(self, *, mode: str):
        self.log.append(("ic.pause_generation", {"mode": mode}))

    async def continue_generation(self):
        self.log.append(("ic.continue_generation", {}))

    async def abort_all(self):
        self.log.append(("ic.abort_all", {}))

    async def prepare_rollout(self, rollout_id: int, model_id: str | None = None):
        self.log.append(("ic.prepare_rollout", {"rollout_id": rollout_id, "model_id": model_id}))


class TestMilesFullFTRuntime:
    async def test_forward_backward_omits_adapter_slots_and_pads_dp(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stored: dict = {}

        class _FakeStore:
            def put(self, *, value, value_spec):
                stored["value"] = value
                return "ref-1"

            def remove(self, ref):
                stored["removed"] = ref

        monkeypatch.setattr(object_store, "get_instance", lambda: _FakeStore())
        trainer = _FakeTrainer()
        ic = _FakeInferenceController(trainer.calls)
        rt = MilesFullFTRuntime(trainer, ic, "http://router:30000", dp_size=2)

        datum = {"tokens": [1, 2], "target_tokens": [2, 3], "target_len": 2, "weights": [1.0, 1.0]}
        out = await rt.forward_backward(1, [(0, datum)], "cross_entropy", {})
        assert len(out) == 1
        assert "adapter_slots" not in stored["value"]
        assert stored["value"]["dynamic_global_batch_size"] == 2
        assert stored["value"]["loss_masks"] == [[1, 1], [0, 0]]
        assert stored["removed"] == "ref-1"

    async def test_initial_weight_sync_and_disagg_sync_do_not_double_pause(self) -> None:
        trainer = _FakeTrainer()
        ic = _FakeInferenceController(trainer.calls)
        rt = MilesFullFTRuntime(trainer, ic, "http://router:30000", colocate=False, offload_rollout=False)

        await rt.initial_weight_sync()
        names = [name for name, _ in trainer.calls]
        assert names == [
            "ic.start_update_weights",
            "trainer.update_weights",
            "ic.end_update_weights",
            "ic.prepare_rollout",
        ]
        assert trainer.calls[-2][1]["weight_version"] == "0"
        assert trainer.calls[-1][1]["rollout_id"] == 0
        assert rt.gpu_owner == "sampling"

        trainer.calls.clear()
        await rt.sync_weights_to_sampler(weight_version=1)
        names = [name for name, _ in trainer.calls]
        assert names == [
            "ic.start_update_weights",
            "trainer.update_weights",
            "ic.end_update_weights",
            "ic.prepare_rollout",
        ]
        assert trainer.calls[-2][1]["weight_version"] == "1"
        assert trainer.calls[-1][1]["rollout_id"] == 1
        assert "ic.pause_generation" not in names

    async def test_sync_aborts_inference_controller_on_trainer_failure(self) -> None:
        trainer = _FakeTrainer(fail_update=True)
        ic = _FakeInferenceController(trainer.calls)
        rt = MilesFullFTRuntime(trainer, ic, "http://router:30000")

        with pytest.raises(RuntimeError, match="nccl failure"):
            await rt.sync_weights_to_sampler(weight_version=2)
        names = [name for name, _ in trainer.calls]
        assert names == ["ic.start_update_weights", "trainer.update_weights", "ic.abort_update_weights"]

    @pytest.mark.parametrize("peak_device", ["cpu", "gpu"])
    async def test_colocate_handoff_sequences(self, peak_device: str) -> None:
        trainer = _FakeTrainer()
        ic = _FakeInferenceController(trainer.calls)
        rt = MilesFullFTRuntime(
            trainer,
            ic,
            "http://router:30000",
            colocate=True,
            offload_train=True,
            offload_rollout=True,
            colocate_memory_peak_device=peak_device,
        )
        await rt.initial_weight_sync()
        assert [name for name, _ in trainer.calls] == [
            "ic.start_update_weights",
            "trainer.update_weights",
            "ic.end_update_weights",
            "ic.onload_kv",
            "ic.prepare_rollout",
        ]

        trainer.calls.clear()
        await rt.ensure_gpu_owner("training")
        assert rt.gpu_owner == "training"
        if peak_device == "gpu":
            assert [name for name, _ in trainer.calls] == ["ic.offload_kv", "trainer.onload", "ic.offload_weights"]
        else:
            assert [name for name, _ in trainer.calls] == ["ic.offload", "trainer.onload"]

        trainer.calls.clear()
        await rt.sync_weights_to_sampler(weight_version=1)
        assert rt.gpu_owner == "sampling"
        names = [name for name, _ in trainer.calls]
        if peak_device == "gpu":
            assert names == [
                "trainer.clear_memory",
                "ic.onload_weights",
                "trainer.offload",
                "ic.start_update_weights",
                "trainer.update_weights",
                "ic.end_update_weights",
                "ic.onload_kv",
                "ic.prepare_rollout",
            ]
        else:
            assert names == [
                "trainer.offload",
                "ic.onload_weights",
                "ic.start_update_weights",
                "trainer.update_weights",
                "ic.end_update_weights",
                "ic.onload_kv",
                "ic.prepare_rollout",
            ]

        # Return to sampling directly (without weight broadcast)
        await rt.ensure_gpu_owner("training")
        trainer.calls.clear()
        await rt.ensure_gpu_owner("sampling")
        assert [name for name, _ in trainer.calls] == [
            "trainer.offload",
            "ic.onload_weights",
            "ic.onload_kv",
            "ic.prepare_rollout",
        ]
        assert trainer.calls[-1][1]["rollout_id"] == 1

    async def test_colocate_gpu_peak_skips_onload_weights_when_offload_rollout_disabled(self) -> None:
        trainer = _FakeTrainer()
        ic = _FakeInferenceController(trainer.calls)
        rt = MilesFullFTRuntime(
            trainer,
            ic,
            "http://router:30000",
            colocate=True,
            offload_train=True,
            offload_rollout=False,
            colocate_memory_peak_device="gpu",
        )
        await rt.ensure_gpu_owner("training")
        trainer.calls.clear()
        await rt.sync_weights_to_sampler(weight_version=1)
        call_names = [name for name, _ in trainer.calls]
        assert "ic.onload_weights" not in call_names
        assert "ic.onload_kv" not in call_names
        assert call_names[:2] == ["trainer.clear_memory", "trainer.offload"]

    async def test_colocate_sync_while_sampling_offloads_and_reloads_kv_when_offload_rollout(self) -> None:
        trainer = _FakeTrainer()
        ic = _FakeInferenceController(trainer.calls)
        rt = MilesFullFTRuntime(
            trainer,
            ic,
            "http://router:30000",
            colocate=True,
            offload_train=True,
            offload_rollout=True,
        )
        assert rt.gpu_owner == "sampling"
        await rt.sync_weights_to_sampler(weight_version=3)
        assert [name for name, _ in trainer.calls] == [
            "ic.offload_kv",
            "ic.start_update_weights",
            "trainer.update_weights",
            "ic.end_update_weights",
            "ic.onload_kv",
            "ic.prepare_rollout",
        ]
        assert trainer.calls[-1][1]["rollout_id"] == 3
        assert trainer.calls[3][1]["weight_version"] == "3"

    async def test_broadcast_aborts_on_empty_cells_or_missing_weight_version(self) -> None:
        trainer = _FakeTrainer()
        ic = _FakeInferenceController(trainer.calls)

        async def _empty_start():
            trainer.calls.append(("ic.start_update_weights", {}))
            return SimpleNamespace(snapshot_cell_id_to_hashes={})

        ic.start_update_weights = _empty_start
        rt = MilesFullFTRuntime(trainer, ic, "http://router:30000")
        with pytest.raises(RuntimeError, match="no updatable inference engine cells"):
            await rt.sync_weights_to_sampler(weight_version=1)
        assert [name for name, _ in trainer.calls] == ["ic.start_update_weights", "ic.abort_update_weights"]

    async def test_state_rpcs_and_sample_omits_lora_path(self, monkeypatch: pytest.MonkeyPatch) -> None:
        sent_payloads: list[dict] = []

        async def _fake_post(url: str, payload: dict):
            sent_payloads.append({"url": url, "payload": payload})
            return {
                "meta_info": {
                    "output_token_logprobs": [(-0.2, 42)],
                    "finish_reason": {"type": "stop"},
                }
            }

        monkeypatch.setattr(tinker_runtime, "post", _fake_post)
        trainer = _FakeTrainer()
        ic = _FakeInferenceController(trainer.calls)
        rt = MilesFullFTRuntime(trainer, ic, "http://router:30000")

        res = await rt.sample(
            {
                "prompt_tokens": [1, 2],
                "num_samples": 1,
                "sampling_params": {"max_tokens": 4, "temperature": 0.7, "top_p": 1.0, "top_k": -1, "seed": None, "stop": None},
                "prompt_logprobs": False,
                "topk_prompt_logprobs": 0,
            }
        )
        assert res["sequences"][0]["tokens"] == [42]
        assert "lora_path" not in sent_payloads[0]["payload"]
        assert "lora_backfill_paths" not in sent_payloads[0]["payload"]

        saved = await rt.save_tinker_state(root="/r", name="n", tenant_digest="d", metadata={})
        assert saved["staging_dir"] == "/tmp/stage"
        exported = await rt.export_tinker_hf(root="/r", name="n", tenant_digest="d", metadata={})
        assert exported["staging_dir"] == "/tmp/hf-stage"
        assert await rt.reset_to_base() is None
        await rt.abort_inflight_samples()
        assert trainer.calls[-1][0] == "ic.abort_all"

        trainer.load_results = [{"error": "bad ckpt", "error_category": "user"}, {"error": "bad ckpt", "error_category": "user"}]
        err = await rt.load_tinker_state(path="/p", load_optimizer=True, expected_metadata={})
        assert err == {"error": "bad ckpt", "error_category": "user"}


class TestAtomicFullFTCheckpoints:
    def test_commit_resolve_ownership_and_corrupt_manifest(self, tmp_path: Path) -> None:
        root = tmp_path / "m1" / "weights"
        staging = root / ".tmp-123"
        (staging / "torch_dist").mkdir(parents=True)
        (staging / "torch_dist" / "w.pt").write_bytes(b"abc")
        digest = tenant_digest("tenant-a")

        commit_id = commit_staged_checkpoint(
            str(root), "s1", str(staging), digest, {"format": "miles_full_ft_torch_dist", "version": 1}, overwrite=False
        )
        assert not staging.exists()
        resolved = resolve_full_ft_checkpoint(str(root), "s1", "tenant-a")
        assert resolved is not None and resolved["commit_id"] == commit_id
        assert resolved["manifest"]["format"] == "miles_full_ft_torch_dist"

        with pytest.raises(OwnershipError):
            resolve_full_ft_checkpoint(str(root), "s1", "tenant-b")

        # Corrupt manifest raises UserInputError
        (Path(resolved["path"]) / "manifest.json").write_text("{not-json")
        with pytest.raises(UserInputError, match="cannot read checkpoint"):
            resolve_full_ft_checkpoint(str(root), "s1", "tenant-a")

        # Metadata-only checkpoint roundtrip
        commit_metadata_checkpoint(str(root), "m-only", digest, {"weight_version": 3}, overwrite=False)
        res2 = resolve_full_ft_checkpoint(str(root), "m-only", "tenant-a")
        assert res2 is not None and res2["manifest"]["weight_version"] == 3

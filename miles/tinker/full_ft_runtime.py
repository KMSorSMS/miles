"""Full Fine-Tuning Tinker runtime and atomic Full-FT checkpoint commit helpers."""

from __future__ import annotations

import json
import os
import secrets
import shutil
from pathlib import Path
from typing import Literal

from miles.tinker.core.types import OwnershipError, UserInputError
from miles.tinker.runtime import (
    TENANT_FILENAME,
    AdapterOwnershipError,
    UncommittedAdapterDir,
    _BaseMilesRuntime,
    _slot_failure,
    commit_adapter_dir,
    delete_adapter,
    delete_retired_adapters,
    resolve_adapter_dir,
    resolve_checkpoint_files,
)

FULL_FT_MANIFEST_FILENAME = "manifest.json"
_COMMIT_ID_NBYTES = 8


def _fsync_path(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def commit_staged_checkpoint(
    root: str,
    name: str,
    staging_dir: str,
    tenant_digest_hex: str,
    manifest: dict,
    *,
    overwrite: bool,
) -> str:
    """Atomically promote a trainer-written staging directory under ``root`` into a committed checkpoint."""
    root_path = Path(root)
    staging_path = Path(staging_dir)
    root_path.mkdir(parents=True, exist_ok=True)
    commit_id = secrets.token_hex(_COMMIT_ID_NBYTES)
    physical = root_path / f".{name}.{commit_id}"
    renamed = False
    try:
        os.rename(staging_path, physical)
        renamed = True
        tenant_file = physical / TENANT_FILENAME
        tenant_file.write_text(json.dumps({"tenant_digest": tenant_digest_hex}))
        manifest_file = physical / FULL_FT_MANIFEST_FILENAME
        manifest_file.write_text(
            json.dumps({**manifest, "commit_id": commit_id, "tenant_digest": tenant_digest_hex}, indent=2)
        )
        _fsync_path(tenant_file)
        _fsync_path(manifest_file)
        _fsync_path(physical)
    except BaseException:
        shutil.rmtree(physical if renamed else staging_path, ignore_errors=True)
        raise
    commit_adapter_dir(root_path, name, UncommittedAdapterDir(physical, commit_id), overwrite=overwrite)
    return commit_id


def commit_metadata_checkpoint(
    root: str,
    name: str,
    tenant_digest_hex: str,
    manifest: dict,
    *,
    overwrite: bool,
) -> str:
    """Atomically commit a lightweight metadata-only checkpoint dir (used for ephemeral Full-FT sampler refs)."""
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    commit_id = secrets.token_hex(_COMMIT_ID_NBYTES)
    physical = root_path / f".{name}.{commit_id}"
    try:
        physical.mkdir(parents=True)
        tenant_file = physical / TENANT_FILENAME
        tenant_file.write_text(json.dumps({"tenant_digest": tenant_digest_hex}))
        manifest_file = physical / FULL_FT_MANIFEST_FILENAME
        manifest_file.write_text(
            json.dumps({**manifest, "commit_id": commit_id, "tenant_digest": tenant_digest_hex}, indent=2)
        )
        _fsync_path(tenant_file)
        _fsync_path(manifest_file)
        _fsync_path(physical)
    except BaseException:
        shutil.rmtree(physical, ignore_errors=True)
        raise
    commit_adapter_dir(root_path, name, UncommittedAdapterDir(physical, commit_id), overwrite=overwrite)
    return commit_id


def resolve_full_ft_checkpoint(root: str, name: str, tenant: str | None) -> dict | None:
    """Resolve a committed Full-FT checkpoint's physical directory and manifest.json."""
    try:
        committed = resolve_adapter_dir(Path(root), name, tenant=tenant)
    except AdapterOwnershipError as error:
        raise OwnershipError(f"checkpoint {name!r} does not belong to this tenant") from error
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UserInputError(f"cannot read checkpoint {name!r}: {error}") from error
    if committed is None:
        return None
    manifest_file = committed.path / FULL_FT_MANIFEST_FILENAME
    try:
        manifest = json.loads(manifest_file.read_text())
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise UserInputError(f"cannot read checkpoint {name!r}: {error}") from error
    if not isinstance(manifest, dict):
        raise UserInputError(f"checkpoint {name!r} has invalid manifest")
    return {"path": str(committed.path), "commit_id": committed.commit_id, "manifest": manifest}


def _rollout_offload_tags(offload_rollout_level: tuple[str, ...]) -> list[str]:
    try:
        from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH, GPU_MEMORY_TYPE_KV_CACHE, GPU_MEMORY_TYPE_WEIGHTS
    except ImportError:
        GPU_MEMORY_TYPE_CUDA_GRAPH = "cuda_graph"
        GPU_MEMORY_TYPE_KV_CACHE = "kv_cache"
        GPU_MEMORY_TYPE_WEIGHTS = "weights"
    tags = [GPU_MEMORY_TYPE_CUDA_GRAPH]
    if "kv_cache" in offload_rollout_level:
        tags.append(GPU_MEMORY_TYPE_KV_CACHE)
    if "weight" in offload_rollout_level:
        tags.append(GPU_MEMORY_TYPE_WEIGHTS)
    return tags


def _rank0_or_error(worker_results: list) -> dict | None:
    for result in worker_results:
        if isinstance(result, dict) and "error" in result:
            return result
    return next((result for result in worker_results if result is not None), None)


class MilesFullFTRuntime(_BaseMilesRuntime):
    """Full Fine-Tuning Miles runtime with NCCL weight sync and optional colocated GPU handoff.

    Holds no locks of its own: callers always serialize mutations under
    TinkerService._trainer_lock -> SamplerGate.exclusive().
    """

    _include_adapter_slots = False

    def __init__(
        self,
        trainer,
        inference_controller,
        router_url: str,
        *,
        dp_size: int = 1,
        colocate: bool = False,
        offload_train: bool = False,
        offload_rollout: bool = False,
        offload_rollout_level: tuple[str, ...] | list[str] = ("kv_cache", "weight"),
        colocate_memory_peak_device: str = "cpu",
        pause_generation_mode: str = "retract",
    ) -> None:
        super().__init__(trainer, router_url, dp_size=dp_size)
        self.inference_controller = inference_controller
        self.colocate = colocate
        self.offload_train = offload_train
        self.offload_rollout = offload_rollout
        self.offload_rollout_level = tuple(offload_rollout_level)
        self.colocate_memory_peak_device = colocate_memory_peak_device
        self.pause_generation_mode = pause_generation_mode
        self.gpu_owner: Literal["sampling", "training"] = "sampling"
        self._last_weight_version: int = 0

    async def _offload_trainer(self) -> None:
        if self.offload_train:
            await self.trainer.offload()
        else:
            await self.trainer.clear_memory()

    async def _resume_inference_health_monitoring(self, *, rollout_id: int) -> None:
        prepare = getattr(self.inference_controller, "prepare_rollout", None)
        if callable(prepare):
            await prepare(rollout_id=rollout_id)

    async def _broadcast_weights(self, *, rollout_id: int) -> None:
        info = await self.inference_controller.start_update_weights()
        if not info.snapshot_cell_id_to_hashes:
            await self.inference_controller.abort_update_weights()
            raise RuntimeError("Full-FT weight broadcast found no updatable inference engine cells")
        try:
            output = await self.trainer.update_weights(info=info, rollout_id=rollout_id)
            if output.weight_version is None:
                raise RuntimeError("Full-FT trainer update_weights returned weight_version=None")
            if len(output.failed_cell_ids) >= len(info.snapshot_cell_id_to_hashes):
                raise RuntimeError(f"Full-FT weight broadcast failed on all inference cells: {output.failed_cell_ids}")
        except BaseException:
            await self.inference_controller.abort_update_weights()
            raise
        await self.inference_controller.end_update_weights(
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
            failed_cell_ids=output.failed_cell_ids,
            collect_checksums=False,
            weight_version=str(output.weight_version),
        )

    async def initial_weight_sync(self) -> None:
        """Startup NCCL broadcast so SGLang cells exit StatePendingWeights and register with router."""
        await self._broadcast_weights(rollout_id=0)
        self._last_weight_version = 0
        if self.offload_rollout:
            await self.inference_controller.onload_kv()
        await self._resume_inference_health_monitoring(rollout_id=0)
        self.gpu_owner = "sampling"

    async def ensure_gpu_owner(self, target: Literal["sampling", "training"]) -> None:
        """Transition colocated GPUs between sampling and training; no-op when not colocated."""
        if not self.colocate or self.gpu_owner == target:
            return
        if target == "training":
            if self.offload_rollout:
                if self.colocate_memory_peak_device == "gpu":
                    await self.inference_controller.offload_kv()
                    if self.offload_train:
                        await self.trainer.onload()
                    await self.inference_controller.offload_weights()
                else:
                    await self.inference_controller.offload(tags=_rollout_offload_tags(self.offload_rollout_level))
                    if self.offload_train:
                        await self.trainer.onload()
            elif self.offload_train:
                await self.trainer.onload()
            self.gpu_owner = "training"
            return

        # target == "sampling" without a weight broadcast
        await self._offload_trainer()
        if self.offload_rollout:
            await self.inference_controller.onload_weights()
            await self.inference_controller.onload_kv()
        await self._resume_inference_health_monitoring(rollout_id=self._last_weight_version)
        self.gpu_owner = "sampling"

    async def sync_weights_to_sampler(self, *, weight_version: int) -> None:
        """Broadcast full trained weights from Megatron to SGLang under SamplerGate.exclusive()."""
        if self.colocate:
            was_training = self.gpu_owner == "training"
            if was_training:
                if self.colocate_memory_peak_device == "gpu":
                    await self.trainer.clear_memory()
                    if self.offload_rollout:
                        await self.inference_controller.onload_weights()
                    await self._offload_trainer()
                else:
                    await self._offload_trainer()
                    if self.offload_rollout:
                        await self.inference_controller.onload_weights()
            elif self.offload_rollout:
                # Keep colocated KV cache offloaded across weight broadcasts (#5681).
                await self.inference_controller.offload_kv()
            else:
                await self.inference_controller.flush_cache()
            await self._broadcast_weights(rollout_id=weight_version)
            self._last_weight_version = weight_version
            if self.offload_rollout:
                await self.inference_controller.onload_kv()
            await self._resume_inference_health_monitoring(rollout_id=weight_version)
            self.gpu_owner = "sampling"
            return

        # Disaggregated GPUs: WeightUpdater owns pause_generation -> flush_cache -> broadcast -> continue_generation.
        await self._broadcast_weights(rollout_id=weight_version)
        self._last_weight_version = weight_version
        await self._resume_inference_health_monitoring(rollout_id=weight_version)
        self.gpu_owner = "sampling"

    async def abort_inflight_samples(self) -> None:
        await self.inference_controller.abort_all()

    async def reset_to_base(self) -> dict | None:
        return _slot_failure(await self.trainer.reset_to_base())

    async def save_tinker_state(self, *, root: str, name: str, tenant_digest: str, metadata: dict) -> dict:
        worker_results = await self.trainer.save_tinker_state(
            root=root, name=name, tenant_digest=tenant_digest, metadata=metadata
        )
        return _rank0_or_error(worker_results)

    async def load_tinker_state(self, *, path: str, load_optimizer: bool, expected_metadata: dict) -> dict | None:
        worker_results = await self.trainer.load_tinker_state(
            path=path, load_optimizer=load_optimizer, expected_metadata=expected_metadata
        )
        return _rank0_or_error(worker_results)

    async def export_tinker_hf(self, *, root: str, name: str, tenant_digest: str, metadata: dict) -> dict:
        worker_results = await self.trainer.export_tinker_hf(
            root=root, name=name, tenant_digest=tenant_digest, metadata=metadata
        )
        return _rank0_or_error(worker_results)

    commit_staged_checkpoint = staticmethod(commit_staged_checkpoint)
    commit_metadata_checkpoint = staticmethod(commit_metadata_checkpoint)
    resolve_checkpoint = staticmethod(resolve_full_ft_checkpoint)
    resolve_checkpoint_files = staticmethod(resolve_checkpoint_files)
    delete_checkpoint = staticmethod(delete_adapter)
    delete_retired = staticmethod(delete_retired_adapters)

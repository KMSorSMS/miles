"""Megatron Ray actor for Tinker Full Fine-Tuning (single-tenant full-weight training)."""

from __future__ import annotations

import json
import shutil
from contextlib import ExitStack
from pathlib import Path
from uuid import uuid4

import torch
import torch.distributed as dist

from miles.backends.megatron_utils import tinker_model
from miles.backends.megatron_utils.actor import MegatronTrainRayActor
from miles.backends.megatron_utils.checkpoint import load_checkpoint
from miles.backends.megatron_utils.checkpoint_request import MegatronCkptLoadConfig
from miles.backends.megatron_utils.hf_export import save_hf_model
from miles.backends.megatron_utils.model import _zero_grads, save
from miles.backends.megatron_utils.optim_diagnostics import reset_diagnostic_step, set_diagnostic_step
from miles.backends.megatron_utils.optimizer_utils import (
    ensure_hdo_state_initialized_on_cpu,
    reset_optimizer_state,
)
from miles.backends.training_utils.data.rollout import get_rollout_data
from miles.backends.training_utils.model_companion import ModelCompanionWeightVersionUtils
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.argparse_utils import inplace_modify_args
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.memory_utils import clear_memory
from miles.utils.object_store import StoreObjectRef
from miles.utils.tracking_utils.structured_log import with_logs
from miles.utils.workers.rpc.common.wire_types import Pickled

TINKER_FULL_FT_TORCH_DIST_FORMAT = "miles_full_ft_torch_dist"
TINKER_FULL_FT_HF_FORMAT = "miles_full_ft_hf"
TINKER_FULL_FT_MANIFEST_VERSION = 1


def _dir_size_bytes(path: Path) -> int:
    return sum(entry.stat().st_size for entry in path.rglob("*") if entry.is_file())


def _broadcast_staging_dir(root: str) -> Path:
    group = get_gloo_group()
    payload = [str(Path(root) / f".tmp-{uuid4().hex}") if dist.get_rank() == 0 else None]
    dist.broadcast_object_list(payload, src=0, group=group)
    assert payload[0] is not None
    return Path(payload[0])


def _validate_tinker_state_dir(path: str, expected_metadata: dict | None) -> tuple[str | None, dict | None]:
    checkpoint_dir = Path(path)
    manifest_path = checkpoint_dir / "manifest.json"
    if not manifest_path.is_file():
        return f"checkpoint {path!r} is missing manifest.json", None

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"checkpoint {path!r} has unreadable manifest.json: {exc}", None

    if not isinstance(manifest, dict):
        return f"checkpoint {path!r} manifest.json must be a JSON object", None

    if manifest.get("format") != TINKER_FULL_FT_TORCH_DIST_FORMAT:
        return (
            f"checkpoint {path!r} has unsupported format {manifest.get('format')!r} "
            f"(expected {TINKER_FULL_FT_TORCH_DIST_FORMAT!r})",
            None,
        )

    if manifest.get("version") != TINKER_FULL_FT_MANIFEST_VERSION:
        return (
            f"checkpoint {path!r} has unsupported manifest version {manifest.get('version')!r} "
            f"(expected {TINKER_FULL_FT_MANIFEST_VERSION})",
            None,
        )

    torch_dist_dir = checkpoint_dir / "torch_dist"
    if not torch_dist_dir.is_dir():
        return f"checkpoint {path!r} is missing torch_dist weights directory", None

    stored_metadata = manifest.get("metadata")
    if not isinstance(stored_metadata, dict):
        return f"checkpoint {path!r} manifest.json metadata must be a JSON object", None

    for key, expected_value in (expected_metadata or {}).items():
        if expected_value is None:
            continue
        actual_value = stored_metadata.get(key)
        if actual_value != expected_value:
            return (
                f"checkpoint {path!r} metadata mismatch for {key!r}: "
                f"expected {expected_value!r}, found {actual_value!r}",
                None,
            )

    return None, manifest


class TinkerFullFTTrainRayActor(MegatronTrainRayActor):
    """Megatron actor serving single-tenant Tinker Full Fine-Tuning.

    Uses Megatron's native BF16 model + DistributedOptimizer (including HybridDeviceOptimizer
    under --optimizer-cpu-offload), defers gradient finalization across multiple
    ``forward_backward`` calls with zero extra VRAM, and reuses Miles's full-weight
    ``WeightUpdater`` for both disaggregated and colocated SGLang weight sync.
    """

    def init(
        self,
        args: Pickled,
        role: str,
        *,
        ckpt_load_config: MegatronCkptLoadConfig | None = None,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
        recv_ckpt_src_rank: int | None = None,
        indep_dp_info: IndepDPInfo,
        indep_dp_store_addr: str | None,
    ) -> int | None:
        self._base_ckpt_load_config: MegatronCkptLoadConfig | None = ckpt_load_config
        return super().init(
            args,
            role,
            ckpt_load_config=ckpt_load_config,
            with_ref=with_ref,
            with_opd_teacher=with_opd_teacher,
            recv_ckpt_src_rank=recv_ckpt_src_rank,
            indep_dp_info=indep_dp_info,
            indep_dp_store_addr=indep_dp_store_addr,
        )

    def _init_training_state(self) -> None:
        self._has_accumulated_grads = False
        self._save_step_counter = 0
        self._init_weight_updater_and_publisher(
            update_weights=not self.args.debug_train_only,
            publish_snapshots=True,
        )
        _zero_grads(self.model, self.optimizer, disable_optimizer=self.optimizer is None)

    def _sync_actor_weights_backup(self) -> None:
        if self._enable_weight_backup:
            self.weights_backuper.backup("actor")
        else:
            torch.cuda.synchronize()

    @with_logs
    def forward_backward(self, batch_id: int, rollout_data_ref: StoreObjectRef) -> dict:
        self._heartbeat.bump()
        with ExitStack() as stack:
            rollout_data, store_get_result = get_rollout_data(
                args=self.args,
                rollout_data_ref=rollout_data_ref,
                output_store=self.output_store,
                train_parallel_config=get_parallel_state().train_parallel_config(supports_precomputed_schedule=True),
                token_space_processor=self.token_space_processor,
            )
            stack.enter_context(store_get_result)
            result = tinker_model.run_tinker_forward_backward(
                self.args,
                batch_id,
                self.model,
                rollout_data,
                forward_only=False,
                adapter_slots=None,
                optimizer=self.optimizer,
                defer_grad_finalize=True,
            )
        self._has_accumulated_grads = True
        self.prof.step(rollout_id=batch_id)
        return result

    @with_logs
    def forward_only(self, batch_id: int, rollout_data_ref: StoreObjectRef) -> dict:
        """Same loss pass as forward_backward without backward or mutating accumulated grads."""
        self._heartbeat.bump()
        with ExitStack() as stack:
            rollout_data, store_get_result = get_rollout_data(
                args=self.args,
                rollout_data_ref=rollout_data_ref,
                output_store=self.output_store,
                train_parallel_config=get_parallel_state().train_parallel_config(supports_precomputed_schedule=True),
                token_space_processor=self.token_space_processor,
            )
            stack.enter_context(store_get_result)
            result = tinker_model.run_tinker_forward_backward(
                self.args,
                batch_id,
                self.model,
                rollout_data,
                forward_only=True,
                adapter_slots=None,
                optimizer=self.optimizer,
                defer_grad_finalize=False,
            )
        self.prof.step(rollout_id=batch_id)
        return result

    @with_logs
    def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        self._heartbeat.bump()
        assert len(adam_params_by_slot) == 1, f"Full-FT expects a single slot, got {sorted(adam_params_by_slot)}"
        ((slot, adam_params),) = adam_params_by_slot.items()
        assert self.optimizer is not None, "Full-FT requires a Megatron optimizer"

        stepped, metrics = tinker_model.full_ft_optim_step(
            self.args,
            self.model,
            self.optimizer,
            adam_params,
            has_accumulated_grads=self._has_accumulated_grads,
        )
        self._has_accumulated_grads = False
        if stepped:
            self._save_step_counter += 1
            self._sync_actor_weights_backup()
        return {slot: metrics}

    @with_logs
    def save_tinker_state(self, root: str, name: str, tenant_digest: str, metadata: dict) -> dict | None:
        """Collectively save Megatron torch_dist weights + optimizer state into a staging dir under ``root``."""
        self._heartbeat.bump()
        self._finalize_pending_async_save()

        group = get_gloo_group()
        staging_dir = _broadcast_staging_dir(root)
        torch_dist_dir = staging_dir / "torch_dist"
        if dist.get_rank() == 0:
            Path(root).mkdir(parents=True, exist_ok=True)
            torch_dist_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier(group=group)

        if self.optimizer is not None:
            ensure_hdo_state_initialized_on_cpu(self.optimizer)

        save_iteration = max(self._save_step_counter, 1)
        overrides = {
            "save": str(torch_dist_dir),
            "no_save_optim": False,
            "no_save_rng": True,
            "async_save": False,
        }
        local_exc: BaseException | None = None
        try:
            with self.args.backend.mutable(), inplace_modify_args(self.args.backend, overrides):
                save(
                    self.args,
                    save_iteration,
                    self.model,
                    self.optimizer,
                    self.opt_param_scheduler,
                    adapter_slots=None,
                    schedule_first_rollout=None,
                )
        except BaseException as exc:
            local_exc = exc

        gathered_errs: list[str | None] = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(
            gathered_errs,
            f"rank {dist.get_rank()}: {type(local_exc).__name__}: {local_exc}" if local_exc is not None else None,
            group=group,
        )
        if any(err is not None for err in gathered_errs):
            if dist.get_rank() == 0:
                shutil.rmtree(staging_dir, ignore_errors=True)
            if local_exc is not None:
                raise local_exc
            first_err = next(err for err in gathered_errs if err is not None)
            raise RuntimeError(f"save_tinker_state failed on peer rank ({first_err})")

        dist.barrier(group=group)
        result = None
        if dist.get_rank() == 0:
            manifest = {
                "format": TINKER_FULL_FT_TORCH_DIST_FORMAT,
                "version": TINKER_FULL_FT_MANIFEST_VERSION,
                "tenant_digest": tenant_digest,
                "name": name,
                "step": self._save_step_counter,
                "metadata": dict(metadata),
            }
            (staging_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            result = {
                "staging_dir": str(staging_dir),
                "size_bytes": _dir_size_bytes(staging_dir),
                "manifest": manifest,
            }
        dist.barrier(group=group)
        return result

    @with_logs
    def export_tinker_hf(self, root: str, name: str, tenant_digest: str, metadata: dict) -> dict | None:
        """Collectively export current weights in HF format into a staging dir under ``root``."""
        self._heartbeat.bump()
        assert self.snapshot_publisher is not None, "HF export requires a snapshot publisher"

        group = get_gloo_group()
        staging_dir = _broadcast_staging_dir(root)
        if dist.get_rank() == 0:
            Path(root).mkdir(parents=True, exist_ok=True)
        dist.barrier(group=group)

        # save_hf_model calls write_checkpoint_dir which wipes and recreates staging_dir,
        # so manifest.json must be written strictly after save_hf_model completes.
        local_exc: BaseException | None = None
        try:
            save_hf_model(
                self.args,
                self._save_step_counter,
                self.model,
                publisher=self.snapshot_publisher,
                adapter_slots=None,
                path=staging_dir,
                raise_on_error=True,
            )
        except BaseException as exc:
            local_exc = exc

        gathered_errs: list[str | None] = [None] * dist.get_world_size(group=group)
        dist.all_gather_object(
            gathered_errs,
            f"rank {dist.get_rank()}: {type(local_exc).__name__}: {local_exc}" if local_exc is not None else None,
            group=group,
        )
        if any(err is not None for err in gathered_errs):
            if dist.get_rank() == 0:
                shutil.rmtree(staging_dir, ignore_errors=True)
            if local_exc is not None:
                raise local_exc
            first_err = next(err for err in gathered_errs if err is not None)
            raise RuntimeError(f"export_tinker_hf failed on peer rank ({first_err})")

        dist.barrier(group=group)
        result = None
        if dist.get_rank() == 0:
            manifest = {
                "format": TINKER_FULL_FT_HF_FORMAT,
                "version": TINKER_FULL_FT_MANIFEST_VERSION,
                "tenant_digest": tenant_digest,
                "name": name,
                "step": self._save_step_counter,
                "metadata": dict(metadata),
            }
            (staging_dir / "manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
            result = {
                "staging_dir": str(staging_dir),
                "size_bytes": _dir_size_bytes(staging_dir),
                "manifest": manifest,
            }
        dist.barrier(group=group)
        return result

    @with_logs
    def load_tinker_state(self, path: str, load_optimizer: bool, expected_metadata: dict) -> dict | None:
        """Validate and collectively load a saved Full-FT torch_dist checkpoint.

        Invalid checkpoints are rejected before mutating model or optimizer state, returning
        ``{"error": ..., "error_category": "user"}`` on all ranks. On success, returns the
        validated manifest dict on rank 0 and ``None`` on other ranks.
        """
        self._heartbeat.bump()
        group = get_gloo_group()

        validation = [None, None]
        if dist.get_rank() == 0:
            validation[0], validation[1] = _validate_tinker_state_dir(path, expected_metadata)
        dist.broadcast_object_list(validation, src=0, group=group)
        error_msg, manifest = validation
        if error_msg is not None:
            return {"error": error_msg, "error_category": "user"}
        assert manifest is not None

        if self.optimizer is not None:
            if not load_optimizer:
                reset_optimizer_state(
                    self.optimizer,
                    stream_optimizer_state_to_disk=self.args.stream_optimizer_state_to_disk,
                    chunked_optimizer_state_offload=self.args.backend.chunked_optimizer_state_offload,
                )
                reset_diagnostic_step(self.optimizer)
            else:
                ensure_hdo_state_initialized_on_cpu(self.optimizer)

        torch_dist_dir = str(Path(path) / "torch_dist")
        ckpt_load_config = MegatronCkptLoadConfig(
            load=torch_dist_dir,
            resume_from_ckpt=True,
            no_load_optim=not load_optimizer,
            no_load_rng=True,
            finetune=not load_optimizer,
            ckpt_step=None,
            adapter_no_load_optim=False,
        )
        with ckpt_load_config.apply(self.args.backend):
            load_checkpoint(
                self.model,
                self.optimizer,
                self.opt_param_scheduler,
                checkpointing_context=None,
                skip_load_to_model_and_opt=False,
                args=self.args,
            )

        _zero_grads(self.model, self.optimizer, disable_optimizer=self.optimizer is None)
        self._has_accumulated_grads = False
        self._save_step_counter = int(manifest.get("step", 0))
        if self.optimizer is not None and load_optimizer:
            set_diagnostic_step(self.optimizer, self._save_step_counter)
        ModelCompanionWeightVersionUtils.bump_weight_version(self.model)
        self._sync_actor_weights_backup()
        clear_memory()
        dist.barrier(group=group)
        return manifest if dist.get_rank() == 0 else None

    @with_logs
    def reset_to_base(self) -> None:
        """Reload initial base weights and clear optimizer moments + accumulated grads."""
        self._heartbeat.bump()
        assert self._base_ckpt_load_config is not None, "base checkpoint load config was not captured during init"

        if self.optimizer is not None:
            reset_optimizer_state(
                self.optimizer,
                stream_optimizer_state_to_disk=self.args.stream_optimizer_state_to_disk,
                chunked_optimizer_state_offload=self.args.backend.chunked_optimizer_state_offload,
            )
            reset_diagnostic_step(self.optimizer)

        base_cfg = MegatronCkptLoadConfig(
            load=self._base_ckpt_load_config.load,
            resume_from_ckpt=False,
            no_load_optim=True,
            no_load_rng=True,
            finetune=True,
            ckpt_step=self._base_ckpt_load_config.ckpt_step,
            adapter_no_load_optim=False,
        )
        with base_cfg.apply(self.args.backend):
            load_checkpoint(
                self.model,
                self.optimizer,
                self.opt_param_scheduler,
                checkpointing_context=None,
                skip_load_to_model_and_opt=False,
                args=self.args,
            )

        _zero_grads(self.model, self.optimizer, disable_optimizer=self.optimizer is None)
        self._has_accumulated_grads = False
        self._save_step_counter = 0
        ModelCompanionWeightVersionUtils.bump_weight_version(self.model)
        self._sync_actor_weights_backup()
        clear_memory()
        dist.barrier(group=get_gloo_group())
        return None

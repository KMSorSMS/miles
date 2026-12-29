"""Single-tenant Full Fine-Tuning gateway backend policy (stdlib + miles.tinker.core.* only)."""

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable

from miles.tinker.core.backend import ModelSpec, PublishedSampler, SampleTarget, SavedCheckpoint, SavedExternal
from miles.tinker.core.input_validation import validate_checkpoint_segment, validate_full_ft_model_config
from miles.tinker.core.sampler_gate import SamplerGate
from miles.tinker.core.types import GatewayConfig, ModelRecord, SamplingSessionRecord, UserInputError
from miles.tinker.core.utils import parse_tinker_path, resolve_checkpoint_dir, tenant_digest

logger = logging.getLogger(__name__)



def _manifest_meta(manifest: dict) -> dict:
    nested = manifest.get("metadata")
    return {**manifest, **nested} if isinstance(nested, dict) else manifest


class FullFTGatewayBackend:
    """Single-tenant Full-FT lifecycle, NCCL sampler sync, stale-version rejection, and Megatron checkpoints."""

    supports_create_via_load_weights = True
    supports_inflight = False

    def __init__(self, runtime, config: GatewayConfig, sampler_gate: SamplerGate | None = None) -> None:
        self.runtime = runtime
        self.config = config
        self.sampler_gate = (
            sampler_gate
            if sampler_gate is not None
            else SamplerGate(needs_sampling_transition=self.needs_sampling_transition)
        )
        # 0 represents the initial base weights synced to SGLang at gateway startup.
        self.live_weight_version: int = 0
        self._engine_is_base: bool = True
        self._trainer_matches_engine: bool = True
        self._weights_dirty: bool = False
        self._has_accumulated_grads: bool = False
        self._live_sampler_paths: set[str] = set()
        self._on_drain_timeout: Callable[[], Awaitable[None]] | None = None

    def set_drain_timeout_handler(self, handler: Callable[[], Awaitable[None]] | None) -> None:
        self._on_drain_timeout = handler

    def _drain_timeout_callback(
        self, override: Callable[[], Awaitable[None]] | None = None
    ) -> Callable[[], Awaitable[None]]:
        return override or self._on_drain_timeout or self.abort_inflight_samples

    def client_config(self) -> dict:
        if self.config.deterministic:
            return {"parallel_fwdbwd_chunks": False}
        return {}

    def capabilities_extra(self) -> dict:
        return {"training_mode": "full_ft"}

    def validate_create_model(self, payload: dict) -> ModelSpec:
        validate_full_ft_model_config(payload.get("lora_config"))
        return ModelSpec(is_lora=False, lora_rank=None, lora_alpha=None)

    def resolve_create_from_state_spec(self, tenant: str, payload: dict) -> ModelSpec:
        del tenant, payload
        return ModelSpec(is_lora=False, lora_rank=None, lora_alpha=None)

    async def trainer_dead(self) -> bool:
        return await self.runtime.trainer_dead()

    def needs_sampling_transition(self) -> bool:
        return self.runtime.colocate and self.runtime.gpu_owner == "training"

    async def ensure_sampling_owner(self) -> None:
        """Called by TinkerService under _trainer_lock before a colocated sampling reader enters."""
        if not self.needs_sampling_transition():
            return
        if self._has_accumulated_grads and self.runtime.offload_train:
            raise UserInputError(
                "cannot switch colocated GPUs to sampling while Full-FT has uncommitted gradients; "
                "call optim_step() before sampling"
            )
        async with self.sampler_gate.exclusive(
            drain_timeout_s=self.config.sampler_drain_timeout_s,
            on_drain_timeout=self._drain_timeout_callback(),
        ):
            await self.runtime.ensure_gpu_owner("sampling")

    async def abort_inflight_samples(self) -> None:
        await self.runtime.abort_inflight_samples()

    async def _ensure_training_owner(
        self, on_drain_timeout: Callable[[], Awaitable[None]] | None = None
    ) -> None:
        if not self.runtime.colocate:
            return
        if self.runtime.gpu_owner == "training":
            return
        async with self.sampler_gate.exclusive(
            drain_timeout_s=self.config.sampler_drain_timeout_s,
            on_drain_timeout=self._drain_timeout_callback(on_drain_timeout),
        ):
            await self.runtime.ensure_gpu_owner("training")

    async def init_model(self, record: ModelRecord) -> dict | None:
        del record
        await self._ensure_training_owner()
        if self._weights_dirty:
            result = await self.runtime.reset_to_base()
            if isinstance(result, dict) and "error" in result:
                return result
            self._weights_dirty = False
            self._has_accumulated_grads = False
            self._trainer_matches_engine = False
            self._engine_is_base = False
            next_version = self.live_weight_version + 1
            async with self.sampler_gate.exclusive(
                drain_timeout_s=self.config.sampler_drain_timeout_s,
                on_drain_timeout=self._drain_timeout_callback(),
            ):
                await self.runtime.sync_weights_to_sampler(weight_version=next_version)
                self.live_weight_version = next_version
                self._engine_is_base = True
                self._trainer_matches_engine = True
                self._live_sampler_paths.clear()
        return None

    async def init_model_from_state(self, record: ModelRecord, load_payload: dict) -> dict | None:
        return await self._load_state_core(record, load_payload)

    async def release_model(self, record: ModelRecord) -> dict | None:
        del record
        self._weights_dirty = True
        self._has_accumulated_grads = False
        self._trainer_matches_engine = False
        self._engine_is_base = False
        self._live_sampler_paths.clear()
        # Monotonically advance live_weight_version so any lingering sampling sessions fail fast as stale.
        self.live_weight_version += 1
        return None

    async def forward_backward(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        await self._ensure_training_owner()
        outputs = await self.runtime.forward_backward(batch_id, slot_datums, loss_fn, loss_fn_config)
        if not (isinstance(outputs, dict) and "error" in outputs):
            self._has_accumulated_grads = True
        return outputs

    async def forward_only(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        await self._ensure_training_owner()
        return await self.runtime.forward_only(batch_id, slot_datums, loss_fn, loss_fn_config)

    async def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        await self._ensure_training_owner()
        outcomes = await self.runtime.optim_step(adam_params_by_slot)
        self._has_accumulated_grads = False
        if any("error" not in outcome and not outcome.get("skipped_nonfinite") for outcome in outcomes.values()):
            self._weights_dirty = True
            self._trainer_matches_engine = False
        return outcomes

    async def save_state(
        self, record: ModelRecord, name: str, overwrite: bool, ttl_seconds: int | None
    ) -> SavedCheckpoint | dict:
        del ttl_seconds
        validate_checkpoint_segment(name)
        checkpoint_dir = resolve_checkpoint_dir(self.config.checkpoint_root, record.model_id, "weights", name)
        if not overwrite and os.path.lexists(checkpoint_dir):
            raise UserInputError(f"checkpoint {name!r} already exists; pass overwrite=True to replace it")
        root = os.path.dirname(checkpoint_dir)
        await self._ensure_training_owner()
        digest = tenant_digest(record.tenant)
        metadata = {
            "is_lora": False,
            "base_model": record.base_model,
            "base_model_fingerprint": self.config.base_model_fingerprint,
            "tenant_digest": digest,
            "model_id": record.model_id,
            "optim_step": record.optim_step,
            "user_metadata": record.user_metadata,
        }
        staged = await self.runtime.save_tinker_state(
            root=root, name=name, tenant_digest=digest, metadata=metadata
        )
        if isinstance(staged, dict) and "error" in staged:
            return staged
        if isinstance(staged.get("manifest"), dict):
            manifest = dict(staged["manifest"])
            manifest.setdefault("metadata", dict(metadata))
        else:
            manifest = {"metadata": dict(metadata), **metadata}
        try:
            commit_id = await asyncio.to_thread(
                self.runtime.commit_staged_checkpoint,
                root,
                name,
                staged["staging_dir"],
                digest,
                manifest,
                overwrite=overwrite,
            )
        except ValueError as error:
            raise UserInputError(f"cannot commit checkpoint {name!r}: {error}") from None
        except OSError as error:
            return {"error": f"cannot commit checkpoint {name!r}: {error}", "error_category": "server"}
        return SavedCheckpoint(path=f"tinker://{record.model_id}/weights/{name}", commit_id=commit_id, root=root)

    async def load_state(self, record: ModelRecord, payload: dict) -> dict:
        failure = await self._load_state_core(record, payload)
        if failure is not None:
            return failure
        return {"op": "load_state", "path": payload["path"], "model_id": record.model_id}

    async def _load_state_core(self, record: ModelRecord, payload: dict) -> dict | None:
        shown_path = payload["path"]
        source_id, kind, name = parse_tinker_path(shown_path)
        if kind != "weights":
            raise UserInputError(f"cannot load {kind} into a training model; use a save_state checkpoint")
        checkpoint_dir = resolve_checkpoint_dir(self.config.checkpoint_root, source_id, kind, name)
        source_tenant = payload.get("weights_access_token")
        if source_tenant is None:
            source_tenant = record.tenant
        resolved = self.runtime.resolve_checkpoint(os.path.dirname(checkpoint_dir), name, source_tenant)
        if resolved is None:
            raise UserInputError(f"unknown checkpoint {shown_path!r}")
        manifest = _manifest_meta(resolved["manifest"])
        if manifest.get("is_lora", False):
            raise UserInputError(f"checkpoint {shown_path!r} is a LoRA checkpoint; this gateway serves full_ft")
        if manifest.get("base_model") != record.base_model:
            raise UserInputError(
                f"checkpoint {shown_path!r} has base_model={manifest.get('base_model')!r}; "
                f"this model has {record.base_model!r}"
            )
        expected_fp = self.config.base_model_fingerprint
        actual_fp = manifest.get("base_model_fingerprint")
        if expected_fp is not None and actual_fp is not None and actual_fp != expected_fp:
            raise UserInputError(
                f"checkpoint {shown_path!r} has incompatible base_model_fingerprint; refusing to load"
            )
        await self._ensure_training_owner()
        result = await self.runtime.load_tinker_state(
            path=os.path.realpath(resolved["path"]),
            load_optimizer=bool(payload["optimizer"]),
            expected_metadata={
                "is_lora": False,
                "base_model": record.base_model,
                "base_model_fingerprint": expected_fp,
            },
        )
        if isinstance(result, dict) and "error" in result:
            return result
        self._weights_dirty = True
        self._has_accumulated_grads = False
        self._trainer_matches_engine = False
        if isinstance(manifest.get("optim_step"), int):
            record.optim_step = manifest["optim_step"]
        return None

    async def publish_sampler_weights(
        self,
        record: ModelRecord,
        sampler_path: str | None,
        ttl_seconds: int | None,
        on_drain_timeout: Callable[[], Awaitable[None]] | None = None,
    ) -> PublishedSampler | dict:
        del ttl_seconds
        version = sampler_path
        if version is None:
            version = str(record.next_sampler_version)
            record.next_sampler_version += 1
        else:
            validate_checkpoint_segment(version)
        path = resolve_checkpoint_dir(self.config.checkpoint_root, record.model_id, "sampler_weights", version)
        if os.path.lexists(path):
            raise UserInputError(f"sampler weights {version!r} already exist; save under a new name")
        root = os.path.dirname(path)
        tinker_path = f"tinker://{record.model_id}/sampler_weights/{version}"

        if not self._trainer_matches_engine:
            if self.runtime.colocate and self._has_accumulated_grads and self.runtime.offload_train:
                raise UserInputError(
                    "cannot publish colocated Full-FT sampler weights while gradients are uncommitted; "
                    "call optim_step() before save_weights_for_sampler()"
                )
            next_version = self.live_weight_version + 1
            async with self.sampler_gate.exclusive(
                drain_timeout_s=self.config.sampler_drain_timeout_s,
                on_drain_timeout=self._drain_timeout_callback(on_drain_timeout),
            ):
                await self.runtime.sync_weights_to_sampler(weight_version=next_version)
                self.live_weight_version = next_version
                self._engine_is_base = False
                self._trainer_matches_engine = True
                self._live_sampler_paths.clear()
        elif self.needs_sampling_transition():
            if self._has_accumulated_grads and self.runtime.offload_train:
                raise UserInputError(
                    "cannot switch colocated GPUs to sampling while Full-FT has uncommitted gradients; "
                    "call optim_step() before save_weights_for_sampler()"
                )
            async with self.sampler_gate.exclusive(
                drain_timeout_s=self.config.sampler_drain_timeout_s,
                on_drain_timeout=self._drain_timeout_callback(on_drain_timeout),
            ):
                await self.runtime.ensure_gpu_owner("sampling")

        digest = tenant_digest(record.tenant)
        sampler_meta = {
            "is_lora": False,
            "base_model": record.base_model,
            "base_model_fingerprint": self.config.base_model_fingerprint,
            "tenant_digest": digest,
            "model_id": record.model_id,
            "optim_step": record.optim_step,
            "weight_version": self.live_weight_version,
            "ephemeral_sampler": True,
        }
        manifest = {
            "format": "tinker_full_ft_sampler_ref",
            "version": 1,
            "weight_version": self.live_weight_version,
            "metadata": sampler_meta,
        }
        try:
            commit_id = await asyncio.to_thread(
                self.runtime.commit_metadata_checkpoint,
                root,
                version,
                digest,
                manifest,
                overwrite=False,
            )
        except ValueError as error:
            raise UserInputError(f"cannot commit sampler weights {version!r}: {error}") from None
        except OSError as error:
            return {"error": f"cannot commit sampler weights {version!r}: {error}", "error_category": "server"}
        self._live_sampler_paths.add(tinker_path)
        return PublishedSampler(
            path=tinker_path,
            commit_id=commit_id,
            weight_version=self.live_weight_version,
        )

    async def save_weights_external(
        self,
        record: ModelRecord,
        name: str,
        ttl_seconds: int | None,
        age_encryption_recipients: list[str],
    ) -> SavedExternal | dict:
        del ttl_seconds
        if age_encryption_recipients:
            raise UserInputError("age encryption is not supported for full_ft external weight exports")
        validate_checkpoint_segment(name)
        path = resolve_checkpoint_dir(self.config.checkpoint_root, record.model_id, "external_weights", name)
        if os.path.lexists(path):
            raise UserInputError(f"external weights {name!r} already exist; save under a new name")
        root = os.path.dirname(path)
        await self._ensure_training_owner()
        digest = tenant_digest(record.tenant)
        metadata = {
            "is_lora": False,
            "base_model": record.base_model,
            "base_model_fingerprint": self.config.base_model_fingerprint,
            "tenant_digest": digest,
            "model_id": record.model_id,
            "optim_step": record.optim_step,
        }
        staged = await self.runtime.export_tinker_hf(
            root=root, name=name, tenant_digest=digest, metadata=metadata
        )
        if isinstance(staged, dict) and "error" in staged:
            return staged
        if isinstance(staged.get("manifest"), dict):
            manifest = dict(staged["manifest"])
            manifest.setdefault("metadata", dict(metadata))
        else:
            manifest = {"metadata": dict(metadata), **metadata}
        try:
            commit_id = await asyncio.to_thread(
                self.runtime.commit_staged_checkpoint,
                root,
                name,
                staged["staging_dir"],
                digest,
                manifest,
                overwrite=False,
            )
        except ValueError as error:
            raise UserInputError(f"cannot commit external weights {name!r}: {error}") from None
        except OSError as error:
            return {"error": f"could not commit external weights {name!r}: {error}", "error_category": "server"}
        return SavedExternal(
            path=f"tinker://{record.model_id}/external_weights/{name}",
            commit_id=commit_id,
            size_bytes=staged.get("size_bytes"),
        )

    def weights_info(self, tenant: str, tinker_path: str) -> dict:
        model_id, kind, name = parse_tinker_path(tinker_path)
        if kind == "external_weights":
            raise UserInputError(f"{tinker_path} is a download; create a training client from a weights checkpoint")
        checkpoint_dir = resolve_checkpoint_dir(self.config.checkpoint_root, model_id, kind, name)
        resolved = self.runtime.resolve_checkpoint(os.path.dirname(checkpoint_dir), name, tenant)
        if resolved is None:
            raise UserInputError(f"unknown checkpoint {tinker_path!r}")
        manifest = _manifest_meta(resolved["manifest"])
        base_model = manifest.get("base_model")
        if not isinstance(base_model, str) or not base_model:
            raise UserInputError(f"checkpoint {tinker_path!r} has missing or invalid base_model metadata")
        return {
            "base_model": base_model,
            "is_lora": False,
            "lora_rank": None,
            "train_attn": None,
            "train_mlp": None,
            "train_unembed": None,
        }

    def validate_sampling_session_creation(self, tenant: str, model_path: str | None) -> int | None:
        if model_path is None:
            if not self._engine_is_base:
                raise UserInputError(
                    f"base model sampling is unavailable after full-FT weights updated "
                    f"(engine is at weight version {self.live_weight_version})"
                )
            return self.live_weight_version
        model_id, kind, name = parse_tinker_path(model_path)
        if kind != "sampler_weights":
            raise UserInputError(
                f"sampling from training checkpoints is not supported: {model_path!r}; use save_weights_for_sampler()"
            )
        checkpoint_dir = resolve_checkpoint_dir(self.config.checkpoint_root, model_id, "sampler_weights", name)
        resolved = self.runtime.resolve_checkpoint(os.path.dirname(checkpoint_dir), name, tenant)
        if resolved is None:
            raise UserInputError(f"unknown checkpoint {model_path!r}")
        version = _manifest_meta(resolved["manifest"]).get("weight_version")
        if version != self.live_weight_version or model_path not in self._live_sampler_paths:
            raise UserInputError(
                f"checkpoint {model_path!r} targets stale full-FT weights (version {version}); "
                f"engine currently serves version {self.live_weight_version}"
            )
        return self.live_weight_version

    def resolve_sample_target(
        self, tenant: str, model_path: str | None, sampling_session: SamplingSessionRecord | None
    ) -> SampleTarget:
        self.validate_sample_target(tenant, model_path, sampling_session)
        return SampleTarget(lora_name=None, lora_path=None, weight_version=self.live_weight_version)

    def validate_sample_target(
        self, tenant: str, model_path: str | None, sampling_session: SamplingSessionRecord | None
    ) -> None:
        if sampling_session is not None:
            if sampling_session.weight_version != self.live_weight_version:
                raise UserInputError(
                    f"sampling session weights (version {sampling_session.weight_version}) were superseded "
                    f"by full-FT weight update (engine now serves version {self.live_weight_version}); "
                    "create a new sampling client"
                )
            if model_path is not None and model_path != sampling_session.model_path:
                self.validate_sampling_session_creation(tenant, model_path)
                return
            if sampling_session.model_path is None:
                if not self._engine_is_base:
                    raise UserInputError(
                        f"base model sampling is unavailable after full-FT weights updated "
                        f"(engine is at weight version {self.live_weight_version})"
                    )
            elif sampling_session.model_path not in self._live_sampler_paths:
                raise UserInputError(
                    f"sampling session checkpoint {sampling_session.model_path!r} is no longer active on the engine"
                )
            return
        self.validate_sampling_session_creation(tenant, model_path)

    async def sample(self, payload: dict, target: SampleTarget) -> dict:
        del target
        return await self.runtime.sample(payload, None, None)

    async def engine_keys(self) -> frozenset[str]:
        raise NotImplementedError("inflight adapters are not supported in full_ft mode")

    async def publish_adapter(self, lora_name: str, lora_path: str) -> dict:
        del lora_name, lora_path
        raise NotImplementedError("inflight adapters are not supported in full_ft mode")

    def resolve_checkpoint_files(self, root: str, name: str, tenant: str | None) -> dict | None:
        return self.runtime.resolve_checkpoint_files(root, name, tenant)

    def delete_checkpoint(
        self, root: str, name: str, tenant: str | None, *, tinker_path: str | None = None
    ) -> None:
        self.runtime.delete_checkpoint(root, name, tenant)
        if tinker_path is not None:
            self._live_sampler_paths.discard(tinker_path)

    def delete_retired(self, root: str) -> None:
        self.runtime.delete_retired(root)

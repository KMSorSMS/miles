"""Multi-LoRA gateway backend policy (stdlib + miles.tinker.core.* only)."""

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable

from miles.tinker.core.backend import ModelSpec, PublishedSampler, SampleTarget, SavedCheckpoint, SavedExternal
from miles.tinker.core.input_validation import validate_checkpoint_segment, validate_model_config
from miles.tinker.core.sampler_gate import NoopSamplerGate
from miles.tinker.core.types import GatewayConfig, ModelRecord, SamplingSessionRecord, UserInputError
from miles.tinker.core.utils import (
    build_parametrization_fields,
    parse_tinker_path,
    read_checkpoint_metadata,
    resolve_checkpoint_dir,
    resolve_sampler_checkpoint,
    resolve_sampler_export,
    tenant_digest,
)

logger = logging.getLogger(__name__)


class MultiLoRAGatewayBackend:
    """Wraps a low-level LoRA runtime (MilesBackend or FakeBackend) under the GatewayBackend contract."""

    supports_create_via_load_weights = True

    def __init__(self, runtime, config: GatewayConfig) -> None:
        self.runtime = runtime
        self.config = config
        self.sampler_gate = NoopSamplerGate()

    @property
    def supports_inflight(self) -> bool:
        return self.config.supports_inflight

    def set_drain_timeout_handler(self, handler: Callable[[], Awaitable[None]] | None) -> None:
        del handler

    def client_config(self) -> dict:
        if self.config.deterministic:
            return {"parallel_fwdbwd_chunks": False}
        return {}

    def capabilities_extra(self) -> dict:
        return {}

    def validate_create_model(self, payload: dict) -> ModelSpec:
        lora_config = payload.get("lora_config") or {}
        validate_model_config(lora_config, self.config)
        rank = lora_config.get("rank", 32)
        alpha = self.config.lora_alpha if self.config.lora_alpha is not None else float(2 * rank)
        lora_seed = lora_config.get("seed")
        if lora_seed is None and self.config.deterministic:
            lora_seed = self.config.default_lora_seed
        return ModelSpec(is_lora=True, lora_rank=rank, lora_alpha=alpha, lora_seed=lora_seed)

    async def trainer_dead(self) -> bool:
        return await self.runtime.trainer_dead()

    async def init_model(self, record: ModelRecord) -> dict | None:
        if record.lora_seed is not None:
            return await self.runtime.load_slot(record.slot, record.lora_rank, record.lora_alpha, seed=record.lora_seed)
        return await self.runtime.load_slot(record.slot, record.lora_rank, record.lora_alpha)

    def resolve_create_from_state_spec(self, tenant: str, payload: dict) -> ModelSpec:
        source_id, kind, name = parse_tinker_path(payload["path"])
        if kind != "weights":
            raise UserInputError(f"cannot load {kind} into a training model; use a save_state checkpoint")
        checkpoint_dir = resolve_checkpoint_dir(self.config.checkpoint_root, source_id, kind, name)
        source_tenant = payload.get("weights_access_token")
        if source_tenant is None:
            source_tenant = tenant
        committed = self.runtime.resolve_adapter(os.path.dirname(checkpoint_dir), name, source_tenant, source_id)
        if committed is None:
            source = read_checkpoint_metadata(checkpoint_dir, source_tenant, payload["path"])
            groups = {
                "train_attn": source["train_attn"],
                "train_mlp": source["train_mlp"],
                "train_unembed": source["train_unembed"],
            }
        else:
            source = committed["parametrization"]
            groups = self.runtime.lora_groups(source["target_modules"])
        if source["base_model"] != self.config.base_model:
            raise UserInputError(
                f"checkpoint {payload['path']!r} has base_model={source['base_model']!r}; "
                f"this gateway serves {self.config.base_model!r}"
            )
        lora_config = {"rank": source["lora_rank"], **groups}
        validate_model_config(lora_config, self.config)
        return ModelSpec(is_lora=True, lora_rank=source["lora_rank"], lora_alpha=source["lora_alpha"])

    async def init_model_from_state(self, record: ModelRecord, load_payload: dict) -> dict | None:
        outcome = await self.load_state(record, load_payload)
        if isinstance(outcome, dict) and "error" in outcome:
            return outcome
        return None

    async def release_model(self, record: ModelRecord) -> dict | None:
        return await self.runtime.unload_slot(record.slot)

    async def forward_backward(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        return await self.runtime.forward_backward(batch_id, slot_datums, loss_fn, loss_fn_config)

    async def forward_only(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        return await self.runtime.forward_only(batch_id, slot_datums, loss_fn, loss_fn_config)

    async def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        return await self.runtime.optim_step(adam_params_by_slot)

    async def save_state(
        self, record: ModelRecord, name: str, overwrite: bool, ttl_seconds: int | None
    ) -> SavedCheckpoint | dict:
        del ttl_seconds
        validate_checkpoint_segment(name)
        checkpoint_dir = resolve_checkpoint_dir(self.config.checkpoint_root, record.model_id, "weights", name)
        if not overwrite and os.path.lexists(checkpoint_dir):
            raise UserInputError(f"checkpoint {name!r} already exists; pass overwrite=True to replace it")
        root = os.path.dirname(checkpoint_dir)
        written = await self.runtime.save_slot(
            slot=record.slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest(record.tenant),
            parametrization_fields=build_parametrization_fields(record, self.config),
        )
        tinker_path = f"tinker://{record.model_id}/weights/{name}"
        try:
            await asyncio.to_thread(self.runtime.commit_adapter, root, name, written, overwrite=overwrite)
        except ValueError as error:
            raise UserInputError(f"cannot commit checkpoint {name!r}: {error}") from None
        except OSError as error:
            return {"error": f"cannot commit checkpoint {name!r}: {error}", "error_category": "server"}
        return SavedCheckpoint(path=tinker_path, commit_id=written.commit_id, root=root)

    async def load_state(self, record: ModelRecord, payload: dict) -> dict:
        source_id, kind, name = parse_tinker_path(payload["path"])
        if kind != "weights":
            raise UserInputError(f"cannot load {kind} into a training model; use a save_state checkpoint")
        checkpoint_dir = resolve_checkpoint_dir(self.config.checkpoint_root, source_id, kind, name)
        source_tenant = payload.get("weights_access_token")
        if source_tenant is None:
            source_tenant = record.tenant
        committed = self.runtime.resolve_adapter(os.path.dirname(checkpoint_dir), name, source_tenant, source_id)
        if committed is None:
            # saved before commits: torch_dist with META.json, which the trainer's legacy loader reads
            source, ckpt_path = (
                read_checkpoint_metadata(checkpoint_dir, source_tenant, payload["path"]),
                checkpoint_dir,
            )
        else:
            source, ckpt_path = committed["parametrization"], committed["path"]
        # the trainer checks the rest of the parametrization against the model
        for key, expected in (("base_model", record.base_model), ("lora_rank", record.lora_rank)):
            if source[key] != expected:
                raise UserInputError(
                    f"checkpoint {payload['path']!r} has {key}={source[key]!r}; this model has {expected!r}"
                )
        fields = build_parametrization_fields(record, self.config) | {"lora_alpha": source["lora_alpha"]}
        failure = await self.runtime.load_slot(
            record.slot,
            record.lora_rank,
            source["lora_alpha"],
            source={
                "path": os.path.realpath(ckpt_path),
                "load_optimizer": payload["optimizer"],
                "parametrization_fields": fields,
            },
        )
        if failure is not None:
            return failure
        # the tenant record owns alpha; the SDK cannot set it, so a loaded adapter keeps its own
        record.lora_alpha = source["lora_alpha"]
        return {"op": "load_state"}

    async def publish_sampler_weights(
        self,
        record: ModelRecord,
        sampler_path: str | None,
        ttl_seconds: int | None,
        on_drain_timeout: Callable[[], Awaitable[None]] | None = None,
    ) -> PublishedSampler | dict:
        del ttl_seconds, on_drain_timeout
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
        written = await self.runtime.export_slot(
            slot=record.slot,
            root=root,
            name=version,
            tenant_digest=tenant_digest(record.tenant),
            parametrization_fields=build_parametrization_fields(record, self.config),
        )
        try:
            await asyncio.to_thread(self.runtime.commit_adapter, root, version, written, overwrite=False)
        except ValueError as error:
            raise UserInputError(f"cannot commit sampler weights {version!r}: {error}") from None
        except OSError as error:
            return {"error": f"cannot commit sampler weights {version!r}: {error}", "error_category": "server"}
        return PublishedSampler(
            path=f"tinker://{record.model_id}/sampler_weights/{version}",
            commit_id=written.commit_id,
            weight_version=None,
        )

    async def save_weights_external(
        self,
        record: ModelRecord,
        name: str,
        ttl_seconds: int | None,
        age_encryption_recipients: list[str],
    ) -> SavedExternal | dict:
        del ttl_seconds
        if not self.config.exports_tinker_names:
            raise UserInputError(
                "this model family has no checked official Tinker names; save_weights_external is unsupported"
            )
        validate_checkpoint_segment(name)
        path = resolve_checkpoint_dir(self.config.checkpoint_root, record.model_id, "external_weights", name)
        if os.path.lexists(path):
            raise UserInputError(f"external weights {name!r} already exist; save under a new name")
        root = os.path.dirname(path)
        written = await self.runtime.export_external(
            slot=record.slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest(record.tenant),
            parametrization_fields=build_parametrization_fields(record, self.config),
            age_encryption_recipients=age_encryption_recipients,
        )
        try:
            await asyncio.to_thread(self.runtime.commit_adapter, root, name, written, overwrite=False)
        except OSError as error:
            return {"error": f"could not commit external weights {name!r}: {error}", "error_category": "server"}
        tinker_path = f"tinker://{record.model_id}/external_weights/{name}"
        try:
            size = await asyncio.to_thread(self._checkpoint_size, root, name, record.tenant)
        except OSError:
            logger.exception(f"could not size {tinker_path}")
            size = None
        return SavedExternal(path=tinker_path, commit_id=written.commit_id, size_bytes=size)

    def _checkpoint_size(self, root: str, name: str, tenant: str) -> int:
        files = self.runtime.resolve_checkpoint_files(root, name, tenant)
        return sum(os.path.getsize(os.path.join(files["path"], f)) for f in files["files"])

    def weights_info(self, tenant: str, tinker_path: str) -> dict:
        model_id, kind, name = parse_tinker_path(tinker_path)
        if kind == "external_weights":
            raise UserInputError(f"{tinker_path} is a download; create a training client from a weights checkpoint")
        checkpoint_dir = resolve_checkpoint_dir(self.config.checkpoint_root, model_id, kind, name)
        if kind == "sampler_weights":
            committed = resolve_sampler_export(
                checkpoint_dir, tenant, model_id, tinker_path, self.runtime.resolve_adapter
            )
        else:
            committed = self.runtime.resolve_adapter(os.path.dirname(checkpoint_dir), name, tenant, model_id)
        if committed is not None:
            parametrization = committed["parametrization"]
            return {
                "base_model": parametrization["base_model"],
                "is_lora": True,
                "lora_rank": parametrization["lora_rank"],
                **self.runtime.lora_groups(parametrization["target_modules"]),
            }
        meta = read_checkpoint_metadata(checkpoint_dir, tenant, tinker_path)
        return {
            "base_model": meta["base_model"],
            "is_lora": True,
            "lora_rank": meta["lora_rank"],
            "train_attn": meta["train_attn"],
            "train_mlp": meta["train_mlp"],
            "train_unembed": meta["train_unembed"],
        }

    def validate_sampling_session_creation(self, tenant: str, model_path: str | None) -> int | None:
        if model_path is not None:
            resolve_sampler_checkpoint(self.config, tenant, model_path, self.runtime.resolve_adapter)
        return None

    def resolve_sample_target(
        self, tenant: str, model_path: str | None, sampling_session: SamplingSessionRecord | None
    ) -> SampleTarget:
        del sampling_session
        if model_path:
            lora_name, lora_path = resolve_sampler_checkpoint(
                self.config, tenant, model_path, self.runtime.resolve_adapter
            )
            return SampleTarget(lora_name=lora_name, lora_path=lora_path)
        return SampleTarget(lora_name=None, lora_path=None)

    def validate_sample_target(
        self, tenant: str, model_path: str | None, sampling_session: SamplingSessionRecord | None
    ) -> None:
        del tenant, model_path, sampling_session

    async def sample(self, payload: dict, target: SampleTarget) -> dict:
        if target.kv_namespace is not None:
            return await self.runtime.sample(
                payload, target.lora_name, target.lora_path, kv_namespace=target.kv_namespace
            )
        return await self.runtime.sample(payload, target.lora_name, target.lora_path)

    async def engine_keys(self) -> frozenset[str]:
        return await self.runtime.engine_keys()

    async def publish_adapter(self, lora_name: str, lora_path: str) -> dict:
        return await self.runtime.publish_adapter(lora_name, lora_path)

    def resolve_checkpoint_files(self, root: str, name: str, tenant: str | None) -> dict | None:
        return self.runtime.resolve_checkpoint_files(root, name, tenant)

    def delete_checkpoint(
        self, root: str, name: str, tenant: str | None, *, tinker_path: str | None = None
    ) -> None:
        del tinker_path
        self.runtime.delete_adapter(root, name, tenant)

    def delete_retired(self, root: str) -> None:
        self.runtime.delete_retired_adapters(root)

    def needs_sampling_transition(self) -> bool:
        return False

    async def ensure_sampling_owner(self) -> None:
        return None

    async def abort_inflight_samples(self) -> None:
        return None

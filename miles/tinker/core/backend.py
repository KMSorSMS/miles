"""Mode-agnostic gateway backend protocol (stdlib-only; separates TinkerService from LoRA vs Full-FT)."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from miles.tinker.core.sampler_gate import SamplerGateProtocol
from miles.tinker.core.types import ModelRecord, SamplingSessionRecord


@dataclass(frozen=True)
class ModelSpec:
    is_lora: bool
    lora_rank: int | None
    lora_alpha: float | None
    lora_seed: int | None = None


@dataclass(frozen=True)
class SampleTarget:
    lora_name: str | None = None
    lora_path: str | None = None
    weight_version: int | None = None
    kv_namespace: str | None = None


@dataclass(frozen=True)
class SavedCheckpoint:
    path: str
    commit_id: str | None
    root: str


@dataclass(frozen=True)
class PublishedSampler:
    path: str
    commit_id: str | None
    weight_version: int | None = None


@dataclass(frozen=True)
class SavedExternal:
    path: str
    commit_id: str | None
    size_bytes: int | None


@runtime_checkable
class GatewayBackend(Protocol):
    runtime: Any
    sampler_gate: SamplerGateProtocol
    supports_create_via_load_weights: bool
    supports_inflight: bool

    def client_config(self) -> dict: ...

    def capabilities_extra(self) -> dict: ...

    def validate_create_model(self, payload: dict) -> ModelSpec: ...

    def resolve_create_from_state_spec(self, tenant: str, payload: dict) -> ModelSpec: ...

    def set_drain_timeout_handler(self, handler: Callable[[], Awaitable[None]] | None) -> None: ...

    async def trainer_dead(self) -> bool: ...

    async def init_model(self, record: ModelRecord) -> dict | None: ...

    async def init_model_from_state(self, record: ModelRecord, load_payload: dict) -> dict | None: ...

    async def release_model(self, record: ModelRecord) -> dict | None: ...

    async def forward_backward(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict: ...

    async def forward_only(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict: ...

    async def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]: ...

    async def save_state(
        self, record: ModelRecord, name: str, overwrite: bool, ttl_seconds: int | None
    ) -> SavedCheckpoint | dict: ...

    async def load_state(self, record: ModelRecord, payload: dict) -> dict: ...

    async def publish_sampler_weights(
        self,
        record: ModelRecord,
        sampler_path: str | None,
        ttl_seconds: int | None,
        on_drain_timeout: Callable[[], Awaitable[None]] | None = None,
    ) -> PublishedSampler | dict: ...

    async def save_weights_external(
        self,
        record: ModelRecord,
        name: str,
        ttl_seconds: int | None,
        age_encryption_recipients: list[str],
    ) -> SavedExternal | dict: ...

    def weights_info(self, tenant: str, tinker_path: str) -> dict: ...

    def validate_sampling_session_creation(self, tenant: str, model_path: str | None) -> int | None: ...

    def resolve_sample_target(
        self, tenant: str, model_path: str | None, sampling_session: SamplingSessionRecord | None
    ) -> SampleTarget: ...

    def validate_sample_target(
        self, tenant: str, model_path: str | None, sampling_session: SamplingSessionRecord | None
    ) -> None: ...

    async def sample(self, payload: dict, target: SampleTarget) -> dict: ...

    async def engine_keys(self) -> frozenset[str]: ...

    async def publish_adapter(self, lora_name: str, lora_path: str) -> dict: ...

    def resolve_checkpoint_files(self, root: str, name: str, tenant: str | None) -> dict | None: ...

    def delete_checkpoint(
        self, root: str, name: str, tenant: str | None, *, tinker_path: str | None = None
    ) -> None: ...

    def delete_retired(self, root: str) -> None: ...

    def needs_sampling_transition(self) -> bool: ...

    async def ensure_sampling_owner(self) -> None: ...

    async def abort_inflight_samples(self) -> None: ...

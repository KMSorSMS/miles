"""Translate gateway datums to trainer batches and sampling requests to SGLang."""

import asyncio
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import secrets
import shutil
import socket
import subprocess
import sys
from argparse import Namespace
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal, TextIO

import httpx

from miles.backends.training_utils.checkpoint.adapter.commit import TENANT_FILENAME
from miles.backends.training_utils.checkpoint.adapter.commit import OwnershipError as AdapterOwnershipError
from miles.backends.training_utils.checkpoint.adapter.commit import (
    UncommittedAdapterDir,
    commit_adapter_dir,
    delete_adapter_dir,
    delete_retired_adapter_dirs,
    delete_unreferenced_adapter_dirs,
    format_sglang_lora_name,
    lock_checkpoint_root,
    resolve_adapter_dir,
)
from miles.backends.training_utils.checkpoint.adapter.parametrization import (
    PARAMETRIZATION_FILENAME,
    read_parametrization,
)
from miles.ray.rollout.train_data_conversion import ROLLOUT_DATA_VALUE_SPEC
from miles.tinker.core.types import OwnershipError, UserInputError
from miles.tinker.core.utils import PRE_COMMIT_META_FILENAME
from miles.utils import object_store
from miles.utils.http_utils import post
from miles.utils.lora.hf_lora_targets import GDN_IN_PROJ_COMPONENTS_BY_MODULE, HfLoraTargets
from miles.utils.lora.utils import matches_lora_target
from tinker.types.topk_logprobs import MASK_LOGPROB

# internal datum key -> trainer batch key
DATUM_TO_BATCH_KEYS = {"weights": "loss_weights", "advantages": "advantages", "sampling_logprobs": "rollout_log_probs"}
FULL_FT_MANIFEST_FILENAME = "manifest.json"
_COMMIT_ID_NBYTES = 8


def _pad_to_dp_multiple(slot_datums: list, dp_size: int) -> list:
    """Equalize DP shares with zero-mask datums; their outputs are dropped after the loss pass."""
    remainder = len(slot_datums) % dp_size
    if remainder == 0:
        return slot_datums
    slot, datum = slot_datums[-1]
    filler = dict(datum) | {"padding": True}
    return slot_datums + [(slot, filler)] * (dp_size - remainder)


def _build_train_data(slot_datums: list, *, include_adapter_slots: bool = True) -> dict:
    """Miles response_lengths select label positions here, including prompt targets."""
    datums = [datum for _, datum in slot_datums]
    train_data = {
        "tokens": [datum["tokens"] for datum in datums],
        "target_tokens": [datum["target_tokens"] for datum in datums],
        "loss_masks": [[0 if datum.get("padding") else 1] * datum["target_len"] for datum in datums],
        "response_lengths": [datum["target_len"] for datum in datums],
        "total_lengths": [len(datum["tokens"]) for datum in datums],
        "sample_indices": list(range(len(datums))),
        "dynamic_global_batch_size": len(datums),
    }
    if include_adapter_slots:
        train_data["adapter_slots"] = [slot for slot, _ in slot_datums]
    for datum_key, batch_key in DATUM_TO_BATCH_KEYS.items():
        if datum_key in datums[0]:
            train_data[batch_key] = [datum[datum_key] for datum in datums]
    return train_data


def _unpack_train_outputs(worker_results: list, num_datums: int) -> list[dict] | dict:
    by_index: dict[int, dict] = {}
    for worker_result in worker_results:
        if "error" in worker_result:
            return worker_result
        for datum_output in worker_result["per_datum"]:
            index = int(datum_output["sample_index"])
            if index not in by_index:
                item = {
                    "loss": float(datum_output["loss"]),
                    "logprobs": datum_output["logprobs"].tolist(),
                }
                if "entropy" in datum_output:
                    entropy = datum_output["entropy"]
                    item["entropy"] = list(entropy) if isinstance(entropy, (list, tuple)) else entropy.tolist()
                if "z_loss_sum" in datum_output:
                    item["z_loss_sum"] = float(datum_output["z_loss_sum"])
                if "logit_tokens" in datum_output:
                    item["logit_tokens"] = int(datum_output["logit_tokens"])
                if "logit_max_abs" in datum_output:
                    item["logit_max_abs"] = float(datum_output["logit_max_abs"])
                for mis_key in ("mis_seq_active", "mis_seq_masked", "mis_token_active", "mis_token_masked"):
                    if mis_key in datum_output:
                        item[mis_key] = float(datum_output[mis_key])
                by_index[index] = item
    return [by_index[index] for index in range(num_datums)]


SERVER_FINGERPRINT_FILENAME = "server_fingerprint.json"

_SECRET_KEY_RE = re.compile(
    r"(?:^|[^a-z0-9])("
    r"secret|password|passwd|credential|cookie|webhook|bearer|dsn|auth|"
    r"token(?!s\b|izer\b|[_-]?(?:id|ids|budget|limit|count|len|length|size)\b)|"
    r"key(?!s\b|[_-]?(?:value|values)\b)"
    r")(?:$|[^a-z0-9])",
    re.IGNORECASE,
)
_URL_CRED_RE = re.compile(r"(https?://)([^/@\s]+@)")
_MEGATRON_CONFIG_KEYS = (
    "bf16",
    "fp16",
    "optimizer",
    "lr",
    "min_lr",
    "weight_decay",
    "adam_beta1",
    "adam_beta2",
    "adam_eps",
    "clip_grad",
    "use_dynamic_batch_size",
    "max_tokens_per_gpu",
    "recompute_granularity",
    "recompute_method",
    "recompute_num_layers",
    "qkv_format",
    "log_probs_chunk_size",
    "attention_backend",
    "attention_dropout",
    "hidden_dropout",
    "attention_softmax_in_fp32",
    "accumulate_allreduce_grads_in_fp32",
    "gradient_accumulation_fusion",
    "megatron_to_hf_mode",
    "num_layers",
    "hidden_size",
    "ffn_hidden_size",
    "num_attention_heads",
    "num_query_groups",
    "vocab_size",
    "rotary_base",
    "kv_channels",
    "qk_layernorm",
)
_VERSION_PACKAGES = (
    "miles",
    "sglang",
    "sglang-router",
    "megatron-core",
    "transformers",
    "ray",
    "flashinfer-python",
    "tinker",
)


def _sanitize_value(key: str, value: Any) -> Any:
    if _SECRET_KEY_RE.search(key):
        return "***"
    if isinstance(value, str):
        return _URL_CRED_RE.sub(r"\1***@", value)
    if isinstance(value, (bool, int, float)) or value is None:
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(key, v) for v in value]
    if isinstance(value, dict):
        return {str(k): _sanitize_value(str(k), v) for k, v in value.items()}
    return str(value)


def _sanitize_argv_value(val: str) -> str:
    stripped = val.strip()
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except Exception:
            parsed = None
        if isinstance(parsed, (dict, list)):
            return json.dumps(_sanitize_value("", parsed), separators=(",", ":"))
    return _URL_CRED_RE.sub(r"\1***@", val)


def _sanitize_argv(argv: list[str] | tuple[str, ...]) -> list[str]:
    out: list[str] = []
    redact_next = False
    for item in argv:
        s = str(item)
        if redact_next:
            out.append("***")
            redact_next = False
            continue
        if s.startswith("-"):
            if "=" in s:
                flag, val = s.split("=", 1)
                redacted = "***" if _SECRET_KEY_RE.search(flag) else _sanitize_argv_value(val)
                out.append(f"{flag}={redacted}")
            else:
                out.append(s)
                if _SECRET_KEY_RE.search(s):
                    redact_next = True
        else:
            out.append(_sanitize_argv_value(s))
    return out


def _collect_server_hardware() -> dict[str, Any]:
    cuda_available = False
    cuda_version = None
    device_count = 0
    device_name = None
    gpu_memory_mib = None
    try:
        import torch

        cuda_version = getattr(torch.version, "cuda", None)
        if torch.cuda.is_available():
            cuda_available = True
            device_count = int(torch.cuda.device_count())
            if device_count > 0:
                device_name = torch.cuda.get_device_name(0)
                props = torch.cuda.get_device_properties(0)
                gpu_memory_mib = int(round(props.total_memory / (1024 * 1024)))
    except Exception:
        pass

    # Fallback when serve_tinker.py driver hides GPUs (e.g. Ray owns GPUs on host).
    if device_count == 0:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
                if lines:
                    cuda_available = True
                    device_count = len(lines)
                    parts = [p.strip() for p in lines[0].split(",")]
                    device_name = parts[0] or None
                    if len(parts) > 1 and parts[1].isdigit():
                        gpu_memory_mib = int(parts[1])
        except (OSError, subprocess.SubprocessError):
            pass

    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "cuda_available": cuda_available,
        "cuda_version": cuda_version,
        "device_count": device_count,
        "device_name": device_name,
        "gpu_memory_mib": gpu_memory_mib,
    }


def _collect_server_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "python": platform.python_version(),
        "torch": None,
        "torch_cuda": None,
    }
    try:
        import torch

        versions["torch"] = torch.__version__
        versions["torch_cuda"] = getattr(torch.version, "cuda", None)
    except Exception:
        pass
    for pkg in _VERSION_PACKAGES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = None
    return versions


def _collect_server_git(repo_dir: Path) -> dict[str, Any]:
    info: dict[str, Any] = {"sha": None, "branch": None, "dirty": None, "dirty_diff_sha256": None}
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=3, check=False)
        if sha.returncode != 0:
            return info
        info["sha"] = sha.stdout.strip() or None
        br = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=3, check=False
        )
        if br.returncode == 0:
            info["branch"] = br.stdout.strip() or None
        st = subprocess.run(["git", "status", "--porcelain"], cwd=repo_dir, capture_output=True, text=True, timeout=3, check=False)
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
            info["dirty"] = dirty
            if dirty:
                diff = subprocess.run(["git", "diff", "HEAD"], cwd=repo_dir, capture_output=True, timeout=3, check=False)
                if diff.returncode == 0:
                    info["dirty_diff_sha256"] = hashlib.sha256(diff.stdout).hexdigest()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def build_tinker_server_config(
    args,
    *,
    dp_size: int,
    base_model: str | None = None,
    base_model_fingerprint_value: str | None = None,
    max_tokens_per_datum: int | None = None,
    max_tokens_per_sample: int | None = None,
    argv: list[str] | None = None,
) -> dict[str, Any]:
    """Build a sanitized, JSON-serializable snapshot of Miles Tinker server configuration."""
    is_ns = isinstance(args, (Namespace, SimpleNamespace))
    raw_vars = vars(args) if is_ns else {}

    def _get(name: str, default: Any = None) -> Any:
        if is_ns:
            return raw_vars.get(name, default)
        return getattr(args, name, default)

    raw_megatron = _get("raw_megatron")
    megatron_base = raw_megatron.base_args if raw_megatron is not None and hasattr(raw_megatron, "base_args") else raw_vars
    sglang_cfg = _get("sglang")

    def _mget(name: str, default: Any = None) -> Any:
        if isinstance(megatron_base, dict) and name in megatron_base:
            return megatron_base[name]
        return _get(name, default)

    sglang_summary: dict[str, Any] = {}
    if sglang_cfg is not None:
        raw_sg = getattr(sglang_cfg, "base_args", None)
        if isinstance(raw_sg, dict):
            for k, v in sorted(raw_sg.items()):
                if v is None:
                    continue
                sglang_summary[str(k)] = _sanitize_value(str(k), v)
        elif hasattr(sglang_cfg, "common_value"):
            for k in (
                "context_length",
                "mem_fraction_static",
                "max_total_tokens",
                "max_running_requests",
                "enable_deterministic_inference",
                "disable_radix_cache",
                "disable_overlap_schedule",
                "attention_backend",
                "tokenizer_path",
            ):
                val = sglang_cfg.common_value(k)
                if val is not None:
                    sglang_summary[k] = _sanitize_value(k, val)

    megatron_summary: dict[str, Any] = {}
    for k in _MEGATRON_CONFIG_KEYS:
        val = _mget(k)
        if val is not None:
            megatron_summary[k] = _sanitize_value(k, val)

    tinker_summary: dict[str, Any] = {
        "training_mode": _get("tinker_training_mode", "lora"),
        "base_model": base_model,
        "base_model_fingerprint": base_model_fingerprint_value,
        "hf_checkpoint": _sanitize_value("hf_checkpoint", _get("hf_checkpoint")),
        "seed": _get("seed", _mget("seed")),
        "tinker_deterministic": bool(_get("tinker_deterministic", False)),
        "tinker_gateway_deterministic": bool(_get("tinker_gateway_deterministic", False)),
        "deterministic_mode": bool(_mget("deterministic_mode", False)),
        "sglang_enable_deterministic_inference": bool(
            sglang_cfg.common_value("enable_deterministic_inference")
            if sglang_cfg is not None and hasattr(sglang_cfg, "common_value")
            else sglang_summary.get("enable_deterministic_inference", False)
        ),
        "debug_deterministic_collective": bool(_get("debug_deterministic_collective", False)),
        "colocate": bool(_get("colocate", False)),
        "offload_train": bool(_get("offload_train", False)),
        "offload_rollout": bool(_get("offload_rollout", False)),
        "offload_rollout_level": _get("offload_rollout_level"),
        "pause_generation_mode": _get("pause_generation_mode"),
        "max_tokens_per_datum": max_tokens_per_datum,
        "max_tokens_per_sample": max_tokens_per_sample,
        "lora_rank": _get("lora_rank"),
        "lora_alpha": _get("lora_alpha"),
        "lora_type": _get("lora_type"),
        "multi_lora_n_adapters": _get("multi_lora_n_adapters"),
    }

    topology: dict[str, Any] = {
        "num_gpus_per_node": _get("num_gpus_per_node"),
        "actor_num_nodes": _get("actor_num_nodes"),
        "actor_num_gpus_per_node": _get("actor_num_gpus_per_node"),
        "rollout_num_gpus": _get("rollout_num_gpus"),
        "rollout_num_gpus_per_engine": _get("rollout_num_gpus_per_engine"),
        "dp_size": int(dp_size),
        "tp_size": int(_mget("tensor_model_parallel_size", 1) or 1),
        "pp_size": int(_mget("pipeline_model_parallel_size", 1) or 1),
        "cp_size": int(_mget("context_parallel_size", 1) or 1),
        "ep_size": int(_mget("expert_model_parallel_size", 1) or 1),
        "etp_size": int(_mget("expert_tensor_parallel_size", 1) or 1),
        "sequence_parallel": bool(_mget("sequence_parallel", False)),
    }

    repo_root = Path(__file__).resolve().parents[2]
    cli_argv = sys.argv[1:] if argv is None else argv
    return {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tinker": tinker_summary,
        "topology": topology,
        "megatron": megatron_summary,
        "sglang": sglang_summary,
        "argv": _sanitize_argv(cli_argv),
        "hardware": _collect_server_hardware(),
        "versions": _collect_server_versions(),
        "git": _collect_server_git(repo_root),
    }


def write_tinker_audit_report(
    args,
    *,
    checkpoint_root: str,
    dp_size: int,
    base_model: str | None = None,
    base_model_fingerprint_value: str | None = None,
) -> Path:
    """Write a redacted ``server_fingerprint.json`` to ``checkpoint_root`` using Miles ``env_report``.

    Opt-in via ``--tinker-save-audit-report`` (independent of ``--tinker-deterministic``).
    Captures git SHAs / dirty diff hashes, installed package versions, redacted environment
    variables, parallelism topology, and determinism flags atomically at server startup.
    """
    from miles.utils.env_report.collector import collect_env_report, collect_env_report_snapshot

    snapshot = collect_env_report_snapshot(args)
    report = collect_env_report(snapshot=snapshot)

    is_ns = isinstance(args, (Namespace, SimpleNamespace))
    megatron_base = (
        (vars(args).get("raw_megatron").base_args if vars(args).get("raw_megatron") is not None else vars(args))
        if is_ns
        else args.raw_megatron.base_args
    )
    sglang_cfg = vars(args).get("sglang") if is_ns else args.sglang
    tinker_summary = {
        "training_mode": vars(args).get("tinker_training_mode", "lora") if is_ns else args.tinker_training_mode,
        "base_model": base_model,
        "base_model_fingerprint": base_model_fingerprint_value,
        "seed": vars(args).get("seed", megatron_base.get("seed")) if is_ns else args.seed,
        "tinker_deterministic": bool(vars(args).get("tinker_deterministic", False))
        if is_ns
        else bool(args.tinker_deterministic),
        "tinker_gateway_deterministic": bool(vars(args).get("tinker_gateway_deterministic", False))
        if is_ns
        else bool(args.tinker_gateway_deterministic),
        "deterministic_mode": bool(megatron_base.get("deterministic_mode", False)),
        "sglang_enable_deterministic_inference": bool(
            sglang_cfg.common_value("enable_deterministic_inference") if sglang_cfg is not None else False
        ),
        "debug_deterministic_collective": bool(
            vars(args).get("debug_deterministic_collective", False)
            if is_ns
            else args.debug_deterministic_collective
        ),
        "topology": {
            "dp_size": int(dp_size),
            "tp_size": int(megatron_base.get("tensor_model_parallel_size", 1)),
            "pp_size": int(megatron_base.get("pipeline_model_parallel_size", 1)),
            "cp_size": int(megatron_base.get("context_parallel_size", 1)),
            "sglang_tp_size": int(
                vars(args).get("rollout_num_gpus_per_engine", 1) if is_ns else args.rollout_num_gpus_per_engine
            ),
        },
    }

    payload = {
        "schema_version": 1,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "tinker": tinker_summary,
        "env_report": report.model_dump(mode="json"),
    }
    root = Path(checkpoint_root)
    root.mkdir(parents=True, exist_ok=True)
    out_path = root / SERVER_FINGERPRINT_FILENAME
    tmp_path = root / f".{SERVER_FINGERPRINT_FILENAME}.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path


def commit_adapter(root: str, name: str, written: UncommittedAdapterDir, overwrite: bool) -> None:
    """The gateway is the committer of every adapter dir under its checkpoint root."""
    commit_adapter_dir(Path(root), name, written, overwrite=overwrite)


def delete_retired_adapters(root: str) -> None:
    delete_retired_adapter_dirs(Path(root))


def take_checkpoint_root(checkpoint_root: str) -> TextIO:
    """Lock the root for this gateway, then recover every checkpoint root under it (``<model_id>/<kind>``)."""
    lock = lock_checkpoint_root(Path(checkpoint_root))
    for adapter_root in Path(checkpoint_root).glob("*/*"):
        if adapter_root.is_dir():
            delete_unreferenced_adapter_dirs(adapter_root)
    return lock


def _is_pre_commit_dir(root: str, name: str) -> bool:
    checkpoint_dir = Path(root) / name
    # by content, not by link: an overwrite interrupted after adopting a pre-commit dir leaves <name> linked to it
    return (checkpoint_dir / PRE_COMMIT_META_FILENAME).is_file() and not (
        checkpoint_dir / PARAMETRIZATION_FILENAME
    ).is_file()


def resolve_adapter(root: str, name: str, tenant: str, model_id: str) -> dict | None:
    """A committed adapter's physical dir, sglang name and parametrization; None for a dir written before commits."""
    if _is_pre_commit_dir(root, name):
        return None
    try:
        committed = resolve_adapter_dir(Path(root), name, tenant=tenant)
        if committed is None:
            return None
        parametrization = read_parametrization(committed.path)
    except AdapterOwnershipError as error:
        raise OwnershipError(f"adapter {name!r} does not belong to this tenant") from error
    # ValueError covers undecodable and unparseable files; KeyError and TypeError a parsed file of the wrong schema
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UserInputError(f"cannot read adapter {name!r}: {error}") from error
    return {
        "path": str(committed.path),
        "lora_name": format_sglang_lora_name(model_id, name, committed.commit_id),
        "parametrization": asdict(parametrization),
    }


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


def resolve_checkpoint_files(root: str, name: str, tenant: str | None) -> dict | None:
    """A committed checkpoint's physical dir, commit id and the files a client may download (not the
    gateway-private tenant.json); None when it does not exist or was written before commits. ``tenant`` None skips
    the ownership check."""
    if _is_pre_commit_dir(root, name):
        return None
    try:
        committed = resolve_adapter_dir(Path(root), name, tenant=tenant)
    except AdapterOwnershipError as error:
        raise OwnershipError(f"checkpoint {name!r} does not belong to this tenant") from error
    if committed is None:
        return None
    files = sorted(p.name for p in committed.path.iterdir() if p.is_file() and p.name != TENANT_FILENAME)
    return {"path": str(committed.path), "commit_id": committed.commit_id, "files": files}


def delete_adapter(root: str, name: str, tenant: str | None) -> None:
    try:
        delete_adapter_dir(Path(root), name, tenant=tenant)
    except AdapterOwnershipError as error:
        raise OwnershipError(f"checkpoint {name!r} does not belong to this tenant") from error


# a fused HF module's adapter is recorded under its components' leaves
_FUSED_LEAF_BY_COMPONENT = {
    component: leaf for leaf, components in GDN_IN_PROJ_COMPONENTS_BY_MODULE.items() for component in components
} | {"gate_proj": "gate_up_proj", "up_proj": "gate_up_proj"}


def classify_lora_groups(target_modules, layout: HfLoraTargets) -> dict[str, bool]:
    """The train_* flags of an adapter from the HF targets it records."""
    groups = {
        "train_attn": layout.attention + layout.whole_fused_attention,
        "train_mlp": layout.mlp,
        "train_unembed": layout.unembed,
    }
    # a checkpoint records routed experts stacked (experts.down_proj) where the layout names them per expert
    groups = {
        flag: (*globs, *(g.replace(".experts.*.", ".experts.") for g in globs)) for flag, globs in groups.items()
    }
    flags = dict.fromkeys(groups, False)
    for module in target_modules:
        parent, _, leaf = module.rpartition(".")
        names = (
            (module, f"{parent}.{_FUSED_LEAF_BY_COMPONENT[leaf]}") if leaf in _FUSED_LEAF_BY_COMPONENT else (module,)
        )
        hits = [flag for flag, globs in groups.items() if any(matches_lora_target(n, g) for n in names for g in globs)]
        if not hits:
            # a checkpoint another gateway wrote may come from another model
            raise UserInputError(f"adapter target {module!r} is in no LoRA group of this model")
        flags.update(dict.fromkeys(hits, True))
    return flags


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


class _BaseMilesRuntime:
    """Shared datum batching, trainer RPC dispatch, and SGLang HTTP sampling."""

    _include_adapter_slots: bool = True

    def __init__(self, trainer, router_url: str, dp_size: int = 1) -> None:
        self.trainer = trainer
        self.router_url = router_url
        self.dp_size = dp_size

    async def trainer_dead(self) -> bool:
        return await self.trainer.has_errored_cell()

    async def forward_backward(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        return await self._execute_batch("forward_backward", batch_id, slot_datums, loss_fn, loss_fn_config)

    async def forward_only(
        self, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        return await self._execute_batch("forward_only", batch_id, slot_datums, loss_fn, loss_fn_config)

    async def _execute_batch(
        self, method: str, batch_id: int, slot_datums: list, loss_fn: str, loss_fn_config: dict
    ) -> list[dict] | dict:
        train_data = _build_train_data(
            _pad_to_dp_multiple(slot_datums, self.dp_size),
            include_adapter_slots=self._include_adapter_slots,
        )
        train_data["loss_fn"] = loss_fn
        train_data["loss_fn_config"] = loss_fn_config
        worker_results = await self._call_trainer(method, batch_id, train_data)
        return _unpack_train_outputs(worker_results, len(slot_datums))

    async def _call_trainer(self, method: str, batch_id: int, train_data: dict) -> list:
        store = object_store.get_instance()
        data_ref = store.put(value=train_data, value_spec=ROLLOUT_DATA_VALUE_SPEC)
        try:
            return await getattr(self.trainer, method)(
                batch_id=batch_id, data_ref=data_ref
            )  # config-access-exempt: attribute selected at runtime from method
        finally:
            store.remove(data_ref)

    async def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        worker_results = await self.trainer.optim_step(adam_params_by_slot=adam_params_by_slot)
        return worker_results[0]

    # -------- sampling --------

    async def sample(self, payload: dict, lora_name: str | None = None, lora_path: str | None = None) -> dict:
        request = self._generate_request(payload, lora_name, lora_path)
        try:
            responses = await asyncio.gather(
                *[
                    post(f"{self.router_url}/generate", _with_sample_seed(request, index))
                    for index in range(payload["num_samples"])
                ]
            )
        except httpx.HTTPStatusError as error:
            if 400 <= error.response.status_code < 500 and error.response.status_code not in (408, 429):
                raise UserInputError(error.response.text) from error
            return {"error": f"{error}: {error.response.text}"}
        except httpx.HTTPError as error:
            return {"error": str(error)}
        sequences = [_to_sequence(response) for response in responses]
        for sequence in sequences:
            if "error" in sequence:
                return sequence
        result = {"sequences": sequences}
        if payload["prompt_logprobs"]:
            result["prompt_logprobs"] = _prompt_logprobs(responses[0])
        if payload["topk_prompt_logprobs"]:
            result["topk_prompt_logprobs"] = _topk_prompt_logprobs(responses[0], payload["topk_prompt_logprobs"])
        return result

    def _generate_request(self, payload: dict, lora_name: str | None, lora_path: str | None = None) -> dict:
        # every SDK SamplingParams field, which core has already validated
        params = payload["sampling_params"]
        sampling_params = {
            "max_new_tokens": params["max_tokens"],
            "temperature": params["temperature"],
            "top_p": params["top_p"],
            "top_k": params["top_k"],
        }
        if params["seed"] is not None:
            sampling_params["sampling_seed"] = params["seed"]
        stop = params["stop"]
        if stop is not None:
            if stop == []:
                # tinker defines stop=[] as disabling every stop token, EOS included
                sampling_params["ignore_eos"] = True
            elif isinstance(stop, list) and isinstance(stop[0], int):
                sampling_params["stop_token_ids"] = stop
            else:
                sampling_params["stop"] = stop
        request = {"input_ids": payload["prompt_tokens"], "sampling_params": sampling_params, "return_logprob": True}
        if payload["prompt_logprobs"] or payload["topk_prompt_logprobs"]:
            request["logprob_start_len"] = 0
        if payload["topk_prompt_logprobs"]:
            request["top_logprobs_num"] = payload["topk_prompt_logprobs"]
        if lora_name is not None:
            request["lora_path"] = lora_name
            if lora_path is not None:
                # request-carried backfill source: the engine refills an evicted version itself
                request["lora_backfill_paths"] = {lora_name: lora_path}
        return request


class MilesBackend(_BaseMilesRuntime):
    """Multi-LoRA Miles runtime (signature and behavior preserved for backward compatibility)."""

    _include_adapter_slots = True

    def __init__(self, trainer, router_url: str, lora_layout: HfLoraTargets, dp_size: int = 1) -> None:
        super().__init__(trainer, router_url, dp_size=dp_size)
        self.lora_layout = lora_layout

    def lora_groups(self, target_modules) -> dict[str, bool]:
        return classify_lora_groups(target_modules, self.lora_layout)

    async def load_slot(
        self, slot: int, rank: int, alpha: float, source: dict | None = None, seed: int | None = None
    ) -> dict | None:
        return _slot_failure(await self.trainer.load_slot(slot, rank, alpha, source=source, seed=seed))

    async def unload_slot(self, slot: int) -> dict | None:
        return _slot_failure(await self.trainer.unload_slot(slot))

    async def save_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        """The uncommitted state every rank agreed on; a failed save raises."""
        worker_results = await self.trainer.save_slot(
            slot=slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
        )
        return worker_results[0]

    async def export_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        """The uncommitted export every rank agreed on; a worker failure raises out of the trainer call."""
        results = await self.trainer.export_slot(
            slot=slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
        )
        return results[0]

    async def export_external(
        self,
        slot: int,
        root: str,
        name: str,
        tenant_digest: str,
        parametrization_fields: dict,
        age_encryption_recipients: list[str],
    ) -> UncommittedAdapterDir:
        worker_results = await self.trainer.export_external_slot(
            slot=slot,
            root=root,
            name=name,
            tenant_digest=tenant_digest,
            parametrization_fields=parametrization_fields,
            age_encryption_recipients=age_encryption_recipients,
        )
        return worker_results[0]

    commit_adapter = staticmethod(commit_adapter)
    delete_retired_adapters = staticmethod(delete_retired_adapters)
    resolve_adapter = staticmethod(resolve_adapter)
    resolve_checkpoint_files = staticmethod(resolve_checkpoint_files)
    delete_adapter = staticmethod(delete_adapter)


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

    async def _offload_trainer(self) -> None:
        if self.offload_train:
            await self.trainer.offload()
        else:
            await self.trainer.clear_memory()

    async def _broadcast_weights(self, *, rollout_id: int) -> None:
        info = await self.inference_controller.start_update_weights()
        try:
            output = await self.trainer.update_weights(info=info, rollout_id=rollout_id)
        except BaseException:
            await self.inference_controller.abort_update_weights()
            raise
        await self.inference_controller.end_update_weights(
            snapshot_cell_id_to_hashes=info.snapshot_cell_id_to_hashes,
            failed_cell_ids=output.failed_cell_ids,
            collect_checksums=False,
        )

    async def initial_weight_sync(self) -> None:
        """Startup NCCL broadcast so SGLang cells exit StatePendingWeights and register with router."""
        await self._broadcast_weights(rollout_id=0)
        if self.offload_rollout:
            await self.inference_controller.onload_kv()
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
            else:
                await self.inference_controller.flush_cache()
            await self._broadcast_weights(rollout_id=weight_version)
            if was_training and self.offload_rollout:
                await self.inference_controller.onload_kv()
            self.gpu_owner = "sampling"
            return

        # Disaggregated GPUs: WeightUpdater owns pause_generation -> flush_cache -> broadcast -> continue_generation.
        await self._broadcast_weights(rollout_id=weight_version)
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


def _slot_failure(worker_results: list) -> dict | None:
    return next((result for result in worker_results if result is not None), None)


def _rank0_or_error(worker_results: list) -> dict | None:
    for result in worker_results:
        if isinstance(result, dict) and "error" in result:
            return result
    return next((result for result in worker_results if result is not None), None)


_SAMPLE_SEED_STRIDE = 0x9E3779B97F4A7C15


def _with_sample_seed(request: dict, index: int) -> dict:
    """Give each sample a distinct non-negative 63-bit seed when the caller pins the request seed.

    Kept in [0, 2**63 - 1] so derived seeds satisfy both Rust sglang-router (u64) and
    SGLang Python SamplingParams (signed int64).
    """
    request = dict(request)
    params = dict(request["sampling_params"])
    if (seed := params.get("sampling_seed")) is not None and (index > 0 or seed < 0 or seed >= (1 << 63)):
        params["sampling_seed"] = (seed + index * _SAMPLE_SEED_STRIDE) & 0x7FFFFFFFFFFFFFFF
    request["sampling_params"] = params
    return request


def _prompt_logprobs(response: dict) -> list[float]:
    entries = response["meta_info"]["input_token_logprobs"]
    return [float("nan") if entry[0] is None else float(entry[0]) for entry in entries]


def _topk_prompt_logprobs(response: dict, k: int) -> dict:
    token_ids, logprobs = [], []
    for position in response["meta_info"]["input_top_logprobs"]:
        candidates = position or []
        candidate_token_ids = [entry[1] for entry in candidates][:k]
        candidate_logprobs = [float(entry[0]) for entry in candidates][:k]
        token_ids.append(candidate_token_ids + [0] * (k - len(candidate_token_ids)))
        logprobs.append(candidate_logprobs + [MASK_LOGPROB] * (k - len(candidate_logprobs)))
    return {"token_ids": token_ids, "logprobs": logprobs}


def _to_sequence(response: dict) -> dict:
    output_token_logprobs = response["meta_info"]["output_token_logprobs"]
    finish = response["meta_info"]["finish_reason"]["type"]
    if finish == "abort":
        # a truncated sequence must fail the request, not pass as a completed sample
        return {"error": "the engine aborted this sample; resubmit the request"}
    return {
        "tokens": [entry[1] for entry in output_token_logprobs],
        "logprobs": [entry[0] for entry in output_token_logprobs],
        "stop_reason": "length" if finish == "length" else "stop",
    }

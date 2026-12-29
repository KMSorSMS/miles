"""Redacted Tinker server configuration snapshot and startup audit report helpers."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import socket
import subprocess
import sys
from argparse import Namespace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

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
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, capture_output=True, text=True, timeout=3, check=False
        )
        if sha.returncode != 0:
            return info
        info["sha"] = sha.stdout.strip() or None
        br = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=repo_dir,
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if br.returncode == 0:
            info["branch"] = br.stdout.strip() or None
        st = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_dir, capture_output=True, text=True, timeout=3, check=False
        )
        if st.returncode == 0:
            dirty = bool(st.stdout.strip())
            info["dirty"] = dirty
            if dirty:
                diff = subprocess.run(
                    ["git", "diff", "HEAD"], cwd=repo_dir, capture_output=True, timeout=3, check=False
                )
                if diff.returncode == 0:
                    info["dirty_diff_sha256"] = hashlib.sha256(diff.stdout).hexdigest()
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def _safe_common_value(sglang_cfg: Any, key: str, default: Any = None) -> Any:
    if sglang_cfg is None or not hasattr(sglang_cfg, "common_value"):
        return default
    try:
        return sglang_cfg.common_value(key)
    except (KeyError, AttributeError, AssertionError):
        return default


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
    megatron_base = (
        raw_megatron.base_args if raw_megatron is not None and hasattr(raw_megatron, "base_args") else raw_vars
    )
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
                val = _safe_common_value(sglang_cfg, k)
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
            _safe_common_value(
                sglang_cfg,
                "enable_deterministic_inference",
                sglang_summary.get("enable_deterministic_inference", False),
            )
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
            _safe_common_value(sglang_cfg, "enable_deterministic_inference", False)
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

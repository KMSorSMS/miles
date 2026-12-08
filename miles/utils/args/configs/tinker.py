from typing import Literal

from miles.utils.args.schema import A, Arg, BaseConfig


class TinkerTrainingModeConfig(BaseConfig):
    tinker_training_mode: A[
        Literal["lora", "full_ft"],
        Arg(
            type_parser=str,
            choices=("lora", "full_ft"),
            help="Training mode served by serve_tinker.py: lora (multi-LoRA) or full_ft (single-tenant full fine-tuning)",
        ),
    ] = "lora"


class TinkerConfig(TinkerTrainingModeConfig):
    tinker_lora_groups: list[str] | None = None
    tinker_sampler_drain_timeout_s: A[
        float,
        Arg(
            help="Seconds to wait for in-flight sampling requests to drain before a full-FT weight sync",
        ),
    ] = 300.0
    tinker_deterministic: A[
        bool,
        Arg(
            help="Enable strict L4 bitwise deterministic mode across Megatron, SGLang, Ray workers, and Tinker Gateway",
        ),
    ] = False
    tinker_gateway_deterministic: A[
        bool,
        Arg(
            help=(
                "Independently enable Tinker Gateway deterministic isolation only (no cross-request coalescing, "
                "parallel_fwdbwd_chunks=false, explicit sampling seed enforcement, fixed default LoRA seed) "
                "without forcing SGLang deterministic inference or Megatron deterministic_mode"
            ),
        ),
    ] = False
    tinker_save_audit_report: A[
        bool,
        Arg(
            help=(
                "Independently write a redacted server_fingerprint.json audit report (git SHA/dirty diff, "
                "package versions, redacted env vars, topology, and determinism flags) to --tinker-checkpoint-root"
            ),
        ),
    ] = False
    tinker_server_host: A[str, Arg()] = "0.0.0.0"
    tinker_server_port: A[int, Arg()] = 10613
    tinker_base_model: A[
        str | None,
        Arg(help="Model name advertised by the gateway (default: --hf-checkpoint)"),
    ] = None
    tinker_checkpoint_root: A[
        str | None,
        Arg(help="Directory for tinker:// checkpoints (required by serve_tinker.py)"),
    ] = None
    tinker_public_url: A[
        str | None,
        Arg(
            help="URL clients reach the gateway at, e.g. https://gw.example.com/tinker/ behind a TLS or path-prefix "
            "ingress; download URLs are built from it (default: the URL each request arrived at)"
        ),
    ] = None

import asyncio
import os
import signal
import logging
from argparse import Namespace
from contextlib import suppress
from types import SimpleNamespace

import uvicorn

from miles.backends.training_utils.checkpoint.adapter.parametrization import base_model_fingerprint
from miles.ray.placement_group import create_trainer_handles
from miles.ray.rollout.router_manager import resolve_router_addrs
from miles.ray.specs.inference import compute_router_providers, create_inference_controller_handle
from miles.ray.specs.train import ACTOR_ROLE, compute_trainer_configs
from miles.ray.train.init_request import TrainerControllerInitRequest
from miles.tinker.arguments import configure_tinker_args, validate_tinker_args
from miles.tinker.core.full_ft_backend import FullFTGatewayBackend
from miles.tinker.core.service import TinkerService
from miles.tinker.core.types import GatewayConfig
from miles.tinker.full_ft_runtime import MilesFullFTRuntime
from miles.tinker.runtime import MilesBackend, take_checkpoint_root
from miles.tinker.server.app import build_app
from miles.tinker.server.encoding import assert_installed_sdk_version
from miles.tinker.server_config import build_tinker_server_config, write_tinker_audit_report
from miles.utils.args.trainer_utils import compute_trainer_ckpt_load_config
from miles.utils.arguments import parse_args
from miles.utils.async_utils import Disposer, with_disposer
from miles.utils.hf_utils.config import load_hf_config
from miles.utils.http_utils import init_http_client
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets
from miles.utils.orchestration_utils import ArgvOrchestratorStartupInfo, init_orchestration_script

logger = logging.getLogger(__name__)


async def serve(args, *, disposer: Disposer):
    assert_installed_sdk_version()
    mode = args.tinker_training_mode
    if mode == "lora":
        assert args.multi_lora, "serve_tinker requires --multi-lora-n-adapters > 0"
    validate_tinker_args(args)
    trainer_configs = compute_trainer_configs(args)
    [actor_config] = [config for config in trainer_configs if config.role == ACTOR_ROLE]
    ckpt_load_config = compute_trainer_ckpt_load_config(args, actor_config)
    assert ckpt_load_config is not None
    assert args.hf_checkpoint is not None, "Tinker requires --hf-checkpoint"
    if mode == "lora":
        assert not ckpt_load_config.resume_from_ckpt, "Tinker LoRA cannot resume base weights from --load"
        if args.megatron_to_hf_mode == "bridge":
            assert (
                ckpt_load_config.load == args.hf_checkpoint
            ), "Tinker trainers and engines must load the same frozen HF base"
        else:
            assert (
                args.ref_load is not None and ckpt_load_config.load == args.ref_load
            ), "Tinker LoRA in --megatron-to-hf-mode raw requires --ref-load <torch_dist>"
    else:
        assert (
            ckpt_load_config.load is not None
        ), "Full-FT Tinker requires a valid checkpoint load source (--hf-checkpoint or --ref-load)"
    full_hf_config = load_hf_config(args.hf_checkpoint)
    hf_config = full_hf_config.get_text_config()
    max_tokens_per_datum = hf_config.max_position_embeddings
    if args.max_tokens_per_gpu is not None:
        # The trainer pads each packed microbatch to this multiple.
        pad_size = args.raw_megatron.base_args["tensor_model_parallel_size"] * args.data_pad_size_multiplier
        local_token_limit = args.max_tokens_per_gpu // pad_size * pad_size
        if args.raw_megatron.base_args["context_parallel_size"] > 1:
            # each rank holds two equal zigzag chunks per datum
            local_token_limit -= local_token_limit % 2
        trainer_token_limit = local_token_limit * args.raw_megatron.base_args["context_parallel_size"]
        max_tokens_per_datum = min(max_tokens_per_datum, trainer_token_limit)
    assert max_tokens_per_datum > 0, "trainer token budget must fit at least one padding block"
    engine_context_length = args.sglang.common_value("context_length") or hf_config.max_position_embeddings
    # SGLang rejects inputs with len >= min(context_len - 1, kv_capacity - 1) - 5, assuming the KV pool
    # exceeds one context; a sequence sampled up to the window must still be accepted as a scoring prompt.
    max_tokens_per_sample = min(max_tokens_per_datum, engine_context_length - 7)
    # a second gateway on this root fails here, not after the trainer and engines start; released after they stop
    checkpoint_root_lock = take_checkpoint_root(args.tinker_checkpoint_root)
    disposer.add(checkpoint_root_lock.close)
    capability = init_orchestration_script(ArgvOrchestratorStartupInfo.create(args), disposer=disposer)
    trainer_request = TrainerControllerInitRequest(
        num_rollout=args.num_rollout,
        wandb_run_id=args.wandb_run_id,
        mlflow_run_id=args.mlflow_run_id,
        ckpt_load_config=ckpt_load_config,
    )

    await resolve_router_addrs(args, router_providers=compute_router_providers(args, capability=capability))
    inference_controller = create_inference_controller_handle(capability=capability)
    await inference_controller.init()
    disposer.add(inference_controller)
    args.inference_runtime_mut_state.set_(await inference_controller.get_inference_runtime_immut_state())
    init_http_client(args)

    trainer = create_trainer_handles(args, trainer_configs=trainer_configs, capability=capability)[
        actor_config.trainer_id
    ]
    await trainer.init(trainer_request)
    disposer.add(trainer)

    router_url = f"http://{args.sglang_router_ip}:{args.sglang_router_port}"
    actor_world_size = args.actor_num_nodes * args.actor_num_gpus_per_node
    dp_size = actor_world_size // (
        args.raw_megatron.base_args["tensor_model_parallel_size"]
        * args.raw_megatron.base_args["pipeline_model_parallel_size"]
        * args.raw_megatron.base_args["context_parallel_size"]
    )

    deterministic = (
        bool(vars(args).get("tinker_deterministic", False))
        if isinstance(args, (Namespace, SimpleNamespace))
        else bool(args.tinker_deterministic)
    )
    gateway_deterministic = deterministic or (
        bool(vars(args).get("tinker_gateway_deterministic", False))
        if isinstance(args, (Namespace, SimpleNamespace))
        else bool(args.tinker_gateway_deterministic)
    )
    save_audit_report = (
        bool(vars(args).get("tinker_save_audit_report", False))
        if isinstance(args, (Namespace, SimpleNamespace))
        else bool(args.tinker_save_audit_report)
    )
    default_lora_seed = (
        vars(args).get("seed", args.raw_megatron.base_args.get("seed"))
        if isinstance(args, (Namespace, SimpleNamespace))
        else args.seed
    )
    base_model_name = args.tinker_base_model or args.hf_checkpoint
    base_fp = base_model_fingerprint(hf_config.to_dict())
    server_cfg = build_tinker_server_config(
        args,
        dp_size=dp_size,
        base_model=base_model_name,
        base_model_fingerprint_value=base_fp,
        max_tokens_per_datum=max_tokens_per_datum,
        max_tokens_per_sample=max_tokens_per_sample,
    )
    if save_audit_report:
        try:
            audit_path = write_tinker_audit_report(
                args,
                checkpoint_root=args.tinker_checkpoint_root,
                dp_size=dp_size,
                base_model=base_model_name,
                base_model_fingerprint_value=base_fp,
            )
            logger.info("Wrote Tinker server audit report to %s", audit_path)
        except Exception:
            logger.warning("Failed to write Tinker server audit report", exc_info=True)

    if mode == "lora":
        lora_layout = get_hf_lora_targets(full_hf_config.to_dict())
        config = GatewayConfig(
            base_model=base_model_name,
            n_slots=args.multi_lora_n_adapters,
            checkpoint_root=args.tinker_checkpoint_root,
            public_url=args.tinker_public_url,
            vocab_size=hf_config.vocab_size,
            exports_tinker_names=bool(lora_layout.tinker_name_renames),
            training_mode="lora",
            max_tokens_per_datum=max_tokens_per_datum,
            max_tokens_per_sample=max_tokens_per_sample,
            lora_alpha=args.lora_alpha,
            lora_type=args.lora_type,
            experts_shared_outer_loras=args.experts_shared_outer_loras,
            base_model_fingerprint=base_fp,
            max_lora_rank=args.lora_rank,
            trains_attn="attn" in args.tinker_lora_groups,
            trains_mlp="mlp" in args.tinker_lora_groups,
            trains_unembed="unembed" in args.tinker_lora_groups,
            # sglang rewrites a loaded adapter's slot in place only without pipeline parallelism; other models' engines
            # never serve the gateway. Disabled under strict deterministic mode since inflight updates mutate serving weights.
            supports_inflight=(
                not gateway_deterministic
                and all(group.pp_size == 1 for group in args.sglang.models[0].server_groups)
            ),
            deterministic=gateway_deterministic,
            default_lora_seed=default_lora_seed,
            server_config=server_cfg,
        )
        service = TinkerService(
            MilesBackend(
                trainer,
                router_url,
                lora_layout,
                dp_size=dp_size,
                inference_controller=inference_controller,
                # resolve_router_addrs sets sglang_router_ip/port to the first model's router
                model_name=args.sglang.models[0].name,
            ),
            config,
        )
    else:
        config = GatewayConfig(
            base_model=base_model_name,
            n_slots=1,
            checkpoint_root=args.tinker_checkpoint_root,
            public_url=args.tinker_public_url,
            vocab_size=hf_config.vocab_size,
            exports_tinker_names=False,
            training_mode="full_ft",
            sampler_drain_timeout_s=args.tinker_sampler_drain_timeout_s,
            max_tokens_per_datum=max_tokens_per_datum,
            max_tokens_per_sample=max_tokens_per_sample,
            base_model_fingerprint=base_fp,
            max_lora_rank=0,
            trains_attn=True,
            trains_mlp=True,
            trains_unembed=True,
            supports_inflight=False,
            deterministic=gateway_deterministic,
            default_lora_seed=default_lora_seed,
            server_config=server_cfg,
        )
        runtime = MilesFullFTRuntime(
            trainer,
            inference_controller,
            router_url,
            dp_size=dp_size,
            colocate=bool(args.colocate),
            offload_train=bool(args.offload_train),
            offload_rollout=bool(args.offload_rollout),
            offload_rollout_level=args.offload_rollout_level,
            colocate_memory_peak_device=args.colocate_memory_peak_device,
            pause_generation_mode=args.pause_generation_mode,
        )
        # Sync initial weights so SGLang cells exit StatePendingWeights and register with router.
        await runtime.initial_weight_sync()
        service = TinkerService(FullFTGatewayBackend(runtime, config), config)

    server = uvicorn.Server(
        uvicorn.Config(
            build_app(service), host=args.tinker_server_host, port=args.tinker_server_port, log_level="info"
        )
    )
    # Prevent uvicorn.Server.serve() from overwriting our graceful drain SIGTERM/SIGINT handlers.
    server.install_signal_handlers = lambda: None
    logger.info(f"tinker gateway ({mode}) serving {config.base_model} on :{args.tinker_server_port}")
    # supervise both: a crashed dispatcher must take the HTTP server down with it,
    # not keep answering /healthz while every training future pends forever
    service_task = asyncio.create_task(service.run())
    server_task = asyncio.create_task(server.serve())
    drain_timeout_s = max(1.0, float(os.environ.get("TINKER_SHUTDOWN_DRAIN_TIMEOUT_S", "60")))

    loop = asyncio.get_running_loop()
    installed_sigs: list[signal.Signals] = []

    def _on_shutdown_signal(sig: signal.Signals) -> None:
        logger.warning(
            "tinker gateway received %s; requesting graceful drain (timeout=%.1fs)",
            sig.name,
            drain_timeout_s,
        )
        service.request_drain()
        server.should_exit = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, _on_shutdown_signal, sig)
            installed_sigs.append(sig)
        except (NotImplementedError, RuntimeError):
            pass

    try:
        done, _ = await asyncio.wait({service_task, server_task}, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
    finally:
        for sig in installed_sigs:
            with suppress(Exception):
                loop.remove_signal_handler(sig)
        # Allow any in-flight save_state / optim_step unit to finish cleanly before cancelling.
        server.should_exit = True
        service.request_drain()
        if not service_task.done():
            try:
                await asyncio.wait_for(asyncio.shield(service_task), timeout=drain_timeout_s)
            except TimeoutError:
                logger.warning(
                    "tinker gateway drain timed out after %.1fs; cancelling dispatcher", drain_timeout_s
                )
            except Exception:
                pass
        for task in (service_task, server_task):
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task


if __name__ == "__main__":
    args = parse_args(entry="serve", preprocess_args=configure_tinker_args)
    asyncio.run(with_disposer(serve, args))

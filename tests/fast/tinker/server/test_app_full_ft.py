"""End-to-end HTTP ASGI tests for Full-FT Tinker gateway validated against tinker==0.36.0 SDK models."""

import asyncio
from contextlib import suppress
from pathlib import Path

import httpx
import pytest
from tests.fast.tinker.core.test_full_ft_service import ADAM, _make_full_ft_service

from miles.tinker.server.app import build_app
from miles.tinker.server.encoding import TINKER_SDK_VERSION
from tinker import types as tinker_types


def _headers(tenant: str = "tenant-a") -> dict:
    return {"X-API-Key": tenant}


async def _poll(client: httpx.AsyncClient, request_id: str, tenant: str = "tenant-a") -> dict:
    for _ in range(400):
        response = await client.post(
            "/api/v1/retrieve_future", json={"request_id": request_id}, headers=_headers(tenant)
        )
        body = response.json()
        if body.get("type") != "try_again":
            return body
        await asyncio.sleep(0.005)
    raise AssertionError(f"{request_id} never settled")


@pytest.fixture
async def full_ft_client(tmp_path: Path):
    service, backend, runtime = _make_full_ft_service(tmp_path)
    run_task = asyncio.create_task(service.run())
    transport = httpx.ASGITransport(app=build_app(service))
    try:
        async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
            http.service = service
            http.backend = backend
            http.runtime = runtime
            yield http
    finally:
        run_task.cancel()
        with suppress(asyncio.CancelledError):
            await run_task


async def test_client_config_and_capabilities_for_full_ft(full_ft_client: httpx.AsyncClient) -> None:
    cfg_resp = await full_ft_client.post(
        "/api/v1/client/config",
        json={"sdk_version": TINKER_SDK_VERSION},
        headers=_headers(),
    )
    assert cfg_resp.status_code == 200
    parsed_cfg = tinker_types.ClientConfigResponse.model_validate(cfg_resp.json())
    assert parsed_cfg.create_model_via_load_weights is True

    caps = (await full_ft_client.get("/api/v1/get_server_capabilities")).json()
    assert caps["supported_models"][0]["training_mode"] == "full_ft"

    unauth_sc = await full_ft_client.get("/api/v1/server_config")
    assert unauth_sc.status_code == 400
    sc_resp = await full_ft_client.get("/api/v1/server_config", headers=_headers())
    assert sc_resp.status_code == 200
    sc = sc_resp.json()
    assert sc["schema_version"] == 1
    assert sc["tinker"]["training_mode"] == "full_ft"
    assert sc["tinker"]["base_model"] == "Qwen/Qwen3.8-27B"


async def test_server_config_endpoint_sanitizes_secrets_and_exposes_snapshot(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from miles.tinker.runtime import build_tinker_server_config

    fake_args = SimpleNamespace(
        tinker_training_mode="full_ft",
        hf_checkpoint="/models/Qwen3-4B",
        seed=42,
        tinker_deterministic=True,
        tinker_gateway_deterministic=True,
        debug_deterministic_collective=False,
        colocate=False,
        offload_train=False,
        offload_rollout=False,
        pause_generation_mode="retract",
        lora_rank=0,
        lora_alpha=None,
        lora_type="lora",
        multi_lora_n_adapters=0,
        num_gpus_per_node=8,
        actor_num_nodes=1,
        actor_num_gpus_per_node=4,
        rollout_num_gpus=4,
        rollout_num_gpus_per_engine=1,
        raw_megatron=SimpleNamespace(
            base_args={
                "tensor_model_parallel_size": 2,
                "pipeline_model_parallel_size": 1,
                "context_parallel_size": 1,
                "sequence_parallel": True,
                "bf16": True,
                "optimizer": "adam",
                "lr": 2e-6,
                "max_tokens_per_gpu": 12288,
                "deterministic_mode": True,
            }
        ),
        sglang=SimpleNamespace(
            base_args={
                "context_length": 6144,
                "mem_fraction_static": 0.72,
                "enable_deterministic_inference": True,
                "tokenizer_path": "/models/Qwen3-4B",
                "eos_token_id": 151645,
                "api_key": "super-secret-token",
                "router_url": "http://admin:topsecret@127.0.0.1:20000",
            },
            common_value=lambda name: True if name == "enable_deterministic_inference" else None,
        ),
    )
    snapshot = build_tinker_server_config(
        fake_args,
        dp_size=2,
        base_model="Qwen/Qwen3-4B",
        base_model_fingerprint_value="abc123",
        argv=[
            "--tinker-training-mode",
            "full_ft",
            "--wandb-key",
            "wandb-secret-value",
            "--api-token=tok-secret",
            "--endpoint=http://user:pw@10.0.0.1:8080/v1",
            "--train-env-vars",
            '{"WANDB_API_KEY":"wandb-env-secret","HF_TOKEN":"hf-secret","SAFE":"ok"}',
            '--rollout-env-vars={"API_KEY":"rollout-secret","PROXY":"http://u:p@10.0.0.2:8080"}',
        ],
    )
    assert snapshot["tinker"]["training_mode"] == "full_ft"
    assert snapshot["tinker"]["tinker_deterministic"] is True
    assert snapshot["topology"]["dp_size"] == 2
    assert snapshot["topology"]["tp_size"] == 2
    assert snapshot["topology"]["actor_num_gpus_per_node"] == 4
    assert snapshot["megatron"]["bf16"] is True
    assert snapshot["megatron"]["max_tokens_per_gpu"] == 12288
    assert snapshot["sglang"]["context_length"] == 6144
    assert snapshot["sglang"]["tokenizer_path"] == "/models/Qwen3-4B"
    assert snapshot["sglang"]["eos_token_id"] == 151645
    assert snapshot["sglang"]["api_key"] == "***"
    assert snapshot["sglang"]["router_url"] == "http://***@127.0.0.1:20000"
    assert "wandb-secret-value" not in snapshot["argv"]
    assert "tok-secret" not in " ".join(snapshot["argv"])
    assert "--api-token=***" in snapshot["argv"]
    assert "--endpoint=http://***@10.0.0.1:8080/v1" in snapshot["argv"]
    joined_argv = " ".join(snapshot["argv"])
    assert "wandb-env-secret" not in joined_argv
    assert "hf-secret" not in joined_argv
    assert "rollout-secret" not in joined_argv
    assert "u:p@" not in joined_argv
    assert '{"WANDB_API_KEY":"***","HF_TOKEN":"***","SAFE":"ok"}' in snapshot["argv"]
    assert '--rollout-env-vars={"API_KEY":"***","PROXY":"http://***@10.0.0.2:8080"}' in snapshot["argv"]
    assert "hostname" in snapshot["hardware"]
    assert "python" in snapshot["versions"]
    assert "sha" in snapshot["git"]

    service, _backend, _runtime = _make_full_ft_service(tmp_path)
    service.config.server_config = snapshot
    transport = httpx.ASGITransport(app=build_app(service))
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as http:
        unauth = await http.get("/api/v1/server_config")
        assert unauth.status_code == 400
        resp = await http.get("/api/v1/server_config", headers=_headers())
        assert resp.status_code == 200
        body = resp.json()
        assert body["topology"]["tp_size"] == 2
        assert body["sglang"]["api_key"] == "***"


async def test_create_get_info_train_save_unload_and_resume_via_load_weights(full_ft_client: httpx.AsyncClient) -> None:
    session_id = (await full_ft_client.post("/api/v1/create_session", json={}, headers=_headers())).json()["session_id"]

    # Reject rank > 0 with HTTP 400
    bad = await full_ft_client.post(
        "/api/v1/create_model",
        json={"base_model": "Qwen/Qwen3.8-27B", "session_id": session_id, "model_seq_id": 0, "lora_config": {"rank": 16}},
        headers=_headers(),
    )
    assert bad.status_code == 400

    # Create model with lora_config=None
    created = await full_ft_client.post(
        "/api/v1/create_model",
        json={"base_model": "Qwen/Qwen3.8-27B", "session_id": session_id, "model_seq_id": 0, "lora_config": None},
        headers=_headers(),
    )
    assert created.status_code == 200
    model_id = created.json()["model_id"]
    assert (await _poll(full_ft_client, created.json()["request_id"]))["type"] == "create_model"

    # get_info returns is_lora=False, lora_rank=None and validates against SDK GetInfoResponse
    info_resp = await full_ft_client.post("/api/v1/get_info", json={"model_id": model_id}, headers=_headers())
    assert info_resp.status_code == 200
    info = tinker_types.GetInfoResponse.model_validate(info_resp.json())
    assert info.is_lora is False
    assert info.lora_rank is None

    # forward_backward + optim_step + save_weights + save_weights_for_sampler
    fb_resp = await full_ft_client.post(
        "/api/v1/forward_backward",
        json={
            "model_id": model_id,
            "seq_id": 1,
            "forward_backward_input": {
                "data": [
                    {
                        "model_input": {"chunks": [{"type": "encoded_text", "tokens": [1, 2, 3]}]},
                        "loss_fn_inputs": {"target_tokens": [2, 3, 4], "weights": [1.0, 1.0, 1.0]},
                    }
                ],
                "loss_fn": "cross_entropy",
            },
        },
        headers=_headers(),
    )
    assert fb_resp.status_code == 200
    assert "loss_fn_outputs" in (await _poll(full_ft_client, fb_resp.json()["request_id"]))

    opt_resp = await full_ft_client.post(
        "/api/v1/optim_step",
        json={"model_id": model_id, "seq_id": 2, "optim_params": dict(ADAM)},
        headers=_headers(),
    )
    assert (await _poll(full_ft_client, opt_resp.json()["request_id"]))["type"] == "optim_step"

    save_resp = await full_ft_client.post(
        "/api/v1/save_weights",
        json={"model_id": model_id, "seq_id": 3, "path": "step-1"},
        headers=_headers(),
    )
    save_body = await _poll(full_ft_client, save_resp.json()["request_id"])
    state_path = save_body["path"]
    assert state_path == f"tinker://{model_id}/weights/step-1"

    pub_resp = await full_ft_client.post(
        "/api/v1/save_weights_for_sampler",
        json={"model_id": model_id, "seq_id": 4, "path": "step-1"},
        headers=_headers(),
    )
    pub_body = await _poll(full_ft_client, pub_resp.json()["request_id"])
    parsed_pub = tinker_types.SaveWeightsForSamplerResponse.model_validate(pub_body)
    assert parsed_pub.path == f"tinker://{model_id}/sampler_weights/step-1"

    # weights_info validates against SDK WeightsInfoResponse
    wi_resp = await full_ft_client.post(
        "/api/v1/weights_info", json={"tinker_path": state_path}, headers=_headers()
    )
    assert wi_resp.status_code == 200
    wi = tinker_types.WeightsInfoResponse.model_validate(wi_resp.json())
    assert wi.is_lora is False and wi.lora_rank is None and wi.base_model == "Qwen/Qwen3.8-27B"

    # unload_model validates against SDK UnloadModelResponse
    unload_resp = await full_ft_client.post(
        "/api/v1/unload_model", json={"model_id": model_id}, headers=_headers()
    )
    assert unload_resp.status_code == 200
    unload_body = await _poll(full_ft_client, unload_resp.json()["request_id"])
    parsed_unload = tinker_types.UnloadModelResponse.model_validate(unload_body)
    assert parsed_unload.model_id == model_id

    # Malformed load_weights (neither model_id nor session_id) -> HTTP 400
    bad_load = await full_ft_client.post(
        "/api/v1/load_weights", json={"path": state_path, "optimizer": False}, headers=_headers()
    )
    assert bad_load.status_code == 400

    # Create-via-load-weights (exact tinker==0.36.0 wire payload)
    resume_resp = await full_ft_client.post(
        "/api/v1/load_weights",
        json={
            "session_id": session_id,
            "model_seq_id": 5,
            "path": state_path,
            "optimizer": True,
            "user_metadata": {"renderer_name": "qwen3_5_disable_thinking"},
        },
        headers=_headers(),
    )
    assert resume_resp.status_code == 200
    resumed_model_id = resume_resp.json()["model_id"]
    assert resumed_model_id == f"{session_id}:train:5"
    resume_body = await _poll(full_ft_client, resume_resp.json()["request_id"])
    parsed_load = tinker_types.LoadWeightsResponse.model_validate(resume_body)
    assert parsed_load.path == state_path and parsed_load.model_id == resumed_model_id

    # In-place load_weights on the resumed model (seq_id=1)
    inplace_resp = await full_ft_client.post(
        "/api/v1/load_weights",
        json={"model_id": resumed_model_id, "seq_id": 1, "path": state_path, "optimizer": False},
        headers=_headers(),
    )
    assert inplace_resp.status_code == 200
    assert (await _poll(full_ft_client, inplace_resp.json()["request_id"]))["type"] == "load_weights"

    # Save checkpoint under colon-containing model_id, set TTL, and delete via REST URL
    save2 = await full_ft_client.post(
        "/api/v1/save_weights",
        json={"model_id": resumed_model_id, "seq_id": 2, "path": "step-2"},
        headers=_headers(),
    )
    save2_path = (await _poll(full_ft_client, save2.json()["request_id"]))["path"]
    assert save2_path == f"tinker://{resumed_model_id}/weights/step-2"

    wi2 = await full_ft_client.post("/api/v1/weights_info", json={"tinker_path": save2_path}, headers=_headers())
    assert wi2.status_code == 200 and wi2.json()["is_lora"] is False

    ttl_resp = await full_ft_client.put(
        f"/api/v1/training_runs/{resumed_model_id}/checkpoints/weights/step-2/ttl",
        json={"ttl_seconds": 7200},
        headers=_headers(),
    )
    assert ttl_resp.status_code == 200

    del_resp = await full_ft_client.delete(
        f"/api/v1/training_runs/{resumed_model_id}/checkpoints/weights/step-2",
        headers=_headers(),
    )
    assert del_resp.status_code == 200

    # After delete, weights_info returns 400 unknown checkpoint
    wi2_gone = await full_ft_client.post("/api/v1/weights_info", json={"tinker_path": save2_path}, headers=_headers())
    assert wi2_gone.status_code == 400

"""Tests for Scale-to-Zero On-Demand Model Endpoints (Embedding, Rerank, LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient

from gpu_boats.app import create_app
from gpu_boats.config import Settings
from gpu_boats.providers import MockProvider
from gpu_boats.storage import now_ms


@pytest.mark.asyncio
async def test_endpoints_scale_to_zero_lifecycle_and_scopes(tmp_path: Path) -> None:
    admin_key = "gb_admin_ep_test_key_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
        max_warm_endpoints_per_account=3,
        max_total_warm_endpoints=3,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="https://test") as client:
            admin_h = {"Authorization": f"Bearer {admin_key}"}

            # Register account
            acc = await client.post(
                "/api/v1/accounts",
                headers=admin_h,
                json={"id": "acc-ep", "label": "Mock Colab", "provider": "colab"},
            )
            assert acc.status_code == 201

            # Create invoke-only key (cannot manage/delete/sleep endpoints)
            k_resp = await client.post(
                "/api/v1/api-keys",
                headers=admin_h,
                json={"name": "linuxband-app", "scopes": ["jobs:read", "endpoints:invoke"]},
            )
            assert k_resp.status_code == 201
            invoke_h = {"Authorization": f"Bearer {k_resp.json()['plaintext_key']}"}

            # Invoke-only key cannot create endpoint
            deny = await client.post(
                "/api/v1/endpoints",
                headers=invoke_h,
                json={
                    "id": "ep-blocked",
                    "name": "Blocked",
                    "capability": "embedding",
                    "account_id": "acc-ep",
                    "model_name": "BAAI/bge-m3",
                },
            )
            assert deny.status_code == 403

            # Admin creates Embedding, Rerank, and LLM (Qwen 27B) endpoints
            for ep_payload in [
                {
                    "id": "ep-bge-m3",
                    "name": "BGE-M3 Embedding",
                    "capability": "embedding",
                    "account_id": "acc-ep",
                    "model_name": "BAAI/bge-m3",
                    "accelerator": "T4",
                    "idle_ttl_seconds": 300,
                },
                {
                    "id": "ep-rerank",
                    "name": "BGE Reranker",
                    "capability": "rerank",
                    "account_id": "acc-ep",
                    "model_name": "BAAI/bge-reranker-v2-m3",
                    "accelerator": "T4",
                    "idle_ttl_seconds": 300,
                },
                {
                    "id": "ep-qwen-27b",
                    "name": "Qwen 27B Chat",
                    "capability": "llm",
                    "account_id": "acc-ep",
                    "model_name": "Qwen/Qwen3-27B-AWQ",
                    "quantization": "awq",
                    "accelerator": "L4",
                    "idle_ttl_seconds": 300,
                },
            ]:
                r = await client.post("/api/v1/endpoints", headers=admin_h, json=ep_payload)
                assert r.status_code == 201
                assert r.json()["state"] == "sleeping"

            # Invoke Embedding (auto-wakes from sleeping -> warm)
            emb = await client.post(
                "/api/v1/endpoints/ep-bge-m3/embeddings",
                headers=invoke_h,
                json={"input": ["Linux kernel networking", "systemd unit files"]},
            )
            assert emb.status_code == 200
            emb_body = emb.json()
            assert emb_body["object"] == "list"
            assert len(emb_body["data"]) == 2
            assert len(emb_body["data"][0]["embedding"]) == 384

            # Invoke Rerank
            rr = await client.post(
                "/api/v1/endpoints/ep-rerank/rerank",
                headers=invoke_h,
                json={
                    "query": "linux kernel",
                    "documents": ["cooking pasta", "linux kernel tuning guide"],
                    "return_documents": True,
                },
            )
            assert rr.status_code == 200
            assert rr.json()["results"][0]["index"] == 1

            # Invoke LLM Chat (OpenAI compatible)
            chat = await client.post(
                "/api/v1/endpoints/ep-qwen-27b/chat/completions",
                headers=invoke_h,
                json={"messages": [{"role": "user", "content": "Explain epoll in 1 sentence"}]},
            )
            assert chat.status_code == 200
            assert chat.json()["object"] == "chat.completion"
            assert "Qwen/Qwen3-27B-AWQ" in chat.json()["choices"][0]["message"]["content"]

            # Invoke-only key cannot sleep endpoint
            deny_sleep = await client.post(
                "/api/v1/endpoints/ep-bge-m3/sleep", headers=invoke_h
            )
            assert deny_sleep.status_code == 403

            # Admin sleeps endpoint -> returns to sleeping (0 CU)
            slept = await client.post("/api/v1/endpoints/ep-bge-m3/sleep", headers=admin_h)
            assert slept.status_code == 200
            assert slept.json()["state"] == "sleeping"

            # Idle reaper automatically sleeps expired warm endpoints
            future_ms = now_ms() + 600_000
            reaped = await app.state.services.endpoints.reap_stale_endpoints(now=future_ms)
            assert reaped == 2


@pytest.mark.asyncio
async def test_endpoint_respects_gpu_kill_switch(tmp_path: Path) -> None:
    admin_key = "gb_admin_ep_kill_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
        gpu_kill_switch=True,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="https://test") as client:
            admin_h = {"Authorization": f"Bearer {admin_key}"}
            await client.post(
                "/api/v1/accounts",
                headers=admin_h,
                json={"id": "acc-k", "label": "Mock", "provider": "colab"},
            )
            await client.post(
                "/api/v1/endpoints",
                headers=admin_h,
                json={
                    "id": "ep-t4",
                    "name": "T4 Embed",
                    "capability": "embedding",
                    "account_id": "acc-k",
                    "model_name": "BAAI/bge-m3",
                    "accelerator": "T4",
                },
            )
            resp = await client.post(
                "/api/v1/endpoints/ep-t4/embeddings",
                headers=admin_h,
                json={"input": "hello"},
            )
            assert resp.status_code == 503
            assert resp.json()["error_code"] == "GPU_KILL_SWITCH_ACTIVE"


@pytest.mark.asyncio
async def test_strata_and_magnitude_tiered_endpoint_support(tmp_path: Path) -> None:
    from gpu_boats.endpoints import _build_remote_worker_script

    admin_key = "gb_admin_ep_strata_0001"
    cfg = Settings(
        data_dir=tmp_path / "data",
        run_root=tmp_path / "run",
        provider_mode="mock",
        bootstrap_api_key=admin_key,
    )
    app = create_app(cfg, provider=MockProvider(cfg.log_dir), start_scheduler=False)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="https://test") as client:
            admin_h = {"Authorization": f"Bearer {admin_key}"}
            await client.post(
                "/api/v1/accounts",
                headers=admin_h,
                json={"id": "acc-s", "label": "Mock", "provider": "colab"},
            )
            created = await client.post(
                "/api/v1/endpoints",
                headers=admin_h,
                json={
                    "id": "ep-qwen4-strata",
                    "name": "Qwen4-35B-A3B (Strata L4)",
                    "capability": "llm",
                    "engine": "strata",
                    "account_id": "acc-s",
                    "model_name": "strata-engine/Qwen4-35B-A3B-Strata",
                    "quantization": "bf16",
                    "accelerator": "L4",
                },
            )
            assert created.status_code == 201
            assert created.json()["engine"] == "strata"

            ep_rec = await app.state.services.storage.get_endpoint("ep-qwen4-strata")
            assert ep_rec is not None
            script = _build_remote_worker_script(ep_rec)
            assert '"engine": "strata"' in script
            assert "MODEL_REV = null" not in script
            assert "127.0.0.1:8080/v1" in script
            # Verify generated config bootstrap executes cleanly in Python with model_revision=None
            cfg_body = script.split("_WORKER_CFG = ", 1)[1].split(
                "PORT = int(_WORKER_CFG['port'])", 1
            )[0]
            cfg_exec = f"_WORKER_CFG = {cfg_body}PORT = int(_WORKER_CFG['port'])\n"
            ns: dict[str, Any] = {"json": json}
            exec(compile(cfg_exec, "<worker>", "exec"), ns)  # noqa: S102
            assert ns["ENGINE"] == "strata"
            assert ns["MODEL_REV"] is None

            chat = await client.post(
                "/api/v1/endpoints/ep-qwen4-strata/chat/completions",
                headers=admin_h,
                json={"messages": [{"role": "user", "content": "hello tiered moe"}]},
            )
            assert chat.status_code == 200
            assert chat.json()["choices"][0]["message"]["role"] == "assistant"


def test_vllm_worker_script_sets_half_dtype_for_fp16_and_pre_ampere_gpus() -> None:
    import ast

    from gpu_boats.endpoints import _build_remote_worker_script
    from gpu_boats.models import ModelEndpointRecord

    ep = ModelEndpointRecord(
        id="ep-t4-llm",
        name="T4 LLM",
        capability="llm",
        engine="auto",
        account_id="acc-t4",
        model_name="tencent/Hy-MT3-1.8B",
        quantization="fp16",
        accelerator="T4",
        idle_ttl_seconds=300,
        max_session_seconds=3600,
        max_daily_cu=4.0,
        daily_estimated_cu=0.0,
        daily_cu_date="2026-12-17",
        state="sleeping",
        lease_epoch=0,
        worker_port=18491,
        created_at=0,
        updated_at=0,
    )
    script = _build_remote_worker_script(ep)
    ast.parse(script)
    assert "elif QUANT == 'fp16':" in script
    assert "kwargs['dtype'] = 'half'" in script
    assert "torch.cuda.get_device_capability(0)" in script

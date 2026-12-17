"""Scale-to-Zero On-Demand Model Endpoint Manager (loopback worker + idle reaper)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import secrets
import tempfile
import time
import uuid
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from gpu_boats.config import Settings
from gpu_boats.estimator import get_cu_rate_per_hour
from gpu_boats.models import (
    AccountStatus,
    ChatMessage,
    EndpointChatChoice,
    EndpointChatRequest,
    EndpointChatResponse,
    EndpointEmbeddingItem,
    EndpointEmbeddingsRequest,
    EndpointEmbeddingsResponse,
    EndpointRerankRequest,
    EndpointRerankResponse,
    EndpointRerankResult,
    ModelEndpointRecord,
)
from gpu_boats.providers.base import ComputeProvider
from gpu_boats.providers.registry import ProviderRegistry
from gpu_boats.storage import Storage, now_ms

logger = logging.getLogger(__name__)

MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # 16 MB hard cap on downloaded inference JSON
_MAX_HEALTH_FAILURES = 3  # Consecutive remote worker failures before circuit-breaker drain (Pi P2)
_REMOTE_CONTENT_DIR = "/content"  # Maps to /content on Colab or $GPUBOATS_WORKDIR elsewhere


def _rate_for_accelerator(accelerator: str) -> float:
    try:
        return get_cu_rate_per_hour(accelerator)
    except ValueError as exc:
        raise EndpointError("UNSUPPORTED_ACCELERATOR", str(exc), status_code=422) from exc


class EndpointError(Exception):
    def __init__(
        self,
        error_code: str,
        message: str,
        *,
        status_code: int = 400,
        retry_after: int | None = None,
    ) -> None:
        super().__init__(message)
        self.error_code = error_code
        self.message = message
        self.status_code = status_code
        self.retry_after = retry_after


def _resolve_endpoint_engine(ep: ModelEndpointRecord) -> str:
    if ep.engine != "auto":
        return ep.engine
    low = ep.model_name.lower()
    if "strata" in low or "qwen4-35b-a3b" in low:
        return "strata"
    if "magnitude" in low:
        return "magnitude"
    return "vllm"


def _build_remote_worker_script(ep: ModelEndpointRecord) -> str:
    """Generate a loopback-only (127.0.0.1) model worker script for Managed Runtime."""
    worker_cfg = {
        "capability": ep.capability,
        "engine": _resolve_endpoint_engine(ep),
        "model_name": ep.model_name,
        "model_revision": ep.model_revision,
        "quantization": ep.quantization,
        "port": ep.worker_port,
    }
    cfg_json_literal = repr(json.dumps(worker_cfg, ensure_ascii=True))
    lines = [
        '"""GPU.Boats ephemeral loopback-only model worker (never binds 0.0.0.0)."""',
        "import json, os, shutil, signal, subprocess, sys, tempfile, time, urllib.request",
        "from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer",
        "from pathlib import Path",
        "",
        f"BASE_DIR = Path(os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r})",
        "TOKEN_FILE = BASE_DIR / '.gpuboats_ep_token'",
        "if not TOKEN_FILE.exists():",
        "    raise RuntimeError('Missing worker token file')",
        "os.chmod(TOKEN_FILE, 0o600)",
        "WORKER_TOKEN = TOKEN_FILE.read_text(encoding='utf-8').strip()",
        "",
        f"_WORKER_CFG = json.loads({cfg_json_literal})",
        "CAPABILITY = _WORKER_CFG['capability']",
        "ENGINE = _WORKER_CFG['engine']",
        "MODEL_NAME = _WORKER_CFG['model_name']",
        "MODEL_REV = _WORKER_CFG['model_revision']",
        "QUANT = _WORKER_CFG['quantization']",
        "PORT = int(_WORKER_CFG['port'])",
        "_model = None",
        "_engine_proc = None",
        "_engine_base_url = None",
        "",
        "def _ensure_tiered_binary(name):",
        "    existing = shutil.which(name)",
        "    if existing:",
        "        return existing",
        "    installer_url = (",
        "        'https://github.com/Niko1221/Strata/releases/latest/download/install.sh'",
        "        if name == 'strata' else 'https://magnitude.dev/install.sh'",
        "    )",
        "    with tempfile.NamedTemporaryFile(suffix='.sh', delete=False) as tf:",
        "        ipath = tf.name",
        "    try:",
        "        req = urllib.request.Request(installer_url, headers={'User-Agent': 'gpu-boats'})",
        "        with urllib.request.urlopen(req, timeout=60) as resp:",
        "            Path(ipath).write_bytes(resp.read())",
        "        subprocess.run(['sh', ipath], check=True)",
        "    finally:",
        "        Path(ipath).unlink(missing_ok=True)",
        "    for cand in (shutil.which(name), str(Path.home() / '.local/bin' / name),",
        "                 str(Path.home() / '.cargo/bin' / name), f'/usr/local/bin/{name}'):",
        "        if cand and Path(cand).exists():",
        "            return cand",
        "    raise RuntimeError(f'Missing {name} binary after install')",
        "",
        "def _load_model():",
        "    global _model, _engine_proc, _engine_base_url",
        "    if _model is not None or _engine_base_url is not None:",
        "        return _model",
        "    if CAPABILITY in ('embedding', 'rerank'):",
        "        try:",
        "            import sentence_transformers",
        "        except ImportError:",
        "            subprocess.check_call(",
        "                [sys.executable, '-m', 'pip', 'install', '-q',",
        "                 'sentence-transformers==3.4.1']",
        "            )",
        "        import torch",
        "        dev = 'cuda' if torch.cuda.is_available() else 'cpu'",
        "        if CAPABILITY == 'embedding':",
        "            from sentence_transformers import SentenceTransformer",
        "            _model = SentenceTransformer(",
        "                MODEL_NAME, revision=MODEL_REV, device=dev, trust_remote_code=False",
        "            )",
        "        else:",
        "            from sentence_transformers import CrossEncoder",
        "            _model = CrossEncoder(",
        "                MODEL_NAME, revision=MODEL_REV, device=dev, trust_remote_code=False",
        "            )",
        "    elif ENGINE in ('strata', 'magnitude'):",
        "        binary = _ensure_tiered_binary(ENGINE)",
        "        if ENGINE == 'strata':",
        "            pack = 'compact' if QUANT == 'awq' else 'balanced'",
        "            cmd = [binary, 'serve', '--host', '127.0.0.1', '--port', '8080',",
        "                   '--model', MODEL_NAME, '--pack', pack]",
        "            health_url = 'http://127.0.0.1:8080/health'",
        "            _engine_base_url = 'http://127.0.0.1:8080/v1'",
        "        else:",
        "            cmd = [binary, 'serve', '--model', MODEL_NAME]",
        "            health_url = 'http://127.0.0.1:10100/inference/v1/models'",
        "            _engine_base_url = 'http://127.0.0.1:10100/inference/v1'",
        "        _engine_proc = subprocess.Popen(cmd, start_new_session=True)",
        "        deadline = time.time() + 420",
        "        while time.time() < deadline:",
        "            try:",
        "                with urllib.request.urlopen(health_url, timeout=3) as r:",
        "                    if r.status == 200:",
        "                        break",
        "            except Exception:",
        "                time.sleep(1.5)",
        "        else:",
        "            raise TimeoutError(f'{ENGINE} loopback server did not become ready')",
        "    else:",
        "        try:",
        "            import vllm",
        "        except ImportError:",
        "            uv_bin = shutil.which('uv')",
        "            installed = False",
        "            if uv_bin:",
        "                try:",
        "                    subprocess.check_call(",
        "                        [",
        "                            uv_bin, 'pip', 'install',",
        "                            '--python', sys.executable, '-q', 'vllm',",
        "                        ]",
        "                    )",
        "                    installed = True",
        "                except subprocess.CalledProcessError:",
        "                    pass",
        "            if not installed:",
        "                subprocess.check_call(",
        "                    [sys.executable, '-m', 'pip', 'install', '-q', 'vllm']",
        "                )",
        "        import torch",
        "        from vllm import LLM",
        "        kwargs = {'model': MODEL_NAME, 'trust_remote_code': False}",
        "        if MODEL_REV:",
        "            kwargs['revision'] = MODEL_REV",
        "        if QUANT in ('awq', 'fp8'):",
        "            kwargs['quantization'] = QUANT",
        "        elif QUANT == 'fp16':",
        "            kwargs['dtype'] = 'half'",
        "        if 'dtype' not in kwargs and torch.cuda.is_available():",
        "            major, _ = torch.cuda.get_device_capability(0)",
        "            if major < 8:",
        "                kwargs['dtype'] = 'half'",
        "        _model = LLM(**kwargs)",
        "    return _model",
        "",
        "class Handler(BaseHTTPRequestHandler):",
        "    def log_message(self, fmt, *args):",
        "        return",
        "    def _send(self, code, obj):",
        "        raw = json.dumps(obj, ensure_ascii=False).encode('utf-8')",
        "        self.send_response(code)",
        "        self.send_header('Content-Type', 'application/json')",
        "        self.send_header('Content-Length', str(len(raw)))",
        "        self.end_headers()",
        "        self.wfile.write(raw)",
        "    def do_GET(self):",
        "        if self.headers.get('X-Worker-Token') != WORKER_TOKEN:",
        "            self._send(403, {'error': 'forbidden'})",
        "            return",
        "        if self.path == '/healthz':",
        "            self._send(200, {'status': 'ok', 'model': MODEL_NAME, 'engine': ENGINE})",
        "            return",
        "        self._send(404, {'error': 'not_found'})",
        "    def do_POST(self):",
        "        if self.headers.get('X-Worker-Token') != WORKER_TOKEN:",
        "            self._send(403, {'error': 'forbidden'})",
        "            return",
        "        length = int(self.headers.get('Content-Length', '0'))",
        "        body = json.loads(self.rfile.read(length).decode('utf-8'))",
        "        m = _load_model()",
        "        if self.path == '/embeddings':",
        "            texts = body['input']",
        "            if isinstance(texts, str):",
        "                texts = [texts]",
        "            norm = bool(body.get('normalize', True))",
        "            vecs = m.encode(texts, normalize_embeddings=norm, show_progress_bar=False)",
        "            data = [{'object': 'embedding', 'index': i, 'embedding': v.tolist()}",
        "                    for i, v in enumerate(vecs)]",
        "            usage = {'prompt_tokens': len(texts), 'total_tokens': len(texts)}",
        "            self._send(200, {'object': 'list', 'model': MODEL_NAME,",
        "                             'data': data, 'usage': usage})",
        "            return",
        "        if self.path == '/rerank':",
        "            query = body['query']",
        "            docs = body['documents']",
        "            scores = m.predict([(query, d) for d in docs])",
        "            ranked = sorted(enumerate(scores), key=lambda x: float(x[1]), reverse=True)",
        "            top_n = body.get('top_n') or len(ranked)",
        "            results = []",
        "            for idx, sc in ranked[:top_n]:",
        "                item = {'index': idx, 'relevance_score': float(sc)}",
        "                if body.get('return_documents'):",
        "                    item['document'] = {'text': docs[idx]}",
        "                results.append(item)",
        "            self._send(200, {'model': MODEL_NAME, 'results': results})",
        "            return",
        "        if self.path == '/chat/completions':",
        "            if _engine_base_url is not None:",
        "                payload = json.dumps({",
        "                    'model': MODEL_NAME,",
        "                    'messages': body['messages'],",
        "                    'max_tokens': int(body.get('max_tokens', 512)),",
        "                    'temperature': float(body.get('temperature', 0.7)),",
        "                }).encode('utf-8')",
        "                req = urllib.request.Request(",
        "                    f'{_engine_base_url}/chat/completions',",
        "                    data=payload,",
        "                    headers={'Content-Type': 'application/json'},",
        "                    method='POST',",
        "                )",
        "                with urllib.request.urlopen(req, timeout=300) as resp:",
        "                    self._send(200, json.loads(resp.read().decode('utf-8')))",
        "                return",
        "            from vllm import SamplingParams",
        "            msgs = body['messages']",
        "            for x in msgs:",
        "                if not isinstance(x.get('content'), str):",
        "                    self._send(422, {",
        "                        'error': 'multimodal_content_unsupported',",
        "                        'message': 'Chat worker accepts text-only string content.',",
        "                    })",
        "                    return",
        "            prompt = '\\n'.join(f\"{x['role']}: {x['content']}\" for x in msgs)",
        "            prompt += '\\nassistant:'",
        "            sp = SamplingParams(",
        "                max_tokens=int(body.get('max_tokens', 512)),",
        "                temperature=float(body.get('temperature', 0.7)),",
        "            )",
        "            outs = m.generate([prompt], sp)",
        "            text = outs[0].outputs[0].text.strip()",
        "            pt = len(prompt.split())",
        "            ct = len(text.split())",
        "            choice = {'index': 0, 'message': {'role': 'assistant', 'content': text},",
        "                      'finish_reason': 'stop'}",
        "            self._send(200, {",
        "                'id': f'chatcmpl-{int(time.time())}',",
        "                'object': 'chat.completion',",
        "                'created': int(time.time()),",
        "                'model': MODEL_NAME,",
        "                'choices': [choice],",
        "                'usage': {'prompt_tokens': pt, 'completion_tokens': ct,",
        "                          'total_tokens': pt + ct},",
        "            })",
        "            return",
        "        self._send(404, {'error': 'not_found'})",
        "",
        "_load_model()",
        "srv = ThreadingHTTPServer(('127.0.0.1', PORT), Handler)",
        "try:",
        "    srv.serve_forever()",
        "finally:",
        "    if _engine_proc is not None:",
        "        try:",
        "            os.killpg(os.getpgid(_engine_proc.pid), signal.SIGTERM)",
        "        except Exception:",
        "            _engine_proc.terminate()",
    ]
    return "\n".join(lines) + "\n"


def _deterministic_mock_embedding(text: str, dim: int = 384) -> list[float]:
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    raw = [((digest[i % len(digest)] + i * 17) % 256 - 128) / 128.0 for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in raw)) or 1.0
    return [round(x / norm, 6) for x in raw]


class EndpointManager:
    """Manages Scale-to-Zero endpoint cold start, warm reuse, and idle reaping."""

    def __init__(
        self,
        settings: Settings,
        storage: Storage,
        providers: ProviderRegistry,
        *,
        absence_verify_attempts: int = 3,
        absence_verify_delay: float = 0.25,
        max_drain_seconds: float = 160.0,
        on_state_change: Callable[[ModelEndpointRecord], None] | None = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.providers = providers
        self._absence_verify_attempts = max(1, absence_verify_attempts)
        self._absence_verify_delay = max(0.0, absence_verify_delay)
        self._max_drain_seconds = max(0.05, max_drain_seconds)
        self._on_state_change = on_state_change
        self._locks: dict[str, asyncio.Lock] = {}
        self._worker_tokens: dict[str, str] = {}
        self._bg_tasks: set[asyncio.Task[Any]] = set()
        self._drain_tasks: dict[str, asyncio.Task[Any]] = {}
        self._inflight: dict[str, int] = {}
        self._inflight_zero: dict[str, asyncio.Event] = {}
        self._inflight_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._cleanup_tasks: set[asyncio.Task[Any]] = set()

    async def shutdown(self, *, timeout_seconds: float = 30.0) -> None:
        """Cancel and drain ALL background, in-flight, and cleanup tasks within a bounded cap."""
        deadline = time.monotonic() + max(1.0, timeout_seconds)
        for _ in range(10):
            bg_tasks = [t for t in list(self._bg_tasks) if not t.done()]
            inflight_tasks = [
                t
                for task_set in list(self._inflight_tasks.values())
                for t in list(task_set)
                if not t.done()
            ]
            cleanup_tasks = [t for t in list(self._cleanup_tasks) if not t.done()]
            if not bg_tasks and not inflight_tasks and not cleanup_tasks:
                break
            for task in [*bg_tasks, *inflight_tasks]:
                task.cancel()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                for task in cleanup_tasks:
                    task.cancel()
                logger.warning(
                    "EndpointManager shutdown timed out after %.1fs with %d pending task(s)",
                    timeout_seconds,
                    len(bg_tasks) + len(inflight_tasks) + len(cleanup_tasks),
                )
                break
            try:
                await asyncio.wait_for(
                    asyncio.gather(
                        *bg_tasks, *inflight_tasks, *cleanup_tasks, return_exceptions=True
                    ),
                    timeout=remaining,
                )
            except TimeoutError:
                for task in [*bg_tasks, *inflight_tasks, *cleanup_tasks]:
                    if not task.done():
                        task.cancel()
                logger.warning(
                    "EndpointManager shutdown exceeded %.1fs deadline; cancelled remaining tasks",
                    timeout_seconds,
                )
                break
        self._bg_tasks.clear()
        self._drain_tasks.clear()
        self._inflight_tasks.clear()
        self._cleanup_tasks.clear()

    def _emit_state_change(self, ep: ModelEndpointRecord | None) -> None:
        if ep is not None and self._on_state_change is not None:
            try:
                self._on_state_change(ep)
            except Exception:
                logger.warning("on_state_change callback failed for endpoint %s", ep.id)

    def _current_provider_mode(self) -> str:
        return "mock" if self.settings.provider_mode == "mock" else "live"

    async def _verify_absent_or_stop_unknown_session(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session_name: str,
        *,
        job_id: str,
    ) -> tuple[bool, str | None, str | None]:
        """Bounded multi-round verification when create_runtime outcome is unknown (P1-08).

        Returns (confirmed_absent, matched_runtime_id, error_detail).
        Never marks absent on a single empty query if eventual consistency could materialize
        the runtime, and never marks absent when an unnamed session (local_name=None) exists.
        """
        caps = provider.capabilities()
        if not caps.supports_session_list or not caps.supports_named_sessions:
            return (
                False,
                None,
                "provider cannot deterministically confirm absence of unnamed session",
            )
        for attempt in range(self._absence_verify_attempts):
            try:
                sessions = await provider.list_sessions(ep.account_id)
            except Exception as list_exc:
                return False, None, f"list_sessions verification failed: {list_exc}"
            matched = next((s for s in sessions if s.local_name == session_name), None)
            if matched is not None:
                ok, stop_err = await self._stop_and_verify_runtime(
                    provider,
                    ep,
                    matched.endpoint_id,
                    session_name,
                    job_id=job_id,
                )
                return ok, matched.endpoint_id, stop_err
            untracked = [s for s in sessions if s.local_name is None]
            if untracked:
                return (
                    False,
                    None,
                    "untracked unnamed remote session present; refusing to assume absence",
                )
            if attempt + 1 < self._absence_verify_attempts and self._absence_verify_delay > 0:
                await asyncio.sleep(self._absence_verify_delay)
        # Fail closed (R-03): never confirm absence on empty lists when create_runtime outcome
        # was unknown — keep session_name persisted and freeze account for operator/reconcile.
        return (
            False,
            None,
            f"creation outcome unknown; session '{session_name}' not observed in "
            f"{self._absence_verify_attempts} verification round(s); preserving tracking ID",
        )

    def _lock_for(self, endpoint_id: str) -> asyncio.Lock:
        lock = self._locks.get(endpoint_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[endpoint_id] = lock
        return lock

    def _inflight_event(self, endpoint_id: str) -> asyncio.Event:
        ev = self._inflight_zero.get(endpoint_id)
        if ev is None:
            ev = asyncio.Event()
            ev.set()
            self._inflight_zero[endpoint_id] = ev
        return ev

    async def _wait_inflight_drain(
        self, endpoint_id: str, *, max_wait_seconds: float = 160.0
    ) -> None:
        """Drain active inference calls before stopping runtime (caller holds _lock_for)."""
        if self._inflight.get(endpoint_id, 0) <= 0:
            return
        ev = self._inflight_event(endpoint_id)
        try:
            async with asyncio.timeout(max_wait_seconds):
                await ev.wait()
        except TimeoutError as exc:
            raise EndpointError(
                "ENDPOINT_BUSY",
                f"Endpoint '{endpoint_id}' still has active inference requests",
                status_code=409,
            ) from exc

    async def _provider_for_endpoint(self, ep: ModelEndpointRecord) -> ComputeProvider:
        acc = await self.storage.get_account(ep.account_id)
        if acc is None:
            raise EndpointError(
                "NOT_FOUND", f"Account '{ep.account_id}' not found", status_code=404
            )
        if not self.providers.has(acc.provider):
            raise EndpointError(
                "PROVIDER_NOT_AVAILABLE",
                f"Provider '{acc.provider}' is not registered",
                status_code=501,
            )
        return self.providers.get(acc.provider)

    async def _stop_and_verify_runtime(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        target: str,
        session_name: str | None,
        *,
        job_id: str,
    ) -> tuple[bool, str | None]:
        """Stop remote runtime and verify absence before claiming release."""
        try:
            res = await provider.stop_runtime(ep.account_id, target, job_id=job_id)
        except Exception as exc:
            return False, f"stop_runtime raised: {exc}"
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or f"rc={res.returncode}").strip()
            return False, f"stop_runtime failed ({res.returncode}): {detail}"
        if provider.capabilities().supports_session_list:
            try:
                sessions = await provider.list_sessions(ep.account_id)
            except Exception as exc:
                return False, f"list_sessions verification failed: {exc}"
            still_present = any(
                s.endpoint_id == target
                or (session_name is not None and s.local_name == session_name)
                for s in sessions
            )
            if still_present:
                return False, f"runtime '{target}' still present after stop_runtime"
        return True, None

    async def _wake_unlocked(self, ep: ModelEndpointRecord) -> ModelEndpointRecord:
        """Internal wake helper — caller MUST hold self._lock_for(ep.id)."""
        if self.settings.gpu_kill_switch and ep.accelerator.upper() != "CPU":
            raise EndpointError(
                "GPU_KILL_SWITCH_ACTIVE",
                "Global GPU kill switch is active; refusing to wake GPU endpoint",
                status_code=503,
            )
        provider = await self._provider_for_endpoint(ep)
        caps = provider.capabilities()
        if ep.state == "warm" and ep.provider_runtime_id:
            if ep.provider_mode != self._current_provider_mode():
                raise EndpointError(
                    "CROSS_MODE_ENDPOINT_MISMATCH",
                    f"Endpoint '{ep.id}' is warm in '{ep.provider_mode}' mode; "
                    f"cannot reuse in '{self._current_provider_mode()}' mode",
                    status_code=409,
                )
            if caps.name == "mock" or ep.id in self._worker_tokens:
                return ep
            # BUG-008: Control Plane restarted and lost the in-memory worker token for a
            # non-mock warm runtime. Fail-closed: stop and confirm release of the orphaned
            # remote runtime BEFORE creating a fresh one (never spawn a second billing GPU).
            ep = await self._sleep_unlocked(ep)
        if not (caps.supports_endpoints and caps.supports_persistent_background_process):
            raise EndpointError(
                "PROVIDER_ENDPOINTS_UNSUPPORTED",
                f"Provider '{caps.name}' does not support persistent Scale-to-Zero endpoints",
                status_code=400,
            )

        # Fixed-length safe session name (24 chars) regardless of endpoint ID length (P2-11)
        ep_hash = hashlib.sha256(ep.id.encode("utf-8")).hexdigest()[:12]
        session_name = f"ep-{ep_hash}-{secrets.token_hex(4)}"
        req_job_id = f"ep-{ep_hash}-boot-{uuid.uuid4().hex[:8]}"
        rate = _rate_for_accelerator(ep.accelerator)
        min_startup_cu = round(rate * (2.0 / 60.0), 4)
        status, reserved_ep = await self.storage.atomic_try_start_endpoint_wake(
            ep.id,
            session_name=session_name,
            max_per_account=self.settings.max_warm_endpoints_per_account,
            max_total=self.settings.max_total_warm_endpoints,
            min_startup_cu=min_startup_cu,
            provider_mode=self._current_provider_mode(),
        )
        if status == "warm" and reserved_ep is not None:
            return reserved_ep
        if status == "not_found" or reserved_ep is None:
            raise EndpointError("NOT_FOUND", f"Endpoint '{ep.id}' not found", status_code=404)
        if status == "cleanup_pending":
            raise EndpointError(
                "ENDPOINT_CLEANUP_PENDING",
                f"Endpoint '{ep.id}' still has an unconfirmed remote runtime "
                f"('{reserved_ep.provider_runtime_id}'); sleep/cleanup it before waking again",
                status_code=409,
            )
        if status == "account_not_active":
            raise EndpointError(
                "ACCOUNT_NOT_ACTIVE",
                f"Account '{ep.account_id}' is not active",
                status_code=409,
            )
        if status == "daily_budget":
            raise EndpointError(
                "BUDGET_EXCEEDED",
                f"Endpoint '{ep.id}' reached daily CU cap ({ep.max_daily_cu:.2f})",
                status_code=422,
            )
        if status == "monthly_budget":
            raise EndpointError(
                "MONTHLY_BUDGET_EXCEEDED",
                f"Account '{ep.account_id}' reached monthly CU cap; cannot wake endpoint '{ep.id}'",
                status_code=422,
            )
        if status == "account_capacity":
            raise EndpointError(
                "ENDPOINT_CAPACITY_EXCEEDED",
                f"Account '{ep.account_id}' reached max warm endpoints "
                f"({self.settings.max_warm_endpoints_per_account}). "
                "Sleep another endpoint first.",
                status_code=503,
                retry_after=30,
            )
        if status == "global_capacity":
            raise EndpointError(
                "GLOBAL_ENDPOINT_CAPACITY_EXCEEDED",
                f"Control Plane reached max total warm endpoints "
                f"({self.settings.max_total_warm_endpoints}).",
                status_code=503,
                retry_after=30,
            )

        self._emit_state_change(reserved_ep)
        provider_rt_id: str | None = None
        wake_started_ms = now_ms()
        try:
            provider_rt_id = await provider.create_runtime(
                ep.account_id,
                session_name,
                ep.accelerator,
                job_id=req_job_id,
            )
            # Persist provider_runtime_id IMMEDIATELY before bootstrap so crashes/failures
            # can never lose track of a billed remote runtime.
            await self.storage.update_endpoint_state(
                ep.id,
                state="warming",
                provider_runtime_id=provider_rt_id,
                session_name=session_name,
            )
            worker_token = secrets.token_urlsafe(32)
            self._worker_tokens[ep.id] = worker_token

            if caps.name != "mock":
                await self._bootstrap_remote_worker(
                    provider, ep, session_name, worker_token, req_job_id
                )

            now = now_ms()
            elapsed_startup_cu = max(0.0, (now - wake_started_ms) / 3_600_000.0) * rate
            monthly_startup_cu = round(max(min_startup_cu, elapsed_startup_cu), 6)
            day_start_ms = (now // 86_400_000) * 86_400_000
            if wake_started_ms < day_start_ms:
                startup_cu = round(max(0.0, (now - day_start_ms) / 3_600_000.0) * rate, 6)
            else:
                startup_cu = monthly_startup_cu
            updated = await self.storage.atomic_finalize_endpoint_wake(
                ep.id,
                provider_runtime_id=provider_rt_id,
                session_name=session_name,
                startup_cu=startup_cu,
                monthly_startup_cu=monthly_startup_cu,
                lease_epoch=reserved_ep.lease_epoch,
                now_ts=now,
                check_monthly_cap=True,
            )
            if updated is None:
                raise RuntimeError("Endpoint lease changed or disappeared during wake")
            if updated.state != "stopping":
                self._emit_state_change(updated)
            new_used = updated.daily_estimated_cu
        except BaseException as exc:
            self._worker_tokens.pop(ep.id, None)
            if provider_rt_id is not None:
                stopped, stop_err = await self._stop_and_verify_runtime(
                    provider,
                    ep,
                    provider_rt_id,
                    session_name,
                    job_id=f"ep-{ep.id}-rollback",
                )
                # Unified single-tx settlement prevents double-billing min_startup + elapsed (N-03)
                if stopped:
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=rate,
                        min_cu=0.0,
                        target_state="error",
                        clear_runtime=True,
                        last_error=f"bootstrap_failed_rolled_back: {exc!r}"[:500],
                    )
                    self._emit_state_change(err_ep)
                else:
                    # Fail closed: settle max(min_startup, elapsed) once, preserve runtime & freeze
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=rate,
                        min_cu=min_startup_cu,
                        target_state="error",
                        clear_runtime=False,
                        provider_runtime_id=provider_rt_id,
                        session_name=session_name,
                        last_error=(
                            f"CLEANUP_UNKNOWN: wake failed ({exc!r}); "
                            f"rollback failed ({stop_err})"
                        )[:500],
                    )
                    self._emit_state_change(err_ep)
                    await self.storage.update_account_status(
                        ep.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=self._current_provider_mode(),
                    )
            else:
                # create_runtime itself failed/cancelled; perform bounded verification and
                # fail closed (never assume absence on empty lists — R-03).
                if isinstance(exc, asyncio.CancelledError):
                    confirmed_absent = False
                    matched_rt_id = None
                    stop_err = "create_runtime cancelled before completion; outcome unconfirmed"
                else:
                    confirmed_absent, matched_rt_id, stop_err = (
                        await self._verify_absent_or_stop_unknown_session(
                            provider,
                            ep,
                            session_name,
                            job_id=f"ep-{ep_hash}-rollback",
                        )
                    )

                if confirmed_absent:
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=rate,
                        min_cu=0.0,
                        target_state="error",
                        clear_runtime=True,
                        last_error=repr(exc)[:500],
                    )
                    self._emit_state_change(err_ep)
                else:
                    err_ep = await self.storage.atomic_settle_endpoint_lifecycle(
                        ep.id,
                        lease_epoch=reserved_ep.lease_epoch,
                        rate_per_hr=rate,
                        min_cu=min_startup_cu,
                        target_state="error",
                        clear_runtime=False,
                        provider_runtime_id=matched_rt_id,
                        session_name=session_name,
                        last_error=(
                            f"CLEANUP_UNKNOWN: create failed ({exc!r}); "
                            f"verification/rollback failed ({stop_err})"
                        )[:500],
                    )
                    self._emit_state_change(err_ep)
                    await self.storage.update_account_status(
                        ep.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=self._current_provider_mode(),
                    )
            if not isinstance(exc, Exception):
                raise
            if isinstance(exc, EndpointError):
                raise
            raise EndpointError(
                "ENDPOINT_WAKE_FAILED",
                f"Failed to warm endpoint '{ep.id}': {exc}",
                status_code=502,
            ) from exc

        if updated.state == "stopping":
            # Monthly CU cap was exceeded atomically INSIDE finalize before publishing 'warm'
            # (P2-01): sleep runtime immediately and return 422 MONTHLY_BUDGET_EXCEEDED.
            await self._sleep_unlocked(updated, now_ts=now)
            _, m_used, m_cap = await self.storage.is_account_monthly_budget_exhausted(
                ep.account_id, now_ts=now
            )
            raise EndpointError(
                "MONTHLY_BUDGET_EXCEEDED",
                f"Account '{ep.account_id}' cold-start exceeded monthly CU cap "
                f"({m_used:.4f}/{m_cap or 0.0:.2f}); runtime has been put to sleep",
                status_code=422,
            )
        if new_used > updated.max_daily_cu:
            await self._sleep_unlocked(updated, now_ts=now)
            raise EndpointError(
                "BUDGET_EXCEEDED",
                f"Endpoint '{ep.id}' startup exceeded daily CU cap "
                f"({new_used:.4f}/{updated.max_daily_cu:.2f}); runtime has been put to sleep",
                status_code=422,
            )
        # Re-verify account-level monthly cap after actual cold-start CU is settled (R-01 P1-C)
        monthly_over, m_used, m_cap = await self.storage.is_account_monthly_budget_exhausted(
            ep.account_id, now_ts=now
        )
        if monthly_over and m_cap is not None:
            await self._sleep_unlocked(updated, now_ts=now)
            raise EndpointError(
                "MONTHLY_BUDGET_EXCEEDED",
                f"Endpoint '{ep.id}' startup exceeded account monthly CU cap "
                f"({m_used:.4f}/{m_cap:.2f}); runtime has been put to sleep",
                status_code=422,
            )
        return updated

    async def wake(self, endpoint_id: str) -> ModelEndpointRecord:
        """Ensure endpoint runtime is warm (single-flight + atomic capacity reservation)."""
        async with self._lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            return await self._wake_unlocked(ep)

    async def _bootstrap_remote_worker(
        self,
        provider: ComputeProvider,
        ep: ModelEndpointRecord,
        session_name: str,
        worker_token: str,
        job_id: str,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="boats-ep-") as tmp:
            tmp_dir = Path(tmp)
            tok_file = tmp_dir / "token"
            tok_file.write_text(worker_token, encoding="utf-8")
            os.chmod(tok_file, 0o600)
            up_tok = await provider.upload(
                ep.account_id,
                session_name,
                tok_file,
                f"{_REMOTE_CONTENT_DIR}/.gpuboats_ep_token",
                job_id=job_id,
            )
            if up_tok.returncode != 0:
                raise RuntimeError(f"Failed to upload worker token (rc={up_tok.returncode})")
            worker_file = tmp_dir / "worker.py"
            worker_file.write_text(_build_remote_worker_script(ep), encoding="utf-8")
            up_worker = await provider.upload(
                ep.account_id,
                session_name,
                worker_file,
                f"{_REMOTE_CONTENT_DIR}/gpuboats_ep_worker.py",
                job_id=job_id,
            )
            if up_worker.returncode != 0:
                raise RuntimeError(f"Failed to upload worker script (rc={up_worker.returncode})")
            launcher = tmp_dir / "start.py"
            launcher.write_text(
                "import os, pathlib, subprocess, sys, time, urllib.request\n"
                "base = pathlib.Path(\n"
                f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                ")\n"
                "tok_file = base / '.gpuboats_ep_token'\n"
                "os.chmod(tok_file, 0o600)\n"
                "worker_tok = tok_file.read_text(encoding='utf-8').strip()\n"
                "log_path = base / 'gpuboats_ep_worker.log'\n"
                "logf = open(str(log_path), 'ab')\n"
                "worker_py = str(base / 'gpuboats_ep_worker.py')\n"
                "env = dict(os.environ)\n"
                "env['PYTHONSAFEPATH'] = '1'\n"
                "proc = subprocess.Popen([sys.executable, '-u', worker_py], "
                "stdout=logf, stderr=subprocess.STDOUT, start_new_session=True, "
                "cwd=str(base), env=env)\n"
                "def _dump_log():\n"
                "    try:\n"
                "        logf.flush()\n"
                "        txt = log_path.read_text("
                "encoding='utf-8', errors='replace')[-2000:]\n"
                "        if txt.strip():\n"
                "            print(txt, file=sys.stderr)\n"
                "    except Exception:\n"
                "        pass\n"
                "for _ in range(540):\n"
                "    rc = proc.poll()\n"
                "    if rc is not None:\n"
                "        print(f'WORKER_EXITED:{rc}', file=sys.stderr)\n"
                "        _dump_log()\n"
                "        raise SystemExit(rc or 1)\n"
                "    try:\n"
                f"        req = urllib.request.Request('http://127.0.0.1:{ep.worker_port}/healthz',"
                " headers={'X-Worker-Token': worker_tok})\n"
                "        with urllib.request.urlopen(req, timeout=2) as r:\n"
                "            if r.status == 200:\n"
                "                print('WORKER_READY')\n"
                "                raise SystemExit(0)\n"
                "    except Exception:\n"
                "        time.sleep(1)\n"
                "print('WORKER_TIMEOUT:540s', file=sys.stderr)\n"
                "_dump_log()\n"
                "raise SystemExit(1)\n",
                encoding="utf-8",
            )
            res = await provider.execute_script(
                ep.account_id, session_name, launcher, job_id=job_id, timeout_seconds=600
            )
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()[-400:]
                suffix = f": {detail}" if detail else ""
                raise RuntimeError(f"Remote worker bootstrap exited {res.returncode}{suffix}")

    async def _sleep_unlocked(
        self,
        ep: ModelEndpointRecord,
        *,
        now_ts: int | None = None,
        force_drain: bool = False,
    ) -> ModelEndpointRecord:
        """Internal fail-closed stop executed while caller holds `_lock_for(ep.id)`."""
        if not force_drain:
            await self._wait_inflight_drain(ep.id, max_wait_seconds=self._max_drain_seconds)
        target = ep.provider_runtime_id or ep.session_name
        # Guard cross-mode BEFORE accruing CU or mutating endpoint state (P1-01, R-05 P1-B)
        if target and ep.provider_mode != self._current_provider_mode():
            raise EndpointError(
                "ENDPOINT_CLEANUP_UNKNOWN",
                f"Cannot confirm release of '{ep.provider_mode}' endpoint '{ep.id}' "
                f"while Control Plane is running in '{self._current_provider_mode()}' mode",
                status_code=502,
            )
        rate = _rate_for_accelerator(ep.accelerator)
        has_runtime = bool(target)
        if ep.state in ("warm", "warming", "draining", "stopping") or (
            ep.state == "error" and has_runtime
        ):
            await self.storage.atomic_accrue_idle_warm_cu(
                ep.id,
                rate_per_hr=rate,
                now_ts=now_ts,
                include_lifecycle_states=True,
            )
        if target:
            stopping_ep = await self.storage.update_endpoint_state(ep.id, state="stopping")
            self._emit_state_change(stopping_ep)
            try:
                provider = await self._provider_for_endpoint(ep)
            except EndpointError as exc:
                err_ep = await self.storage.update_endpoint_state(
                    ep.id,
                    state="error",
                    last_error=f"CLEANUP_UNKNOWN: {exc.message}"[:500],
                )
                self._emit_state_change(err_ep)
                raise EndpointError(
                    "ENDPOINT_CLEANUP_UNKNOWN",
                    f"Cannot confirm release of endpoint '{ep.id}': {exc.message}",
                    status_code=502,
                ) from exc

            # When provider_runtime_id is missing (failed create_runtime), run bounded
            # verification and fail closed if session cannot be verified/stopped (R-03).
            already_absent = False
            resolved_target = target
            if ep.provider_runtime_id is None:
                if ep.session_name is None:
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="error",
                        last_error="CLEANUP_UNKNOWN: missing runtime ID and session name",
                    )
                    self._emit_state_change(err_ep)
                    raise EndpointError(
                        "ENDPOINT_CLEANUP_UNKNOWN",
                        f"Cannot verify absence of endpoint '{ep.id}' without runtime/session ID",
                        status_code=502,
                    )
                confirmed, matched_rt, verify_err = (
                    await self._verify_absent_or_stop_unknown_session(
                        provider,
                        ep,
                        ep.session_name,
                        job_id=f"ep-{ep.id[:12]}-sleep",
                    )
                )
                if confirmed:
                    already_absent = True
                else:
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="error",
                        provider_runtime_id=matched_rt,
                        session_name=ep.session_name,
                        last_error=f"CLEANUP_UNKNOWN: {verify_err}"[:500],
                    )
                    self._emit_state_change(err_ep)
                    await self.storage.update_account_status(
                        ep.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=self._current_provider_mode(),
                    )
                    raise EndpointError(
                        "ENDPOINT_CLEANUP_UNKNOWN",
                        f"Cannot verify release of session '{target}': {verify_err}",
                        status_code=502,
                    )

            if not already_absent:
                stopped, stop_err = await self._stop_and_verify_runtime(
                    provider,
                    ep,
                    resolved_target,
                    ep.session_name,
                    job_id=f"ep-{ep.id}-sleep",
                )
                post_stop_ts = None if now_ts is None else max(now_ts, now_ms())
                await self.storage.atomic_accrue_idle_warm_cu(
                    ep.id,
                    rate_per_hr=rate,
                    now_ts=post_stop_ts,
                    include_lifecycle_states=True,
                )
                if not stopped:
                    err_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="error",
                        provider_runtime_id=ep.provider_runtime_id or resolved_target,
                        session_name=ep.session_name,
                        last_error=f"CLEANUP_UNKNOWN: {stop_err}"[:500],
                    )
                    self._emit_state_change(err_ep)
                    await self.storage.update_account_status(
                        ep.account_id,
                        status=AccountStatus.FROZEN,
                        frozen_provider_mode=self._current_provider_mode(),
                    )
                    raise EndpointError(
                        "ENDPOINT_CLEANUP_UNKNOWN",
                        f"Remote runtime '{resolved_target}' release unconfirmed ({stop_err}); "
                        "runtime ID preserved and account frozen for safety",
                        status_code=502,
                    )

        self._worker_tokens.pop(ep.id, None)
        updated = await self.storage.update_endpoint_state(
            ep.id,
            state="sleeping",
            clear_runtime=True,
            clear_error=True,
        )
        if updated is None:
            raise RuntimeError("Endpoint disappeared during sleep")
        self._emit_state_change(updated)
        return updated

    async def acknowledge_stopped(
        self, endpoint_id: str, *, note: str
    ) -> ModelEndpointRecord:
        """Admin-audited escape hatch for an endpoint stuck in error/stopping after operator
        verifies absence in the cloud provider console (Pi P1-1)."""
        async with self._lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if (
                ep.state == "sleeping"
                and not ep.provider_runtime_id
                and not ep.session_name
            ):
                return ep
            current_mode = self._current_provider_mode()
            if ep.provider_mode not in (current_mode, "legacy_unknown"):
                raise EndpointError(
                    "CROSS_MODE_RELEASE_BLOCKED",
                    f"Refusing to acknowledge '{ep.provider_mode}' endpoint "
                    f"in '{current_mode}' mode",
                    status_code=502,
                )
            stuck_sleeping = ep.state == "sleeping" and bool(
                ep.provider_runtime_id or ep.session_name
            )
            if ep.state not in ("error", "stopping") and not stuck_sleeping:
                raise EndpointError(
                    "ENDPOINT_STATE_INVALID",
                    f"Endpoint '{endpoint_id}' is in state '{ep.state}'; sleep it normally first",
                    status_code=409,
                )
            if ep.provider_mode == current_mode:
                provider = await self._provider_for_endpoint(ep)
                if provider.capabilities().supports_session_list:
                    try:
                        sessions = await provider.list_sessions(ep.account_id)
                    except Exception as exc:
                        raise EndpointError(
                            "PROVIDER_CHECK_FAILED",
                            f"Cannot verify absence before manual acknowledgement: {exc}",
                            status_code=502,
                        ) from exc
                    if any(
                        (ep.provider_runtime_id and s.endpoint_id == ep.provider_runtime_id)
                        or (ep.session_name and s.local_name == ep.session_name)
                        for s in sessions
                    ):
                        raise EndpointError(
                            "ENDPOINT_REMOTE_STILL_ACTIVE",
                            "Remote runtime for endpoint is still reported active; "
                            "sleep/stop it before acknowledging",
                            status_code=409,
                        )
            rate = _rate_for_accelerator(ep.accelerator)
            await self.storage.atomic_accrue_idle_warm_cu(
                ep.id,
                rate_per_hr=rate,
                include_lifecycle_states=True,
            )
            drain_task = self._drain_tasks.pop(endpoint_id, None)
            if drain_task is not None and not drain_task.done():
                drain_task.cancel()
            self._worker_tokens.pop(ep.id, None)
            updated = await self.storage.update_endpoint_state(
                ep.id,
                state="sleeping",
                clear_runtime=True,
                health_failures=0,
                last_error=f"ACKNOWLEDGED_STOPPED: {note}"[:500],
                bump_epoch=True,
            )
            if updated is None:
                raise RuntimeError("Endpoint disappeared during acknowledge_stopped")
            self._emit_state_change(updated)
            return updated

    @asynccontextmanager
    async def _bounded_lock_for(
        self, endpoint_id: str, *, timeout_seconds: float = 30.0
    ) -> AsyncGenerator[None]:
        lock = self._lock_for(endpoint_id)
        try:
            async with asyncio.timeout(timeout_seconds):
                await lock.acquire()
        except TimeoutError as exc:
            raise EndpointError(
                "ENDPOINT_BUSY",
                f"Endpoint '{endpoint_id}' is busy (e.g. cold-starting); retry shortly",
                status_code=409,
            ) from exc
        try:
            yield
        finally:
            lock.release()

    async def sleep(self, endpoint_id: str) -> ModelEndpointRecord:
        """Fail-closed stop of remote runtime; only marks sleeping once release is confirmed."""
        orig_epoch: int | None = None
        orig_rt_id: str | None = None
        async with self._bounded_lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if self._inflight.get(endpoint_id, 0) <= 0:
                return await self._sleep_unlocked(ep)
            orig_epoch = ep.lease_epoch
            orig_rt_id = ep.provider_runtime_id
            if ep.state == "warm":
                draining_ep = await self.storage.update_endpoint_state(
                    ep.id,
                    state="draining",
                    expected_state="warm",
                    expected_epoch=orig_epoch,
                )
                self._emit_state_change(draining_ep)
            # Always arm hard-bounded drain owner so caller timeout/disconnect NEVER strands
            # the endpoint in 'draining' forever (R-09 P1-A, G-07).
            self._schedule_drain_sleep(
                ep.id, expected_epoch=orig_epoch, expected_rt_id=orig_rt_id
            )
        # Wait for in-flight requests OUTSIDE _lock_for so concurrent invokes fail fast (503)
        await self._wait_inflight_drain(endpoint_id, max_wait_seconds=self._max_drain_seconds)
        async with self._bounded_lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if ep.state == "sleeping" and not ep.provider_runtime_id and not ep.session_name:
                return ep
            # Lease-epoch CAS guard (R-09): do not stop a freshly re-woken runtime
            if ep.lease_epoch != orig_epoch or ep.provider_runtime_id != orig_rt_id:
                return ep
            return await self._sleep_unlocked(ep)

    async def delete_endpoint(self, endpoint_id: str) -> None:
        """Atomically stop any active/unverified runtime and delete endpoint under one lock."""
        needs_drain = False
        orig_epoch: int | None = None
        orig_rt_id: str | None = None
        async with self._bounded_lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            orig_epoch = ep.lease_epoch
            orig_rt_id = ep.provider_runtime_id
            if self._inflight.get(endpoint_id, 0) > 0:
                needs_drain = True
                if ep.state == "warm":
                    draining_ep = await self.storage.update_endpoint_state(
                        ep.id,
                        state="draining",
                        expected_state="warm",
                        expected_epoch=orig_epoch,
                    )
                    self._emit_state_change(draining_ep)
                self._schedule_drain_sleep(
                    ep.id, expected_epoch=orig_epoch, expected_rt_id=orig_rt_id
                )
        if needs_drain:
            await self._wait_inflight_drain(endpoint_id, max_wait_seconds=self._max_drain_seconds)
        lock_obj = self._lock_for(endpoint_id)
        async with self._bounded_lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            # Allow clean background drain completion of THIS SAME lease epoch (state='sleeping',
            # runtime cleared) without raising spurious 409; reject only genuine concurrent re-wake
            # or foreign runtime mutation (P2-03).
            same_epoch_drained = (
                ep.lease_epoch == orig_epoch
                and ep.state == "sleeping"
                and not ep.provider_runtime_id
                and not ep.session_name
            )
            if not same_epoch_drained and (
                ep.lease_epoch != orig_epoch or ep.provider_runtime_id != orig_rt_id
            ):
                raise EndpointError(
                    "ENDPOINT_BUSY",
                    f"Endpoint '{endpoint_id}' lease changed concurrently during delete",
                    status_code=409,
                )
            needs_stop = ep.state in ("warm", "warming", "draining", "stopping") or bool(
                ep.provider_runtime_id or ep.session_name
            )
            if needs_stop:
                await self._sleep_unlocked(ep)
            deleted = await self.storage.delete_endpoint_if_clean(endpoint_id)
            if not deleted:
                raise EndpointError(
                    "ENDPOINT_BUSY",
                    f"Endpoint '{endpoint_id}' could not be deleted safely because it is not idle",
                    status_code=409,
                )
            drain_task = self._drain_tasks.pop(endpoint_id, None)
            if drain_task is not None and not drain_task.done():
                drain_task.cancel()
            self._worker_tokens.pop(endpoint_id, None)
            self._inflight.pop(endpoint_id, None)
            self._inflight_zero.pop(endpoint_id, None)
        if self._locks.get(endpoint_id) is lock_obj and not lock_obj.locked():
            self._locks.pop(endpoint_id, None)

    async def _record_worker_failure(self, ep: ModelEndpointRecord, err_code: str) -> None:
        """Atomically increment health_failures under CAS; trip circuit breaker at threshold."""
        updated, tripped = await self.storage.atomic_record_endpoint_worker_failure(
            ep.id,
            expected_epoch=ep.lease_epoch,
            threshold=_MAX_HEALTH_FAILURES,
            err_code=err_code,
        )
        if tripped and updated is not None:
            self._emit_state_change(updated)
            self._schedule_drain_sleep(
                ep.id,
                expected_epoch=updated.lease_epoch,
                expected_rt_id=updated.provider_runtime_id,
            )

    async def _record_worker_success(self, ep: ModelEndpointRecord) -> None:
        await self.storage.atomic_reset_endpoint_worker_failures(
            ep.id, expected_epoch=ep.lease_epoch
        )

    async def _validate_remote_response[T: BaseModel](
        self, ep: ModelEndpointRecord, model_cls: type[T], raw: dict[str, Any]
    ) -> T:
        try:
            validated = model_cls.model_validate(raw)
        except ValidationError as exc:
            await self._record_worker_failure(ep, "ENDPOINT_INVALID_RESPONSE")
            raise EndpointError(
                "ENDPOINT_INVALID_RESPONSE",
                "Remote runtime returned malformed response schema",
                status_code=502,
            ) from exc
        await self._record_worker_success(ep)
        return validated

    async def _invoke_remote_json(
        self,
        ep: ModelEndpointRecord,
        path: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        """Send JSON to remote loopback worker and download raw JSON response (never via stdout)."""
        provider = await self._provider_for_endpoint(ep)
        req_id = uuid.uuid4().hex[:10]
        job_id = f"ep-{ep.id}-{req_id}"
        req_name = f"gpuboats_ep_req_{req_id}.json"
        resp_name = f"gpuboats_ep_resp_{req_id}.json"
        remote_req = f"{_REMOTE_CONTENT_DIR}/{req_name}"
        remote_resp = f"{_REMOTE_CONTENT_DIR}/{resp_name}"
        session = ep.session_name or ep.id

        with tempfile.TemporaryDirectory(prefix="boats-ep-call-") as tmp:
            tmp_dir = Path(tmp)
            req_file = tmp_dir / "req.json"
            req_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            try:
                up_req = await provider.upload(
                    ep.account_id, session, req_file, remote_req, job_id=job_id
                )
                if up_req.returncode != 0:
                    await self._record_worker_failure(ep, "ENDPOINT_UPLOAD_FAILED")
                    raise EndpointError(
                        "ENDPOINT_UPLOAD_FAILED",
                        f"Failed to upload inference payload (rc={up_req.returncode})",
                        status_code=502,
                    )

                caller = tmp_dir / "call.py"
                caller.write_text(
                    "import os, pathlib, sys, urllib.request\n"
                    "base = pathlib.Path(\n"
                    f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                    ")\n"
                    "tok = (base / '.gpuboats_ep_token').read_text(encoding='utf-8').strip()\n"
                    f"req_p = base / {req_name!r}\n"
                    f"resp_p = base / {resp_name!r}\n"
                    f"max_b = {MAX_RESPONSE_BYTES}\n"
                    "try:\n"
                    "    data = req_p.read_bytes()\n"
                    "    hdrs = {'Content-Type': 'application/json', 'X-Worker-Token': tok}\n"
                    f"    url = 'http://127.0.0.1:{ep.worker_port}{path}'\n"
                    "    req = urllib.request.Request(\n"
                    "        url, data=data, headers=hdrs, method='POST'\n"
                    "    )\n"
                    "    with urllib.request.urlopen(req, timeout=120) as r:\n"
                    "        raw_out = r.read(max_b + 1)\n"
                    "        if len(raw_out) > max_b:\n"
                    "            sys.stderr.write('RESPONSE_TOO_LARGE\\n')\n"
                    "            sys.exit(2)\n"
                    "        resp_p.write_bytes(raw_out)\n"
                    "finally:\n"
                    "    req_p.unlink(missing_ok=True)\n",
                    encoding="utf-8",
                )
                res = await provider.execute_script(
                    ep.account_id,
                    session,
                    caller,
                    job_id=job_id,
                    timeout_seconds=150,
                )
                if res.returncode != 0:
                    if "RESPONSE_TOO_LARGE" in (res.stderr or ""):
                        raise EndpointError(
                            "RESPONSE_TOO_LARGE",
                            f"Inference response exceeds {MAX_RESPONSE_BYTES} byte limit",
                            status_code=502,
                        )
                    await self._record_worker_failure(ep, "ENDPOINT_INVOKE_FAILED")
                    raise EndpointError(
                        "ENDPOINT_INVOKE_FAILED",
                        f"Remote worker call failed (rc={res.returncode})",
                        status_code=502,
                    )

                local_resp = tmp_dir / "resp.json"
                dl = await provider.download(
                    ep.account_id,
                    session,
                    remote_resp,
                    local_resp,
                    job_id=job_id,
                    max_bytes=MAX_RESPONSE_BYTES,
                )
                if dl.returncode != 0 or not local_resp.exists():
                    if "ARTIFACT_TOO_LARGE" in (dl.stderr or ""):
                        raise EndpointError(
                            "RESPONSE_TOO_LARGE",
                            f"Inference response exceeds {MAX_RESPONSE_BYTES} byte limit",
                            status_code=502,
                        )
                    await self._record_worker_failure(ep, "ENDPOINT_RESPONSE_MISSING")
                    raise EndpointError(
                        "ENDPOINT_RESPONSE_MISSING",
                        "Failed to download inference response from runtime",
                        status_code=502,
                    )
                if local_resp.stat().st_size > MAX_RESPONSE_BYTES:
                    local_resp.unlink(missing_ok=True)
                    raise EndpointError(
                        "RESPONSE_TOO_LARGE",
                        f"Inference response exceeds {MAX_RESPONSE_BYTES} byte limit",
                        status_code=502,
                    )
                try:
                    raw_obj = json.loads(local_resp.read_text(encoding="utf-8"))
                    if not isinstance(raw_obj, dict):
                        raise TypeError("Remote worker JSON root must be an object")
                    parsed = dict(raw_obj)
                except (ValueError, TypeError, OSError) as exc:
                    await self._record_worker_failure(ep, "ENDPOINT_INVALID_RESPONSE")
                    raise EndpointError(
                        "ENDPOINT_INVALID_RESPONSE",
                        "Remote runtime returned invalid JSON response",
                        status_code=502,
                    ) from exc
                return parsed
            finally:
                # Track remote JSON cleanup with its OWN self-contained temp directory so outer
                # cancellation cannot unlink clean.py prematurely; propagate caller CancelledError
                # while keeping clean_task tracked for shutdown() to drain cleanly (P2-06, P2-12).
                clean_task = asyncio.create_task(
                    self._cleanup_remote_json_files(
                        provider, ep.account_id, session, job_id, req_name, resp_name
                    )
                )
                self._cleanup_tasks.add(clean_task)
                clean_task.add_done_callback(self._cleanup_tasks.discard)
                await asyncio.shield(clean_task)

    async def _cleanup_remote_json_files(
        self,
        provider: ComputeProvider,
        account_id: str,
        session: str,
        job_id: str,
        req_name: str,
        resp_name: str,
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="boats-ep-clean-") as ctmp:
            cleaner = Path(ctmp) / "clean.py"
            cleaner.write_text(
                "import os, pathlib, time\n"
                "base = pathlib.Path(\n"
                f"    os.environ.get('GPUBOATS_WORKDIR') or {_REMOTE_CONTENT_DIR!r}\n"
                ")\n"
                "now = time.time()\n"
                f"for name in ({req_name!r}, {resp_name!r}):\n"
                "    (base / name).unlink(missing_ok=True)\n"
                "for stale in base.glob('gpuboats_ep_*_*.json'):\n"
                "    try:\n"
                "        if (now - stale.stat().st_mtime) > 600:\n"
                "            stale.unlink(missing_ok=True)\n"
                "    except OSError:\n"
                "        pass\n",
                encoding="utf-8",
            )
            for attempt in range(2):
                try:
                    clean_res = await provider.execute_script(
                        account_id,
                        session,
                        cleaner,
                        job_id=f"{job_id}-clean-{attempt}",
                        timeout_seconds=30,
                    )
                    if clean_res.returncode == 0:
                        return
                    logger.warning(
                        "Remote JSON cleanup for %s exited rc=%d (attempt %d/2)",
                        job_id,
                        clean_res.returncode,
                        attempt + 1,
                    )
                except Exception as clean_exc:
                    logger.warning(
                        "Remote JSON cleanup for %s failed (attempt %d/2): %r",
                        job_id,
                        attempt + 1,
                        clean_exc,
                    )
                if attempt == 0:
                    await asyncio.sleep(0.2)

    def _on_bg_wake_done(self, task: asyncio.Task[Any]) -> None:
        self._bg_tasks.discard(task)
        if not task.cancelled():
            exc = task.exception()
            if exc is not None:
                logger.warning("Background endpoint wake failed: %s", exc)

    def _schedule_drain_sleep(
        self,
        endpoint_id: str,
        *,
        expected_epoch: int | None = None,
        expected_rt_id: str | None = None,
    ) -> None:
        existing = self._drain_tasks.get(endpoint_id)
        if existing is not None and not existing.done():
            return

        async def _drain() -> None:
            force_stop = False
            try:
                # Hard-bounded drain wait OUTSIDE _lock_for so stuck invokes cannot hold
                # billed GPU forever (R-09).
                try:
                    async with asyncio.timeout(self._max_drain_seconds):
                        await self._inflight_event(endpoint_id).wait()
                except TimeoutError:
                    logger.warning(
                        "Endpoint %s drain exceeded %.1fs deadline; "
                        "cancelling %d in-flight call(s)",
                        endpoint_id,
                        self._max_drain_seconds,
                        self._inflight.get(endpoint_id, 0),
                    )
                    force_stop = True
                    for stuck in list(self._inflight_tasks.get(endpoint_id, ())):
                        if not stuck.done():
                            stuck.cancel()
                    try:
                        async with asyncio.timeout(5.0):
                            await self._inflight_event(endpoint_id).wait()
                    except TimeoutError:
                        pass
                async with self._lock_for(endpoint_id):
                    ep = await self.storage.get_endpoint(endpoint_id)
                    if ep is None or ep.state != "draining":
                        return
                    if expected_epoch is not None and ep.lease_epoch != expected_epoch:
                        return
                    if expected_rt_id is not None and ep.provider_runtime_id != expected_rt_id:
                        return
                    if not force_stop and self._inflight.get(endpoint_id, 0) > 0:
                        return
                    await self._sleep_unlocked(ep, force_drain=force_stop)
            finally:
                if self._drain_tasks.get(endpoint_id) is asyncio.current_task():
                    self._drain_tasks.pop(endpoint_id, None)

        task = asyncio.create_task(_drain())
        self._drain_tasks[endpoint_id] = task
        self._bg_tasks.add(task)
        task.add_done_callback(self._on_bg_wake_done)

    @asynccontextmanager
    async def _acquire_invoke_lease(
        self, endpoint_id: str, *, expected_cap: str, wait: bool
    ) -> AsyncGenerator[ModelEndpointRecord]:
        """Hold an in-flight lease while invoking so sleep/reap cannot tear down active GPU."""
        # Fast-fail lock-free snapshot check so concurrent wait=false / draining callers never
        # pile up behind a minute-long remote cold start or drain (Pi Shard 1 P1-1).
        snap = await self.storage.get_endpoint(endpoint_id)
        if snap is None:
            raise EndpointError(
                "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
            )
        if snap.capability != expected_cap:
            raise EndpointError(
                "CAPABILITY_MISMATCH",
                f"Endpoint '{snap.id}' has capability '{snap.capability}', "
                f"expected '{expected_cap}'",
                status_code=400,
            )
        if snap.state in ("draining", "stopping"):
            raise EndpointError(
                "ENDPOINT_DRAINING",
                f"Endpoint '{snap.id}' is draining active requests before sleep; retry shortly",
                status_code=503,
                retry_after=15,
            )
        if not wait and (
            snap.state == "warming"
            or (snap.state != "warm" and self._lock_for(endpoint_id).locked())
        ):
            raise EndpointError(
                "ENDPOINT_WARMING",
                f"Endpoint '{snap.id}' is waking up; retry after 15s or pass wait=true",
                status_code=503,
                retry_after=15,
            )

        async with self._lock_for(endpoint_id):
            ep = await self.storage.get_endpoint(endpoint_id)
            if ep is None:
                raise EndpointError(
                    "NOT_FOUND", f"Endpoint '{endpoint_id}' not found", status_code=404
                )
            if ep.capability != expected_cap:
                raise EndpointError(
                    "CAPABILITY_MISMATCH",
                    f"Endpoint '{ep.id}' has capability '{ep.capability}', "
                    f"expected '{expected_cap}'",
                    status_code=400,
                )
            if ep.state in ("draining", "stopping"):
                raise EndpointError(
                    "ENDPOINT_DRAINING",
                    f"Endpoint '{ep.id}' is draining active requests before sleep; retry shortly",
                    status_code=503,
                    retry_after=15,
                )

            if ep.state == "warm" and ep.provider_mode != self._current_provider_mode():
                raise EndpointError(
                    "CROSS_MODE_ENDPOINT_MISMATCH",
                    f"Endpoint '{ep.id}' is warm in '{ep.provider_mode}' mode; "
                    f"cannot invoke in '{self._current_provider_mode()}' mode",
                    status_code=409,
                )

            # Enforce max_session_seconds BEFORE admitting new requests (P1-11 / R-09)
            now_invoke_ms = now_ms()
            if (
                ep.state == "warm"
                and ep.warmed_at is not None
                and ep.warmed_at + ep.max_session_seconds * 1000 <= now_invoke_ms
            ):
                if self._inflight.get(ep.id, 0) > 0 or not wait:
                    draining_ep = await self.storage.update_endpoint_state(
                        ep.id, state="draining"
                    )
                    self._emit_state_change(draining_ep)
                    self._schedule_drain_sleep(
                        ep.id,
                        expected_epoch=ep.lease_epoch,
                        expected_rt_id=ep.provider_runtime_id,
                    )
                    raise EndpointError(
                        "ENDPOINT_DRAINING",
                        f"Endpoint '{ep.id}' reached max_session_seconds and is releasing GPU; "
                        "retry shortly",
                        status_code=503,
                        retry_after=15,
                    )
                ep = await self._sleep_unlocked(ep, now_ts=now_invoke_ms)

            provider = await self._provider_for_endpoint(ep)
            needs_token_recycle = (
                ep.state == "warm"
                and provider.capabilities().name != "mock"
                and ep.id not in self._worker_tokens
            )
            if ep.state != "warm" or not ep.provider_runtime_id or needs_token_recycle:
                if not wait:
                    task = asyncio.create_task(self.wake(ep.id))
                    self._bg_tasks.add(task)
                    task.add_done_callback(self._on_bg_wake_done)
                    raise EndpointError(
                        "ENDPOINT_WARMING",
                        f"Endpoint '{ep.id}' is waking up; retry after 45s or pass wait=true",
                        status_code=503,
                        retry_after=45,
                    )
                ep = await self._wake_unlocked(ep)

            assert ep.provider_runtime_id is not None
            rate = _rate_for_accelerator(ep.accelerator)
            min_req_cu = round(rate * (10.0 / 3600.0), 6)
            meter_status, used_cu, cap_cu = (
                await self.storage.atomic_touch_and_meter_warm_endpoint(
                    ep.id,
                    expected_runtime_id=ep.provider_runtime_id,
                    rate_per_hr=rate,
                    min_delta_cu=min_req_cu,
                )
            )
            if meter_status in ("budget_exceeded", "monthly_budget_exceeded"):
                if self._inflight.get(ep.id, 0) > 0:
                    draining_ep = await self.storage.update_endpoint_state(
                        ep.id, state="draining"
                    )
                    self._emit_state_change(draining_ep)
                    self._schedule_drain_sleep(
                        ep.id,
                        expected_epoch=ep.lease_epoch,
                        expected_rt_id=ep.provider_runtime_id,
                    )
                else:
                    await self._sleep_unlocked(ep)
                err_code = (
                    "MONTHLY_BUDGET_EXCEEDED"
                    if meter_status == "monthly_budget_exceeded"
                    else "BUDGET_EXCEEDED"
                )
                cap_kind = "monthly" if meter_status == "monthly_budget_exceeded" else "daily"
                raise EndpointError(
                    err_code,
                    f"Endpoint '{ep.id}' reached {cap_kind} CU cap ({used_cu:.4f}/{cap_cu:.2f}); "
                    "runtime has been put to sleep",
                    status_code=422,
                )
            if meter_status != "ok":
                raise EndpointError(
                    "ENDPOINT_NOT_READY",
                    f"Endpoint '{ep.id}' state changed concurrently; retry request",
                    status_code=503,
                    retry_after=5,
                )
            self._inflight[endpoint_id] = self._inflight.get(endpoint_id, 0) + 1
            self._inflight_event(endpoint_id).clear()
            cur_task = asyncio.current_task()
            if cur_task is not None:
                self._inflight_tasks.setdefault(endpoint_id, set()).add(cur_task)

        try:
            yield ep
        finally:
            cur_task = asyncio.current_task()
            if cur_task is not None:
                tset = self._inflight_tasks.get(endpoint_id)
                if tset is not None:
                    tset.discard(cur_task)
                    if not tset:
                        self._inflight_tasks.pop(endpoint_id, None)
            rem = max(0, self._inflight.get(endpoint_id, 0) - 1)
            self._inflight[endpoint_id] = rem
            if rem == 0:
                self._inflight_event(endpoint_id).set()

    async def invoke_embeddings(
        self, endpoint_id: str, req: EndpointEmbeddingsRequest
    ) -> EndpointEmbeddingsResponse:
        async with self._acquire_invoke_lease(
            endpoint_id, expected_cap="embedding", wait=req.wait
        ) as ep:
            provider = await self._provider_for_endpoint(ep)
            texts = [req.input] if isinstance(req.input, str) else list(req.input)
            if provider.capabilities().name == "mock":
                items = [
                    EndpointEmbeddingItem(index=i, embedding=_deterministic_mock_embedding(t))
                    for i, t in enumerate(texts)
                ]
                pt = sum(len(t.split()) for t in texts)
                return EndpointEmbeddingsResponse(
                    model=ep.model_name,
                    data=items,
                    usage={"prompt_tokens": pt, "total_tokens": len(texts)},
                )
            raw = await self._invoke_remote_json(
                ep, "/embeddings", {"input": texts, "normalize": req.normalize}
            )
            return await self._validate_remote_response(ep, EndpointEmbeddingsResponse, raw)

    async def invoke_rerank(
        self, endpoint_id: str, req: EndpointRerankRequest
    ) -> EndpointRerankResponse:
        async with self._acquire_invoke_lease(
            endpoint_id, expected_cap="rerank", wait=req.wait
        ) as ep:
            provider = await self._provider_for_endpoint(ep)
            if provider.capabilities().name == "mock":
                q_terms = set(req.query.lower().split())
                scored: list[tuple[int, float]] = []
                for idx, doc in enumerate(req.documents):
                    d_terms = set(doc.lower().split())
                    overlap = len(q_terms & d_terms)
                    score = round((overlap + 0.1) / (len(q_terms) + 1.0), 6)
                    scored.append((idx, score))
                scored.sort(key=lambda x: x[1], reverse=True)
                top_n = req.top_n or len(scored)
                results = [
                    EndpointRerankResult(
                        index=idx,
                        relevance_score=sc,
                        document={"text": req.documents[idx]} if req.return_documents else None,
                    )
                    for idx, sc in scored[:top_n]
                ]
                return EndpointRerankResponse(model=ep.model_name, results=results)
            raw = await self._invoke_remote_json(
                ep,
                "/rerank",
                {
                    "query": req.query,
                    "documents": req.documents,
                    "top_n": req.top_n,
                    "return_documents": req.return_documents,
                },
            )
            return await self._validate_remote_response(ep, EndpointRerankResponse, raw)

    async def invoke_chat(
        self, endpoint_id: str, req: EndpointChatRequest
    ) -> EndpointChatResponse:
        async with self._acquire_invoke_lease(
            endpoint_id, expected_cap="llm", wait=req.wait
        ) as ep:
            provider = await self._provider_for_endpoint(ep)
            if provider.capabilities().name == "mock":
                last_user = next(
                    (m.content for m in reversed(req.messages) if m.role == "user"),
                    req.messages[-1].content,
                )
                reply = f"[mock {ep.model_name}] Received: {last_user[:160]}"
                return EndpointChatResponse(
                    id=f"chatcmpl-{uuid.uuid4().hex[:12]}",
                    created=int(time.time()),
                    model=ep.model_name,
                    choices=[
                        EndpointChatChoice(
                            index=0,
                            message=ChatMessage(role="assistant", content=reply),
                            finish_reason="stop",
                        )
                    ],
                    usage={
                        "prompt_tokens": len(last_user.split()),
                        "completion_tokens": len(reply.split()),
                        "total_tokens": len(last_user.split()) + len(reply.split()),
                    },
                )
            raw = await self._invoke_remote_json(
                ep,
                "/chat/completions",
                {
                    "messages": [m.model_dump() for m in req.messages],
                    "max_tokens": req.max_tokens,
                    "temperature": req.temperature,
                },
            )
            return await self._validate_remote_response(ep, EndpointChatResponse, raw)

    async def reap_stale_endpoints(
        self, *, now: int | None = None, include_warming: bool = False
    ) -> int:
        """Accrue idle warm CU, stop stale/over-budget endpoints, and retry failed cleanup."""
        scan_ts = now if now is not None else now_ms()
        stale = await self.storage.find_stale_endpoints(now=scan_ts)
        needing_cleanup = await self.storage.find_endpoints_needing_cleanup(
            include_warming=True
        )
        warm_eps = await self.storage.list_warm_endpoints()
        seen: set[str] = set()
        reaped = 0
        for cand in [*stale, *needing_cleanup, *warm_eps]:
            if cand.id in seen:
                continue
            seen.add(cand.id)
            # If a live wake is actively holding this endpoint's lock, do not block the reaper.
            if cand.state == "warming" and not include_warming and self._lock_for(cand.id).locked():
                continue
            try:
                async with self._lock_for(cand.id):
                    ep = await self.storage.get_endpoint(cand.id)
                    if ep is None:
                        continue
                    # Never accrue CU or mutate cross-mode endpoints during reap (R-05 P1-B)
                    if ep.provider_mode != self._current_provider_mode():
                        continue
                    # Re-read wall clock AFTER acquiring per-endpoint lock (P1-12)
                    ep_ts = now if now is not None else now_ms()
                    should_sleep = False
                    if ep.state in ("warm", "draining"):
                        rate = _rate_for_accelerator(ep.accelerator)
                        exhausted, _used, _cap = await self.storage.atomic_accrue_idle_warm_cu(
                            ep.id, rate_per_hr=rate, now_ts=ep_ts
                        )
                        max_sess_expired = (
                            ep.warmed_at is not None
                            and ep.warmed_at + ep.max_session_seconds * 1000 < ep_ts
                        )
                        idle_expired = (
                            ep.last_invoked_at is not None
                            and ep.last_invoked_at + ep.idle_ttl_seconds * 1000 < ep_ts
                        )
                        kill_switch_hit = (
                            self.settings.gpu_kill_switch
                            and ep.accelerator.upper() != "CPU"
                        )
                        if self._inflight.get(cand.id, 0) > 0:
                            # Stop admitting new requests once max_session/budget/kill-switch hits
                            if (
                                exhausted or max_sess_expired or kill_switch_hit
                            ) and ep.state == "warm":
                                draining_ep = await self.storage.update_endpoint_state(
                                    ep.id, state="draining"
                                )
                                self._emit_state_change(draining_ep)
                                self._schedule_drain_sleep(
                                    ep.id,
                                    expected_epoch=ep.lease_epoch,
                                    expected_rt_id=ep.provider_runtime_id,
                                )
                            elif ep.state == "draining":
                                # Guarantee even manually-initiated draining always has a bounded
                                # force-stop owner (R-09 P1-A, G-07).
                                self._schedule_drain_sleep(
                                    ep.id,
                                    expected_epoch=ep.lease_epoch,
                                    expected_rt_id=ep.provider_runtime_id,
                                )
                            continue
                        should_sleep = (
                            ep.state == "draining"
                            or exhausted
                            or max_sess_expired
                            or idle_expired
                            or kill_switch_hit
                        )
                    elif ep.state in ("warming", "stopping", "error") and (
                        ep.provider_runtime_id or ep.session_name
                    ):
                        # Holding _lock_for(cand.id) guarantees no active wake is in progress,
                        # so any 'warming' row seen here is orphaned and must be reaped.
                        if self._inflight.get(cand.id, 0) > 0:
                            continue
                        should_sleep = True
                    if should_sleep:
                        await self._sleep_unlocked(ep, now_ts=ep_ts)
                        reaped += 1
            except EndpointError as exc:
                logger.warning("Reap/cleanup deferred for endpoint %s: %s", cand.id, exc.message)
        return reaped

"""Google Colab Provider wrapping google-colab-cli 0.8.1."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import secrets
import shutil
from pathlib import Path

from cryptography.exceptions import InvalidTag

from gpu_boats.providers._exec import run_sanitized_subprocess
from gpu_boats.providers._ssh_transport import (
    enforce_local_file_max_bytes,
    parse_remote_byte_size,
)
from gpu_boats.providers.base import (
    ExecResult,
    PreCreateValidationError,
    ProviderCapabilities,
    RemoteSession,
    UsageInfo,
    WhoamiInfo,
)
from gpu_boats.providers.parsers import (
    lookup_endpoint_in_sessions_json,
    parse_sessions,
    parse_usage,
    parse_whoami,
)
from gpu_boats.security import CredentialVault, LogSanitizer

_SAFE_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")
_SAFE_SESSION_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")
_SAFE_REMOTE_SEG_RE = re.compile(r"^[A-Za-z0-9._@+-]{1,255}$")
_COLAB_ALLOWED_ACCELERATORS = frozenset(
    {"CPU", "T4", "L4", "G4", "A100", "H100", "V5E1", "V6E1"}
)
_BLOCKED_EXEC_ENV_KEYS = frozenset(
    {
        "GPUBOATS_WORKDIR",
        "PYTHONSAFEPATH",
        "PYTHONPATH",
        "PYTHONSTARTUP",
        "PYTHONHOME",
        "PYTHONUSERBASE",
        "PYTHONINSPECT",
    }
)


def _validate_colab_remote_path(remote_path: str) -> str:
    cleaned = remote_path.strip()
    if not cleaned or "\x00" in cleaned or cleaned.startswith("-"):
        raise ValueError(f"Invalid Colab remote path: {remote_path!r}")
    is_abs = cleaned.startswith("/")
    rel = cleaned.lstrip("/")
    parts = [p for p in rel.split("/") if p]
    if not parts or any(p in {".", ".."} for p in parts):
        raise ValueError(f"Invalid Colab remote path: {remote_path!r}")
    if any(not _SAFE_REMOTE_SEG_RE.match(p) or p.startswith("-") for p in parts):
        raise ValueError(f"Unsafe characters in Colab remote path: {remote_path!r}")
    return f"/{'/'.join(parts)}" if is_abs else "/".join(parts)


def _write_ephemeral_colab_script(run_root: Path, prefix: str, source: str) -> Path:
    run_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(run_root, 0o700)
    tmp_path = run_root / f"{prefix}-{secrets.token_hex(8)}.py"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(tmp_path, flags, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(source)
    except Exception:
        _wipe_colab_wrapper(tmp_path)
        raise
    return tmp_path


def _write_colab_env_wrapper(
    run_root: Path, local_script: Path, clean_env: dict[str, str]
) -> Path:
    orig_src = local_script.read_text(encoding="utf-8")
    env_json = json.dumps(clean_env, ensure_ascii=False)
    wrapper_src = (
        "import json as _gb_json, os as _gb_os\n"
        f"_gb_os.environ.update(_gb_json.loads({env_json!r}))\n"
        "del _gb_json, _gb_os\n"
        f"_gb_src = {orig_src!r}\n"
        f"exec(compile(_gb_src, {local_script.name!r}, 'exec'), "
        f"{{'__name__': '__main__', '__file__': {local_script.name!r}}})\n"
    )
    return _write_ephemeral_colab_script(run_root, "colab-exec", wrapper_src)


def _write_colab_stat_probe(run_root: Path, remote_path: str) -> Path:
    probe_src = (
        "import os, sys\n"
        f"_p = {remote_path!r}\n"
        "if not os.path.isfile(_p):\n"
        "    sys.exit(2)\n"
        "print(os.path.getsize(_p), flush=True)\n"
    )
    return _write_ephemeral_colab_script(run_root, "colab-stat", probe_src)


def _wipe_colab_wrapper(tmp_wrapper: Path) -> None:
    if not tmp_wrapper.exists():
        return
    with contextlib.suppress(OSError):
        size = tmp_wrapper.stat().st_size
        if size > 0:
            with tmp_wrapper.open("r+b") as fp:
                fp.write(b"\x00" * size)
                fp.flush()
    with contextlib.suppress(OSError):
        tmp_wrapper.unlink(missing_ok=True)


class ColabProviderError(RuntimeError):
    """Raised on non-zero or unparseable google-colab-cli invocations."""


class ColabProvider:
    """Adapter for official google-colab-cli 0.8.1 with isolated encrypted credentials."""

    def __init__(
        self,
        vault: CredentialVault,
        log_dir: Path,
        colab_bin: str = "colab",
    ) -> None:
        self.vault = vault
        self.log_dir = log_dir
        self.colab_bin = colab_bin

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            name="colab",
            supports_endpoints=True,
            supports_persistent_background_process=True,
            billing_unit="CU",
            execution_model="runtime",
        )

    async def _run_cli(
        self,
        account_id: str,
        args: list[str],
        *,
        job_id: str | None = None,
        cmd_timeout: float = 120.0,
        cancel_event: asyncio.Event | None = None,
        extra_secrets: list[str] | None = None,
    ) -> ExecResult:
        exe = shutil.which(self.colab_bin) or self.colab_bin
        self.log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(self.log_dir, 0o700)
        sanitizer = LogSanitizer(extra_secrets or None)

        async with self.vault.isolated_env(account_id) as (_run_dir, env):
            return await run_sanitized_subprocess(
                [exe, "--auth", "oauth2", *args],
                sanitizer=sanitizer,
                log_dir=self.log_dir,
                job_id=job_id,
                timeout_seconds=max(1, int(cmd_timeout)),
                cancel_event=cancel_event,
                env=env,
            )

    async def whoami(self, account_id: str) -> WhoamiInfo:
        res = await self._run_cli(account_id, ["whoami"], cmd_timeout=30.0)
        if res.returncode != 0:
            raise ColabProviderError(f"colab whoami failed ({res.returncode}): {res.stderr}")
        return parse_whoami(res.stdout)

    async def get_usage(self, account_id: str) -> UsageInfo:
        res = await self._run_cli(account_id, ["usage"], cmd_timeout=30.0)
        if res.returncode != 0:
            raise ColabProviderError(f"colab usage failed ({res.returncode}): {res.stderr}")
        return parse_usage(res.stdout)

    async def list_sessions(self, account_id: str) -> list[RemoteSession]:
        res = await self._run_cli(account_id, ["sessions"], cmd_timeout=30.0)
        if res.returncode != 0:
            raise ColabProviderError(f"colab sessions failed ({res.returncode}): {res.stderr}")
        return parse_sessions(res.stdout)

    async def create_runtime(
        self,
        account_id: str,
        session_name: str,
        accelerator: str,
        *,
        job_id: str,
        cancel_event: asyncio.Event | None = None,
    ) -> str:
        # Pre-create validation/cancellation happens strictly before invoking `colab new`,
        # so zero remote runtime can exist (P1-7); mid-create failure stays fail-closed.
        if cancel_event is not None and cancel_event.is_set():
            raise PreCreateValidationError("Cancelled before Colab runtime creation")
        if not _SAFE_SESSION_NAME_RE.match(session_name):
            raise PreCreateValidationError(f"Invalid Colab session name: {session_name!r}")
        acc = accelerator.upper()
        if acc not in _COLAB_ALLOWED_ACCELERATORS:
            raise PreCreateValidationError(f"Unsupported Colab accelerator: {accelerator}")

        args = ["new", "--session", session_name]
        if acc in ("T4", "L4", "G4", "A100", "H100"):
            args.extend(["--gpu", acc])
        elif acc in ("V5E1", "V6E1"):
            args.extend(["--tpu", acc])

        try:
            res = await self._run_cli(
                account_id, args, job_id=job_id, cmd_timeout=180.0, cancel_event=cancel_event
            )
        except (FileNotFoundError, PermissionError, InvalidTag) as exc:
            raise PreCreateValidationError(
                f"Colab CLI or vault unavailable before runtime creation: {exc}"
            ) from exc
        if res.cancelled:
            raise ColabProviderError("create_runtime cancelled")
        if res.returncode != 0:
            raise ColabProviderError(f"colab new failed ({res.returncode}): {res.stderr}")

        endpoint = lookup_endpoint_in_sessions_json(
            self.vault.account_sessions_file(account_id), session_name
        )
        if endpoint is not None:
            return endpoint
        # Fallback: query `colab sessions` to match local_name
        for sess in await self.list_sessions(account_id):
            if sess.local_name == session_name:
                return sess.endpoint_id
        raise ColabProviderError(
            f"Runtime created for {session_name} but remote Colab endpoint not found"
        )

    async def upload(
        self,
        account_id: str,
        session_name: str,
        local_path: Path,
        remote_path: str,
        *,
        job_id: str,
    ) -> ExecResult:
        safe_remote = _validate_colab_remote_path(remote_path)
        return await self._run_cli(
            account_id,
            ["upload", "--session", session_name, str(local_path), safe_remote],
            job_id=job_id,
            cmd_timeout=120.0,
        )

    async def execute_script(
        self,
        account_id: str,
        session_name: str,
        local_script: Path,
        *,
        job_id: str,
        env_vars: dict[str, str] | None = None,
        timeout_seconds: int = 300,
        cancel_event: asyncio.Event | None = None,
    ) -> ExecResult:
        clean_env: dict[str, str] = {}
        secret_vals: list[str] = []
        for k, v in (env_vars or {}).items():
            if not _SAFE_ENV_KEY_RE.match(k):
                raise ValueError(f"Unsafe environment variable key for Colab: {k!r}")
            if k in _BLOCKED_EXEC_ENV_KEYS:
                continue
            clean_env[k] = v
            if len(v) >= 6:
                secret_vals.append(v)

        # Avoid passing secret values via `--env K=V` in argv (/proc/<pid>/cmdline exposure,
        # Pi P1-5): inject env_vars inside an ephemeral 0600 tmpfs wrapper script wiped on exit.
        tmp_wrapper: Path | None = None
        exec_file = local_script
        try:
            if clean_env:
                tmp_wrapper = await asyncio.to_thread(
                    _write_colab_env_wrapper, self.vault.run_root, local_script, clean_env
                )
                exec_file = tmp_wrapper

            args = [
                "exec",
                "--session",
                session_name,
                "--file",
                str(exec_file),
                "--timeout",
                str(float(timeout_seconds)),
            ]
            return await self._run_cli(
                account_id,
                args,
                job_id=job_id,
                cmd_timeout=float(timeout_seconds + 30),
                cancel_event=cancel_event,
                extra_secrets=secret_vals,
            )
        finally:
            if tmp_wrapper is not None:
                await asyncio.to_thread(_wipe_colab_wrapper, tmp_wrapper)

    async def download(
        self,
        account_id: str,
        session_name: str,
        remote_path: str,
        local_path: Path,
        *,
        job_id: str,
        max_bytes: int | None = None,
    ) -> ExecResult:
        safe_remote = _validate_colab_remote_path(remote_path)
        if max_bytes is not None:
            if max_bytes < 0:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=f"ARTIFACT_TOO_LARGE: invalid negative max_bytes={max_bytes}",
                )
            probe_path: Path | None = None
            try:
                probe_path = await asyncio.to_thread(
                    _write_colab_stat_probe, self.vault.run_root, safe_remote
                )
                sz_res = await self._run_cli(
                    account_id,
                    [
                        "exec",
                        "--session",
                        session_name,
                        "--file",
                        str(probe_path),
                        "--timeout",
                        "30.0",
                    ],
                    job_id=job_id,
                    cmd_timeout=45.0,
                )
            finally:
                if probe_path is not None:
                    await asyncio.to_thread(_wipe_colab_wrapper, probe_path)
            if sz_res.returncode != 0:
                return ExecResult(
                    returncode=sz_res.returncode,
                    stdout="",
                    stderr=(
                        "ARTIFACT_SIZE_CHECK_FAILED: unable to verify remote Colab file size "
                        f"before download: {sz_res.stderr[:240]}"
                    ),
                )
            remote_size = parse_remote_byte_size(sz_res.stdout)
            if remote_size is None:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        "ARTIFACT_SIZE_CHECK_FAILED: unparseable remote Colab file size "
                        "before download"
                    ),
                )
            if remote_size > max_bytes:
                return ExecResult(
                    returncode=1,
                    stdout="",
                    stderr=(
                        f"ARTIFACT_TOO_LARGE: remote file ({remote_size} bytes) "
                        f"exceeds max_bytes={max_bytes}"
                    ),
                )

        local_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        res = await self._run_cli(
            account_id,
            ["download", "--session", session_name, safe_remote, str(local_path)],
            job_id=job_id,
            cmd_timeout=120.0,
        )
        oversized = await asyncio.to_thread(enforce_local_file_max_bytes, local_path, max_bytes)
        if oversized is not None:
            return ExecResult(
                returncode=1,
                stdout="",
                stderr=(
                    f"ARTIFACT_TOO_LARGE: downloaded file ({oversized} bytes) "
                    f"exceeds max_bytes={max_bytes}"
                ),
            )
        return res

    async def stop_runtime(
        self,
        account_id: str,
        session_or_endpoint: str,
        *,
        job_id: str | None = None,
    ) -> ExecResult:
        return await self._run_cli(
            account_id,
            ["stop", "--session", session_or_endpoint],
            job_id=job_id,
            cmd_timeout=60.0,
        )

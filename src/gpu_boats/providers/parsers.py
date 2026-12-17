"""Golden-tested output parsers for google-colab-cli 0.8.1."""

from __future__ import annotations

import json
import re
from pathlib import Path

from gpu_boats.providers.base import RemoteSession, UsageInfo, WhoamiInfo

_BALANCE_RE = re.compile(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)\s*compute units", re.IGNORECASE)
_RATE_RE = re.compile(r"Usage rate:\s*([0-9]+(?:\.[0-9]+)?)/hr", re.IGNORECASE)
_ACTIVE_RE = re.compile(r"Active assignments:\s*(\d+)", re.IGNORECASE)

_ENDPOINT_ID_PATTERN = r"[a-zA-Z0-9][a-zA-Z0-9_-]*-[a-zA-Z0-9-]+"
_ENDPOINT_ID_RE = re.compile(rf"^{_ENDPOINT_ID_PATTERN}$")
_SESSION_LINE_RE = re.compile(
    rf"^\[([^\]]+)\]\s+({_ENDPOINT_ID_PATTERN})\s*\|\s*"
    r"Hardware:\s*([^|]+?)\s*\|\s*Shape:\s*([^|]+?)(?:\s*\||$)"
)

_EMAIL_RE = re.compile(r"^Email:\s*(\S+)", re.MULTILINE)
_EXPIRES_RE = re.compile(r"^Expires in:\s*(.+)$", re.MULTILINE)
_AUTH_PROVIDER_RE = re.compile(r"^Auth provider:\s*(\S+)", re.MULTILINE)


class ParseError(ValueError):
    """Raised when google-colab-cli output deviates from expected 0.8.1 contract."""


def parse_usage(stdout: str) -> UsageInfo:
    m_bal = _BALANCE_RE.search(stdout)
    m_rate = _RATE_RE.search(stdout)
    m_act = _ACTIVE_RE.search(stdout)
    if not (m_bal and m_rate and m_act):
        raise ParseError(f"Unable to parse `colab usage` output: {stdout[:200]!r}")
    return UsageInfo(
        cu_balance=float(m_bal.group(1)),
        usage_rate_per_hr=float(m_rate.group(1)),
        active_assignments=int(m_act.group(1)),
        raw=stdout,
    )


def parse_sessions(stdout: str) -> list[RemoteSession]:
    sessions: list[RemoteSession] = []
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("[colab]"):
            continue
        m = _SESSION_LINE_RE.match(line)
        if not m:
            raise ParseError(f"Unrecognized `colab sessions` line: {line[:120]!r}")
        name_raw = m.group(1).strip()
        local_name = None if name_raw == "?" else name_raw
        sessions.append(
            RemoteSession(
                local_name=local_name,
                endpoint_id=m.group(2).strip(),
                hardware=m.group(3).strip(),
                shape=m.group(4).strip(),
            )
        )
    return sessions


def parse_whoami(stdout: str) -> WhoamiInfo:
    m_prov = _AUTH_PROVIDER_RE.search(stdout)
    m_email = _EMAIL_RE.search(stdout)
    m_exp = _EXPIRES_RE.search(stdout)
    if not m_email:
        raise ParseError(f"Unable to parse `colab whoami` output: {stdout[:200]!r}")
    return WhoamiInfo(
        provider=m_prov.group(1).strip() if m_prov else "oauth2",
        email=m_email.group(1).strip(),
        expires_in=m_exp.group(1).strip() if m_exp else None,
        raw=stdout,
    )


def lookup_endpoint_in_sessions_json(sessions_json_path: Path, session_name: str) -> str | None:
    """Read google-colab-cli 0.8.1 sessions.json and extract the remote endpoint ID."""
    if not sessions_json_path.exists():
        return None
    try:
        data = json.loads(sessions_json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    entry = data.get(session_name)
    if not isinstance(entry, dict):
        return None
    for key in ("endpoint", "endpoint_id", "runtime_endpoint"):
        val = entry.get(key)
        if isinstance(val, str):
            stripped = val.strip()
            if _ENDPOINT_ID_RE.match(stripped):
                return stripped
    return None

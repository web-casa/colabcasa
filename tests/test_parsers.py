"""Golden fixture tests for google-colab-cli 0.8.1 output parsers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpu_boats.providers.parsers import (
    ParseError,
    lookup_endpoint_in_sessions_json,
    parse_sessions,
    parse_usage,
    parse_whoami,
)

FIXTURES = Path(__file__).parent / "fixtures" / "colab_0_8_1"


def _extract_stdout(raw: str) -> str:
    if "---STDOUT---" in raw:
        part = raw.split("---STDOUT---\n", 1)[1]
        return part.split("---STDERR---", 1)[0]
    return raw


def test_parse_usage_golden() -> None:
    stdout = _extract_stdout((FIXTURES / "usage.txt").read_text(encoding="utf-8"))
    info = parse_usage(stdout)
    assert info.cu_balance == pytest.approx(2540.23)
    assert info.usage_rate_per_hr == pytest.approx(0.0)
    assert info.active_assignments == 0


def test_parse_usage_invalid() -> None:
    with pytest.raises(ParseError):
        parse_usage("unexpected output")


def test_parse_sessions_empty_and_active_golden() -> None:
    empty_out = _extract_stdout((FIXTURES / "sessions.txt").read_text(encoding="utf-8"))
    assert parse_sessions(empty_out) == []

    active_out = (FIXTURES / "sessions_active.txt").read_text(encoding="utf-8")
    sessions = parse_sessions(active_out)
    assert len(sessions) == 1
    assert sessions[0].local_name is None
    assert sessions[0].endpoint_id == "m-s-ass1a3-25ibnpif2rjfv"
    assert sessions[0].hardware == "CPU"
    assert sessions[0].shape == "Standard"


def test_parse_sessions_fail_closed_on_unrecognized_line() -> None:
    with pytest.raises(ParseError):
        parse_sessions("MALFORMED_SESSION_OUTPUT_LINE\n")


def test_parse_named_session() -> None:
    out = (
        "[casa-abcdef0123456789] m-s-abc-12345 "
        "| Hardware: T4 | Shape: Standard | Variant: DEFAULT\n"
    )
    sessions = parse_sessions(out)
    assert len(sessions) == 1
    assert sessions[0].local_name == "casa-abcdef0123456789"
    assert sessions[0].endpoint_id == "m-s-abc-12345"
    assert sessions[0].hardware == "T4"


def test_parse_whoami_golden() -> None:
    stdout = _extract_stdout((FIXTURES / "whoami.txt").read_text(encoding="utf-8"))
    info = parse_whoami(stdout)
    assert info.provider == "oauth2"
    assert info.email == "user@example.com"
    assert info.expires_in == "59m"


def test_lookup_endpoint_in_sessions_json(tmp_path: Path) -> None:
    p = tmp_path / "sessions.json"
    p.write_text(
        json.dumps(
            {
                "casa-123": {"endpoint": "m-s-xyz-999", "name": "casa-123"},
                "ep-t4": {
                    "endpoint": "gpu-t4-s-usc1b1-130bdgsxap3xe",
                    "name": "ep-t4",
                },
                "ep-tpu": {
                    "endpoint": "tpu-v5e1-s-usc1a1-abcdef123",
                    "name": "ep-tpu",
                },
                "ep-bad": {"endpoint": "not an endpoint", "name": "ep-bad"},
            }
        ),
        encoding="utf-8",
    )
    assert lookup_endpoint_in_sessions_json(p, "casa-123") == "m-s-xyz-999"
    assert lookup_endpoint_in_sessions_json(p, "ep-t4") == "gpu-t4-s-usc1b1-130bdgsxap3xe"
    assert lookup_endpoint_in_sessions_json(p, "ep-tpu") == "tpu-v5e1-s-usc1a1-abcdef123"
    assert lookup_endpoint_in_sessions_json(p, "ep-bad") is None
    assert lookup_endpoint_in_sessions_json(p, "missing") is None


def test_parse_gpu_and_tpu_endpoint_sessions() -> None:
    out = (
        "[ep-494c88943a75-74da1565] gpu-t4-s-usc1b1-130bdgsxap3xe "
        "| Hardware: T4 | Shape: Standard | Variant: GPU\n"
        "[?] tpu-v5e1-s-usc1a1-abcdef123 "
        "| Hardware: V5E1 | Shape: Standard | Variant: TPU\n"
    )
    sessions = parse_sessions(out)
    assert len(sessions) == 2
    assert sessions[0].local_name == "ep-494c88943a75-74da1565"
    assert sessions[0].endpoint_id == "gpu-t4-s-usc1b1-130bdgsxap3xe"
    assert sessions[0].hardware == "T4"
    assert sessions[0].shape == "Standard"
    assert sessions[1].local_name is None
    assert sessions[1].endpoint_id == "tpu-v5e1-s-usc1a1-abcdef123"
    assert sessions[1].hardware == "V5E1"
    assert sessions[1].shape == "Standard"

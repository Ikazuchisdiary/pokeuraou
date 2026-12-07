"""Small dev-ops tools: the priors fetch's curl fallback, the port staleness check, and
the skip audit's environment classes."""

from __future__ import annotations

import os
import subprocess
import sys
import time
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import ci_skip_audit  # noqa: E402
import fetch_priors  # noqa: E402

from pokeuraou import engine_client  # noqa: E402

# ------------------------------------------------------------------ fetch_priors


def test_priors_fetch_falls_back_to_curl_on_cert_failure(monkeypatch) -> None:
    def refuse(*_a, **_k):
        raise urllib.error.URLError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate has expired")

    calls: list[list[str]] = []

    def fake_run(cmd, **_k):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=b"payload", stderr=b"")

    monkeypatch.setattr(fetch_priors.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(fetch_priors.shutil, "which", lambda _name: "curl")
    monkeypatch.setattr(fetch_priors.subprocess, "run", fake_run)

    assert fetch_priors.download("https://example.invalid/x.json.gz") == b"payload"
    (cmd,) = calls
    assert "-fsSL" in cmd and "-A" in cmd
    assert cmd[-1] == "https://example.invalid/x.json.gz"
    assert "-k" not in cmd and "--insecure" not in cmd


def test_priors_fetch_propagates_other_errors(monkeypatch) -> None:
    def refuse(*_a, **_k):
        raise urllib.error.URLError("Name or service not known")

    def no_run(*_a, **_k):
        raise AssertionError("curl must not run for a non-TLS error")

    monkeypatch.setattr(fetch_priors.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(fetch_priors.subprocess, "run", no_run)
    with pytest.raises(urllib.error.URLError):
        fetch_priors.download("https://example.invalid/x.json.gz")


# ----------------------------------------------------- engine_client staleness check


@pytest.mark.parametrize(
    "relative",
    [
        "src/infer.cu",
        "build.rs",
        "Cargo.lock",
        "Cargo.toml",
        "src/lib_part.rs",
        "src/deepen/step.rs",
        "src/smnode/tree.rs",
    ],
)
def test_sources_newer_than_binary(tmp_path: Path, monkeypatch, relative: str) -> None:
    rust = tmp_path / "rust"
    (rust / "src").mkdir(parents=True)
    binary = rust / "target" / "release" / "pokeuraou-engine"
    binary.parent.mkdir(parents=True)
    for name in (
        "src/main.rs",
        "src/infer.cu",
        "src/lib_part.rs",
        "src/deepen/step.rs",
        "src/smnode/tree.rs",
        "build.rs",
        "Cargo.toml",
        "Cargo.lock",
    ):
        target = rust / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"x\n")
    binary.write_bytes(b"bin")
    old = time.time() - 100
    for p in [*rust.rglob("*")]:
        if p.is_file():
            os.utime(p, (old, old))
    os.utime(binary, (old + 10, old + 10))

    monkeypatch.delenv(engine_client.ENV_BINARY, raising=False)
    monkeypatch.delenv(engine_client.ENV_BINARY_LEGACY, raising=False)
    monkeypatch.setattr(engine_client, "repo_root", lambda: tmp_path)
    monkeypatch.setattr(engine_client, "binary_path", lambda: binary)
    assert engine_client.sources_newer_than_binary() == []

    touched = rust / relative
    os.utime(touched, (old + 20, old + 20))
    rust_src = rust / "src"
    expected = (
        touched.relative_to(rust_src).as_posix()
        if touched.is_relative_to(rust_src)
        else touched.name
    )
    assert engine_client.sources_newer_than_binary() == [expected]


# ------------------------------------------------------------------ skip audit


@pytest.mark.parametrize(
    ("reason", "name", "environment"),
    [
        ("needs node and the built sim-bridge, as the oracle tests do", "oracle", True),
        ("node is not on the path", "node", True),
        ("no node on PATH", "node", True),
        ("no git on PATH", "git", True),
        ("no git on PATH, so there is no list of tracked files to check", "git", True),
        ("numpy has no OpenBLAS this test can ask", "openblas", False),
        ("one core: OpenBLAS takes one thread anyway", "openblas", False),
    ],
)
def test_skip_audit_classifies(reason: str, name: str, environment: bool) -> None:
    cls = ci_skip_audit.classify(reason)
    assert cls is not None, reason
    assert cls.name == name
    assert cls.environment is environment


def test_skip_audit_git_and_node_probe() -> None:
    by_name = {c.name: c for c in ci_skip_audit.CLASSES}
    assert by_name["git"].probe is not None and by_name["node"].probe is not None
    assert isinstance(by_name["git"].probe(), bool)

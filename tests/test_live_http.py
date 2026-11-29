"""IKA-479: the analysis view's ``/api/*`` (external capture tools) is closed unless asked for,
and then answers only a request that carries the start-up token and the declared content type.

The positive control is the version before the fix (5600bea): ``/api/*`` answered any request,
with ``Access-Control-Allow-Origin: *``, a text/plain body read as JSON, and no token."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

import pytest

from pokeuraou import liveview

TOKEN = "test-token-123"


def _request(
    server: liveview.LiveServer,
    method: str,
    path: str,
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        server.url.rstrip("/") + path, data=body, method=method, headers=headers or {}
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as got:
            return got.status, dict(got.headers), got.read()
    except urllib.error.HTTPError as problem:
        return problem.code, dict(problem.headers), problem.read()


class _Calls:
    def __init__(self) -> None:
        self.seen: list[tuple[str, str, bytes]] = []

    def __call__(self, method: str, path: str, body: bytes) -> tuple[int, dict[str, Any]] | None:
        self.seen.append((method, path, body))
        if path.startswith("/api/boom"):
            raise RuntimeError("boom")
        if path.startswith("/api/bad"):
            raise ValueError("bad side")
        if path.startswith("/api/none"):
            return None
        return 200, {"ok": True, "method": method, "path": path}


@pytest.fixture
def calls() -> _Calls:
    return _Calls()


@pytest.fixture
def server(calls: _Calls) -> Iterator[liveview.LiveServer]:
    srv = liveview.LiveServer(
        "127.0.0.1", 0, on_http=calls, api_token=TOKEN,
        allow_origins=("http://localhost:5173",), binary_paths=("/api/capture/frame",),
        max_body=1024,
    ).start()
    try:
        yield srv
    finally:
        srv.close()


@pytest.fixture
def closed() -> Iterator[liveview.LiveServer]:
    """No ``on_http``: what `tools/analyze.py` builds without ``--live`` / ``--matches-dir``."""
    srv = liveview.LiveServer("127.0.0.1", 0).start()
    try:
        yield srv
    finally:
        srv.close()


def _json(token: str | None = TOKEN) -> dict[str, str]:
    out = {"Content-Type": "application/json"}
    if token is not None:
        out[liveview.TOKEN_HEADER] = token
    return out


def test_no_api_without_live(closed: liveview.LiveServer) -> None:
    for method, body in (("GET", None), ("POST", b"{}"), ("DELETE", None)):
        status, _, _ = _request(closed, method, "/api/matches", body, _json())
        assert status == 404, method


def test_api_refuses_a_request_without_the_token(server: liveview.LiveServer, calls: _Calls) -> None:
    for token in (None, "wrong"):
        for method, body in (("GET", None), ("POST", b"{}"), ("DELETE", None)):
            status, headers, _ = _request(server, method, "/api/matches/x", body, _json(token))
            assert status == 403, (method, token)
            assert "Access-Control-Allow-Origin" not in headers
    assert calls.seen == []


def test_api_refuses_a_simple_cross_site_post(server: liveview.LiveServer, calls: _Calls) -> None:
    """text/plain is what a page on any site can POST without a preflight."""
    status, _, _ = _request(
        server, "POST", "/api/videos/import", b'{"videoPath": "C:/x.mp4"}',
        {"Content-Type": "text/plain", liveview.TOKEN_HEADER: TOKEN},
    )
    assert status == 415
    assert calls.seen == []


def test_api_answers_the_token_and_json(server: liveview.LiveServer, calls: _Calls) -> None:
    status, headers, raw = _request(server, "POST", "/api/live?x=1", b'{"side": 0}', _json())
    assert status == 200
    assert json.loads(raw)["path"] == "/api/live?x=1"
    assert calls.seen == [("POST", "/api/live?x=1", b'{"side": 0}')]
    # No Origin header: no CORS header either.
    assert "Access-Control-Allow-Origin" not in headers
    status, _, _ = _request(server, "DELETE", "/api/matches/m1?y=2", None, _json())
    assert status == 200
    assert calls.seen[-1] == ("DELETE", "/api/matches/m1?y=2", b"")


def test_cors_only_for_named_origins(server: liveview.LiveServer) -> None:
    status, headers, _ = _request(
        server, "GET", "/api/matches", None, {**_json(), "Origin": "http://evil.example"}
    )
    assert status == 200
    assert "Access-Control-Allow-Origin" not in headers
    status, headers, _ = _request(
        server, "GET", "/api/matches", None, {**_json(), "Origin": "http://localhost:5173"}
    )
    assert headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    status, _, _ = _request(server, "OPTIONS", "/api/matches", None, {"Origin": "http://evil.example"})
    assert status == 403


def test_api_checks_body(server: liveview.LiveServer, calls: _Calls) -> None:
    assert _request(server, "POST", "/api/live", b"[1, 2]", _json())[0] == 400
    assert _request(server, "POST", "/api/live", b"{nope", _json())[0] == 400
    assert _request(server, "POST", "/api/live", b"{}" + b" " * 2000, _json())[0] == 413
    # A frame is binary: an image type is required, JSON is not.
    frame = {"Content-Type": "image/png", liveview.TOKEN_HEADER: TOKEN}
    assert _request(server, "POST", "/api/capture/frame", b"\x89PNG", frame)[0] == 200
    assert _request(server, "POST", "/api/capture/frame", b"\x89PNG", _json())[0] == 415
    assert calls.seen == [("POST", "/api/capture/frame", b"\x89PNG")]


def test_handler_errors_answer_json(server: liveview.LiveServer) -> None:
    status, _, raw = _request(server, "GET", "/api/bad", None, _json())
    assert status == 400 and "bad side" in json.loads(raw)["error"]
    status, _, raw = _request(server, "GET", "/api/boom", None, _json())
    assert status == 500 and "boom" in json.loads(raw)["error"]
    assert _request(server, "GET", "/api/none", None, _json())[0] == 404


def test_serve_keeps_analyze_match_queued_behind_analyze() -> None:
    """The loop that replaces an ``analyze`` with a newer one waiting behind it used to drop
    every other request it took off the queue (an ``analyze-match`` among them)."""
    import queue

    from pokeuraou import analysis

    service = object.__new__(analysis.Service)
    service.commands = queue.Queue()
    ran: list[tuple[str, Any]] = []
    service.publish_catalogue = lambda: None  # type: ignore[method-assign]
    service.analyze = lambda message: ran.append(("analyze", message["n"]))  # type: ignore[method-assign]

    def match(message: dict[str, Any]) -> None:
        ran.append(("match", message["decision"]))
        if message["decision"] == 1:
            service.commands.put({"cmd": "quit"})

    service.analyze_match_turn = match  # type: ignore[method-assign]
    for message in (
        {"cmd": "analyze", "n": 1},
        {"cmd": "analyze-match", "matchId": "m", "decision": 0},
        {"cmd": "analyze", "n": 2},
        {"cmd": "analyze-match", "matchId": "m", "decision": 1},
    ):
        service.commands.put(message)
    import threading

    loop = threading.Thread(target=service.serve, daemon=True)
    loop.start()
    loop.join(10)
    assert not loop.is_alive(), f"the loop waits for requests it dropped: {ran}"
    assert ran == [("analyze", 2), ("match", 0), ("match", 1)]


def _upgrade(server: liveview.LiveServer, origin: str | None) -> int:
    import socket

    host, port = server.address
    lines = [
        "GET /ws HTTP/1.1", f"Host: {host}:{port}", "Upgrade: websocket", "Connection: Upgrade",
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==", "Sec-WebSocket-Version: 13",
    ]
    if origin is not None:
        lines.append(f"Origin: {origin}")
    with socket.create_connection((host, port), timeout=10) as sock:
        crlf = "\r\n"
        sock.sendall((crlf.join(lines) + crlf + crlf).encode())
        head = sock.recv(64).decode("latin-1")
    return int(head.split()[1])


def test_the_socket_refuses_another_site(server: liveview.LiveServer) -> None:
    # Before the follow-up fix /ws took any origin: another site could send {"cmd": "quit"}.
    _, port = server.address
    assert _upgrade(server, "https://evil.example") == 403
    assert _upgrade(server, f"http://localhost:{port}") == 101
    assert _upgrade(server, f"http://127.0.0.1:{port}") == 101
    assert _upgrade(server, "http://localhost:5173") == 101
    assert _upgrade(server, None) == 101

"""The shared HTTP plumbing (`pokeuraou.http_server`) and the two servers built on it
(`liveview.LiveServer`, `rankedweb.RankedServer`), plus the `studio_api.StudioHost` surface.

The body, content-type and token checks run on a stand-in handler (headers + a body
stream); the servers are checked over a real socket for the one error envelope."""

from __future__ import annotations

import io
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest

from pokeuraou import http_server, liveview
from pokeuraou.http_server import HttpError, check_token, json_error, read_json_body
from pokeuraou.rankedentry import RankedError
from pokeuraou.rankedweb import RankedServer
from pokeuraou.studio_api import StudioHost, handle_studio_http


def _handler(body: bytes = b"", **headers: str) -> Any:  # noqa: ANN401 - a stand-in handler
    named = {k.replace("_", "-"): v for k, v in headers.items()}
    if "Content-Length" not in named:
        named["Content-Length"] = str(len(body))
    return SimpleNamespace(headers=named, rfile=io.BytesIO(body))


def _refused(fn: Any, *args: Any, **kwargs: Any) -> HttpError:  # noqa: ANN401
    with pytest.raises(HttpError) as caught:
        fn(*args, **kwargs)
    return caught.value


JSON = {"Content_Type": "application/json"}


# ------------------------------------------------------------------------------ read_json_body


def test_read_json_body_accepts_a_json_object() -> None:
    assert read_json_body(_handler(b'{"a": 1}', **JSON)) == {"a": 1}
    assert read_json_body(_handler(b'{"a": 1}', Content_Type="application/json; charset=utf-8")) == {"a": 1}
    assert read_json_body(_handler(b"", **JSON)) == {}


def test_read_json_body_refuses_another_content_type() -> None:
    for kind in ("text/plain", "", "application/jsonx", "multipart/form-data"):
        err = _refused(read_json_body, _handler(b"{}", Content_Type=kind))
        assert err.status == 415, kind
    # Without the check, the type is not looked at.
    assert read_json_body(_handler(b"{}", Content_Type="text/plain"), require_json_ct=False) == {}


def test_read_json_body_refuses_an_oversized_body_unread() -> None:
    handler = _handler(b"{}" + b" " * 100, **JSON)
    err = _refused(read_json_body, handler, max_body=50)
    assert err.status == 413
    assert handler.rfile.tell() == 0  # not read


def test_read_json_body_refuses_bad_json_and_bad_length() -> None:
    for body in (b"{nope", b"[1, 2]", b'"text"', b"\xff\xfe"):
        assert _refused(read_json_body, _handler(body, **JSON)).status == 400, body
    for length in ("abc", "-1", "1.5", "١"):
        assert _refused(read_json_body, _handler(b"{}", Content_Length=length, **JSON)).status == 400, length


def test_binary_types_are_prefixes() -> None:
    http_server.require_content_type(_handler(Content_Type="image/png"), http_server.BINARY_TYPES)
    http_server.require_content_type(_handler(Content_Type="application/octet-stream"),
                                     http_server.BINARY_TYPES)
    err = _refused(http_server.require_content_type, _handler(Content_Type="application/json"),
                   http_server.BINARY_TYPES)
    assert err.status == 415 and "image/*" in err.message


# ------------------------------------------------------------------------------ check_token


def test_check_token() -> None:
    check_token(_handler(), None)  # no token asked for: anything passes
    for headers in ({}, {http_server.TOKEN_HEADER: "wrong"}, {http_server.TOKEN_HEADER: ""},
                    {"Authorization": "Bearer wrong"}, {"Authorization": "Basic secret"}):
        err = _refused(check_token, SimpleNamespace(headers=headers), "secret")
        assert err.status == 403, headers
    check_token(SimpleNamespace(headers={http_server.TOKEN_HEADER: "secret"}), "secret")
    check_token(SimpleNamespace(headers={"Authorization": "Bearer secret"}), "secret")
    # The refusal's status can be chosen; an empty expected token refuses everything.
    assert _refused(check_token, SimpleNamespace(headers={}), "secret", status=401).status == 401
    assert _refused(check_token, SimpleNamespace(headers={http_server.TOKEN_HEADER: ""}), "").status == 403


def test_check_token_compares_in_constant_time(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[bytes, bytes]] = []

    def spy(a: bytes, b: bytes) -> bool:
        seen.append((a, b))
        return a == b

    monkeypatch.setattr(http_server.hmac, "compare_digest", spy)
    check_token(SimpleNamespace(headers={http_server.TOKEN_HEADER: "secret"}), "secret")
    assert seen == [(b"secret", b"secret")]


def test_json_error_envelope() -> None:
    assert json_error(404, "nope") == (404, {"ok": False, "error": "nope"})
    assert json_error(400, "bad", code="bad_side") == (400, {"ok": False, "error": "bad", "code": "bad_side"})
    assert HttpError(415, "x", code="ct").reply() == (415, {"ok": False, "error": "x", "code": "ct"})
    assert http_server.error_reply(ValueError("v")) == (400, {"ok": False, "error": "ValueError: v"})
    assert http_server.error_reply(RuntimeError("r"))[0] == 500


def test_router_refuses_a_route_twice() -> None:
    routes = http_server.Router()
    routes.add("GET", "/a", lambda: 1)
    assert routes.find("get", "/a") is not None and routes.find("POST", "/a") is None
    with pytest.raises(ValueError, match="twice"):
        routes.add("GET", "/a", lambda: 2)


def test_set_meta_escapes() -> None:
    page = b'<head><meta name="sprite-url" content="old"></head>'
    out = http_server.set_meta(page, "sprite-url", '"><script>x</script>')
    assert b"<script>" not in out and b"&quot;&gt;&lt;script&gt;" in out
    out = http_server.add_metas(page, {"game-url": "<x>"})
    assert b'<meta name="game-url" content="&lt;x&gt;">\n</head>' in out


# ------------------------------------------------------------------------------ the servers


def _request(base: str, method: str, path: str, body: bytes | None = None,
             headers: dict[str, str] | None = None) -> tuple[int, Any]:  # noqa: ANN401
    req = urllib.request.Request(base.rstrip("/") + path, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=10) as got:
            return got.status, json.loads(got.read())
    except urllib.error.HTTPError as problem:
        return problem.code, json.loads(problem.read())


class _App:
    """Just what `rankedweb.ranked_routes` calls on the routes used here."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.board = SimpleNamespace(job=lambda: {"state": "idle"})

    def meta(self) -> dict[str, Any]:
        return {"event": "stub"}

    def start(self) -> dict[str, Any]:
        raise RankedError("nothing loaded")

    def set_mine(self, text: str) -> dict[str, Any]:
        return {"mine": text}

    def match_store(self) -> None:
        return None


@pytest.fixture
def ranked() -> Iterator[RankedServer]:
    server = RankedServer(_App(), "127.0.0.1", 0).start()  # type: ignore[arg-type]
    try:
        yield server
    finally:
        server.close()


@pytest.fixture
def ranked_token() -> Iterator[RankedServer]:
    server = RankedServer(_App(), "127.0.0.1", 0, token="secret").start()  # type: ignore[arg-type]
    try:
        yield server
    finally:
        server.close()


def test_ranked_token_guards_posts(ranked_token: RankedServer) -> None:
    url = ranked_token.url
    body = json.dumps({"text": "x"}).encode()
    for token in (None, "wrong"):
        headers = {"Content-Type": "application/json"}
        if token is not None:
            headers[http_server.TOKEN_HEADER] = token
        status, payload = _request(url, "POST", "/api/mine", body, headers)
        assert status == 403 and payload["ok"] is False, token
        assert _request(url, "DELETE", "/api/matches/m1", None, headers)[0] == 403
    status, payload = _request(url, "POST", "/api/mine", body,
                               {"Content-Type": "application/json", http_server.TOKEN_HEADER: "secret"})
    assert (status, payload) == (200, {"mine": "x"})
    status, payload = _request(url, "POST", "/api/mine", body,
                               {"Content-Type": "application/json", "Authorization": "Bearer secret"})
    assert status == 200
    # GETs stay open (the page reads them).
    assert _request(url, "GET", "/api/meta") == (200, {"event": "stub"})


def test_ranked_without_token_is_open(ranked: RankedServer) -> None:
    body = json.dumps({"text": "y"}).encode()
    assert _request(ranked.url, "POST", "/api/mine", body, {"Content-Type": "application/json"}) == (
        200, {"mine": "y"})
    with pytest.raises(ValueError, match="empty"):
        RankedServer(_App(), "127.0.0.1", 0, token="")  # type: ignore[arg-type]


def test_ranked_errors_share_the_envelope(ranked: RankedServer) -> None:
    json_ct = {"Content-Type": "application/json"}
    cases = [
        ("POST", "/api/mine", b"{}", {"Content-Type": "text/plain"}, 415),
        ("POST", "/api/mine", b"[1]", json_ct, 400),
        ("POST", "/api/mine", b"{nope", json_ct, 400),
        ("POST", "/api/solve", b"{}", json_ct, 400),  # RankedError
        ("POST", "/api/nowhere", b"{}", json_ct, 404),
        ("GET", "/api/nowhere", None, {}, 404),
        ("GET", "/api/matches", None, {}, 404),  # no store
    ]
    for method, path, body, headers, want in cases:
        status, payload = _request(ranked.url, method, path, body, headers)
        assert status == want, (method, path)
        assert payload["ok"] is False and isinstance(payload["error"], str), (method, path)


def test_liveview_errors_share_the_envelope() -> None:
    def on_http(method: str, path: str, body: bytes) -> tuple[int, dict[str, Any]] | None:
        del method, body
        if path.startswith("/api/bad"):
            raise ValueError("bad")
        return None

    server = liveview.LiveServer("127.0.0.1", 0, on_http=on_http, api_token="tok").start()
    try:
        ok = {"Content-Type": "application/json", liveview.TOKEN_HEADER: "tok"}
        cases = [
            ("GET", "/api/none", None, {}, 403),
            ("GET", "/api/none", None, ok, 404),
            ("GET", "/api/bad", None, ok, 400),
            ("POST", "/api/none", b"{}", {**ok, "Content-Type": "text/plain"}, 415),
            ("POST", "/api/none", b"[1]", ok, 400),
        ]
        for method, path, body, headers, want in cases:
            status, payload = _request(server.url, method, path, body, headers)
            assert status == want, (method, path, headers)
            assert payload["ok"] is False and isinstance(payload["error"], str), (method, path)
        # The bearer form is read too.
        assert _request(server.url, "GET", "/api/none", None, {"Authorization": "Bearer tok"})[0] == 404
    finally:
        server.close()
    assert liveview.MAX_BODY == http_server.MAX_BODY and liveview.TOKEN_HEADER == http_server.TOKEN_HEADER


# ------------------------------------------------------------------------------ StudioHost


class _Host:
    """A `StudioHost` without an `analysis.Service`."""

    def __init__(self, reg: Any, tmp: Any) -> None:  # noqa: ANN401
        from pokeuraou.match_store import MatchStore

        self.reg = reg
        self.loc = None
        self.match_store = MatchStore(tmp / "matches")
        self.capture = SimpleNamespace(status=lambda: {"state": "idle"})
        self.video_importer = SimpleNamespace(list_jobs=lambda: [{"id": "j1"}])
        self.auto_seconds = 2.0
        self.latest_live_summary = {"matchId": "m", "turn": 3}


def test_studio_host_is_structural(reg: Any, tmp_path: Any) -> None:  # noqa: ANN401
    host = _Host(reg, tmp_path)
    assert isinstance(host, StudioHost)
    assert not isinstance(object(), StudioHost)
    status, payload = handle_studio_http(host, "GET", "/api/live/latest", b"")  # type: ignore[misc]
    assert status == 200 and payload["latest"] == {"matchId": "m", "turn": 3}
    assert payload["capture"] == {"state": "idle"}
    jobs = handle_studio_http(host, "GET", "/api/videos/jobs", b"")
    assert jobs == (200, {"ok": True, "jobs": [{"id": "j1"}]})
    assert handle_studio_http(host, "POST", "/api/videos/import", b"{}") == (
        400, {"ok": False, "error": "videoPath が必要です"})
    assert handle_studio_http(host, "GET", "/api/elsewhere", b"") is None


def test_analysis_service_is_a_studio_host(reg: Any, tmp_path: Any) -> None:  # noqa: ANN401
    from pokeuraou import analysis

    class _Server:
        def listener(self, kind: str, payload: Any) -> None:  # noqa: ANN401
            del kind, payload

        def status(self, frame: bytes) -> None:
            del frame

    analyzer = analysis.Analyzer(reg, None, "stub")
    service = analysis.Service(analyzer, _Server(), [], matches_dir=tmp_path / "matches", auto_seconds=0.5)
    assert isinstance(service, StudioHost)
    assert service.reg is reg and service.latest_live_summary is None
    status, payload = service.handle_http("GET", "/api/live/latest", b"")  # type: ignore[misc]
    assert status == 200 and payload["latest"] is None

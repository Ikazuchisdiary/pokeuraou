"""The HTTP plumbing shared by the local web servers (`liveview.LiveServer`,
`rankedweb.RankedServer`): reading a request body within a size limit, the content-type
check that keeps a cross-site page from posting without a preflight, the token check,
JSON / file answers, and the error envelope ``{"ok": False, "error": ...}``.

Everything here works on a `http.server.BaseHTTPRequestHandler`; a check that fails raises
`HttpError`, which the server's handler answers with `send_http_error`.
"""

from __future__ import annotations

import hmac
import html
import json
import re
from collections.abc import Callable, Mapping, Sequence
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

#: The largest POST body read (64 MB: a captured frame is a few MB; a long video is imported
#: from a file under ``data/`` instead). A longer one is refused with 413, unread.
MAX_BODY = 64 * 2**20

#: The header that carries a server's API token (IKA-479). A custom header also makes a
#: browser ask first (CORS preflight), so a page on another origin cannot send it unless
#: that origin is allowed. ``Authorization: Bearer <token>`` is read as well.
TOKEN_HEADER = "X-Pokeuraou-Token"

#: Accepted content types: an entry ending in "/" is a prefix (``image/`` = ``image/*``).
JSON_TYPES = ("application/json",)
BINARY_TYPES = ("image/", "video/", "application/octet-stream")

#: A route's answer: (status, JSON payload).
Reply = tuple[int, Any]


class HttpError(Exception):
    """A request refused with ``status`` and a message for the page (`json_error`)."""

    def __init__(self, status: int, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.status = int(status)
        self.message = message
        self.code = code

    def reply(self) -> tuple[int, dict[str, Any]]:
        return json_error(self.status, self.message, code=self.code)


def json_error(status: int, message: str, *, code: str | None = None) -> tuple[int, dict[str, Any]]:
    """The error envelope every server answers with: ``{"ok": False, "error": message}``,
    plus ``"code"`` when given."""
    payload: dict[str, Any] = {"ok": False, "error": message}
    if code is not None:
        payload["code"] = code
    return int(status), payload


def error_reply(exc: BaseException) -> tuple[int, dict[str, Any]]:
    """A route handler's exception as an answer: `HttpError` as itself, a ``ValueError`` /
    ``TypeError`` / ``KeyError`` (bad input) as 400, anything else as 500."""
    if isinstance(exc, HttpError):
        return exc.reply()
    status = 400 if isinstance(exc, (ValueError, TypeError, KeyError)) else 500
    return json_error(status, f"{type(exc).__name__}: {exc}")


def request_path(raw_path: str) -> str:
    """The request's path without its query."""
    return raw_path.split("?", 1)[0]


def media_type(handler: BaseHTTPRequestHandler) -> str:
    """The request's Content-Type without parameters, lower-cased ("" when absent)."""
    return (handler.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()


def _type_label(accepted: Sequence[str]) -> str:
    return "・".join(f"{kind}*" if kind.endswith("/") else kind for kind in accepted)


def require_content_type(handler: BaseHTTPRequestHandler, accepted: Sequence[str] = JSON_TYPES) -> None:
    """415 unless the request declares one of ``accepted`` (see `JSON_TYPES`). A page on
    another site can POST ``text/plain`` without a preflight, never ``application/json``."""
    kind = media_type(handler)
    if not any(kind.startswith(a) if a.endswith("/") else kind == a for a in accepted):
        raise HttpError(415, f"Content-Type は {_type_label(accepted)} にしてください")


def read_body(handler: BaseHTTPRequestHandler, *, max_body: int = MAX_BODY) -> bytes:
    """The request body: 400 when Content-Length is not a number, 413 (unread) past
    ``max_body``."""
    length = (handler.headers.get("Content-Length") or "0").strip()
    if not re.fullmatch(r"[0-9]+", length):
        raise HttpError(400, "Content-Length が数ではありません")
    size = int(length)
    if size > max_body:
        raise HttpError(413, f"本文が {max_body} バイトを超えています")
    return handler.rfile.read(size) if size > 0 else b""


def parse_json_object(raw: bytes) -> dict[str, Any]:
    """``raw`` as a JSON object (an empty body is ``{}``); 400 otherwise."""
    if not raw:
        return {}
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as problem:
        raise HttpError(400, f"JSON が読めません: {problem}") from None
    if not isinstance(parsed, dict):
        raise HttpError(400, "JSON のオブジェクトを送ってください")
    return parsed


def read_json_request(
    handler: BaseHTTPRequestHandler, *, max_body: int = MAX_BODY, require_json_ct: bool = True
) -> tuple[bytes, dict[str, Any]]:
    """The body as bytes and as a JSON object (415 / 400 / 413 as in `require_content_type`,
    `read_body` and `parse_json_object`)."""
    if require_json_ct:
        require_content_type(handler, JSON_TYPES)
    raw = read_body(handler, max_body=max_body)
    return raw, parse_json_object(raw)


def read_json_body(
    handler: BaseHTTPRequestHandler, *, max_body: int = MAX_BODY, require_json_ct: bool = True
) -> dict[str, Any]:
    """The body as a JSON object (`read_json_request`)."""
    return read_json_request(handler, max_body=max_body, require_json_ct=require_json_ct)[1]


def sent_token(handler: BaseHTTPRequestHandler, header: str = TOKEN_HEADER) -> str:
    """The token the request carries: ``header``, else ``Authorization: Bearer``."""
    sent = handler.headers.get(header)
    if sent:
        return sent
    auth = handler.headers.get("Authorization") or ""
    scheme, _, value = auth.partition(" ")
    return value.strip() if scheme.lower() == "bearer" else ""


def check_token(
    handler: BaseHTTPRequestHandler,
    expected_token: str | None,
    *,
    header: str = TOKEN_HEADER,
    status: int = 403,
) -> None:
    """Refuse (``status``) a request that does not carry ``expected_token``; no-op when it
    is None. Compared in constant time. 403 by default: the viewer (``matches.js``) asks
    for the token on a 403."""
    if expected_token is None:
        return
    sent = sent_token(handler, header)
    if not sent or not hmac.compare_digest(sent.encode("utf-8"), expected_token.encode("utf-8")):
        raise HttpError(status, f"{header} が合いません")


def send_bytes(
    handler: BaseHTTPRequestHandler,
    status: int,
    body: bytes,
    content_type: str,
    *,
    headers: Mapping[str, str] | None = None,
) -> None:
    """Answer ``body`` (not cached)."""
    handler.send_response(status)
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.send_header("Content-Type", content_type)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-store")
    handler.end_headers()
    handler.wfile.write(body)


def send_json(
    handler: BaseHTTPRequestHandler,
    status: int,
    payload: Any,  # noqa: ANN401 - any JSON value
    *,
    headers: Mapping[str, str] | None = None,
) -> None:
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    send_bytes(handler, status, raw, "application/json; charset=utf-8", headers=headers)


def send_http_error(
    handler: BaseHTTPRequestHandler, err: HttpError, *, headers: Mapping[str, str] | None = None
) -> None:
    """Answer ``err`` as JSON. The body may be unread, so the connection is not reused."""
    handler.close_connection = True
    send_json(handler, *err.reply(), headers=headers)


# ----------------------------------------------------------------------------- pages


def set_meta(body: bytes, name: str, value: str) -> bytes:
    """``body`` (HTML) with the content of its ``<meta name=...>`` set to ``value``, escaped."""
    tag = f'<meta name="{html.escape(name)}" content="'.encode()
    found = re.compile(re.escape(tag) + rb'[^"]*">')
    new = tag + html.escape(value).encode("utf-8") + b'">'
    return found.sub(lambda _m: new, body)


def add_metas(body: bytes, metas: Mapping[str, str]) -> bytes:
    """``body`` (HTML) with a ``<meta>`` per entry before ``</head>``, escaped."""
    if not metas:
        return body
    extra = "".join(
        f'<meta name="{html.escape(k)}" content="{html.escape(v)}">' for k, v in metas.items()
    ).encode("utf-8")
    return body.replace(b"</head>", extra + b"\n</head>", 1)


def send_static(
    handler: BaseHTTPRequestHandler,
    web: Path,
    files: Mapping[str, tuple[str, str]],
    path: str,
    *,
    edit: Callable[[str, bytes], bytes] | None = None,
) -> bool:
    """Answer the page file ``files[path]`` (``(name under web, content type)``); False when
    ``path`` is not one. ``edit(name, body)`` may rewrite it (meta tags) before it is sent."""
    found = files.get(path)
    if found is None:
        return False
    name, kind = found
    body = (web / name).read_bytes()
    if edit is not None:
        body = edit(name, body)
    send_bytes(handler, 200, body, kind)
    return True


# ----------------------------------------------------------------------------- routes


class Router:
    """A table of ``(method, path) -> handler`` for exact paths."""

    def __init__(self) -> None:
        self._routes: dict[tuple[str, str], Callable[..., Any]] = {}

    def add(self, method: str, path: str, fn: Callable[..., Any]) -> None:
        key = (method.upper(), path)
        if key in self._routes:
            raise ValueError(f"route {method} {path} is defined twice")
        self._routes[key] = fn

    def route(self, method: str, path: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator form of `add`."""

        def register(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.add(method, path, fn)
            return fn

        return register

    def find(self, method: str, path: str) -> Callable[..., Any] | None:
        return self._routes.get((method.upper(), path))

"""Local video-to-kifu extractor for Pokemon Champions (1080p doubles).

Reads a recorded battle video directly with ffmpeg, locates fixed 1080p UI ROIs
(team preview, move-selection screen, field-effect banner, 4 HP plates, bottom
message box, left/right ability & item banners), detects stable change points
with local CV, and OCRs only the cropped ROIs with Windows' built-in WinRT OCR
(zero API cost).

An optional OpenAI-compatible VLM client (`OpenAICompatVlm`) can be plugged in
for the one-shot team-preview opponent recognition (6 sprites + type icons),
but the default path runs completely offline with no API keys.
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.error
import urllib.request
import zlib
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from .names import Localiser, localiser
from .regulation import Regulation, to_id

W, H = 1920, 1080
DEFAULT_FPS = 4.0

# ----------------------------------------------------------------------------- ROIs (1920x1080)

SLOTS: dict[str, dict[str, Any]] = {
    "opp_left": {
        "side": "opponent",
        "slot": "left",
        "hdr": (1100, 36, 1440, 109),
        "bar": (1216, 127, 1445, 139),
        "name": (1185, 42, 1425, 104),
        "hp": (1310, 120, 1470, 172),
    },
    "opp_right": {
        "side": "opponent",
        "slot": "right",
        "hdr": (1496, 36, 1836, 109),
        "bar": (1612, 127, 1841, 139),
        "name": (1581, 42, 1821, 104),
        "hp": (1706, 120, 1866, 172),
    },
    "ally_left": {
        "side": "ally",
        "slot": "left",
        "hdr": (50, 928, 430, 994),
        "bar": (171, 1008, 400, 1020),
        "name": (135, 932, 375, 992),
        "hp": (225, 1002, 430, 1062),
    },
    "ally_right": {
        "side": "ally",
        "slot": "right",
        "hdr": (446, 928, 826, 994),
        "bar": (567, 1008, 796, 1020),
        "name": (531, 932, 771, 992),
        "hp": (621, 1002, 826, 1062),
    },
}

MSG_ROI = (280, 770, 1180, 945)
BANNER_L_ROI = (110, 495, 510, 650)
BANNER_R_ROI = (1490, 495, 1890, 650)
FIELD_BANNER_ROI = (280, 35, 920, 105)
MOVES_ROI = (1340, 530, 1900, 1040)
PREVIEW_LEFT_ROI = (55, 140, 625, 935)
PREVIEW_RIGHT_ROI = (1500, 140, 1875, 935)

# Six vertical card rows on the team-preview screen (y1, y2)
PREVIEW_ROWS: tuple[tuple[int, int], ...] = (
    (160, 274),
    (286, 400),
    (412, 526),
    (538, 652),
    (664, 778),
    (790, 904),
)


# ----------------------------------------------------------------------------- PNG & WinRT OCR


def encode_png(rgb: np.ndarray) -> bytes:
    """Encode an (H, W, 3) uint8 RGB array to PNG bytes using stdlib zlib."""
    height, width, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw, 1))
        + chunk(b"IEND", b"")
    )


def upscale(img: np.ndarray, factor: int = 2) -> np.ndarray:
    return np.repeat(np.repeat(img, factor, axis=0), factor, axis=1)


def prepare_hp_digits(sub: np.ndarray, scale: int = 3) -> np.ndarray:
    """Isolate bright white HP digits and invert to dark-on-white for high-accuracy OCR."""
    up = upscale(sub, scale)
    r = up[:, :, 0].astype(np.int16)
    g = up[:, :, 1].astype(np.int16)
    b = up[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    is_neutral = (mx - mn) <= 55
    lum = np.where(is_neutral, mx, 0).astype(np.float32)
    gray = np.clip((235.0 - lum) / 115.0 * 255.0, 0, 255).astype(np.uint8)
    pad = 24
    h, w = gray.shape
    canvas = np.full((h + pad * 2, w + pad * 2), 255, dtype=np.uint8)
    canvas[pad : pad + h, pad : pad + w] = gray
    return np.stack([canvas, canvas, canvas], axis=-1)


_WINOCR_SCRIPT = r"""param(
    [Parameter(Mandatory=$true)][string]$InputListPath,
    [Parameter(Mandatory=$true)][string]$OutputJsonPath,
    [string]$Lang = "ja"
)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and
    $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($WinRtTask, $ResultType) {
    $asTask = $asTaskGeneric.MakeGenericMethod($ResultType)
    $netTask = $asTask.Invoke($null, @($WinRtTask))
    $netTask.Wait(-1) | Out-Null
    return $netTask.Result
}
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null
$language = New-Object Windows.Globalization.Language($Lang)
$ocrEngine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($language)
if ($null -eq $ocrEngine) {
    [Console]::Error.WriteLine("no WinRT OCR engine for language '$Lang' (install its OCR language pack)")
    exit 1
}
$paths = Get-Content -Path $InputListPath -Encoding UTF8 | Where-Object { $_.Trim() -ne "" }
$results = @{}
foreach ($p in $paths) {
    try {
        $fs = [System.IO.File]::OpenRead($p)
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fs)
        $decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) `
            ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Await ($decoder.GetSoftwareBitmapAsync()) `
            ([Windows.Graphics.Imaging.SoftwareBitmap])
        $ocrResult = Await ($ocrEngine.RecognizeAsync($bitmap)) `
            ([Windows.Media.Ocr.OcrResult])
        $lines = @()
        foreach ($line in $ocrResult.Lines) { $lines += $line.Text }
        $results[$p] = ($lines -join "`n")
        $stream.Dispose()
        $fs.Dispose()
    } catch {
        $results[$p] = ""
    }
}
$json = $results | ConvertTo-Json -Depth 3 -Compress
[System.IO.File]::WriteAllText($OutputJsonPath, $json, [System.Text.UTF8Encoding]::new($false))
"""


#: Seconds allowed for one OCR batch: a fixed start-up allowance plus a per-image share.
OCR_TIMEOUT_BASE = 60.0
OCR_TIMEOUT_PER_IMAGE = 2.0


def run_winrt_ocr_batch(paths: Sequence[Path], *, lang: str = "ja") -> dict[str, str]:
    """Run Windows built-in WinRT OCR over a batch of image paths in one process.

    Raises ``RuntimeError`` when the OCR engine for ``lang`` is missing (no language pack),
    when PowerShell fails, or when the batch exceeds its timeout, instead of returning
    empty strings that would read as "nothing on screen".
    """
    if not paths:
        return {}
    if sys.platform != "win32":
        raise RuntimeError("WinRT OCR is only available on Windows")
    timeout = OCR_TIMEOUT_BASE + OCR_TIMEOUT_PER_IMAGE * len(paths)
    with tempfile.TemporaryDirectory(prefix="pokeuraou_ocr_") as td:
        tmp = Path(td)
        ps1 = tmp / "ocr.ps1"
        lst = tmp / "list.txt"
        out = tmp / "out.json"
        ps1.write_bytes(_WINOCR_SCRIPT.encode("utf-8"))
        lst.write_bytes(("\n".join(str(p) for p in paths) + "\n").encode("utf-8"))
        cmd = [
            "powershell.exe",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ps1),
            "-InputListPath",
            str(lst),
            "-OutputJsonPath",
            str(out),
            "-Lang",
            lang,
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"WinRT OCR timed out after {timeout:.0f}s ({len(paths)} images)") from exc
        if proc.returncode != 0:
            detail = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"WinRT OCR failed (exit {proc.returncode}, lang={lang}): {detail}")
        raw = out.read_bytes().decode("utf-8") if out.is_file() else ""
        data = json.loads(raw) if raw.strip() else {}
        return {str(k): str(v) for k, v in data.items()}


# ----------------------------------------------------------------------------- Optional VLM hook


class VlmClient(Protocol):
    """Minimal vision-model interface (one-shot team-preview recognition)."""

    model: str

    def ask_image(self, png_bytes: bytes, prompt: str) -> str: ...


DEFAULT_ANTHROPIC_MODEL = "claude-haiku-5-5"


#: Environment variable naming the Anthropic `ant` CLI. The CLI is never looked up on PATH:
#: a bare ``ant`` there is as likely to be Apache Ant as the Anthropic tool.
ANT_CLI_ENV = "POKEURAOU_ANT_CLI"
ANT_CLI_TIMEOUT = 15.0


def _find_ant_cli() -> str | None:
    named = os.environ.get(ANT_CLI_ENV, "").strip()
    if not named:
        return None
    found = shutil.which(named)
    if found:
        return found
    return named if Path(named).is_file() else None


def resolve_anthropic_auth(key_env: str = "ANTHROPIC_API_KEY") -> tuple[str, str]:
    """Resolve Anthropic credentials from env vars or `ant auth login` OAuth token.

    The `ant` CLI is asked only when ``POKEURAOU_ANT_CLI`` names it. Returns
    ``(kind, secret)`` where ``kind`` is ``"api_key"`` or ``"auth_token"``, or ``("", "")``.
    Call it outside any lock: the CLI can take seconds.
    """
    api_key = os.environ.get(key_env, "").strip()
    if api_key:
        return "api_key", api_key
    env_token = os.environ.get("ANTHROPIC_AUTH_TOKEN", "").strip()
    if env_token:
        return "auth_token", env_token
    ant_bin = _find_ant_cli()
    if ant_bin:
        try:
            res = subprocess.run(
                [ant_bin, "auth", "print-credentials", "--access-token"],
                capture_output=True,
                text=True,
                stdin=subprocess.DEVNULL,
                timeout=ANT_CLI_TIMEOUT,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return "", ""
        token = (res.stdout or "").strip()
        if res.returncode == 0 and token:
            return "auth_token", token
    return "", ""


@dataclass(frozen=True, slots=True)
class AnthropicVlm:
    """Native Anthropic Messages API client (Claude Haiku 5.5 / Sonnet) using stdlib only.

    Supports both ``x-api-key`` (``api_key``) and OAuth Bearer tokens from ``ant auth login``
    (``auth_token``).
    """

    api_key: str = field(default="", repr=False)
    auth_token: str = field(default="", repr=False)
    model: str = DEFAULT_ANTHROPIC_MODEL
    base_url: str = "https://api.anthropic.com"
    max_tokens: int = 1024
    timeout: float = 45.0

    def ask_image(self, png_bytes: bytes, prompt: str) -> str:
        url = self.base_url.rstrip("/") + "/v1/messages"
        b64 = base64.b64encode(png_bytes).decode("ascii")
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": "image/png",
                                "data": b64,
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        if self.auth_token:
            headers["Authorization"] = f"Bearer {self.auth_token}"
        elif self.api_key:
            headers["x-api-key"] = self.api_key
        else:
            raise ValueError("AnthropicVlm requires either api_key or auth_token")
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
                payload = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"HTTP {exc.code}: {detail}") from exc
        blocks = payload.get("content") or []
        return "\n".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text")


@dataclass(frozen=True, slots=True)
class OpenAICompatVlm:
    """Thin OpenAI-compatible vision client (OpenRouter / OpenAI / Ollama / LM Studio).

    Not called unless explicitly passed to ``extract_video``.
    """

    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    timeout: float = 45.0

    def ask_image(self, png_bytes: bytes, prompt: str) -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        b64 = base64.b64encode(png_bytes).decode("ascii")
        body = {
            "model": self.model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }
            ],
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            url, data=json.dumps(body).encode("utf-8"), headers=headers, method="POST"
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310
            payload = json.loads(resp.read().decode("utf-8"))
        return str(payload["choices"][0]["message"]["content"])


_PREVIEW_OPP_PROMPT = (
    "You see the RIGHT column of a Pokemon Champions Double Battle team-preview screen "
    "(6 opponent Pokemon cards from top to bottom). Each card shows the Pokemon sprite "
    "and 1-2 type icons to its right (and possibly shiny colors).\n"
    "For each of the 6 cards from top to bottom:\n"
    "1. Read the displayed type icon(s) FIRST (do not assume types from body color).\n"
    "2. Identify the exact species and regional/alternate form matching silhouette + types.\n"
    "Return ONLY a JSON array of 6 English Showdown species names in top-to-bottom order, "
    'e.g. ["Charizard", "Gardevoir", "Raichu", "Greninja", "Gengar", "Steelix"].'
)


# ----------------------------------------------------------------------------- Dictionary & fuzzy match

_OCR_CHAR_MAP = str.maketrans(
    {
        "工": "エ",
        "力": "カ",
        "口": "ロ",
        "二": "ニ",
        "夕": "タ",
        "−": "ー",
        "-": "ー",
        "―": "ー",
        "〜": "ー",
        "~": "ー",
    }
)


def normalize_ocr_ja(text: str) -> str:
    """Normalize Japanese OCR text by stripping whitespace, voicing marks, and common confusions."""
    t = unicodedata.normalize("NFKC", text)
    t = re.sub(r"[\s\u3000・、。!！/\\.,:;「」『』()（）\[\]]+", "", t)
    t = t.translate(_OCR_CHAR_MAP)
    # Convert katakana to hiragana, then strip dakuten/handakuten via NFD
    chars = []
    for ch in t:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            ch = chr(code - 0x60)
        decomp = unicodedata.normalize("NFD", ch)
        base = "".join(c for c in decomp if c not in ("\u3099", "\u309a"))
        # Small kana -> large kana for OCR tolerance (っ/ゃ/ゅ/ょ/ぁ/ぃ/ぅ/ぇ/ぉ)
        small = {
            "ぁ": "あ",
            "ぃ": "い",
            "ぅ": "う",
            "ぇ": "え",
            "ぉ": "お",
            "っ": "つ",
            "ゃ": "や",
            "ゅ": "ゆ",
            "ょ": "よ",
        }
        chars.append(small.get(base, base))
    return "".join(chars)


def _levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[-1]


class RegulationDict:
    """Japanese/English lookup and fuzzy OCR matcher built directly from a Regulation."""

    def __init__(self, reg: Regulation, loc: Localiser | None = None) -> None:
        self.reg = reg
        self.loc = loc or localiser(reg, "ja")
        # id -> canonical Japanese display name
        self.species_ja: dict[str, str] = {}
        self.moves_ja: dict[str, str] = {}
        self.abilities_ja: dict[str, str] = {}
        self.items_ja: dict[str, str] = {}
        # normalized_ja -> list of ids (base species preferred)
        self._species_by_norm: dict[str, list[str]] = {}
        self._moves_by_norm: dict[str, list[str]] = {}
        self._abilities_by_norm: dict[str, list[str]] = {}
        self._items_by_norm: dict[str, list[str]] = {}

        for sid, sp in reg.species.items():
            if not sp.team_legal and not sp.is_mega:
                continue
            ja = self.loc.species(sid)
            self.species_ja[sid] = ja
            # In battle plates/messages, base name (e.g. フラエッテ / イダイトウ) appears.
            # Also look up the base species in Names directly when only a special forme
            # (e.g. floetteeternal) is team-legal in the regulation.
            base_ja = ja.split("（", 1)[0].split("(", 1)[0].strip()
            names_base = self.loc.names.species_full_name(to_id(sp.base_species))
            variants = {ja, base_ja}
            if names_base:
                variants.add(names_base)
                self.species_ja[sid] = names_base if ja.isascii() else ja
            for variant in variants:
                nk = normalize_ocr_ja(variant)
                if nk:
                    self._species_by_norm.setdefault(nk, []).append(sid)

        # Supplement base Japanese names for the handful of regulation-legal species
        # whose Showdown translation is absent in ja.json.
        extra_species_ja = {
            "floetteeternal": "フラエッテ",
            "alcremie": "マホイップ",
            "toxtricity": "ストリンダー",
            "toxtricitylowkey": "ストリンダー",
        }
        for sid, ja_name in extra_species_ja.items():
            if sid in reg.species:
                self.species_ja[sid] = ja_name
                nk = normalize_ocr_ja(ja_name)
                if nk:
                    self._species_by_norm.setdefault(nk, []).append(sid)

        # Prefer non-mega, default forme first when multiple formes share a Japanese base name
        for nk, sids in self._species_by_norm.items():
            sids.sort(key=lambda s: (reg.species[s].is_mega, bool(reg.species[s].forme), s))
            self._species_by_norm[nk] = sids

        for mid in reg.moves:
            ja = self.loc.move(mid)
            self.moves_ja[mid] = ja
            nk = normalize_ocr_ja(ja)
            if nk:
                self._moves_by_norm.setdefault(nk, []).append(mid)

        for aid in reg.abilities:
            ja = self.loc.ability(aid)
            self.abilities_ja[aid] = ja
            nk = normalize_ocr_ja(ja)
            if nk:
                self._abilities_by_norm.setdefault(nk, []).append(aid)

        for iid in reg.items:
            ja = self.loc.item(iid)
            self.items_ja[iid] = ja
            nk = normalize_ocr_ja(ja)
            if nk:
                self._items_by_norm.setdefault(nk, []).append(iid)

    def _match_table(
        self,
        raw: str,
        table: dict[str, list[str]],
        *,
        restrict: Sequence[str] | None = None,
        max_rel_dist: float = 0.34,
        prefer_non_mega: bool = True,
    ) -> str | None:
        key = normalize_ocr_ja(raw)
        if not key:
            return None
        allowed = set(restrict) if restrict else None

        def pick(cands: list[str]) -> str | None:
            if allowed is not None:
                hit = [c for c in cands if c in allowed]
                if hit:
                    return hit[0]
                return None
            return cands[0] if cands else None

        if key in table:
            got = pick(table[key])
            if got is not None:
                return got

        # Fuzzy match against allowed subset first (if given), else whole table
        best_id: str | None = None
        best_score = 999.0
        for nk, cands in table.items():
            target = pick(cands)
            if target is None:
                continue
            if abs(len(nk) - len(key)) > max(2, int(len(nk) * 0.45)):
                continue
            d = _levenshtein(key, nk)
            rel = d / max(len(nk), len(key), 1)
            if rel <= max_rel_dist and (d <= 2 or rel <= 0.28):
                # Tie-break: prefer exact length match and non-mega
                mega_pen = (
                    0.01
                    if (prefer_non_mega and target in self.reg.species and self.reg.species[target].is_mega)
                    else 0.0
                )
                score = rel + mega_pen
                if score < best_score:
                    best_score = score
                    best_id = target
        return best_id

    def match_species(
        self, raw: str, *, roster: Sequence[str] | None = None, allow_english: bool = True
    ) -> str | None:
        if allow_english:
            tid = to_id(raw)
            if tid in self.reg.species:
                return tid
        if roster:
            hit = self._match_table(raw, self._species_by_norm, restrict=roster, max_rel_dist=0.45)
            if hit is not None:
                return hit
        return self._match_table(raw, self._species_by_norm, max_rel_dist=0.34)

    def find_species_in_text(self, text: str, *, roster: Sequence[str] | None = None) -> str | None:
        """Find a species name inside a noisy sentence (roster candidates checked first)."""
        norm = normalize_ocr_ja(text)
        if not norm:
            return None
        # 1. Exact substring match against roster first, longest name first
        if roster:
            entries = []
            for sid in roster:
                ja = self.species_ja.get(sid, "").split("（", 1)[0].split("(", 1)[0]
                nk = normalize_ocr_ja(ja)
                if nk:
                    entries.append((len(nk), nk, sid))
            entries.sort(reverse=True)
            for _ln, nk, sid in entries:
                if nk in norm:
                    return sid
            # 2. Sliding-window fuzzy match against roster (handles OCR corruption like グッコウガ / ハガネル)
            best: tuple[float, str] | None = None
            for _ln, nk, sid in entries:
                if len(nk) < 2:
                    continue
                for i in range(max(1, len(norm) - len(nk) + 2)):
                    for wlen in (len(nk) - 1, len(nk), len(nk) + 1):
                        if wlen < 2 or i + wlen > len(norm):
                            continue
                        sub = norm[i : i + wlen]
                        d = _levenshtein(sub, nk)
                        rel = d / len(nk)
                        if d <= max(1, len(nk) // 3) and rel <= 0.35 and (best is None or rel < best[0]):
                            best = (rel, sid)
            if best is not None:
                return best[1]

        # 3. Exact substring match against entire regulation (longest first)
        matches = []
        for nk, sids in self._species_by_norm.items():
            if len(nk) >= 3 and nk in norm:
                matches.append((len(nk), sids[0]))
        if matches:
            matches.sort(reverse=True)
            return matches[0][1]
        return None

    def match_move(self, raw: str) -> str | None:
        tid = to_id(raw)
        if tid in self.reg.moves:
            return tid
        return self._match_table(raw, self._moves_by_norm, max_rel_dist=0.34, prefer_non_mega=False)

    def find_move_in_text(self, text: str) -> str | None:
        norm = normalize_ocr_ja(text)
        if not norm:
            return None
        # 1. Exact substring match (longest first)
        hits = [(len(nk), mids[0]) for nk, mids in self._moves_by_norm.items() if len(nk) >= 3 and nk in norm]
        if hits:
            hits.sort(reverse=True)
            return hits[0][1]
        # 2. Fuzzy match on the part after the LAST "の" ("相手の <species>の <move>!")
        if "の" in norm:
            tail = norm.rsplit("の", 1)[1]
            if len(tail) >= 2:
                got = self._match_table(tail, self._moves_by_norm, max_rel_dist=0.38, prefer_non_mega=False)
                if got is not None:
                    return got
        # 3. Sliding-window fuzzy match for 2-line OCR interleaving (e.g. "ハガネへヒーホンバールの")
        best: tuple[float, int, str] | None = None
        for nk, mids in self._moves_by_norm.items():
            ln = len(nk)
            if ln < 5 or ln > len(norm) + 1:
                continue
            for i in range(max(1, len(norm) - ln + 2)):
                sub = norm[i : i + ln]
                if len(sub) < ln - 1:
                    continue
                d = _levenshtein(sub, nk)
                if d <= 1 or (ln >= 6 and d <= 2 and d / ln <= 0.28):
                    rel = d / ln
                    cand = (rel, -ln, mids[0])
                    if best is None or cand < best:
                        best = cand
        return best[2] if best is not None else None

    def match_ability(self, raw: str) -> str | None:
        tid = to_id(raw)
        if tid in self.reg.abilities:
            return tid
        return self._match_table(raw, self._abilities_by_norm, max_rel_dist=0.35, prefer_non_mega=False)

    def find_ability_in_text(self, text: str) -> str | None:
        norm = normalize_ocr_ja(text)
        hits = [
            (len(nk), aids[0]) for nk, aids in self._abilities_by_norm.items() if len(nk) >= 3 and nk in norm
        ]
        if hits:
            hits.sort(reverse=True)
            return hits[0][1]
        if "の" in norm:
            tail = norm.split("の", 1)[1]
            return self._match_table(tail, self._abilities_by_norm, max_rel_dist=0.36, prefer_non_mega=False)
        return None

    def match_item(self, raw: str) -> str | None:
        tid = to_id(raw)
        if tid in self.reg.items:
            return tid
        return self._match_table(raw, self._items_by_norm, max_rel_dist=0.35, prefer_non_mega=False)

    def find_item_in_text(self, text: str) -> str | None:
        norm = normalize_ocr_ja(text)
        hits = [(len(nk), iids[0]) for nk, iids in self._items_by_norm.items() if len(nk) >= 3 and nk in norm]
        if hits:
            hits.sort(reverse=True)
            return hits[0][1]
        if "の" in norm:
            tail = norm.split("の", 1)[1]
            return self._match_table(tail, self._items_by_norm, max_rel_dist=0.36, prefer_non_mega=False)
        return None


# ----------------------------------------------------------------------------- Low-level CV detectors


def plate_present(frame: np.ndarray, side: str, hdr_roi: tuple[int, int, int, int]) -> bool:
    x1, y1, x2, y2 = hdr_roi
    sub = frame[y1:y2, x1:x2]
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    if side == "opponent":
        m = (r > 150) & (g < 85) & (b > 55) & (b < 165)
    else:
        m = (b > 145) & (r > 35) & (r < 145) & (g > 35) & (g < 145)
    return int(m.sum()) >= 3500


def read_hp_bar(frame: np.ndarray, bar_roi: tuple[int, int, int, int]) -> tuple[float, str]:
    """Measure HP bar fill ratio (0..100) and color ('g'/'y'/'r'/'0') from bar pixels."""
    x1, y1, x2, y2 = bar_roi
    sub = frame[y1:y2, x1:x2]
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    green = (g > 165) & (b < 100) & (r > 70)
    yellow = (r > 195) & (g > 165) & (b < 80)
    red = (r > 175) & (g < 95) & (b < 105)
    filled = green | yellow | red
    col_filled = filled.mean(axis=0) >= 0.40
    xs = np.where(col_filled)[0]
    if len(xs) == 0:
        return 0.0, "0"
    pct = min(100.0, max(1.0, (float(xs[-1] + 1) / (x2 - x1)) * 100.0))
    counts = {"g": int(green.sum()), "y": int(yellow.sum()), "r": int(red.sum())}
    color = max(counts, key=lambda k: counts[k])
    return round(pct, 1), color


def is_select_screen(frame: np.ndarray) -> bool:
    """Detect COMMAND / move list screen via purple move buttons + COMMAND text."""
    sub = frame[540:1020, 1400:1860]
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    purple = (b > 140) & (r > 50) & (r < 140) & (g > 45) & (g < 130)
    cmd = frame[295:355, 1560:1850]
    cmd_white = (cmd[:, :, 0] > 200) & (cmd[:, :, 1] > 200) & (cmd[:, :, 2] > 200)
    return int(purple.sum()) > 12000 and int(cmd_white.sum()) > 300


def is_team_preview(frame: np.ndarray) -> bool:
    """Detect team-preview via the 6 crimson opponent cards on the right column."""
    sub = frame[150:920, 1520:1860]
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    red_card = (r > 100) & (g < 50) & (b > 20) & (b < 110) & ((r - g) > 85)
    return int(red_card.sum()) > 50000


def preview_has_names(frame: np.ndarray) -> bool:
    """True while the left column still shows wide cards with species names (not collapsed)."""
    # Wide cards extend across x=350..560; collapsed icon cards stop near x=310.
    # Also require the bottom '選出完了' bar (x=110..560, y=915..985) to remain dark blue,
    # rejecting mid-fade transition frames.
    sub = frame[170:890, 350:555]
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    card_bg = ((b > 130) & (r > 50) & (r < 165)) | ((g > 180) & (r > 120) & (b < 90))
    return int(card_bg.sum()) > 48000


def text_signature(
    frame: np.ndarray, roi: tuple[int, int, int, int], *, white_min: int = 190
) -> tuple[np.ndarray, int, float]:
    """White-text binary mask (2x downsampled), area, and horizontal edge-to-area ratio."""
    x1, y1, x2, y2 = roi
    sub = frame[y1:y2, x1:x2]
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    white = (mx >= white_min) & ((mx - mn) <= 40)
    small = white[::2, ::2]
    edges = int(np.abs(np.diff(white.astype(np.int8), axis=1)).sum())
    area = int(white.sum())
    return small, area, edges / max(area, 1)


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int((a & b).sum())
    union = int((a | b).sum())
    return inter / union if union > 0 else 1.0


@dataclass
class _SegmentTracker:
    kind: str
    roi: tuple[int, int, int, int]
    white_min: int = 190
    min_area: int = 350
    max_area: int = 18000
    min_edge_ratio: float = 0.14
    active: bool = False
    start_t: float = 0.0
    prev_sig: np.ndarray | None = None
    best_score: float = -1.0
    best_t: float = 0.0
    best_crop: np.ndarray | None = None
    segments: list[tuple[float, float, np.ndarray]] = field(default_factory=list)

    def flush(self) -> None:
        if self.active and self.best_crop is not None:
            self.segments.append((self.start_t, self.best_t, self.best_crop))
        self.active = False
        self.prev_sig = None
        self.best_score = -1.0
        self.best_crop = None

    def step(self, t: float, frame: np.ndarray, *, suppress: bool = False) -> None:
        if suppress:
            self.flush()
            return
        sig, area, er = text_signature(frame, self.roi, white_min=self.white_min)
        if not (self.min_area <= area <= self.max_area and er >= self.min_edge_ratio):
            self.flush()
            return
        score = area * min(er, 0.45)
        x1, y1, x2, y2 = self.roi
        if not self.active:
            self.active = True
            self.start_t = t
            self.prev_sig = sig
            self.best_score = score
            self.best_t = t
            self.best_crop = frame[y1:y2, x1:x2].copy()
        else:
            iou = mask_iou(self.prev_sig, sig) if self.prev_sig is not None else 0.0
            if iou < 0.45:
                self.flush()
                self.active = True
                self.start_t = t
                self.prev_sig = sig
                self.best_score = score
                self.best_t = t
                self.best_crop = frame[y1:y2, x1:x2].copy()
            else:
                self.prev_sig = sig
                if score > self.best_score:
                    self.best_score = score
                    self.best_t = t
                    self.best_crop = frame[y1:y2, x1:x2].copy()


# ----------------------------------------------------------------------------- Parsers (HP / field / message)


def parse_ally_hp(text: str, *, bar_pct: float, max_hint: int | None = None) -> tuple[int, int] | None:
    """Parse ally 'cur/max' OCR string (with bar-ratio sanity check)."""
    cleaned = text.replace(" ", "").replace("|", "1").replace("l", "1").replace("I", "1").replace("O", "0")
    m = re.search(r"(\d{1,3})\s*/\s*(\d{2,3})", cleaned)
    if m:
        cur, mx = int(m.group(1)), int(m.group(2))
        if max_hint is not None and mx != max_hint:
            # Reject misread max HP if we already know the species' max HP
            if cur <= max_hint:
                mx = max_hint
            else:
                return None
        if 0 <= cur <= mx and 50 <= mx <= 714:
            return cur, mx
    # Fallback when cur is single-digit and bar is near 0%
    if max_hint is not None and bar_pct <= 1.5:
        m2 = re.search(r"(\d{1,2})", cleaned)
        if m2 and int(m2.group(1)) <= max(5, max_hint // 20):
            return int(m2.group(1)), max_hint
    return None


def parse_opp_hp_percent(text: str, *, bar_pct: float, bar_color: str) -> int:
    """Parse opponent HP percentage from OCR + bar fallback."""
    cleaned = text.replace(" ", "").replace("|", "1").replace("l", "1").replace("I", "1").replace("O", "0")
    m = re.search(r"(\d{1,3})\s*%", cleaned)
    if m:
        val = int(m.group(1))
        if 0 <= val <= 100 and (abs(val - bar_pct) <= 12 or (val == 1 and bar_pct <= 3.0)):
            return val
    # Bar-only fallback: if red bar or non-zero bar near 1%, keep >= 1
    if bar_color == "0" and bar_pct == 0.0:
        # Distinguish 1% (red sliver) vs 0% via OCR digits if present
        m2 = re.search(r"(\d{1,2})", cleaned)
        if m2 and 1 <= int(m2.group(1)) <= 5:
            return int(m2.group(1))
        return 0
    return max(1, min(100, int(round(bar_pct))))


def parse_field_banner(text: str) -> list[dict[str, Any]]:
    """Parse top-left select-screen field status banner (e.g. 'おいかぜ状態 3/4')."""
    if not text.strip():
        return []
    out: list[dict[str, Any]] = []
    norm = normalize_ocr_ja(text)
    ratio = re.search(r"(\d)\s*/\s*(\d)", unicodedata.normalize("NFKC", text))
    rem = int(ratio.group(1)) if ratio else None
    total = int(ratio.group(2)) if ratio else None

    patterns = [
        ("tailwind", ("おいかせ", "追い風", "追風")),
        ("trickroom", ("とりつくるーむ", "トリックルーム")),
        ("reflect", ("りふれくた",)),
        ("lightscreen", ("ひかりのかへ",)),
        ("auroraveil", ("おーろらへーる",)),
        ("sunnyday", ("にほんはれ", "ひさし", "はれ")),
        ("raindance", ("あまこい", "あめ")),
        ("sandstorm", ("すなあらし",)),
        ("snow", ("ゆき", "あられ")),
        ("electricterrain", ("えれきふいーると",)),
        ("grassyterrain", ("くらすふいーると",)),
        ("mistyterrain", ("みすとふいーると",)),
        ("psychicterrain", ("さいこふいーると",)),
    ]
    for eff_id, keys in patterns:
        if any(normalize_ocr_ja(k) in norm for k in keys):
            entry: dict[str, Any] = {"effect": eff_id}
            if rem is not None:
                entry["remaining"] = rem
            if total is not None:
                entry["total"] = total
            out.append(entry)
    return out


_STAT_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("atk", ("こうけき", "攻撃")),
    ("def", ("ほうきよ", "防御")),
    ("spa", ("とくこう", "特攻")),
    ("spd", ("とくほう", "特防")),
    ("spe", ("すはやさ", "素早さ")),
)

_STATUS_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("brn", ("やけと", "火傷")),
    ("par", ("まひ", "麻痺")),
    ("psn", ("とく状態", "とくになつた", "毒")),
    ("tox", ("もうとく", "猛毒")),
    ("slp", ("ねむつ", "眠")),
    ("frz", ("こおつ", "氷")),
)


def parse_message_event(
    text: str,
    rdict: RegulationDict,
    *,
    ally_roster: Sequence[str],
    foe_roster: Sequence[str],
    t_sec: float,
) -> list[dict[str, Any]]:
    """Convert one OCR'd message box line into 0+ structured battle facts."""
    raw = re.sub(r"\s+", " ", text).strip()
    if not raw:
        return []
    compact = re.sub(r"\s+", "", raw)
    # Ignore timer / trainer name noise leaked from transitions
    if re.fullmatch(r"[\d:\.\sの]+", raw) or len(normalize_ocr_ja(raw)) <= 3:
        return []

    norm = normalize_ocr_ja(raw)
    # 「勝負に負けた」も「勝」と「負」を両方含むので、助詞「に」の後ろの 1 字で勝ち負けを分ける。
    if "勝負に勝" in compact or "勝負に勝" in norm:
        return [{"t": t_sec, "kind": "match-end", "result": "win", "raw": raw}]
    if "勝負に負" in compact or "勝負に負" in norm:
        return [{"t": t_sec, "kind": "match-end", "result": "lose", "raw": raw}]

    # Determine side from Japanese prefix
    is_opp_prefix = any(p in norm for p in ("あいての", "相手の", "相手", "をいての")) or "相手" in compact
    is_ally_marker = any(p in norm for p in ("味方に", "みかたに", "味方の", "みかたの")) or "味方" in compact

    side: str | None = "opponent" if is_opp_prefix else ("ally" if is_ally_marker else None)
    roster = (
        foe_roster
        if side == "opponent"
        else (ally_roster if side == "ally" else list(ally_roster) + list(foe_roster))
    )
    actor = rdict.find_species_in_text(raw, roster=roster)
    if side is None and actor is not None:
        in_ally = actor in ally_roster
        in_foe = actor in foe_roster
        if in_ally and not in_foe:
            side = "ally"
        elif in_foe and not in_ally:
            side = "opponent"

    facts: list[dict[str, Any]] = []

    # 1. Mega Evolution & Keystone reaction
    if "めかしんかした" in norm or "メガシンカ" in compact:
        if actor:
            facts.append({"t": t_sec, "kind": "mega", "side": side, "species": actor, "raw": raw})
        return facts
    if "せんふいりんく" in norm or "反応した" in compact or "はんのう" in norm:
        item = rdict.find_item_in_text(raw)
        if actor and item:
            facts.append(
                {
                    "t": t_sec,
                    "kind": "item",
                    "side": side,
                    "species": actor,
                    "item": item,
                    "consumed": False,
                    "raw": raw,
                }
            )
        return facts

    # 2. Switch-in ("ARM56は リザードンを 繰り出した！" / "ゆけっ！ フラエッテ！")
    if "繰り出し" in compact or "くりたし" in norm:
        sp = rdict.find_species_in_text(raw, roster=foe_roster or None)
        if sp:
            facts.append(
                {
                    "t": t_sec,
                    "kind": "switch",
                    "side": "opponent",
                    "species": sp,
                    "direction": "in",
                    "raw": raw,
                }
            )
        return facts
    if "ゆけつ" in norm or norm.startswith("ゆけ") or "もどれ" in norm or "戻れ" in compact:
        sp = rdict.find_species_in_text(raw, roster=ally_roster or None)
        direction = "out" if ("もどれ" in norm or "戻れ" in compact) else "in"
        if sp:
            facts.append(
                {
                    "t": t_sec,
                    "kind": "switch",
                    "side": "ally",
                    "species": sp,
                    "direction": direction,
                    "raw": raw,
                }
            )
        return facts

    # 3. Life Orb / Focus Sash / recoil / sturdy (must precede faint check!)
    # 「いのち」だけでは技の「いのちがけ」や「いのちのしずく」にも当たるので、珠の名前か
    # 「命が少し」の形まで見る。
    if (
        "少し削られ" in compact
        or "すこしけすられ" in norm
        or "いのちのたま" in norm
        or "命の珠" in compact
        or "いのちかすこし" in norm
        or "命が少し" in compact
    ):
        if actor:
            facts.append(
                {
                    "t": t_sec,
                    "kind": "item",
                    "side": side,
                    "species": actor,
                    "item": "lifeorb",
                    "consumed": False,
                    "raw": raw,
                }
            )
            facts.append({"t": t_sec, "kind": "lifeorb-recoil", "side": side, "species": actor, "raw": raw})
        return facts
    if "もちこたえた" in norm:
        item = rdict.find_item_in_text(raw)
        if actor and item:
            facts.append(
                {
                    "t": t_sec,
                    "kind": "item",
                    "side": side,
                    "species": actor,
                    "item": item,
                    "consumed": True,
                    "raw": raw,
                }
            )
        return facts
    if "反動による" in compact or "はんとう" in norm:
        return [{"t": t_sec, "kind": "recoil", "side": side, "species": actor, "raw": raw}]
    if "こらえた" in norm:
        return [{"t": t_sec, "kind": "endured", "side": side, "species": actor, "raw": raw}]

    # 4. Faint
    if any(k in norm for k in ("たおれた", "たあれ", "こおれた")) or "倒れた" in compact:
        if actor:
            facts.append({"t": t_sec, "kind": "faint", "side": side, "species": actor, "raw": raw})
        return facts

    # 5. Protect / block result lines (must NOT be double-counted as move-used)
    if "守りの" in compact or "体勢に" in compact or "たいせい" in norm:
        return [{"t": t_sec, "kind": "protect-stance", "side": side, "species": actor, "raw": raw}]
    if "身を守" in compact or "攻撃を防" in compact or "みをまも" in norm:
        return [{"t": t_sec, "kind": "protected", "side": side, "species": actor, "raw": raw}]

    # 6. Type change ("あいての ゲッコウガは くさタイプに なった！")
    if "たいふになつた" in norm or "タイプにな" in compact:
        type_map = {
            "のーまる": "Normal",
            "ほのお": "Fire",
            "みす": "Water",
            "てんき": "Electric",
            "くさ": "Grass",
            "こおり": "Ice",
            "かくとう": "Fighting",
            "とく": "Poison",
            "しめん": "Ground",
            "ひこう": "Flying",
            "えすはー": "Psychic",
            "むし": "Bug",
            "いわ": "Rock",
            "こーすと": "Ghost",
            "とらこん": "Dragon",
            "あく": "Dark",
            "はかね": "Steel",
            "ふえありー": "Fairy",
        }
        for k, tname in type_map.items():
            if f"{k}たいふ" in norm:
                if actor:
                    facts.append(
                        {
                            "t": t_sec,
                            "kind": "type-change",
                            "side": side,
                            "species": actor,
                            "types": [tname],
                            "raw": raw,
                        }
                    )
                return facts

    # 7. Effectiveness flavor
    if "効果は" in compact or "こうかは" in norm or "バツグン" in compact or "いまひとつ" in norm:
        eff = (
            "super"
            if ("はつくん" in norm or "バツグン" in compact)
            else ("resist" if "いまひとつ" in norm else "other")
        )
        if actor:
            facts.append(
                {
                    "t": t_sec,
                    "kind": "hit-confirm",
                    "side": side,
                    "species": actor,
                    "effectiveness": eff,
                    "raw": raw,
                }
            )
        return facts

    # 8. Stat change ("素早さが 上がった！", "攻撃が 下がった！")
    if "あかつた" in norm or "上がった" in compact or "さかつた" in norm or "下がった" in compact:
        direction = 1 if ("あかつた" in norm or "上がった" in compact) else -1
        mag = 2 if ("くーんと" in norm or "かくつと" in norm) else 1
        changes = {}
        for st, keys in _STAT_KEYWORDS:
            if any(normalize_ocr_ja(k) in norm for k in keys):
                changes[st] = direction * mag
        if actor and changes:
            facts.append(
                {
                    "t": t_sec,
                    "kind": "stat-change",
                    "side": side,
                    "species": actor,
                    "changes": changes,
                    "raw": raw,
                }
            )
            return facts

    # 9. Field effects
    if "追い風" in compact or "おいかせ" in norm:
        if "吹き始め" in compact or "ふきはしめ" in norm or "吹" in compact:
            facts.append(
                {"t": t_sec, "kind": "field", "effect": "tailwind", "active": True, "side": side, "raw": raw}
            )
            return facts
        if "やんだ" in norm or "止んだ" in compact:
            facts.append(
                {"t": t_sec, "kind": "field", "effect": "tailwind", "active": False, "side": side, "raw": raw}
            )
            return facts
    if "トリックルーム" in compact or "とりつくるーむ" in norm:
        if "歪" in compact or "ゆかん" in norm:
            facts.append({"t": t_sec, "kind": "field", "effect": "trickroom", "active": True, "raw": raw})
            return facts
        if "戻" in compact or "もとつ" in norm:
            facts.append({"t": t_sec, "kind": "field", "effect": "trickroom", "active": False, "raw": raw})
            return facts

    # 10. Aura / Ability flavor ("フェアリーオーラを 放っている！")
    if "オーラ" in compact or "おーら" in norm:
        ab = rdict.find_ability_in_text(raw)
        if actor and ab:
            facts.append(
                {"t": t_sec, "kind": "ability", "side": side, "species": actor, "ability": ab, "raw": raw}
            )
        return facts

    # 11. Status condition
    for st_id, keys in _STATUS_KEYWORDS:
        if any(normalize_ocr_ja(k) in norm for k in keys) and (
            "なつた" in norm or "うけた" in norm or "動けない" in compact
        ):
            if actor:
                facts.append(
                    {
                        "t": t_sec,
                        "kind": "status",
                        "side": side,
                        "species": actor,
                        "status": st_id,
                        "raw": raw,
                    }
                )
            return facts

    # 12. Move used ("<Pokemon>の <Move>!")
    if "の" in compact or "の" in norm:
        move_id = rdict.find_move_in_text(raw)
        if move_id:
            if actor is None:
                # 2-line OCR interleaving can split species around move text ("ハガネへヒーホンバールの")
                mv_norm = normalize_ocr_ja(rdict.moves_ja.get(move_id, ""))
                stripped = norm
                if mv_norm:
                    # Remove approximate move span before re-matching species
                    best_span = None
                    ln = len(mv_norm)
                    for i in range(max(1, len(norm) - ln + 1)):
                        d = _levenshtein(norm[i : i + ln], mv_norm)
                        if best_span is None or d < best_span[0]:
                            best_span = (d, i, i + ln)
                    if best_span and best_span[0] <= max(2, ln // 3):
                        stripped = norm[: best_span[1]] + norm[best_span[2] :]
                actor = rdict.find_species_in_text(stripped, roster=roster)
            if actor is not None:
                facts.append(
                    {"t": t_sec, "kind": "move", "side": side, "species": actor, "move": move_id, "raw": raw}
                )
                if move_id == "tailwind":
                    facts.append(
                        {
                            "t": t_sec,
                            "kind": "field",
                            "effect": "tailwind",
                            "active": True,
                            "side": side,
                            "raw": raw,
                        }
                    )
                return facts

    return [{"t": t_sec, "kind": "other", "side": side, "species": actor, "raw": raw}]


_CONSUMED_ON_BANNER_ITEMS = frozenset(
    {
        "focussash",
        "whiteherb",
        "mentalherb",
        "powerherb",
        "mirrorherb",
        "weaknesspolicy",
        "throatspray",
        "roomservice",
        "ejectpack",
        "ejectbutton",
        "redcard",
        "boosterenergy",
        "adrenalineorb",
    }
)


def parse_banner_event(
    text: str,
    side: str,
    rdict: RegulationDict,
    *,
    roster: Sequence[str],
    t_sec: float,
) -> dict[str, Any] | None:
    """Parse a left (ally) or right (opponent) ability/item activation banner."""
    raw = re.sub(r"\s+", " ", text).strip()
    if not raw or len(normalize_ocr_ja(raw)) < 4:
        return None
    actor = rdict.find_species_in_text(raw, roster=roster or None)
    if actor is None:
        return None
    # Strip actor name from text so we match the ability/item cleanly
    ab = rdict.find_ability_in_text(raw)
    if ab:
        return {"t": t_sec, "kind": "ability", "side": side, "species": actor, "ability": ab, "raw": raw}
    item = rdict.find_item_in_text(raw)
    if item:
        consumed = item in _CONSUMED_ON_BANNER_ITEMS or item.endswith(("berry", "gem", "seed"))
        return {
            "t": t_sec,
            "kind": "item",
            "side": side,
            "species": actor,
            "item": item,
            "consumed": consumed,
            "raw": raw,
        }
    return None


# ----------------------------------------------------------------------------- Team preview parser


def parse_preview_left(
    row_texts: Sequence[str],
    badge_numbers: Sequence[int | None],
    rdict: RegulationDict,
    *,
    has_badge: Sequence[bool] | None = None,
) -> tuple[list[dict[str, Any]], list[int]]:
    """Parse the 6 ally rows from team-preview OCR + selection badges (1..4)."""
    six: list[dict[str, Any]] = []
    ordered_picks: list[tuple[int, int]] = []
    flagged_picks: list[int] = []
    for idx, txt in enumerate(row_texts):
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        first = lines[0] if lines else txt
        rest = " ".join(lines[1:]) if len(lines) > 1 else txt
        sp = rdict.match_species(first) or rdict.find_species_in_text(txt)
        item = rdict.find_item_in_text(rest) or rdict.find_item_in_text(txt)
        badge = badge_numbers[idx] if idx < len(badge_numbers) else None
        selected = (
            bool(has_badge[idx]) if (has_badge is not None and idx < len(has_badge)) else (badge is not None)
        )
        six.append(
            {"slot": idx, "species": sp, "item": item, "pickOrder": badge, "selected": selected, "raw": txt}
        )
        if badge is not None:
            ordered_picks.append((badge, idx))
        if selected:
            flagged_picks.append(idx)
    if len(ordered_picks) == 4:
        ordered_picks.sort()
        return six, [idx for _order, idx in ordered_picks]
    # Fall back to the 4 white-tab cards (lead order is refined once Turn 1 is seen)
    return six, flagged_picks[:4]


def pick_rows_to_six(
    rows: Sequence[dict[str, Any]], pick_rows: Sequence[int], six: Sequence[str]
) -> list[int]:
    """Turn `parse_preview_left`'s screen-row picks into indices of ``six``.

    The kifu's ``ally.pick`` indexes ``ally.six``, whose order may differ from the screen
    (a registered party keeps its file order) and which skips rows OCR could not read.
    """
    out: list[int] = []
    for r in pick_rows:
        sp = rows[r].get("species") if 0 <= r < len(rows) else None
        if sp and sp in six:
            idx = list(six).index(sp)
            if idx not in out:
                out.append(idx)
    return out


# ----------------------------------------------------------------------------- Main extraction pipeline


#: Seconds to wait for ffmpeg to exit after its last frame.
FFMPEG_EXIT_TIMEOUT = 60.0


def iter_video_frames(video_path: Path, fps: float) -> Iterator[np.ndarray]:
    """Yield 1920x1080 RGB frames of ``video_path`` sampled at ``fps`` via ffmpeg.

    A non-zero ffmpeg exit raises ``RuntimeError`` with its stderr, so a truncated or
    unreadable video is not mistaken for a short one. Closing the generator early (or an
    exception in the consumer) kills ffmpeg and waits for it.
    """
    frame_bytes = W * H * 3
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(video_path),
                "-vf",
                f"fps={fps},scale={W}:{H}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=err,
        )
        assert proc.stdout is not None
        exited = False
        try:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape((H, W, 3))
            rc = proc.wait(timeout=FFMPEG_EXIT_TIMEOUT)
            exited = True
            if rc != 0:
                err.seek(0)
                detail = err.read().decode("utf-8", errors="replace").strip()
                raise RuntimeError(f"ffmpeg failed on {video_path} (exit {rc}): {detail}")
        finally:
            if not exited:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
            proc.stdout.close()


def extract_video(
    video_path: Path,
    reg: Regulation,
    *,
    fps: float = DEFAULT_FPS,
    own_six_hint: Sequence[str] | None = None,
    foe_six_hint: Sequence[str] | None = None,
    vlm: VlmClient | None = None,
    ocr_fn: Callable[[Sequence[Path], str], dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Extract a structured kifu dict from a 1080p Champions battle recording.

    Runs completely locally by default (ffmpeg + numpy CV + Windows WinRT OCR).
    """
    t_start = time.perf_counter()
    rdict = RegulationDict(reg)
    ocr = ocr_fn or (lambda paths, lang: run_winrt_ocr_batch(paths, lang=lang))

    frames = iter_video_frames(video_path, fps)

    msg_tr = _SegmentTracker("msg", MSG_ROI, white_min=185, min_area=350)
    bl_tr = _SegmentTracker("banner_ally", BANNER_L_ROI, white_min=160, min_area=240, min_edge_ratio=0.11)
    br_tr = _SegmentTracker("banner_opp", BANNER_R_ROI, white_min=160, min_area=240, min_edge_ratio=0.11)

    # Track select blocks (turns), team preview, and stable HP snapshots during battle
    preview_last_named: tuple[float, np.ndarray] | None = None
    select_snaps: list[dict[str, Any]] = []
    hp_snaps: list[dict[str, Any]] = []

    in_select = False
    select_start = 0.0
    select_taken = False
    last_select_msg_count = -1
    last_select_t = -999.0

    # Per-slot HP stability tracker (captures stabilized HP drops/changes during battle)
    slot_prev: dict[str, tuple[float, str] | None] = {s: None for s in SLOTS}
    slot_streak: dict[str, int] = {s: 0 for s in SLOTS}
    slot_last_logged: dict[str, tuple[float, str] | None] = {s: None for s in SLOTS}

    n_frames = 0
    try:
        for idx, frame in enumerate(frames):
            n_frames = idx + 1
            t = idx / fps

            tp = (not select_snaps) and is_team_preview(frame)
            if tp:
                if preview_has_names(frame):
                    preview_last_named = (t, frame.copy())
                msg_tr.flush()
                bl_tr.flush()
                br_tr.flush()
                continue

            sel = is_select_screen(frame)
            if sel:
                if not in_select:
                    in_select = True
                    select_start = t
                    select_taken = False
                # Capture one crisp frame ~0.75s into the select screen
                if not select_taken and t - select_start >= 0.75:
                    # A real new turn happens only after battle messages played since the last select
                    # (multiple select screens within one turn for left/right mons have 0 battle msgs)
                    msgs_since = (
                        len(msg_tr.segments) - last_select_msg_count if last_select_msg_count >= 0 else 99
                    )
                    is_new_turn = (not select_snaps) or (msgs_since >= 2) or (t - last_select_t >= 35.0)
                    plates_now = {}
                    for sname, sdef in SLOTS.items():
                        if plate_present(frame, sdef["side"], sdef["hdr"]):
                            pct, col = read_hp_bar(frame, sdef["bar"])
                            plates_now[sname] = {
                                "barPct": pct,
                                "color": col,
                                "nameCrop": frame[
                                    sdef["name"][1] : sdef["name"][3], sdef["name"][0] : sdef["name"][2]
                                ].copy(),
                                "hpCrop": frame[
                                    sdef["hp"][1] : sdef["hp"][3], sdef["hp"][0] : sdef["hp"][2]
                                ].copy(),
                            }
                    select_snaps.append(
                        {
                            "t": t,
                            "startT": select_start,
                            "isNewTurn": is_new_turn,
                            "fieldCrop": frame[
                                FIELD_BANNER_ROI[1] : FIELD_BANNER_ROI[3],
                                FIELD_BANNER_ROI[0] : FIELD_BANNER_ROI[2],
                            ].copy(),
                            "plates": plates_now,
                        }
                    )
                    select_taken = True
                    last_select_msg_count = len(msg_tr.segments)
                    last_select_t = t
                msg_tr.flush()
                bl_tr.flush()
                br_tr.flush()
                continue

            in_select = False

            # Battle frame: track messages, banners, and stabilized plate HP readings
            msg_tr.step(t, frame, suppress=False)
            bl_tr.step(t, frame, suppress=False)
            br_tr.step(t, frame, suppress=False)

            for sname, sdef in SLOTS.items():
                if not plate_present(frame, sdef["side"], sdef["hdr"]):
                    slot_prev[sname] = None
                    slot_streak[sname] = 0
                    continue
                pct, col = read_hp_bar(frame, sdef["bar"])
                cur = (pct, col)
                prev = slot_prev[sname]
                if prev is not None and abs(cur[0] - prev[0]) <= 1.0 and cur[1] == prev[1]:
                    slot_streak[sname] += 1
                else:
                    slot_prev[sname] = cur
                    slot_streak[sname] = 1
                if slot_streak[sname] == 2:
                    last = slot_last_logged[sname]
                    if last is None or abs(cur[0] - last[0]) >= 1.5 or cur[1] != last[1]:
                        slot_last_logged[sname] = cur
                        hp_snaps.append(
                            {
                                "t": t,
                                "slotKey": sname,
                                "side": sdef["side"],
                                "slot": sdef["slot"],
                                "barPct": pct,
                                "color": col,
                                "nameCrop": frame[
                                    sdef["name"][1] : sdef["name"][3], sdef["name"][0] : sdef["name"][2]
                                ].copy(),
                                "hpCrop": frame[
                                    sdef["hp"][1] : sdef["hp"][3], sdef["hp"][0] : sdef["hp"][2]
                                ].copy(),
                            }
                        )
    finally:
        frames.close()
    msg_tr.flush()
    bl_tr.flush()
    br_tr.flush()
    t_scan = time.perf_counter() - t_start

    # ------------------------------------------------------------------ Batch OCR (ja + en-US)
    t_ocr0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="pokeuraou_crops_") as td:
        cdir = Path(td)
        ja_jobs: list[tuple[Path, str, int, str]] = []
        en_jobs: list[tuple[Path, str, int, str]] = []

        def add_ja(img: np.ndarray, kind: str, index: int, tag: str) -> None:
            p = cdir / f"ja_{kind}_{index:04d}_{tag}.png"
            p.write_bytes(encode_png(upscale(img, 2)))
            ja_jobs.append((p, kind, index, tag))

        def add_en_hp(img: np.ndarray, kind: str, index: int, tag: str) -> None:
            p = cdir / f"en_{kind}_{index:04d}_{tag}.png"
            p.write_bytes(encode_png(prepare_hp_digits(img, scale=3)))
            en_jobs.append((p, kind, index, tag))

        def add_ja_white(img: np.ndarray, kind: str, index: int, tag: str) -> None:
            p = cdir / f"ja_{kind}_{index:04d}_{tag}.png"
            p.write_bytes(encode_png(prepare_hp_digits(img, scale=3)))
            ja_jobs.append((p, kind, index, tag))

        # Preview left 6 rows (keep raw colors -- white text on blue/green card reads cleanly in WinRT)
        preview_row_has_badge: list[bool] = []
        if preview_last_named is not None:
            _pt, pframe = preview_last_named
            for r_i, (y1, y2) in enumerate(PREVIEW_ROWS):
                add_ja(pframe[y1:y2, 130:510], "preview_row", r_i, "text")
                # Selection number badge sits on the white left tab (x=75..135)
                badge_sub = pframe[y1 + 20 : y2 - 20, 75:135]
                white_tab = (
                    (badge_sub[:, :, 0] > 215) & (badge_sub[:, :, 1] > 215) & (badge_sub[:, :, 2] > 215)
                )
                has_badge = int(white_tab.sum()) > 1200
                preview_row_has_badge.append(has_badge)
                if has_badge:
                    p_b = cdir / f"en_preview_badge_{r_i:04d}_num.png"
                    p_b.write_bytes(encode_png(upscale(pframe[y1 + 10 : y2 - 10, 75:135], 3)))
                    en_jobs.append((p_b, "preview_badge", r_i, "num"))

        for k, (_st, _bt, crop) in enumerate(msg_tr.segments):
            add_ja(crop, "msg", k, "m")
        for k, (_st, _bt, crop) in enumerate(bl_tr.segments):
            add_ja(crop, "banner_ally", k, "l")
        for k, (_st, _bt, crop) in enumerate(br_tr.segments):
            add_ja(crop, "banner_opp", k, "r")

        for k, snap in enumerate(select_snaps):
            add_ja(snap["fieldCrop"], "select_field", k, "f")
            for sname, pdata in snap["plates"].items():
                add_ja_white(pdata["nameCrop"], "select_name", k, sname)
                add_en_hp(pdata["hpCrop"], "select_hp", k, sname)

        for k, hsnap in enumerate(hp_snaps):
            add_ja_white(hsnap["nameCrop"], "hp_name", k, hsnap["slotKey"])
            add_en_hp(hsnap["hpCrop"], "hp_val", k, hsnap["slotKey"])

        ja_res = ocr([j[0] for j in ja_jobs], "ja")
        en_res = ocr([j[0] for j in en_jobs], "en-US")

        # Index OCR results
        ja_map = {(kind, i, tag): ja_res.get(str(p), "") for p, kind, i, tag in ja_jobs}
        en_map = {(kind, i, tag): en_res.get(str(p), "") for p, kind, i, tag in en_jobs}

    t_ocr = time.perf_counter() - t_ocr0

    # ------------------------------------------------------------------ Assemble rosters
    warnings: list[str] = []
    ally_six: list[str] = []
    ally_preview_items: dict[str, str] = {}
    ally_pick_indices: list[int] = []

    if own_six_hint:
        for name in own_six_hint:
            sid = rdict.match_species(name)
            if sid:
                ally_six.append(sid)
    elif preview_last_named is not None:
        row_texts = [ja_map.get(("preview_row", i, "text"), "") for i in range(6)]
        badges: list[int | None] = []
        for i in range(6):
            if i < len(preview_row_has_badge) and preview_row_has_badge[i]:
                btxt = en_map.get(("preview_badge", i, "num"), "")
                m = re.search(r"[1-4]", btxt.replace("|", "1").replace("I", "1").replace("l", "1"))
                badges.append(int(m.group(0)) if m else None)
            else:
                badges.append(None)
        parsed_rows, pick_rows = parse_preview_left(
            row_texts, badges, rdict, has_badge=preview_row_has_badge
        )
        for row in parsed_rows:
            if row["species"]:
                ally_six.append(row["species"])
                if row["item"]:
                    ally_preview_items[row["species"]] = row["item"]
            else:
                warnings.append(
                    f"選出画面の味方スロット {row['slot'] + 1} の種族を特定できませんでした: {row['raw']!r}"
                )
        # parse_preview_left numbers the screen rows; the kifu's pick indexes ally.six, which
        # skips unreadable rows, so convert through the species.
        ally_pick_indices = pick_rows_to_six(parsed_rows, pick_rows, ally_six)

    foe_six: list[str] = []
    if foe_six_hint:
        for name in foe_six_hint:
            sid = rdict.match_species(name)
            if sid:
                foe_six.append(sid)
    elif vlm is not None and preview_last_named is not None:
        _pt, pframe = preview_last_named
        rcrop = pframe[
            PREVIEW_RIGHT_ROI[1] : PREVIEW_RIGHT_ROI[3], PREVIEW_RIGHT_ROI[0] : PREVIEW_RIGHT_ROI[2]
        ]
        try:
            reply = vlm.ask_image(encode_png(rcrop), _PREVIEW_OPP_PROMPT)
            m = re.search(r"\[[\s\S]*?\]", reply)
            if m:
                for raw_name in json.loads(m.group(0)):
                    sid = rdict.match_species(str(raw_name))
                    if sid and sid not in foe_six:
                        foe_six.append(sid)
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"VLM での選出画面相手6体認識に失敗しました: {exc}")

    # Discover any additional species from select-screen plates (essential when API is off)
    for k, snap in enumerate(select_snaps):
        for sname in snap["plates"]:
            raw_name = ja_map.get(("select_name", k, sname), "")
            if sname.startswith("ally"):
                sid = rdict.match_species(raw_name, roster=ally_six or None)
                if sid and sid not in ally_six:
                    ally_six.append(sid)
            else:
                sid = rdict.match_species(raw_name, roster=foe_six or None)
                if sid and sid not in foe_six:
                    foe_six.append(sid)

    # Also discover from switch-in messages when API is off
    for k, (_st, _bt, _crop) in enumerate(msg_tr.segments):
        raw_msg = ja_map.get(("msg", k, "m"), "")
        if "繰り出し" in raw_msg or "くりたし" in normalize_ocr_ja(raw_msg):
            sid = rdict.find_species_in_text(raw_msg, roster=foe_six or None)
            if sid and sid not in foe_six:
                foe_six.append(sid)

    # ------------------------------------------------------------------ Parse select snapshots -> Turns
    # Keep first select snapshot per turn (ignore 2nd pokemon selection screen of the same turn)
    turns: list[dict[str, Any]] = []
    ally_max_hp: dict[str, int] = {}

    for k, snap in enumerate(select_snaps):
        if not snap["isNewTurn"] and turns:
            # Update max_hp / missing plates if the 2nd select screen has clearer readings
            continue
        board_slots: dict[str, dict[str, Any]] = {}
        for sname, pdata in snap["plates"].items():
            side = "ally" if sname.startswith("ally") else "opponent"
            roster = ally_six if side == "ally" else foe_six
            raw_name = ja_map.get(("select_name", k, sname), "")
            sid = rdict.match_species(raw_name, roster=roster or None)
            raw_hp = en_map.get(("select_hp", k, sname), "")
            entry: dict[str, Any] = {
                "species": sid,
                "barPct": pdata["barPct"],
                "barColor": pdata["color"],
                "rawName": raw_name.strip(),
                "rawHp": raw_hp.strip(),
            }
            if side == "ally":
                parsed = parse_ally_hp(raw_hp, bar_pct=pdata["barPct"], max_hint=ally_max_hp.get(sid or ""))
                if parsed is not None:
                    entry["hp"], entry["maxhp"] = parsed
                    if sid:
                        ally_max_hp[sid] = parsed[1]
            else:
                pct = parse_opp_hp_percent(raw_hp, bar_pct=pdata["barPct"], bar_color=pdata["color"])
                # A Pokemon standing on the field at move-selection is alive (>= 1% HP)
                entry["hpPercent"] = 1 if pct == 0 else pct
            board_slots[sname] = entry

        field_raw = ja_map.get(("select_field", k, "f"), "")
        turns.append(
            {
                "turn": len(turns) + 1,
                "selectTime": round(snap["startT"], 2),
                "boardStart": {
                    "slots": board_slots,
                    "fieldBanner": parse_field_banner(field_raw),
                    "rawFieldBanner": field_raw.strip(),
                },
                "events": [],
            }
        )

    # Fallback: if no select screen was found (e.g. clipped video), create Turn 1
    if not turns:
        turns.append(
            {"turn": 1, "selectTime": 0.0, "boardStart": {"slots": {}, "fieldBanner": []}, "events": []}
        )
        warnings.append("コマンド選択画面が検出できなかったため、全体を 1 ターンとして出力しました")

    # ------------------------------------------------------------------ Parse battle events & assign to turns
    raw_events: list[dict[str, Any]] = []
    for k, (st, _bt, _crop) in enumerate(msg_tr.segments):
        txt = ja_map.get(("msg", k, "m"), "")
        if not txt.strip():
            continue
        # Ignore pre-battle messages before the first turn's select screen
        if turns and st < turns[0]["selectTime"]:
            continue
        raw_events.extend(
            parse_message_event(txt, rdict, ally_roster=ally_six, foe_roster=foe_six, t_sec=round(st, 2))
        )

    for k, (st, _bt, _crop) in enumerate(bl_tr.segments):
        if turns and st < turns[0]["selectTime"]:
            continue
        txt = ja_map.get(("banner_ally", k, "l"), "")
        ev = parse_banner_event(txt, "ally", rdict, roster=ally_six, t_sec=round(st, 2))
        if ev is not None:
            raw_events.append(ev)

    for k, (st, _bt, _crop) in enumerate(br_tr.segments):
        if turns and st < turns[0]["selectTime"]:
            continue
        txt = ja_map.get(("banner_opp", k, "r"), "")
        ev = parse_banner_event(txt, "opponent", rdict, roster=foe_six, t_sec=round(st, 2))
        if ev is not None:
            raw_events.append(ev)

    # Stabilized in-battle HP readings
    for k, hsnap in enumerate(hp_snaps):
        if turns and hsnap["t"] < turns[0]["selectTime"]:
            continue
        side = hsnap["side"]
        roster = ally_six if side == "ally" else foe_six
        raw_name = ja_map.get(("hp_name", k, hsnap["slotKey"]), "")
        sid = rdict.match_species(raw_name, roster=roster or None)
        if sid is None:
            continue
        raw_hp = en_map.get(("hp_val", k, hsnap["slotKey"]), "")
        ev_hp: dict[str, Any] = {
            "t": round(hsnap["t"], 2),
            "kind": "hp-observed",
            "side": side,
            "slot": hsnap["slot"],
            "species": sid,
            "barPct": hsnap["barPct"],
            "barColor": hsnap["color"],
        }
        if side == "ally":
            parsed = parse_ally_hp(raw_hp, bar_pct=hsnap["barPct"], max_hint=ally_max_hp.get(sid))
            if parsed is not None:
                ev_hp["hp"], ev_hp["maxhp"] = parsed
                ally_max_hp[sid] = parsed[1]
            else:
                continue
        else:
            ev_hp["hpPercent"] = parse_opp_hp_percent(
                raw_hp, bar_pct=hsnap["barPct"], bar_color=hsnap["color"]
            )
        raw_events.append(ev_hp)

    raw_events.sort(key=lambda e: (e["t"], 0 if e["kind"] != "hp-observed" else 1))

    # Deduplicate consecutive identical semantic events within 3.5s
    deduped: list[dict[str, Any]] = []
    for ev in raw_events:
        if deduped:
            prev = deduped[-1]
            same_key = (
                prev.get("kind") == ev.get("kind")
                and prev.get("side") == ev.get("side")
                and prev.get("species") == ev.get("species")
                and prev.get("move") == ev.get("move")
                and prev.get("ability") == ev.get("ability")
                and prev.get("item") == ev.get("item")
                and prev.get("effect") == ev.get("effect")
                and ev["kind"] != "hp-observed"
            )
            if same_key and (ev["t"] - prev["t"]) <= 4.0:
                continue
        deduped.append(ev)

    # Assign events to turns based on selectTime boundaries
    for ev in deduped:
        target_turn = turns[0]
        for turn in turns:
            if ev["t"] >= turn["selectTime"]:
                target_turn = turn
            else:
                break
        target_turn["events"].append(ev)

    # Merge empty select-screen splits (e.g. left-mon -> right-mon / check status inside the same turn)
    action_kinds = {
        "move",
        "mega",
        "faint",
        "switch",
        "field",
        "stat-change",
        "status",
        "type-change",
        "recoil",
        "lifeorb-recoil",
        "protected",
        "endured",
        "match-end",
    }
    merged_turns: list[dict[str, Any]] = []
    carry_board: dict[str, Any] | None = None
    for turn in turns:
        has_action = any(ev["kind"] in action_kinds for ev in turn["events"])
        if not has_action and len(turns) > 1:
            # Keep the cleanest boardStart snapshot (preferring more identified species)
            if carry_board is None:
                carry_board = turn["boardStart"]
            else:
                prev_cnt = sum(1 for v in carry_board["slots"].values() if v.get("species"))
                cur_cnt = sum(1 for v in turn["boardStart"]["slots"].values() if v.get("species"))
                if cur_cnt >= prev_cnt:
                    carry_board = turn["boardStart"]
            continue
        if carry_board is not None:
            # Fill missing species/HP from an earlier select snap of the same turn
            for sk, sv in carry_board["slots"].items():
                cur_slot = turn["boardStart"]["slots"].get(sk)
                if cur_slot is None:
                    turn["boardStart"]["slots"][sk] = sv
                else:
                    if not cur_slot.get("species") and sv.get("species"):
                        cur_slot["species"] = sv["species"]
                    if cur_slot.get("hp") is None and sv.get("hp") is not None:
                        cur_slot["hp"] = sv["hp"]
                        cur_slot["maxhp"] = sv.get("maxhp")
            if not turn["boardStart"]["fieldBanner"] and carry_board["fieldBanner"]:
                turn["boardStart"]["fieldBanner"] = carry_board["fieldBanner"]
            carry_board = None
        turn["turn"] = len(merged_turns) + 1
        merged_turns.append(turn)
    if merged_turns:
        turns = merged_turns

    # Carry forward cleaner OCR opponent HP% across turn boundaries when select-screen HP OCR was blank,
    # and fix 0% -> 1% on hp-observed immediately followed by an 'endured' (Sturdy / Focus Sash) event.
    last_opp_hp_ocr: dict[str, int] = {}
    for turn in turns:
        for sname, sinfo in turn["boardStart"]["slots"].items():
            if not sname.startswith("opp"):
                continue
            sid = sinfo.get("species")
            if not sid:
                continue
            if sinfo.get("rawHp"):
                if sinfo.get("hpPercent") is not None:
                    last_opp_hp_ocr[sid] = int(sinfo["hpPercent"])
            elif sid in last_opp_hp_ocr:
                prev_pct = last_opp_hp_ocr[sid]
                bar_pct = float(sinfo.get("barPct") or 0.0)
                if abs(prev_pct - bar_pct) <= 3.5:
                    sinfo["hpPercent"] = prev_pct

        evs = turn["events"]
        for i, ev in enumerate(evs):
            if ev["kind"] == "hp-observed" and ev.get("side") == "opponent" and ev.get("species"):
                sid = ev["species"]
                # If an 'endured' event follows for the same species in this turn, HP is 1 (not 0)
                if ev.get("hpPercent") == 0 and any(
                    nxt.get("kind") == "endured" and nxt.get("species") == sid for nxt in evs[i + 1 : i + 6]
                ):
                    ev["hpPercent"] = 1
                if ev.get("hpPercent") is not None:
                    last_opp_hp_ocr[sid] = int(ev["hpPercent"])
            elif ev["kind"] in ("faint", "switch") and ev.get("side") == "opponent" and ev.get("species"):
                last_opp_hp_ocr.pop(ev["species"], None)

    # ------------------------------------------------------------------ Summarize observed sets & result
    observed: dict[str, dict[str, dict[str, Any]]] = {"ally": {}, "opponent": {}}

    def obs_entry(side: str, sid: str) -> dict[str, Any]:
        return observed[side].setdefault(
            sid, {"species": sid, "moves": [], "ability": None, "item": None, "mega": False}
        )

    for sid, item in ally_preview_items.items():
        obs_entry("ally", sid)["item"] = item

    match_result: str | None = None
    ally_seen: list[str] = []
    foe_seen: list[str] = []

    for turn in turns:
        for sname, sinfo in turn["boardStart"]["slots"].items():
            sid = sinfo.get("species")
            if not sid:
                continue
            if sname.startswith("ally"):
                if sid not in ally_seen:
                    ally_seen.append(sid)
                obs_entry("ally", sid)
            else:
                if sid not in foe_seen:
                    foe_seen.append(sid)
                obs_entry("opponent", sid)

        for ev in turn["events"]:
            kind = ev["kind"]
            side = ev.get("side")
            sid = ev.get("species")
            if kind == "match-end" and match_result is None:
                match_result = ev["result"]
            if side in ("ally", "opponent") and sid:
                seen_list = ally_seen if side == "ally" else foe_seen
                if sid not in seen_list:
                    seen_list.append(sid)
                ent = obs_entry(side, sid)
                if kind == "move" and ev.get("move") and ev["move"] not in ent["moves"]:
                    ent["moves"].append(ev["move"])
                elif kind == "ability" and ev.get("ability"):
                    ent["ability"] = ev["ability"]
                elif kind == "item" and ev.get("item"):
                    ent["item"] = ev["item"]
                elif kind == "mega":
                    ent["mega"] = True
                elif kind == "type-change" and not ent["ability"]:
                    sp_obj = reg.species.get(sid)
                    if sp_obj is not None:
                        legal_abs = {to_id(a) for a in sp_obj.abilities}
                        for ab_id in ("protean", "libero"):
                            if ab_id in legal_abs:
                                ent["ability"] = ab_id
                                break

    # Order ally_pick_indices so Turn 1 leads come first when badge digits were unreadable
    if ally_pick_indices and turns:
        t1_slots = turns[0]["boardStart"]["slots"]
        lead_sps = [
            t1_slots[k].get("species")
            for k in ("ally_left", "ally_right")
            if k in t1_slots and t1_slots[k].get("species")
        ]
        lead_idxs = [ally_six.index(sp) for sp in lead_sps if sp in ally_six]
        reordered = [i for i in lead_idxs if i in ally_pick_indices]
        reordered.extend(i for i in ally_pick_indices if i not in reordered)
        ally_pick_indices = reordered

    return {
        "kind": "pokecam-kifu",
        "version": 1,
        "regulation": reg.meta.format_id,
        "sourceVideo": video_path.name,
        "meta": {
            "fps": fps,
            "framesScanned": n_frames,
            "videoSeconds": round(n_frames / fps, 1),
            "scanSeconds": round(t_scan, 2),
            "ocrSeconds": round(t_ocr, 2),
            "ocrEngine": "winrt",
            "vlmModel": vlm.model if vlm is not None else None,
        },
        "result": match_result,
        "ally": {
            "six": ally_six,
            "pick": ally_pick_indices,
            "seen": ally_seen,
            "maxHp": ally_max_hp,
            "observed": observed["ally"],
        },
        "opponent": {
            "six": foe_six,
            "seen": foe_seen,
            "observed": observed["opponent"],
        },
        "turns": turns,
        "warnings": warnings,
    }


def write_kifu(path: Path, kifu: dict[str, Any]) -> None:
    """Write kifu JSON as LF UTF-8 bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(kifu, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


__all__ = [
    "DEFAULT_ANTHROPIC_MODEL",
    "DEFAULT_FPS",
    "AnthropicVlm",
    "OpenAICompatVlm",
    "RegulationDict",
    "VlmClient",
    "encode_png",
    "extract_video",
    "normalize_ocr_ja",
    "parse_ally_hp",
    "parse_banner_event",
    "parse_field_banner",
    "parse_message_event",
    "parse_opp_hp_percent",
    "resolve_anthropic_auth",
    "write_kifu",
]

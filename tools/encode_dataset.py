"""Encodes self-play games into arrays once, so training does not re-parse 1.2 GB of JSON.

Encoding is per directory and cached. A generation is written once and never changes, so
re-encoding the whole pool every time a new one lands is work that grows with the square
of the number of generations: 46,604 games took 169 seconds, and at the 800,000 games this
is heading for it would be well over an hour on every single training run. Each directory
gets its own `-encoded.npz`, and the pool is the concatenation.

A cached shard is reused only when the directory's files still have exactly the byte sizes
they had when it was written, and when the vocabulary and the filtering arguments match.
Self-play files are append-only, so a worker that wrote more games after the shard was
built shows up as a size change and the shard is rebuilt. `--force` rebuilds regardless.

Also the place where the dataset's own properties get printed before anything is trained
on it: how many games, how the outcomes are balanced, how many decisions offered a real
choice, and which volatiles the encoder did not recognise. A volatile in the `other`
bucket is a feature the network cannot see, so the count is worth reading rather than
discovering later as unexplained error.

The per-game loop runs in the port (`pokeuraou-engine encode-games`, IKA-347): reading the
JSON, rebuilding the positions and encoding them were 85% of the 225 seconds
`data/selfplay-mc0` took here, and the arrays it hands back are the same bytes this file's
own loop writes (`--engine python`, kept as the reference the port is compared against).
`--jobs N` reads N files at once; the npz itself is still written here.

    uv run --group learn python tools/encode_dataset.py --dir data/selfplay-gen1
    uv run --group learn python tools/encode_dataset.py \
        --dir data/selfplay-gen5 data/selfplay-gen6 data/selfplay-gen7 \
        --out data/selfplay-fresh-encoded.npz
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pokeuraou import engine_client
from pokeuraou.encode import ENCODING_REVISION, Encoded, Encoder
from pokeuraou.packed import AsType, NpzMember
from pokeuraou.payoff import HP_SHARE
from pokeuraou.position import Position
from pokeuraou.provenance import SELF_PLAY
from pokeuraou.regulation import load_regulation
from pokeuraou.value import Dataset, concat_datasets, load_dataset, save_dataset


def shard_path(directory: Path) -> Path:
    return directory.parent / f"{directory.name}-encoded.npz"


def sources_of(directory: Path) -> list[list[Any]]:
    """What the directory holds right now: each file's name and size, sorted.

    Size rather than mtime. A checkout, a copy or a touch moves mtime without changing a
    byte, and would throw away an hour of encoding for nothing; a generation worker that
    appends more games does change the size. The one thing this misses -- a file rewritten
    to exactly its old length -- does not happen to append-only JSONL.
    """
    return [[p.name, p.stat().st_size] for p in sorted(directory.glob("*.jsonl"))]


#: Every key `encode_dir` puts in a shard's meta. A shard whose meta was written before a
#: key existed is not a shard this code would write, so it is re-encoded rather than
#: merged into a summary that silently omits it.
META_KEYS = (
    "sources",
    "kinds_filter",
    "limit",
    "meta_keys",
    "games",
    "search_limits",
    "provenances",
    "engines",
    "objectives",
    "information",
    "selections",
    "branching",
    "foe_names",
    "format_id",
    "source_dir",
    "unknown_volatiles",
    "vocab_fingerprint",
    "encoding_revision",
)


def _lacks_foe_values(cache: Path, directory: Path, sources: list[list[Any]]) -> bool:
    """A shard without `foe_search_value` over games that record `foeSearchValue`.

    Only such a shard is stale for the column: every game before IKA-127 has no value to
    read, so re-encoding one would write NaN where the cache already means "none". The
    first line of each file is enough -- a file is written by one build.
    """
    try:
        with np.load(cache, allow_pickle=False) as data:
            if "foe_search_value" in data.files:
                return False
    except (ValueError, OSError):
        return True
    for name, _size in sources:
        with (directory / name).open(encoding="utf-8") as handle:
            if '"shownIdentities"' in handle.readline():
                return True
    return False


def _lacks_full_search(cache: Path, directory: Path, sources: list[list[Any]]) -> bool:
    """A shard without `full_search` over games that record `fullSearch` (M-SM self-play).

    As `_lacks_foe_values`: a pool before M-SM has no column to write, so only a shard of
    games that do record it is stale for it. The first line of each file is enough.
    """
    try:
        with np.load(cache, allow_pickle=False) as data:
            if "full_search" in data.files:
                return False
    except (ValueError, OSError):
        return True
    for name, _size in sources:
        with (directory / name).open(encoding="utf-8") as handle:
            if '"fullSearch"' in handle.readline():
                return True
    return False


@dataclass
class Games:
    """One directory's finished games, encoded, and the counts its meta is made of."""

    encoder: Encoder
    dataset: Dataset
    games: int
    search_limits: Counter[str]
    provenances: Counter[str]
    engines: Counter[str]
    objectives: Counter[str]
    selections: Counter[str]
    information: Counter[str]
    branching: Counter[int]
    #: The port's header line (`--engine rust` only).
    port: dict[str, Any] | None = None


def _first_format(directory: Path, sources: list[list[Any]]) -> str | None:
    """The format of the first finished game, which is what the Python loop built for."""
    for name, _size in sources:
        with (directory / name).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("outcome") is not None:
                    return record["decisions"][0]["position"]["format"]
    return None


#: A missing key, as against one present with the value null.
_ABSENT = object()

_ENCODED_ARRAYS = ("species", "ability", "item", "moves", "mon", "mask", "side", "field")


def _meta_keys(field: str, pairs: list[list[Any]]) -> Counter[str]:
    """A meta counter from the port's (raw JSON text or null, count) pairs.

    The port does not decide what a field's value *means*: it hands over each distinct
    raw text in the order it was first met, and this applies the same `.get(key,
    default)`, `or {}` and `str()` the Python loop applied to the parsed record.
    """
    out: Counter[str] = Counter()
    for raw, count in pairs:
        value = _ABSENT if raw is None else json.loads(raw)
        if field == "provenance":
            key = ({} if value is _ABSENT else (value or {})).get("kind", SELF_PLAY)
        elif field == "engine":
            key = str(({} if value is _ABSENT else (value or {})).get("sources", "unrecorded"))
        else:
            default = {"selectionSource": "uniform", "information": "open"}.get(field)
            key = str(default if value is _ABSENT else value)
        out[key] += count
    return out


def _read_rust(
    directory: Path, sources: list[list[Any]], args: argparse.Namespace
) -> Games | None:
    """The same loop in the port (`encode-games`), its arrays read straight into numpy."""
    format_id = args.regulation or _first_format(directory, sources)
    if format_id is None:
        return None
    return read_rust_files(format_id, [directory / name for name, _size in sources], args)


def read_rust_files(
    format_id: str, files: list[Path], args: argparse.Namespace, extra: list[str] | None = None
) -> Games | None:
    """`encode-games` over `files` in order; `extra` are more of its arguments (Phase D-1's
    ``--policy-out``, `tools/encode_vpq.py`). `args` gives ``jobs``, ``limit`` and ``kinds``."""
    reg = load_regulation(format_id)
    encoder = Encoder(reg)
    print(
        f"encoding for {encoder.vocab.format_id} "
        f"(vocab {encoder.vocab.fingerprint()}), widths {encoder.widths}"
    )
    engine_client.require_current_binary()
    command = [
        str(engine_client.binary_path()),
        "encode-games",
        str(reg.source),
        "--jobs",
        str(args.jobs),
    ]
    if args.limit:
        command += ["--limit", str(args.limit)]
    for kind in args.kinds or []:
        command += ["--kind", kind]
    command += [*(extra or []), "--", *(str(path) for path in files)]
    arrays: dict[str, np.ndarray] = {}
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        assert process.stdout is not None
        line = process.stdout.readline()
        header = json.loads(line) if line else None
        if header is not None:
            n, m = header["decisions"], header["monsPerSide"]
            shapes = {
                "species": (n, 2, m),
                "ability": (n, 2, m),
                "item": (n, 2, m),
                "moves": (n, 2, m, 4),
                "mon": (n, 2, m, header["monWidth"]),
                "mask": (n, 2, m),
                "side": (n, 2, header["sideWidth"]),
                "field": (n, header["fieldWidth"]),
            }
            for name, dtype in header["arrays"]:
                array = np.empty(shapes.get(name, (n,)), dtype=np.dtype(dtype))
                view = memoryview(array.reshape(-1).view(np.uint8))
                got = 0
                while got < len(view):
                    read = process.stdout.readinto(view[got:])
                    if not read:
                        break
                    got += read
                if got != len(view):
                    raise SystemExit(f"encode-games stopped inside {name} ({got} of {len(view)} bytes)")
                arrays[name] = array.astype(array.dtype.newbyteorder("="), copy=False)
            if process.stdout.read(1):
                raise SystemExit("encode-games wrote more than its header declared")
    if process.returncode != 0 or header is None:
        raise SystemExit(f"encode-games failed (exit {process.returncode}); see above")
    if header.get("control"):
        print("  (the port was built with ika347-control: the turn feature is one slot along)")
    widths = {"mon": header["monWidth"], "side": header["sideWidth"], "field": header["fieldWidth"]}
    if widths != encoder.widths:
        raise SystemExit(f"the port encodes widths {widths}, this encoder {encoder.widths}")
    if header["games"] == 0 or header["decisions"] == 0:
        return None
    meta = header["meta"]
    encoded = Encoded(
        **{name: arrays[name] for name in _ENCODED_ARRAYS},
        unknown_volatiles=dict(header["unknownVolatiles"]),
    )
    return Games(
        encoder=encoder,
        dataset=Dataset(
            encoded=encoded,
            outcome=arrays["outcome"],
            game=arrays["game"],
            turn=arrays["turn"],
            search_value=arrays["search_value"],
            hp_share=arrays["hp_share"],
            kind=arrays["kind"],
            foe=arrays["foe"],
            foe_names=tuple("?" if raw is None else json.loads(raw) for raw in header["foeLabels"]),
            foe_search_value=arrays["foe_search_value"],
            # Present only when a game of these files recorded `fullSearch`.
            full_search=arrays.get("full_search", np.zeros(0, dtype=bool)),
        ),
        games=header["games"],
        search_limits=_meta_keys("searchLimit", meta["searchLimit"]),
        provenances=_meta_keys("provenance", meta["provenance"]),
        engines=_meta_keys("engine", meta["engine"]),
        objectives=_meta_keys("searchObjective", meta["searchObjective"]),
        selections=_meta_keys("selectionSource", meta["selectionSource"]),
        information=_meta_keys("information", meta["information"]),
        branching=Counter({int(k): v for k, v in header["branching"]}),
        port=header,
    )


def _read_python(
    directory: Path, sources: list[list[Any]], args: argparse.Namespace
) -> Games | None:
    """The loop as it ran here until IKA-347: the reference `_read_rust` is held to."""
    encoder: Encoder | None = None
    pending: list[Position] = []
    chunks: list[Encoded] = []
    outcomes: list[float] = []
    games: list[int] = []
    turns: list[int] = []
    #: The value the generating search reported. Named `proxies` when that was hp-share;
    #: it has been the previous model's searched value since generation 2.
    proxies: list[float] = []
    #: Side 1's own value in side 0's units (`foeSearchValue`, IKA-127), NaN where the
    #: decision carries none. Kept beside `proxies` so a target that mixes both seats'
    #: opinions can be tried without re-reading the JSON; nothing trains on it yet.
    foe_values: list[float] = []
    #: M-SM's playout cap (``fullSearch``, Milestone 2B-1): True on a full search's move
    #: decision, False elsewhere; kept only when some decision of these files records it.
    full_searches: list[bool] = []
    has_full_search = False
    #: The parameter-free hp-share of the position, which is what "is a learned value
    #: function worth having" is measured against.
    hp_shares: list[float] = []
    kinds: list[int] = []
    foes: list[int] = []
    foe_names: list[str] = []
    foe_index: dict[str, int] = {}
    branching: Counter[int] = Counter()
    search_limits: Counter[str] = Counter()
    provenances: Counter[str] = Counter()
    engines: Counter[str] = Counter()
    objectives: Counter[str] = Counter()
    selections: Counter[str] = Counter()
    information: Counter[str] = Counter()
    unknown: Counter[str] = Counter()
    game_id = 0

    def flush() -> None:
        nonlocal pending
        if not pending or encoder is None:
            return
        piece = encoder.encode_positions(pending)
        unknown.update(piece.unknown_volatiles)
        chunks.append(piece)
        pending = []

    for name, _size in sources:
        with (directory / name).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue  # a run still in flight can leave a partial last line
                if record.get("outcome") is None:
                    continue
                if args.limit and game_id >= args.limit:
                    break
                if encoder is None:
                    format_id = args.regulation or record["decisions"][0]["position"]["format"]
                    encoder = Encoder(load_regulation(format_id))
                    print(
                        f"encoding for {encoder.vocab.format_id} "
                        f"(vocab {encoder.vocab.fingerprint()}), widths {encoder.widths}"
                    )
                # Where the game came from. Self-play is the default and the only thing
                # that existed before the head-to-head tools started recording; a match
                # game has real outcomes but a *mismatched* pair of agents, so a dataset
                # that silently mixes them would blur what the value is conditional on.
                kind = (record.get("provenance") or {}).get("kind", SELF_PLAY)
                if args.kinds and kind not in args.kinds:
                    continue
                provenances[kind] += 1
                search_limits[str(record.get("searchLimit"))] += 1
                objectives[str(record.get("searchObjective"))] += 1
                selections[str(record.get("selectionSource", "uniform"))] += 1
                information[str(record.get("information", "open"))] += 1
                engine = record.get("engine") or {}
                engines[str(engine.get("sources", "unrecorded"))] += 1
                label = record.get("foeArchetype", "?")
                if label not in foe_index:
                    foe_index[label] = len(foe_names)
                    foe_names.append(label)
                for decision in record["decisions"]:
                    # Converted once and used twice: the encoder took JSON and converted
                    # it internally, so this moves the conversion rather than adding one,
                    # and hp-share needs the same object.
                    position = Position.from_json(decision["position"])
                    pending.append(position)
                    outcomes.append(float(record["outcome"]))
                    games.append(game_id)
                    turns.append(int(decision["turn"]))
                    proxies.append(float(decision["searchValue"]))
                    foe_value = decision.get("foeSearchValue")
                    foe_values.append(float("nan") if foe_value is None else float(foe_value))
                    if "fullSearch" in decision:
                        has_full_search = True
                    full_searches.append(bool(decision.get("fullSearch", False)))
                    hp_shares.append(float(HP_SHARE(position)))
                    kinds.append(0 if decision["kind"] == "move" else 1)
                    foes.append(foe_index[label])
                    branching[len(decision["ownActions"])] += 1
                    if len(pending) >= args.chunk:
                        flush()
                game_id += 1
        if args.limit and game_id >= args.limit:
            break
    flush()

    if encoder is None or not chunks:
        return None
    encoded = Encoded(
        species=np.concatenate([c.species for c in chunks]),
        ability=np.concatenate([c.ability for c in chunks]),
        item=np.concatenate([c.item for c in chunks]),
        moves=np.concatenate([c.moves for c in chunks]),
        mon=np.concatenate([c.mon for c in chunks]),
        mask=np.concatenate([c.mask for c in chunks]),
        side=np.concatenate([c.side for c in chunks]),
        field=np.concatenate([c.field for c in chunks]),
        unknown_volatiles=dict(unknown),
    )
    return Games(
        encoder=encoder,
        dataset=Dataset(
            encoded=encoded,
            outcome=np.array(outcomes, dtype=np.float32),
            game=np.array(games, dtype=np.int32),
            turn=np.array(turns, dtype=np.int16),
            search_value=np.array(proxies, dtype=np.float32),
            hp_share=np.array(hp_shares, dtype=np.float32),
            kind=np.array(kinds, dtype=np.int8),
            foe=np.array(foes, dtype=np.int32),
            foe_names=tuple(foe_names),
            foe_search_value=np.array(foe_values, dtype=np.float32),
            full_search=(
                np.array(full_searches, dtype=bool) if has_full_search else np.zeros(0, dtype=bool)
            ),
        ),
        games=game_id,
        search_limits=search_limits,
        provenances=provenances,
        engines=engines,
        objectives=objectives,
        selections=selections,
        information=information,
        branching=branching,
    )


def _packed(dataset: Dataset) -> Dataset:
    """The dataset with its big arrays in `load_dataset`'s packed forms (same values).

    Ids in the narrowest integer type, float arrays of two or more axes as `PackedFloat`:
    the rule `value._read_packed` applies to a file, applied to arrays in memory.
    """
    from dataclasses import replace

    from pokeuraou.packed import CHUNK_ROWS, PackedFloat, narrow_ints

    def small(array: np.ndarray) -> Any:
        if array.dtype.kind in "iu":
            chunks = (array[i : i + CHUNK_ROWS] for i in range(0, len(array), CHUNK_ROWS))
            return narrow_ints(chunks, len(array), array.shape[1:])
        if array.dtype == np.float32 and array.ndim >= 2:
            return PackedFloat.from_array(array)
        return array

    e = dataset.encoded
    encoded = Encoded(
        **{name: small(getattr(e, name)) for name in _ENCODED_ARRAYS},
        unknown_volatiles=e.unknown_volatiles,
    )
    return replace(dataset, encoded=encoded)


def _read_in_parts(
    directory: Path,
    sources: list[list[Any]],
    args: argparse.Namespace,
    read: Any,  # noqa: ANN401 - _read_rust or _read_python
    parts: int,
) -> Games | None:
    """`read` over `parts` runs of the directory's files in order, joined (IKA-427).

    One generation of 400,000 games is 13.6 GB of dense per-Pokemon features at encoding
    revision 2 and more at revision 3; read whole, it does not fit beside a training run
    in 31 GB. Each run of files is read dense, packed (`_packed`, a fifth of the size) and
    let go, and the packed runs are joined. The files are taken in `sources_of`'s order
    and `concat_datasets` numbers the games on from the run before, so the shard holds the
    same games, numbers and values as a single read.
    """
    from pokeuraou.value import concat_datasets

    pieces: list[Games] = []
    for q in range(parts):
        group = sources[q * len(sources) // parts : (q + 1) * len(sources) // parts]
        got = read(directory, group, args)
        print(f"  part {q + 1}/{parts}: {len(group)} files, "
              f"{0 if got is None else len(got.dataset):,} decisions", flush=True)
        if got is not None:
            got.dataset = _packed(got.dataset)
            pieces.append(got)
    if not pieces:
        return None

    def total(name: str) -> Counter[Any]:
        out: Counter[Any] = Counter()
        for piece in pieces:
            out.update(getattr(piece, name))
        return out

    return Games(
        encoder=pieces[0].encoder,
        dataset=concat_datasets([piece.dataset for piece in pieces]),
        games=sum(piece.games for piece in pieces),
        search_limits=total("search_limits"),
        provenances=total("provenances"),
        engines=total("engines"),
        objectives=total("objectives"),
        selections=total("selections"),
        information=total("information"),
        branching=total("branching"),
    )


def shard_want(sources: list[list[Any]], args: argparse.Namespace) -> dict[str, Any]:
    """The meta keys a cached shard must match to be reused."""
    want: dict[str, Any] = {
        "sources": sources,
        "kinds_filter": sorted(args.kinds) if args.kinds else None,
        "limit": args.limit,
    }
    # A cache is also stale when it predates a FIELD, not only when its games changed.
    #
    # `information` -- what the search could see -- was added on 2026-09-18, and
    # `data/selfplay-gen11L-encoded.npz` was written the day before. The three keys above
    # all still matched, so it would have been reused; `merged()` skips a missing key, so
    # a 24,000-game hidden pool would have been described as 12,000 hidden. The field the
    # whole hidden-versus-open experiment turns on, wrong by half, in the meta of the
    # model that experiment produces.
    #
    # So the cache records which keys it was written with, and any old shard is missing
    # that and re-encodes once. Cheap: a shard is a few minutes, and the alternative is a
    # model whose record describes a pool it was not trained on.
    want["meta_keys"] = sorted(META_KEYS)
    # And stale when a column changed meaning under it. The games are the same bytes and
    # every key above still matches, but `can_mega` was read off a slot number until
    # IKA-121 -- a shard from before it would hand the next generation the old feature
    # beside new shards that have the new one.
    want["encoding_revision"] = ENCODING_REVISION
    return want


def shard_meta(directory: Path, want: dict[str, Any], read_games: Games) -> dict[str, Any]:
    """A shard's meta: `want`, the vocabulary and the games' counts."""
    encoder = read_games.encoder
    game_id = read_games.games
    search_limits = read_games.search_limits
    provenances = read_games.provenances
    engines = read_games.engines
    objectives = read_games.objectives
    information = read_games.information
    selections = read_games.selections
    branching = read_games.branching
    return {
        **want,
        "format_id": encoder.vocab.format_id,
        "vocab_fingerprint": encoder.vocab.fingerprint(),
        "source_dir": str(directory),
        "games": game_id,
        "search_limits": dict(search_limits),
        "provenances": dict(provenances),
        # Which build of the engine played these games. Recorded per shard because a
        # dataset that spans an engine fix needs to be able to say where the seam is.
        "engines": dict(engines),
        # Which leaf produced `search_value`. A `value:<model>` leaf makes it a win
        # probability; `hp-share` makes it a share of remaining HP, which is a different
        # quantity on the same [0, 1] scale and cannot be mixed into a win-probability
        # target. The TD target refuses a pool that mixes the two, and this is how it
        # knows.
        "objectives": dict(objectives),
        # What the search could see while these games were played. A value trained
        # on omniscient play predicts omniscient play: on place 109 the leaf claims
        # 62.8%, open play returns 59.2% and hidden-bench play 50.0%. The pool that
        # taught it is the only place that answers which of those it meant.
        "information": dict(information),
        # What this shard's meta was written with, so a later reader can tell a shard
        # that says `{"open": 0}` from one written before the key existed.
        "meta_keys": sorted(META_KEYS),
        # How the four of six were chosen. The axis that separates generation 8 from
        # every generation before it, and the one a pooled dataset would otherwise lose:
        # drawing the selection from the cached equilibrium instead of uniformly is worth
        # +18.9 points, so "how much of this pool is book-selected" is a question about
        # the data's quality, not its bookkeeping.
        "selections": dict(selections),
        # How many actions each decision offered. Kept in the shard because it is a
        # property of the games, not of the arrays, and re-deriving it would mean
        # re-reading the JSON that the shard exists to avoid re-reading.
        "branching": {str(k): v for k, v in sorted(branching.items())},
    }


def encode_dir(
    directory: Path, args: argparse.Namespace, *, load: bool = True
) -> tuple[Dataset | None, dict[str, Any]]:
    """Encodes one directory of games, or reads back the cache if it is still valid.

    With ``load=False`` (a cacheable run only) the dataset is not handed back: a current
    shard is not read, and a fresh one is let go once written. `main` then joins the
    shards from the files a chunk at a time (`write_joined`, IKA-430).
    """
    if not load and (args.limit or args.kinds):
        raise ValueError("load=False needs a cached shard, and a filtered run writes none")
    cache = shard_path(directory)
    sources = sources_of(directory)
    if not sources:
        raise SystemExit(f"no games in {directory}")
    want = shard_want(sources, args)
    # A filtered run does not get a cache, in either direction. `--limit 50` is a
    # debugging flag, and letting it write `data/selfplay-gen7-encoded.npz` would replace
    # a full generation with fifty games under a name that says otherwise -- a trap that
    # would be sprung an hour later by a training run that read the file and believed it.
    cacheable = not args.limit and not args.kinds
    if cacheable and cache.exists() and not args.force:
        try:
            have = json.loads(str(np.load(cache, allow_pickle=False)["meta_json"]))
        except (KeyError, ValueError, OSError):
            have = {}
        if (
            all(have.get(k) == v for k, v in want.items())
            and not _lacks_foe_values(cache, directory, sources)
            and not _lacks_full_search(cache, directory, sources)
        ):
            if not load:
                print(f"  {directory.name}: shard is current")
                return None, have
            # Read once and joined in memory: no mapped copy beside each shard (IKA-426).
            dataset = load_dataset(cache, cache=False)
            print(f"  {directory.name}: {len(dataset):,} decisions from cache")
            return dataset, have
        print(f"  {directory.name}: cache is stale, re-encoding")

    started = time.perf_counter()
    read = _read_python if args.engine == "python" else _read_rust
    parts = max(1, min(getattr(args, "parts", 1), len(sources)))
    if parts > 1:
        read_games = _read_in_parts(directory, sources, args, read, parts)
    else:
        read_games = read(directory, sources, args)
    if read_games is None:
        raise SystemExit(f"no finished games found in {directory}")
    dataset = read_games.dataset
    game_id = read_games.games
    meta = shard_meta(directory, want, read_games)
    if cacheable:
        save_dataset(cache, dataset, meta=meta)
    print(
        f"  {directory.name}: {game_id:,} games, {len(dataset):,} decisions "
        f"in {time.perf_counter() - started:.0f}s"
        + (f" -> {cache.name}" if cacheable else " (filtered run, not cached)")
    )
    return (dataset if load else None), meta


#: The per-decision columns of a shard: small enough to hold whole for a join.
_SMALL_ARRAYS = (
    "outcome", "game", "turn", "search_value", "hp_share", "kind", "foe", "foe_search_value",
    "full_search",
)


@dataclass
class Joined:
    """The small columns of shards joined as `concat_datasets` joins them.

    The big arrays (`_ENCODED_ARRAYS`) stay in the files; `write_joined` streams them.
    """

    shards: list[Path]
    small: dict[str, np.ndarray]
    foe_names: tuple[str, ...]
    unknown_volatiles: dict[str, int]


def join_small(shards: list[Path]) -> Joined:
    """`concat_datasets`' renumbering, on the small columns read from the shard files.

    ``game`` restarts at zero in each shard and is offset by the games before it; ``foe``
    indexes the shard's own ``foe_names`` and is remapped into one list in order of first
    appearance; a shard without ``foe_search_value`` is NaN there when another has it, and
    one without ``full_search`` is False there when another has it.
    """
    columns: dict[str, list[np.ndarray]] = {k: [] for k in _SMALL_ARRAYS}
    names: list[str] = []
    index: dict[str, int] = {}
    unknown: Counter[str] = Counter()
    offset = 0
    for path in shards:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta_json"]))
            arrays = {k: data[k] for k in _SMALL_ARRAYS if k in data.files}
        rows = len(arrays["outcome"])
        if len(arrays.get("hp_share", ())) != rows:
            raise SystemExit(
                f"{path} carries no hp_share; re-encode it rather than joining, because a "
                "zero there is a real value (the opponent has everything left)"
            )
        unknown.update(meta.get("unknown_volatiles") or {})
        remap = np.empty(len(meta["foe_names"]), dtype=np.int32)
        for i, name in enumerate(meta["foe_names"]):
            if name not in index:
                index[name] = len(names)
                names.append(name)
            remap[i] = index[name]
        game = arrays["game"]
        arrays["foe"] = remap[arrays["foe"]] if len(arrays["foe"]) else arrays["foe"]
        arrays["game"] = game.astype(np.int64) + offset
        offset += int(game.max()) + 1 if len(game) else 0
        for k in _SMALL_ARRAYS:
            columns[k].append(arrays.get(k, np.zeros(0, dtype=np.float32)))
    if len(shards) == 1:
        with np.load(shards[0], allow_pickle=False) as data:
            small = {k: data[k] for k in _SMALL_ARRAYS if k in data.files}
        small.setdefault("foe_search_value", np.zeros(0, dtype=np.float32))
        small.setdefault("full_search", np.zeros(0, dtype=bool))
        return Joined(list(shards), small, tuple(names), dict(unknown))
    small = {
        k: np.concatenate(columns[k])
        for k in _SMALL_ARRAYS
        if k not in ("foe_search_value", "full_search")
    }
    small["game"] = small["game"].astype(np.int32)
    small["foe"] = small["foe"].astype(np.int32)
    have = [len(f) == len(o) for f, o in zip(columns["foe_search_value"], columns["outcome"], strict=True)]
    small["foe_search_value"] = (
        np.concatenate(
            [
                f.astype(np.float32) if ok else np.full(len(o), np.nan, dtype=np.float32)
                for f, o, ok in zip(columns["foe_search_value"], columns["outcome"], have, strict=True)
            ]
        )
        if any(have)
        else np.zeros(0, dtype=np.float32)
    )
    has = [len(f) == len(o) for f, o in zip(columns["full_search"], columns["outcome"], strict=True)]
    small["full_search"] = (
        np.concatenate(
            [
                f.astype(bool) if ok else np.zeros(len(o), dtype=bool)
                for f, o, ok in zip(columns["full_search"], columns["outcome"], has, strict=True)
            ]
        )
        if any(has)
        else np.zeros(0, dtype=bool)
    )
    return Joined(list(shards), small, tuple(names), dict(unknown))


class _Streamed(AsType):
    """One big member of every shard, one after another, a chunk of rows at a time."""

    def __init__(self, shards: list[Path], key: str, dtype: Any = None) -> None:  # noqa: ANN401
        self.members = [NpzMember(p, key) for p in shards]
        dtypes = {m.dtype for m in self.members}
        tails = {m.shape[1:] for m in self.members}
        if len(dtypes) != 1 or len(tails) != 1:
            raise SystemExit(f"shards disagree on {key}: dtypes {dtypes}, row shapes {tails}")
        stored = np.dtype(dtypes.pop())
        self.dtype = stored if dtype is None else np.dtype(dtype)
        self.shape = (sum(m.shape[0] for m in self.members), *tails.pop())

    def chunks(self, rows: int | None = None) -> Any:  # noqa: ANN401 - an iterator of arrays
        for member in self.members:
            for chunk in member.chunks(rows):
                yield chunk if chunk.dtype == self.dtype else chunk.astype(self.dtype)


def write_joined(out: Path, joined: Joined, meta: dict[str, Any]) -> None:
    """The npz `save_dataset(out, concat_datasets(shards), meta)` writes, without the join.

    IKA-430: joining gen-0..4 in memory held 13 GB (IKA-427 §2.4). Here the big arrays go
    from each shard's file to the output a chunk of rows at a time, in the shards' order,
    and only the small columns are held. The members, their order, dtypes and the meta are
    the ones `save_dataset` writes (`tests/test_encode_join_streamed.py`).
    """
    from pokeuraou.packed import save_npz_streamed

    ids = ("species", "ability", "item", "moves")  # save_dataset writes ids as int64
    entries: dict[str, Any] = {
        k: _Streamed(joined.shards, k, np.int64 if k in ids else None) for k in _ENCODED_ARRAYS
    }
    # `save_dataset` writes `full_search` only when the pool has it; so does the join.
    entries.update({k: v for k, v in joined.small.items() if k != "full_search" or len(v)})
    entries["meta_json"] = np.asarray(
        json.dumps(
            {
                **meta,
                "foe_names": list(joined.foe_names),
                "unknown_volatiles": joined.unknown_volatiles,
            }
        )
    )
    save_npz_streamed(out, entries)


def _summary(metas: list[dict[str, Any]], small: dict[str, np.ndarray], foe_names: Any, unknown: Any) -> None:  # noqa: ANN401
    """The dataset's properties, printed before anything is trained on it."""

    def merged(key: str) -> dict[str, int]:
        out: Counter[str] = Counter()
        for meta in metas:
            out.update(meta.get(key) or {})
        return dict(out)

    outcome = small["outcome"]
    total_games = sum(int(m.get("games", 0)) for m in metas)
    print(f"\n{total_games:,} finished games, {len(outcome):,} decisions")
    print(f"  side-0 win rate {outcome.mean() * 100:.1f}%")
    print(f"  search budget per game: {merged('search_limits')}")
    print(f"  games by provenance: {merged('provenances')}")
    print(f"  games by engine build: {merged('engines')}")
    print(f"  games by generating leaf: {merged('objectives')}")
    print(f"  games by what the search could see: {merged('information')}")
    print(f"  games by selection rule: {merged('selections')}")
    foe_values = small["foe_search_value"]
    if len(foe_values) == len(outcome):
        # The two seats' opinions of the same decision under a hidden bench (IKA-127).
        # Their gap is how different the two games each side solved were; zero-width
        # would mean the belief changed nothing.
        both = ~np.isnan(foe_values)
        if both.any():
            gap = small["search_value"][both] - foe_values[both]
            print(
                f"  decisions carrying side 1's own value: {int(both.sum()):,} of "
                f"{len(outcome):,}; searchValue - foeSearchValue mean {gap.mean():+.4f}, "
                f"mean |gap| {np.abs(gap).mean():.4f}"
            )
    full = small.get("full_search", np.zeros(0, dtype=bool))
    if len(full) == len(outcome):
        moves = int((small["kind"] == 0).sum())
        print(
            f"  M-SM full searches (playout cap): {int(full.sum()):,} of {moves:,} move decisions"
        )
    branching = merged("branching")
    total = sum(branching.values())
    if total:
        single = branching.get("1", 0)
        print(
            f"  decisions offering only one action: {single:,} of {total:,} "
            f"({single / total * 100:.1f}%) -- no policy to learn there, value only"
        )
    print(
        "  opponent pools: "
        f"{dict(Counter(foe_names[i] for i in small['foe']).most_common(6))}"
    )
    unknown = Counter(unknown)
    if unknown:
        print("  volatiles the encoder does not name (they land in one 'other' bit):")
        for name, count in unknown.most_common(12):
            print(f"    {count:>7}  {name}")
    else:
        print("  every volatile encountered is in the vocabulary")


def _joined_meta(args: argparse.Namespace, metas: list[dict[str, Any]]) -> dict[str, Any]:
    def merged(key: str) -> dict[str, int]:
        out: Counter[str] = Counter()
        for meta in metas:
            out.update(meta.get(key) or {})
        return dict(out)

    return {
        "format_id": metas[0]["format_id"],
        "vocab_fingerprint": metas[0]["vocab_fingerprint"],
        "encoding_revision": ENCODING_REVISION,
        "source_dir": [str(d) for d in args.dir],
        "games": sum(int(m.get("games", 0)) for m in metas),
        "search_limits": merged("search_limits"),
        "provenances": merged("provenances"),
        "engines": merged("engines"),
        "objectives": merged("objectives"),
        "information": merged("information"),
        "selections": merged("selections"),
    }


def _check_fingerprints(metas: list[dict[str, Any]]) -> None:
    fingerprints = {m.get("vocab_fingerprint") for m in metas}
    if len(fingerprints) > 1:
        raise SystemExit(
            f"shards were encoded with different vocabularies ({fingerprints}); "
            "delete the stale ones and re-encode, because the embedding indices in one "
            "do not mean the same species in another"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", type=Path, nargs="+", default=[Path("data/selfplay-gen1")])
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--regulation", default=None, help="default: read it from the games")
    ap.add_argument(
        "--limit", type=int, default=0, help="stop after this many games, per directory"
    )
    ap.add_argument(
        "--chunk", type=int, default=4096, help="positions per encode call (--engine python)"
    )
    ap.add_argument(
        "--engine",
        choices=("rust", "python"),
        default="rust",
        help="who runs the per-game loop: the port (IKA-347) or the Python loop it replaced, "
        "kept as the reference the port's arrays are compared against",
    )
    ap.add_argument(
        "--jobs", type=int, default=1, help="files the port reads at once (--engine rust)"
    )
    ap.add_argument(
        "--parts",
        type=int,
        default=1,
        help="read each directory's files in this many runs, packing each before the next "
        "(IKA-427): the same shard in a fraction of the memory. A 400,000-game generation "
        "is 13.6 GB dense in one run",
    )
    ap.add_argument(
        "--force", action="store_true", help="re-encode even when a shard looks current"
    )
    ap.add_argument(
        "--kinds",
        nargs="*",
        default=None,
        help="keep only games with these provenance kinds (selfplay, generation-match, "
        "width-match, ...). Default keeps everything and prints the breakdown, because "
        "the question of whether match games help is one to measure, not to assume.",
    )
    args = ap.parse_args()
    if args.parts > 1 and args.limit:
        raise SystemExit("--limit counts games per read, so it would mean another thing per part")

    started = time.perf_counter()
    out = args.out or shard_path(args.dir[0])
    joining = out != shard_path(args.dir[0]) or len(args.dir) > 1
    metas: list[dict[str, Any]] = []
    if not args.limit and not args.kinds:
        # Every directory ends as a shard on disk, so the join reads them back a chunk at
        # a time instead of holding them (IKA-430; 13 GB for gen-0..4 in IKA-427 §2.4).
        for directory in args.dir:
            metas.append(encode_dir(directory, args, load=False)[1])
        _check_fingerprints(metas)
        joined = join_small([shard_path(d) for d in args.dir])
        _summary(metas, joined.small, joined.foe_names, joined.unknown_volatiles)
        if joining:
            write_joined(out, joined, _joined_meta(args, metas))
    else:
        # A filtered run writes no shards: the old join in memory.
        parts: list[Dataset] = []
        for directory in args.dir:
            dataset, meta = encode_dir(directory, args)
            assert dataset is not None
            parts.append(dataset)
            metas.append(meta)
        _check_fingerprints(metas)
        dataset = concat_datasets(parts)
        small = {k: getattr(dataset, k) for k in _SMALL_ARRAYS}
        _summary(metas, small, dataset.foe_names, dataset.encoded.unknown_volatiles)
        if joining:
            save_dataset(out, dataset, meta=_joined_meta(args, metas))
    size = out.stat().st_size / 1e6
    print(f"\n-> {out} ({size:,.0f} MB) in {time.perf_counter() - started:.0f}s")


if __name__ == "__main__":
    main()

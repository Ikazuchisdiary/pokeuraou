"""The set-up shared by the tools that build a person's agent (Phase E-2c).

`tools/play_human.py`, `tools/analyze.py`, `tools/ranked_entry.py`, `tools/time_match.py` and
`tools/ranked_position_controls.py` all load the same leaf, Q and VPQ, start (or join) the same
inference server and rank their menus the same way. Before Phase E-2c that set-up lived in
`tools/play_human.py` and the other tools imported it from there (through ``sys.path`` or
``importlib``) or kept their own copy. It lives here now; no tool imports another for it.

* `resolve_agent_paths`: the leaf, the Q and the VPQ files -- the named ones, else the
  regulation's shipped ones (`shipped.for_regulation`, never another regulation's).
* `resolve_search`: the search below the root -- M-SM (`engine_deepen.SEARCH`) unless named,
  with the vp prior (and so the vp root menus) where a VPQ is read, else the q prior.
* `AgentConfig`: those files and that search with the settings the tools share.
* `add_model_args`: the model flags (``--value``, ``--q-model``, ``--vpq-model`` / ``--vpq``),
  registered the same way in every tool; `add_search_args` the search flags (``--search``,
  ``--sm-prior``, ``--sm-root``, ``--sm-pipe``, ``--sm-trees``, ``--sm-async-oracle``);
  `add_regulation_args` / `resolve_pool` the
  pool and the regulation (``--pool``, ``--regulation``; unnamed, the registry's default
  regulation's shipped pool).
* `build_served_arms`: the inference server's value / Q / VPQ arms and the leaf on them.
* `install_menus` / `install_deepening_q` / `install_agent_menus`: the menus' fill and Q.
* `oracle_width_for`, `leaf_name`, `memory_watch`: small helpers every one of them reads.

Importing this module loads no torch (the tools call `openmp.quiet_wait` first, IKA-360).
"""

from __future__ import annotations

import argparse
import math
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import analysis, engine_deepen, humanplay, qrank, regulation, shipped
from .search import DEFAULT_RANK_FILL, SHIPPED_RANK_FILL, parse_rank_fill

#: The leaf, the Q and the VPQ a tool reads when no flag names them: the regulation's in
#: `configs/shipped.json` (`shipped.for_regulation`). Without the Q a person's menus fall
#: back, with a note -- here, not in generation or on the board, which stop (IKA-338).
SHIPPED_DEFAULT = "the pool's regulation's shipped one (configs/shipped.json)"
#: The fill the user chose on 9/26 for boards and human play (IKA-274 stage 2), and M-C
#: generation's since IKA-338.
Q_FILL = SHIPPED_RANK_FILL
#: What a person's game ranks by when it has no Q to read -- no file, no leaf's encoder, or a
#: Q of another vocabulary than the leaf's -- with a note (IKA-330; kept by the user's decision
#: of 9/28, IKA-341). Named here: no library default.
NO_Q_FILL = DEFAULT_RANK_FILL

Say = Callable[[str], None]


def _format_id(reg: Any) -> str:  # noqa: ANN401 - a Regulation or a format id
    return reg if isinstance(reg, str) else reg.meta.format_id


def resolve_agent_paths(
    reg: Any,  # noqa: ANN401 - a Regulation or a format id
    *,
    value: Sequence[Path | str] | None = None,
    q_model: Path | str | None = None,
    vpq_model: Sequence[Path | str] | None = None,
    data_root: Path | None = None,
    require_vpq: bool = False,
    vpq_reason: str | None = None,
) -> tuple[list[Path], Path | None, list[Path]]:
    """The leaf's files, the Q's file and the VPQ's files of an agent on ``reg``.

    A named file is taken as given. Unnamed, each is the regulation's shipped one
    (`shipped.for_regulation`, which raises `shipped.UnknownRegulation` for a regulation it
    ships nothing for -- never another regulation's), under the repository root, or under
    ``data_root`` for a tool given the data directory (`shipped.data_relative`).

    The shipped leaf must be there (`SystemExit` otherwise). The shipped Q is returned whether
    or not its file exists: `install_menus` decides what a missing Q means. The shipped VPQ is
    used only when every file is there; ``require_vpq`` stops instead of reading none."""
    own = shipped.for_regulation(_format_id(reg))

    def place(path: str) -> Path:
        if data_root is not None:
            return Path(data_root) / shipped.data_relative(path)
        return regulation.repo_root() / path

    if value is not None:
        values = [Path(v) for v in value]
    else:
        values = [place(p) for p in own["value"]]
        missing = next((p for p in values if not p.exists()), None)
        if missing is not None:
            raise SystemExit(f"no {missing} here: --value names the agent's leaf")
    if q_model is not None:
        q_path: Path | None = Path(q_model)
    else:
        q_path = place(own["q"]) if own.get("q") else None
    if vpq_model is not None:
        vpqs = [Path(v) for v in vpq_model]
    else:
        shipped_vpq = [place(p) for p in own.get("vpq") or ()]
        vpqs = shipped_vpq if shipped_vpq and all(p.exists() for p in shipped_vpq) else []
    if require_vpq and not vpqs:
        who = vpq_reason or "this reading"
        raise SystemExit(f"{who} needs a VPQ arm: --vpq-model names its files")
    return values, q_path, vpqs


def resolve_search(
    search: str | None, sm_prior: str | None, sm_root: str | None, *, has_vpq: bool,
) -> tuple[str, str | None, str | None]:
    """(search, M-SM prior, M-SM root menus) a tool's agent reads, each named or its default.

    The search defaults to `engine_deepen.SEARCH` (``sm``). On M-SM the prior defaults to
    ``vp`` when a VPQ arm is read (``has_vpq``: named, or the regulation's shipped one) and to
    ``q`` (the regulation's Q) otherwise -- Reg M-D ships a VPQ, Reg M-C does not -- and the
    root menus follow `engine_deepen.sm_root` (``vp`` with the vp prior: no Q asked). The
    deepening (``search="deepen"``, named) reads neither: its prior and root are None unless
    named. An impossible pair stops the tool (`SystemExit`)."""
    chosen = engine_deepen.SEARCH if search is None else search
    if chosen not in engine_deepen.SEARCHES:
        raise SystemExit(f"--search is one of {engine_deepen.SEARCHES}, not {chosen!r}")
    prior = sm_prior
    if prior is None and chosen == "sm":
        prior = "vp" if has_vpq else "q"
    if prior is not None and prior not in engine_deepen.SM_PRIORS:
        raise SystemExit(f"--sm-prior is one of {engine_deepen.SM_PRIORS}, not {prior!r}")
    try:
        root = engine_deepen.sm_root(chosen, prior, sm_root)
    except ValueError as problem:
        raise SystemExit(f"--sm-root: {problem}") from None
    return chosen, prior, (root if chosen == "sm" or sm_root is not None else None)


@dataclass(frozen=True)
class AgentConfig:
    """The files and the settings an agent of a person's tool is built from."""

    regulation: str
    value_paths: tuple[Path, ...]
    q_path: Path | None
    vpq_paths: tuple[Path, ...] = ()
    #: No deepening: the width rule alone (no deepening Q is installed).
    width_only: bool = False
    #: The root's swap oracle's width (`oracle_width_for`), or None: none.
    oracle_width: int | None = None
    #: The menus' fill as named (None: `Q_FILL` when a Q is there, else `NO_Q_FILL`).
    rank_fill: str | None = None
    #: The search below the root (None: `engine_deepen.SEARCH`, "sm"). `resolve` names it.
    search: str | None = None
    #: M-SM's expansion prior and root menus (None: `engine_deepen`'s defaults). `resolve`
    #: names them on M-SM (`resolve_search`: vp where a VPQ is read, else q).
    sm_prior: str | None = None
    sm_root: str | None = None
    #: M-SM's batches overlapped (None: `engine_deepen.SM_PIPE`, 2).
    sm_pipe: int | None = None
    #: M-SM's swap-oracle clock and endgame skip (None: `engine_deepen.SM_ORACLE_FREE_MS`,
    #: `SM_ORACLE_MS`, `SM_SKIP_DONE`: off).
    sm_oracle_free_ms: float | None = None
    sm_oracle_ms: float | None = None
    sm_skip_done: bool | None = None
    #: Root-parallel M-SM's trees (None: `engine_deepen.SM_TREES`, 1).
    sm_trees: int | None = None
    #: M-SM's async oracle (None: `engine_deepen.SM_ASYNC_ORACLE`, off). Wall-clock reads only.
    sm_async_oracle: bool | None = None
    #: M-SM's lanes, in-flight damping and the adaptive skip's floors (None:
    #: `engine_deepen.SM_LANES`, `SM_VLOSS`, `SM_SKIP_MIN_LIVE`, `SM_SKIP_MIN_STILL`: off).
    sm_lanes: int | None = None
    sm_vloss: float | None = None
    sm_skip_live: float | None = None
    sm_skip_still: float | None = None
    #: The data directory the shipped paths were placed under (None: the repository's).
    data_root: Path | None = None

    @classmethod
    def resolve(
        cls, reg: Any, *,  # noqa: ANN401 - a Regulation or a format id
        value: Sequence[Path | str] | None = None, q_model: Path | str | None = None,
        vpq_model: Sequence[Path | str] | None = None, data_root: Path | None = None,
        require_vpq: bool = False, use_vpq: bool | None = True, vpq_reason: str | None = None,
        search: str | None = None, sm_prior: str | None = None, sm_root: str | None = None,
        **settings: Any,  # noqa: ANN401
    ) -> AgentConfig:
        """`resolve_agent_paths` for ``reg`` and `resolve_search` on what it found, with
        ``settings`` (the other fields). ``use_vpq=False`` reads no VPQ, named or shipped;
        ``use_vpq=None`` reads it only when the search reads it (M-SM's vp prior). A vp prior
        (named, or the default where a VPQ is there) with no VPQ stops the tool."""
        values, q_path, vpqs = resolve_agent_paths(
            reg, value=value, q_model=q_model, vpq_model=vpq_model, data_root=data_root,
            require_vpq=require_vpq and use_vpq is not False, vpq_reason=vpq_reason)
        if use_vpq is False:
            vpqs = []
        search, sm_prior, sm_root = resolve_search(search, sm_prior, sm_root, has_vpq=bool(vpqs))
        if search == "sm" and sm_prior == "vp" and not vpqs:
            raise SystemExit(f"{vpq_reason or '--sm-prior vp'} needs a VPQ arm: --vpq-model "
                             "names its files")
        if use_vpq is None and sm_prior != "vp":
            vpqs = []
        return cls(regulation=_format_id(reg), value_paths=tuple(values), q_path=q_path,
                   vpq_paths=tuple(vpqs), data_root=data_root, search=search,
                   sm_prior=sm_prior, sm_root=sm_root, **settings)

    @property
    def vpq(self) -> list[Path] | None:
        """The VPQ files as the server and the leaf take them (None: no VPQ arm)."""
        return list(self.vpq_paths) or None

    @property
    def leaf_name(self) -> str:
        return leaf_name(list(self.value_paths))

    @property
    def reads_q_below_root(self) -> bool:
        """Whether the search below the root asks the Q on the inference server: the
        deepening's children's menus, or M-SM's q prior. M-SM with the vp prior asks none,
        and neither does a width-only game."""
        if self.width_only:
            return False
        search = engine_deepen.SEARCH if self.search is None else self.search
        prior = engine_deepen.SM_PRIOR if self.sm_prior is None else self.sm_prior
        return not (search == "sm" and prior == "vp")

    def describe_search(self, *, root: bool = True) -> str:
        """One phrase for the tools' start-up line: the search and, on M-SM, its prior, root
        menus (``root=False``: a reading whose root menus are its fill's) and pipe."""
        search = engine_deepen.SEARCH if self.search is None else self.search
        if search != "sm":
            return f"search {search}"
        menus = (f", root menus {engine_deepen.sm_root(search, self.sm_prior, self.sm_root)}"
                 if root else "")
        trees = self.sm_trees or engine_deepen.SM_TREES
        on = engine_deepen.SM_ASYNC_ORACLE if self.sm_async_oracle is None else self.sm_async_oracle
        lanes = engine_deepen.SM_LANES if self.sm_lanes is None else self.sm_lanes
        vloss = engine_deepen.SM_VLOSS if self.sm_vloss is None else self.sm_vloss
        return (f"search sm (prior {self.sm_prior or engine_deepen.SM_PRIOR}{menus}, "
                f"pipe {self.sm_pipe or engine_deepen.SM_PIPE}"
                + (f", {trees} trees" if trees > 1 else "")
                + (", async oracle" if on else "")
                + (f", {lanes} lanes" if lanes else "")
                + (f", vloss {vloss:g}" if vloss else "") + ")")

    def analysis_sm(self) -> dict[str, Any] | None:
        """M-SM's settings as `analysis.Settings.sm` takes them (None: the defaults)."""
        out = {k: v for k, v in (("prior", self.sm_prior), ("pipe", self.sm_pipe),
                                 ("oracle_free_ms", self.sm_oracle_free_ms),
                                 ("oracle_ms", self.sm_oracle_ms),
                                 ("skip_done", self.sm_skip_done),
                                 ("trees", self.sm_trees),
                                 ("async_oracle", self.sm_async_oracle),
                                 ("lanes", self.sm_lanes), ("vloss", self.sm_vloss),
                                 ("skip_min_live", self.sm_skip_live),
                                 ("skip_min_still", self.sm_skip_still)) if v is not None}
        return out or None


def add_model_args(
    parser: argparse.ArgumentParser, *, include_vpq: bool = True,
    value_help: str | None = None, q_help: str | None = None, vpq_help: str | None = None,
) -> None:
    """The model flags, one way in every tool: ``--value`` (one model or an ensemble),
    ``--q-model``, and ``--vpq-model`` with its alias ``--vpq`` (both ``args.vpq_model``).
    Each defaults to None: the tool resolves it (`resolve_agent_paths`)."""
    parser.add_argument("--value", type=Path, nargs="+", default=None,
                        help=value_help or "the leaf (one model or an ensemble). "
                        f"Default: {SHIPPED_DEFAULT}")
    parser.add_argument("--q-model", type=Path, default=None,
                        help=q_help or f"the Q. Default: {SHIPPED_DEFAULT}")
    if include_vpq:
        parser.add_argument("--vpq-model", "--vpq", dest="vpq_model", type=Path, nargs="+",
                            default=None,
                            help=vpq_help or "VPQ file(s) (`vpq.save_vpq`), served as arm 'vpq'. "
                            "Default: the regulation's shipped VPQ when present")


#: The search flags `add_search_args` registers: a tool that declares one itself drifts.
SEARCH_FLAGS = ("--search", "--sm-prior", "--sm-root", "--sm-pipe", "--sm-trees",
                "--sm-async-oracle", "--sm-lanes", "--sm-vloss")


def _on_off(text: str) -> bool:
    """``on`` / ``off`` as a flag's value."""
    if text == "on":
        return True
    if text == "off":
        return False
    raise argparse.ArgumentTypeError(f"on or off, not {text!r}")


def _vloss(text: str) -> float:
    """``--sm-vloss``'s value: a number, 0 or more."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"a number, 0 or more, not {text!r}") from None
    if not (value >= 0.0 and value != float("inf")):
        raise argparse.ArgumentTypeError(f"a number, 0 or more, not {text!r}")
    return value


def add_search_args(parser: argparse.ArgumentParser, *, include_root: bool = True) -> None:
    """The search flags, one way in every tool: ``--search``, ``--sm-prior``, ``--sm-root``
    (unless ``include_root=False``: a reading whose root menus are its fill's), ``--sm-pipe``,
    ``--sm-trees``, ``--sm-async-oracle``, ``--sm-lanes`` and ``--sm-vloss``. Each defaults to
    None: `AgentConfig.resolve` resolves it (`resolve_search`)."""
    parser.add_argument("--search", choices=engine_deepen.SEARCHES, default=None,
                        help=f"the search below the root. Default: {engine_deepen.SEARCH} "
                        "(M-SM); deepen is the best-first deepening, kept for comparisons")
    parser.add_argument("--sm-prior", choices=engine_deepen.SM_PRIORS, default=None,
                        help="M-SM's expansion prior. Default: vp when a VPQ is read (named, or "
                        "the regulation's shipped one), else q (the regulation's Q)")
    if include_root:
        parser.add_argument("--sm-root", choices=engine_deepen.SM_ROOTS, default=None,
                            help="how M-SM's root menus are ranked. Default: vp with the vp prior "
                            "(no Q asked), else q")
    parser.add_argument("--sm-pipe", type=int, choices=engine_deepen.SM_PIPES, default=None,
                        help=f"M-SM's batches overlapped (1: one batch at a time; 2: two in "
                        f"flight). Default: {engine_deepen.SM_PIPE}. Read only with --search sm")
    parser.add_argument("--sm-trees", type=int, choices=range(1, engine_deepen.SM_MAX_TREES + 1),
                        default=None, metavar=f"1..{engine_deepen.SM_MAX_TREES}",
                        help="root-parallel M-SM: independent trees below one root, each on a "
                        "thread of its own, their root cells merged. Default: "
                        f"{engine_deepen.SM_TREES}. Read only with --search sm")
    parser.add_argument("--sm-async-oracle", type=_on_off, choices=(True, False), default=None,
                        metavar="on|off",
                        help="M-SM's swap oracle and its LP on a helper thread while the batches "
                        "go on (wall-clock reads only). Default: "
                        f"{'on' if engine_deepen.SM_ASYNC_ORACLE else 'off'}. Read only with "
                        "--search sm")
    parser.add_argument("--sm-lanes", type=int, choices=range(0, engine_deepen.SM_MAX_LANES + 1),
                        default=None, metavar=f"0..{engine_deepen.SM_MAX_LANES}",
                        help="M-SM's lanes: up to this many batches of the one tree in flight, "
                        "each on a lane thread of its own (0: off). Default: "
                        f"{engine_deepen.SM_LANES}. Read only with --search sm")
    parser.add_argument("--sm-vloss", type=_vloss, default=None, metavar="X",
                        help="M-SM's in-flight damping: a draw weighs an action by 1 / (1 + X * "
                        "its descents in flight), both sides alike (0: off). Default: "
                        f"{engine_deepen.SM_VLOSS:g}. Read only with --search sm")


def add_regulation_args(parser: argparse.ArgumentParser, *, pool_help: str | None = None) -> None:
    """``--pool`` and ``--regulation`` (an id or an alias such as ``regmc``), both None by
    default: `resolve_pool` gives the pool."""
    parser.add_argument("--pool", default=None,
                        help=pool_help or "the pool (an id under data/pool, or a file). Default: "
                        "--regulation's shipped pool (configs/shipped.json)")
    parser.add_argument("--regulation", default=None,
                        help="the regulation whose shipped pool is played when --pool is left "
                        f"off (an id or an alias: regmc, regmd). Default: "
                        f"{shipped.default_regulation()} (configs/shipped.json's defaultRegulation)")


def resolve_pool(pool: str | None, regulation_name: str | None = None) -> str:
    """The pool a tool plays: ``pool`` when named (its regulation must be ``regulation_name``'s
    when both are named), else the shipped pool of ``regulation_name`` (None: the registry's
    default regulation, `shipped.for_regulation`)."""
    if pool is None:
        try:
            return str(shipped.for_regulation(regulation_name)["pool"])
        except shipped.UnknownRegulation as problem:
            raise SystemExit(f"--regulation: {problem}") from None
    if regulation_name is not None:
        import json

        from .pool import find_pool

        try:
            wanted = shipped.resolve_format_id(regulation_name)
        except ValueError as problem:
            raise SystemExit(f"--regulation: {problem}") from None
        own = str(json.loads(find_pool(pool).read_bytes().decode("utf-8"))["regulation"])
        if own != wanted:
            raise SystemExit(f"--pool {pool} is a {own} pool, not --regulation {wanted}'s")
    return pool


@dataclass(frozen=True)
class ServedLeaf:
    """The inference server an agent reads and its leaf on it."""

    address: str
    evaluate: Any
    encoder: Any
    name: str


def build_served_arms(reg: Any, config: AgentConfig, say: Say, *,  # noqa: ANN401
                      inference: str | None = None) -> ServedLeaf:
    """The server at ``inference`` (else ``POKEURAOU_INFERENCE``, else the Rust server started
    for this process, IKA-460) with the config's value, Q and VPQ arms, and the leaf on its
    value arm (IKA-363: the forward passes on the server; no CUDA context here)."""
    values = list(config.value_paths)
    address = humanplay.inference_address_or_start(
        inference, reg, values, config.q_path, say, vpq_path=config.vpq)
    evaluate, encoder = humanplay.served_leaf(reg, address, values, vpq_path=config.vpq)
    return ServedLeaf(address=address, evaluate=evaluate, encoder=encoder, name=leaf_name(values))


def install_menus(
    named: str | None, q_path: Path | None, encoder: Any, address: str | None,  # noqa: ANN401
    say: Say,
) -> tuple[str, list[str]]:
    """The fill a person's opponent (or a reading) ranks its menus by, and the Q files it
    installed (`qrank.install`).

    A named fill is played or the tool stops (a q fill with no leaf or no Q). Unnamed,
    `Q_FILL` by the Q at ``q_path`` when there is one this leaf's encoder reads, else
    `NO_Q_FILL` with a note -- as for a missing leaf -- where generation and the board stop
    (IKA-338). A Q of another vocabulary (`qrank.QVocabularyError`, e.g. a pool on another
    regulation than the Q's) is one it cannot read: a note, not a stop (IKA-341, the user's
    decision of 9/28). The fallback is never silent: it is said, and the record names the fill.
    """
    fill = named
    have_q = q_path is not None and Path(q_path).exists()
    if fill is None:
        fill = Q_FILL if have_q and encoder is not None else NO_Q_FILL
        if fill != Q_FILL:
            why = "no leaf to read its encoding" if encoder is None else f"no Q at {q_path}"
            say(f"note: menus ranked by {fill}, not {Q_FILL} ({why}; --q-model names one)")
    parse_rank_fill(fill)
    if not qrank.is_q(fill):
        return fill, []
    if encoder is None:
        raise SystemExit(f"{fill} needs a leaf's encoder (not --hp-share)")
    if not have_q:
        raise SystemExit(f"{fill} needs a Q: no file at {q_path}")
    try:
        # A person's game and a reading read the server's Q arm (`address`); only a tool with no
        # server (a test, a research read of the Q alone) loads it here.
        model = (humanplay.served_q(address, q_path, encoder) if address
                 else qrank.LocalQ(q_path, encoder, device="cpu"))
    except qrank.QVocabularyError as problem:
        if named is not None:
            raise
        say(f"note: menus ranked by {NO_Q_FILL}, not {Q_FILL} ({problem}; --q-model names one)")
        return NO_Q_FILL, []
    qrank.install(model)
    return fill, model.describe()


def install_deepening_q(
    q_path: Path | None, encoder: Any, address: str | None, say: Say,  # noqa: ANN401
) -> None:
    """The Q the deepening ranks its children's menus by, and M-SM's q prior expands by
    (IKA-464: the port reads the Q on the inference server, `engine_deepen._q_server`). The menus' Q when
    `install_menus` installed the server's; else the server's Q arm at ``q_path``, installed
    for the children alone (a ``refs2`` root reads no Q, so its menus do not change). Stops
    where there is none: a move would stop at its first deepening."""
    installed = qrank._INSTALLED.get("")  # noqa: SLF001
    if type(installed) is qrank.RemoteQ:
        return
    if address is None or encoder is None or q_path is None or not Path(q_path).exists():
        raise SystemExit(
            f"the deepening (and M-SM's q prior) reads the Q on the inference server, and "
            f"there is none at {q_path} (--q-model names one; --sm-prior vp with a VPQ asks "
            "none; --width-only plays without deepening)"
        )
    qrank.install(humanplay.served_q(address, q_path, encoder))
    say(f"note: the deepening's children are ranked by the Q {Path(q_path).name}")


def install_agent_menus(config: AgentConfig, served: ServedLeaf, say: Say) -> tuple[str, list[str]]:
    """`install_menus` for the config's fill and Q on ``served``, then, when the search below
    the root asks the Q (`AgentConfig.reads_q_below_root`: not width only, not M-SM's vp
    prior), `install_deepening_q`."""
    fill, q_files = install_menus(config.rank_fill, config.q_path, served.encoder,
                                  served.address, say)
    if config.reads_q_below_root:
        install_deepening_q(config.q_path, served.encoder, served.address, say)
    return fill, q_files


def oracle_width_for(spec: str | None) -> int | None:
    """``--oracle``: ``s<W>`` or ``sall`` as a width (`deepen.ALL_ACTIONS` for every action),
    ``none`` (or None) for none. The oracle is read only while deepening, but a width-only game
    keeps the parsed width: its record names the oracle as before."""
    from .deepen import ALL_ACTIONS

    if spec is None or spec == "none":
        return None
    if spec == "sall":
        return ALL_ACTIONS
    if spec.startswith("s") and spec[1:].isdigit() and int(spec[1:]) > 0:
        return int(spec[1:])
    raise SystemExit(f"--oracle is s<W>, sall or none, not {spec!r}")


def leaf_name(files: Sequence[Path | str]) -> str:
    """A model stem, `-sN` dropped, `xN` for an ensemble (`pool_match.leaf_name`)."""
    stem = re.sub(r"-s\d+$", "", Path(files[0]).stem)
    return stem if len(files) == 1 else f"{stem}x{len(files)}"


def memory_watch(
    limits: analysis.Limits, halt: threading.Event, say: Say,
    emit: Callable[[str, dict], None] | None = None, *, start: bool = True,
    **readers: Callable,
) -> analysis.MemoryWatch:
    """IKA-337's memory watch over a person's game (IKA-343, IKA-355): twice a second it
    reads this process with its workers, the host's free memory and the card, and reads
    them by `analysis.Reading.brake`:

    * this process past ``rss_gb``, the card past ``gpu_gb``, the host under
      ``hard_free_gb``, or under ``free_gb`` because this move's deepening grew this
      process: it sets ``halt``, which makes the move in hand stop deepening at its next
      step and play the answer it has (`humanplay.Halt`);
    * the host under ``free_gb`` because other work took the memory: it reads on and says so.
      Before IKA-355 this stopped every move too, and on a busy machine the agent played at
      0.08-0.19 of its budget (IKA-343 §1.2).

    A `humanplay.MemoryBrake` ``halt`` tells it when each move starts deepening: the
    growth is measured from there, and the brake is lifted and read again. Within a move the
    brake is lifted only once every limit is back under 90% (``limits.warn``).

    Each change of state (``stop``, ``low``, ``ok``) is said once on the terminal and, with
    ``emit``, sent to the page as a ``memory`` event. ``readers`` replace the watch's
    readings (``read_host``, ``read_rss``, ``read_gpu``: the tests'); ``start=False``
    leaves the thread off (the tests call ``look``)."""
    state = {"base": math.nan, "shown": ""}

    def show(kind: str, why: str) -> None:
        if kind == state["shown"]:
            return
        state["shown"] = kind
        if kind == "stop":
            say(f"note: memory near its limit, the agent stops deepening: {why}")
        elif kind == "low":
            say(f"note: host memory is low from other work; the agent reads on (it stops "
                f"under {limits.hard_free_gb:g} GB free): {why}")
        else:
            say("note: memory back under its limits")
        if emit is not None:
            emit("memory", {"state": kind or "ok", "why": why,
                            "freeGb": limits.free_gb, "hardFreeGb": limits.hard_free_gb})

    def judge(reading: analysis.Reading) -> str:
        kind, why = reading.brake(limits, state["base"])
        if kind == "low" and not halt.is_set():
            show("low", why)
        return why if kind == "stop" else ""

    def stop(reason: str, why: str) -> None:  # noqa: ARG001
        if not halt.is_set():
            halt.why = why  # type: ignore[attr-defined]
        halt.set()
        show("stop", why)

    def tick(reading: analysis.Reading) -> None:
        kind, _why = reading.brake(limits, state["base"], limits.warn)
        if kind:
            return
        halt.clear()
        show("", "")

    watch = analysis.MemoryWatch(limits, stop, tick=tick, judge=judge, **readers)
    rss = watch.read_rss()
    state["base"] = math.nan if rss is None else rss

    def begin() -> None:
        with watch.lock:
            got = watch.read_rss()
            state["base"] = math.nan if got is None else got
            halt.clear()
            watch.look()

    if isinstance(halt, humanplay.MemoryBrake):
        halt.on_begin = begin
    return watch.start() if start else watch

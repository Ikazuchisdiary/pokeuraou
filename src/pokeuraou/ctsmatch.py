"""Closed team sheet (CTS) matches for `timematch` (``tools/time_match.py --cts``).

Both seats see only the other side's six species at team preview. The game itself is played on
the true teams exactly as `timematch` plays it; what changes is what each seat is given:

- **belief**: each seat holds its own record of what the other side has shown (moves used,
  items and abilities revealed, Mega Evolution, switch-ins, move order, damage) and reads the
  other side's sets from it with `cts_belief.build_species_belief` over a
  `rankedentry.FieldPrior` (``--cts-prior``);
- **selection**: `ctsSelectionSolve` over ``--cts-sheets`` weighted opposing sheets drawn from
  the prior, on the seat's own leaf (and VPQ);
- **moves**: one Bayesian M-SM root whose types are (set world x hidden-bench completion), each
  with its own menu (the port's ``theirsByWorld``);
- **replacements and mid-turn switches**: over the same worlds.

**What a seat's solver is given is built, never copied.** `public_position` makes a world
position from the true one by keeping only what the game shows and taking everything else from
the world's set: exact HP becomes the displayed per cent, unrevealed item / ability / moves /
nature / SP come from the set, and the state that would give them away (``choicelock``, the
Substitute's HP, mega-capable slots, an extended screen or weather timer, Unburden) is rebuilt
from the set. The true sheet is read for one thing only: to tell that an item or ability has
*changed* (an announced event), in which case the current one is shown.

Observations are deliberately conservative: what cannot be attributed is not revealed.

Known approximations (the same for both seats):

- a mid-turn switch is chosen with the other side's still-pending actions removed from the
  turn (the open game reads them; a closed sheet must not);
- Illusion is not modelled (the position shows the true species, as in the open-sheet game);
- random counters (sleep, confusion) are read as in the open-sheet game;
- abilities are revealed on entry only where the game always announces them
  (`_ENTRY_ANNOUNCED`, weather and terrain setters) or where the turn's trace names them.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import json
import re
import time
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from . import (
    cts_belief,
    engine,
    engine_client,
    engine_deepen,
    humanplay,
    luck,
    replacenode,
    rootmenus,
    timematch,
    vpq,
)
from .actions import SideAction, side_actions
from .chance import ChanceConfig
from .deepen import COSTS, CountedBudget, WallBudget, cells_for_seconds
from .equilibrium import EquilibriumError
from .hidden import (
    Determinization,
    completions,
    drop_light,
    identity,
    seen_identities,
    seen_slots,
    shown_species,
)
from .hpdisplay import displayed_percent, uses_floor_display
from .position import Effect, MoveSlot, Pokemon, Position, Side
from .priors import SampledSet
from .rankedentry import (
    CHOICE_ITEMS,
    FIELD_SOURCES,
    FieldPrior,
    RankedError,
    neutral_spread,
    solve_ranked_cts,
    spread_pool_paths,
)
from .regulation import STAT_IDS, Regulation, repo_root, to_id
from .selection_cache import BenchPrior
from .selfplay import Decision, _make_pokemon, _record_self_switch, _sample_index

#: ``--cts-sheets``: the weighted opposing sheets of the selection solve, and the most set
#: worlds a decision branches into (before the hidden bench multiplies them).
DEFAULT_SHEETS = 4
#: ``--cts-particles``: the candidate sets kept per opposing species
#: (`cts_belief.build_species_belief`'s ``max_candidates``, its production default).
DEFAULT_PARTICLES = 4
#: ``--cts-selection``: the K-sheet selection's stage (`selection.solve_selection_cts`).
SELECTION_STAGES = ("sm", "d1")

#: The keys a CTS condition must hold: the Bayesian root over worlds is M-SM's with the vp
#: prior and vp menus, and has no swap oracle.
_FORCED = {"search": "sm", "sm_prior": "vp", "sm_root": "vp", "oracle": "none"}


def arm_spec(spec: str) -> str:
    """A ``--arm`` spec as a CTS match reads it: `_FORCED` added where left out. A condition
    that names something a CTS read cannot do is refused."""
    name, sep, rest = spec.partition(":")
    if not sep or not rest:
        return spec  # `timematch.parse_condition` says what is wrong
    given = {}
    for item in rest.split(","):
        key, _eq, value = item.partition("=")
        given[key.strip().replace("-", "_")] = value.strip()
    for key, value in _FORCED.items():
        if key in given and given[key] != value:
            raise ValueError(f"{name}: --cts reads {key}={value} only, not {key}={given[key]}")
    for key in ("selection", "width_only"):
        if key in given and given[key] not in ("off", "0", "false", "no"):
            raise ValueError(f"{name}: --cts has no {key}= (the K-sheet selection and M-SM are its own)")
    added = [f"{key}={value}" for key, value in _FORCED.items() if key not in given]
    return f"{name}:{','.join([rest, *added])}"


# ----------------------------------------------------------------------------- the prior


@dataclass
class CtsSettings:
    """What every CTS game of a run shares."""

    prior: FieldPrior
    sheets: int = DEFAULT_SHEETS
    particles: int = DEFAULT_PARTICLES
    selection: str = "sm"
    #: ``--cts-log``: each game line carries its seats' `CtsLog` (``ctsLog``), which
    #: ``tools/belief_replay.py`` replays offline. The games are the same with it on.
    log: bool = False
    #: ``--ots-hidden`` (`ots_belief.OTS_MODES`): an open team sheet with the SP hidden
    #: (``sp``) or the nature and SP hidden (``nature+sp``); each seat reads the other side's
    #: through `ots_belief.OtsSeatBelief`. None: a closed team sheet (CTS).
    ots: str | None = None

    @property
    def knowledge(self) -> str:
        """What a seat knows of the other side: ``cts``, ``ots-sp`` or ``ots-nature-sp``."""
        if self.ots is None:
            return "cts"
        from .ots_belief import KNOWLEDGE, parse_mode

        return KNOWLEDGE[parse_mode(self.ots)]


def _digest(path: Path) -> str:
    """A file's sha256, or a directory's (each file's name and bytes, by name)."""
    h = hashlib.sha256()
    if path.is_dir():
        for one in sorted(p for p in path.rglob("*") if p.is_file()):
            h.update(one.relative_to(path).as_posix().encode("utf-8"))
            h.update(b"\0")
            h.update(hashlib.sha256(one.read_bytes()).digest())
    else:
        h.update(path.read_bytes())
    return h.hexdigest()


def prior_path(reg: Regulation, given: Path | None, data_dir: Path | None = None) -> Path:
    """The field source of the run's prior: ``--cts-prior``, else the regulation's own
    (``data/standings``, `rankedentry.FIELD_SOURCES`). Refused when it is not there."""
    if given is not None:
        if not given.exists():
            raise FileNotFoundError(f"--cts-prior {given} does not exist")
        return given
    root = Path(data_dir or repo_root() / "data") / "standings"
    format_id = reg.meta.format_id
    compact = root / f"{format_id}-field.json.gz"
    if compact.exists():
        return compact
    source = FIELD_SOURCES.get(format_id)
    if source is None or not (root / source[1]).exists():
        where = compact if source is None else root / source[1]
        raise FileNotFoundError(
            f"no tournament field for {format_id} ({where} is missing): name one with --cts-prior")
    return root / source[1]


def without_moves(prior: FieldPrior, moves: Collection[str]) -> FieldPrior:
    """``prior`` with ``moves`` taken off every field set: moves the port refuses are left out
    of the pools' teams (their ``excludedMoves``), so no belief may hold one either."""
    banned = {to_id(m) for m in moves}
    if not banned:
        return prior
    teams = [
        replace(team, members=tuple(
            replace(m, moves=tuple(mv for mv in m.moves if mv not in banned)) for m in team.members))
        for team in prior.standings.teams
    ]
    spreads = [(sid, nature, sp) for sid, have in prior.spreads.items() for nature, sp in have]
    return FieldPrior(
        prior.reg, replace(prior.standings, teams=teams), None, event_file=prior.event_file,
        spread_sets=spreads, pool_label=prior.pool_id, pool_teams=prior.pool_teams,
        smoothing=prior.smoothing,
    )


def team_key(sets: Sequence[Any]) -> frozenset[tuple[str, str, str]]:  # noqa: ANN401
    """A team's (species, item, ability) six, as `without_teams` compares them: a field team's
    `TeamMember` list or a pool roster's `SampledSet` list."""
    return frozenset(
        (to_id(str(s.species)), to_id(str(s.item or "")), to_id(str(s.ability or ""))) for s in sets)


def without_teams(prior: FieldPrior, teams: Sequence[Any]) -> tuple[FieldPrior, int]:  # noqa: ANN401
    """``prior`` with every field team whose six (species, item, ability) equal one of
    ``teams`` (rosters, or member lists) left out, and how many were.

    A held-out prior for a match on ``teams``' pool: a decklist that copies an evaluated team
    would otherwise hand a seat that team's sets through the composition weighting (the
    ``regmd-eval`` pool is 60 of 60 inside ``limitless-regmd``). Real play keeps the full
    prior."""
    keys = {team_key(getattr(t, "sets", t)) for t in teams}
    kept = [team for team in prior.standings.teams if team_key(team.members) not in keys]
    removed = len(prior.standings.teams) - len(kept)
    if not removed:
        return prior, 0
    spreads = [(sid, nature, sp) for sid, have in prior.spreads.items() for nature, sp in have]
    out = FieldPrior(
        prior.reg, replace(prior.standings, teams=kept), None, event_file=prior.event_file,
        spread_sets=spreads, pool_label=prior.pool_id, pool_teams=prior.pool_teams,
        smoothing=prior.smoothing,
    )
    return out, removed


def load_prior(
    reg: Regulation, given: Path | None = None, *, data_dir: Path | None = None,
    pool_file: Path | None = None, exclude: Sequence[Any] | None = None,  # noqa: ANN401
    spread_pools: Sequence[str | Path] | None = None,
    spread_teams: Sequence[Sequence[dict[str, Any]]] | None = None,
) -> tuple[FieldPrior, dict[str, Any]]:
    """The run's `FieldPrior` and what ``settings.json`` records of it: the field source and
    the pool files its spreads come from, each with its sha256, and the moves left off it
    (those pools' ``excludedMoves``, ``pool_file``'s among them).

    ``exclude`` (``--cts-exclude-pool``: the match pool's rosters) leaves out every field
    team that copies one of them (`without_teams`); ``excludedTeams`` says how many.
    ``spread_pools`` (``--cts-spread-pools``) names the pools read for spreads in place of
    the regulation's (`rankedentry.spread_pool_names`; empty: every spread neutral), and
    ``spread_teams`` adds teams' pasted spreads (a player split's prior half)."""
    root = Path(data_dir or repo_root() / "data")
    path = prior_path(reg, given, data_dir=root)
    try:
        prior = FieldPrior.load(reg, data_dir=root, field_path=path, spread_pools=spread_pools,
                                spread_teams=spread_teams)
    except (OSError, ValueError, KeyError, gzip.BadGzipFile) as problem:
        raise ValueError(f"--cts-prior {path} is not a field this regulation reads: {problem}") from problem
    if not prior.standings.teams:
        raise ValueError(f"{path} holds no team legal in {reg.meta.format_id}")
    files = {p.stem: p for p in spread_pool_paths(root, reg.meta.format_id, spread_pools)}
    files = {name: path_ for name, path_ in files.items() if path_.exists()}
    excluded: set[str] = set()
    for one in [*files.values(), *([pool_file] if pool_file is not None else [])]:
        data = json.loads(Path(one).read_bytes().decode("utf-8"))
        if data.get("regulation") == reg.meta.format_id:
            excluded |= {to_id(m) for m in data.get("excludedMoves") or ()}
    about: dict[str, Any] = {}
    if exclude is not None:
        prior, removed = without_teams(prior, exclude)
        about["excludedTeams"] = removed
    return without_moves(prior, excluded), {
        "path": str(path), "sha256": _digest(path), "teams": len(prior.standings.teams),
        "spreadPools": {name: _digest(path_) for name, path_ in files.items()},
        **({"spreadTeams": len(spread_teams)} if spread_teams else {}),
        "excludedMoves": sorted(excluded), **about,
    }


def blank_set(reg: Regulation, species_id: str) -> SampledSet:
    """A species the field never shows: nothing about it is known, so nothing is taken from
    the true set."""
    abilities = reg.species[species_id].abilities
    return SampledSet(
        species=species_id, ability=to_id(abilities[0]) if abilities else "", item=None,
        nature="Serious", sp=neutral_spread(reg, species_id), moves=["protect"],
    )


# ----------------------------------------------------------------------------- the public view

#: Timed effects an item extends by three turns (Light Clay, the weather rocks, Terrain
#: Extender): their standard length, and the extension.
_STANDARD_TURNS = 5
_EXTENDED_BY = 3
_SCREENS = frozenset({"reflect", "lightscreen", "auroraveil"})


class TimerBook:
    """Which of the timed effects on the board were set extended. The counter would otherwise
    say so before the game does: an extended one is shown on the standard count until it
    outlives it."""

    def __init__(self) -> None:
        self._extended: dict[tuple[str, str], bool] = {}

    def note(self, pos: Position, opp: int) -> None:
        live: dict[tuple[str, str], int | None] = {}
        if pos.field.weather:
            live[("weather", pos.field.weather)] = pos.field.weather_duration
        if pos.field.terrain:
            live[("terrain", pos.field.terrain)] = pos.field.terrain_duration
        for effect in pos.sides[opp].side_conditions:
            if effect.id in _SCREENS:
                live[("screen", effect.id)] = effect.duration
        for key in [k for k in self._extended if k not in live]:
            del self._extended[key]
        for key, duration in live.items():
            if key not in self._extended:
                self._extended[key] = duration is not None and duration > _STANDARD_TURNS

    def shown(self, kind: str, effect: str, duration: int | None) -> int | None:
        if duration is None or not self._extended.get((kind, effect)):
            return duration
        return duration - _EXTENDED_BY if duration > _EXTENDED_BY else duration


def _shown_hp(mon: Pokemon, maxhp: int, floor_rule: bool) -> int:
    """An HP in a ``maxhp`` that the screen shows as it shows ``mon``'s."""
    if mon.fainted or mon.hp <= 0:
        return 0
    if mon.hp >= mon.maxhp:
        return maxhp
    percent = displayed_percent(mon.hp, mon.maxhp, floor_rule=floor_rule)
    near = round(percent * maxhp / 100)
    same = [h for h in range(max(1, near - 4), min(maxhp, near + 5))
            if displayed_percent(h, maxhp, floor_rule=floor_rule) == percent]
    return same[len(same) // 2] if same else max(1, min(maxhp - 1, near))


def _fresh_move(reg: Regulation, move_id: str) -> MoveSlot:
    pp = reg.moves[move_id].start_pp
    return MoveSlot(id=move_id, pp=pp, maxpp=pp)


def _world_moves(reg: Regulation, guess: SampledSet, have: Sequence[MoveSlot]) -> list[MoveSlot]:
    """The world's moves, the ones the Pokemon has spent PP on among them as they stand."""
    spent = {m.id: m for m in have if m.pp < m.maxpp or m.used}
    names = list(dict.fromkeys(guess.moves))[:4]
    for move_id in sorted(set(spent) - set(names)):
        unspent = [n for n in names if n not in spent]
        if len(names) >= 4 and unspent:
            names.remove(unspent[-1])
        if len(names) < 4:
            names.append(move_id)
    return [spent[n].copy() if n in spent else _fresh_move(reg, n) for n in names]


def public_mon(
    reg: Regulation, mon: Pokemon, guess: SampledSet, original: SampledSet,
    *, ability_shown: bool, floor_rule: bool,
) -> Pokemon:
    """A Pokemon the other side has shown, as one world has it: what the game shows from
    ``mon``, the rest from ``guess``. ``original`` (the true set) only says whether the item
    or ability has changed since the game began, which the game announces."""
    new = mon.copy()
    new.nature = guess.nature
    new.sp = {stat: int(guess.sp.get(stat, 0)) for stat in STAT_IDS}
    built = _make_pokemon(reg, mon.slot, guess, None)
    new.maxhp = built.maxhp
    new.hp = _shown_hp(mon, built.maxhp, floor_rule)
    if mon.stats_override is not None and not mon.transformed:
        new.stats_override = None
    original_item = to_id(original.item) if original.item else None
    held = to_id(mon.item) if mon.item else None
    if not mon.is_mega:
        if held == original_item:
            new.item = guess.item
            new.base_item = guess.item
        elif (to_id(mon.base_item) if mon.base_item else None) == original_item:
            new.base_item = guess.item
    if mon.transformed:
        # It wears a copy of one of ours; what comes back on a switch out is its own.
        new.base_ability = guess.ability
        new.base_moves = _world_moves(reg, guess, mon.base_moves or ())
    else:
        if not mon.is_mega and to_id(mon.ability) == to_id(original.ability):
            new.ability = guess.ability
        new.moves = _world_moves(reg, guess, mon.moves)
    if not (mon.is_mega or ability_shown) or new.ability != mon.ability:
        new.ability_state = {}
    kept = [v.copy() for v in mon.volatiles if v.id not in ("choicelock", "unburden")]
    for effect in kept:
        if effect.id == "substitute" and "hp" in effect.extra:
            effect.extra["hp"] = new.maxhp // 4
    if (new.item in CHOICE_ITEMS and mon.active_index is not None and mon.last_move
            and any(m.id == mon.last_move for m in new.moves)):
        kept.append(Effect(id="choicelock", move=mon.last_move))
    if new.ability == "unburden" and mon.item is None and original_item is not None:
        kept.append(Effect(id="unburden"))
    new.volatiles = kept
    return new


def public_position(  # noqa: PLR0913 - the truth, who looks, and the world
    reg: Regulation,
    pos: Position,
    viewer: int,
    originals: dict[str, SampledSet],
    sets: dict[str, SampledSet],
    seen: Collection[str],
    *,
    abilities_shown: Collection[str] = (),
    timers: TimerBook | None = None,
) -> Position:
    """The world position ``viewer`` reads: its own side as it is, the other side with what it
    has shown (``seen`` identities) and ``sets`` (by species) for the rest. An unseen slot
    holds one of the species not yet shown (`hidden.completions` then fills every way)."""
    opp = 1 - viewer
    floor_rule = uses_floor_display(reg)
    world = pos.copy()
    side = pos.sides[opp]
    shown = seen_slots(pos, opp, seen)
    on_board = shown_species(pos, opp, shown)
    spare = sorted(sid for sid in sets if sid not in on_board)
    mons: list[Pokemon] = []
    for mon in side.pokemon:
        if mon.slot not in shown:
            mons.append(_make_pokemon(reg, mon.slot, sets[spare.pop(0)], None))
            continue
        who = identity(mon)
        mons.append(public_mon(
            reg, mon, sets[who], originals[who], ability_shown=who in abilities_shown,
            floor_rule=floor_rule,
        ))
    conditions = [effect.copy() for effect in side.side_conditions]
    if timers is not None:
        timers.note(pos, opp)
        for effect in conditions:
            if effect.id in _SCREENS:
                effect.duration = timers.shown("screen", effect.id, effect.duration)
        if world.field.weather:
            world.field.weather_duration = timers.shown(
                "weather", world.field.weather, world.field.weather_duration)
        if world.field.terrain:
            world.field.terrain_duration = timers.shown(
                "terrain", world.field.terrain, world.field.terrain_duration)
    world.sides[opp] = Side(
        id=side.id, name=side.name, active=list(side.active), pokemon=mons,
        side_conditions=conditions,
        slot_conditions=[[e.copy() for e in group] for group in side.slot_conditions],
        mega_used=side.mega_used,
        mega_capable_slots=[m.slot for m in mons if reg.mega_target(m.species, m.item) is not None],
    )
    return world


# ----------------------------------------------------------------------------- observations

#: Abilities the game announces every time their holder comes in.
_ENTRY_ANNOUNCED = frozenset({
    "intimidate", "pressure", "moldbreaker", "teravolt", "turboblaze", "unnerve", "trace",
    "intrepidsword", "dauntlessshield", "neutralizinggas",
})
#: Announced when they change the field to this.
_ENTRY_WEATHER = {"drizzle": "raindance", "drought": "sunnyday", "sandstream": "sandstorm",
                  "snowwarning": "snowscape", "orichalcumpulse": "sunnyday"}
_ENTRY_TERRAIN = {"electricsurge": "electricterrain", "grassysurge": "grassyterrain",
                  "mistysurge": "mistyterrain", "psychicsurge": "psychicterrain",
                  "hadronengine": "electricterrain"}
#: Effects a trace line puts on one Pokemon that another one's ability or item caused.
_OTHERS = frozenset({
    "intimidate", "roughskin", "ironbarbs", "static", "flamebody", "poisonpoint", "effectspore",
    "gooey", "tanglinghair", "cursedbody", "mummy", "lingeringaroma", "aftermath", "innardsout",
    "perishbody", "cottondown", "poisontouch", "synchronize", "pressure", "magicbounce",
    "rockyhelmet", "jabocaberry", "rowapberry",
})

#: Named by the port's trace but never announced by the game.
_SILENT = frozenset({"regenerator"})

_HP = re.compile(r"^(p[12][ab]) ([+-])(\d+) \((.+)\)$")
_SUBJECT = re.compile(r"^(p[12][ab])\b")
_ENTERS = re.compile(r"^(p[12][ab]) <- (\S+)$")
_FAINT = re.compile(r"^(p[12][ab]) fainted$")
_STATUS = re.compile(r"^(p[12][ab]) -> (brn|psn|tox|par|slp|frz)(?: \(.+\))?$")
_BOOST = re.compile(r"^(p[12][ab]) (\w+) ([+-]\d+) -> ([+-]?\d+)(?: \(.+\))?$")
_PROTECTED = re.compile(r"^(p[12][ab]) .*protected")
#: The port's field lines (S2): weather and terrain coming up (``weather -> x``, ``terrain ->
#: x``, ``p1a set x``), a side condition starting or ending (``p1 side +x`` / ``-x``), a
#: field-wide condition, weather or terrain starting or ending (``x started`` / ``x ended``).
_WEATHER_TO = re.compile(r"^weather -> (\w+)$")
_TERRAIN_TO = re.compile(r"^terrain -> (\w+)$")
_SET = re.compile(r"^p[12][ab] set (\w+)$")
_SIDE = re.compile(r"^p([12]) side ([+-])(\w+)$")
_STARTED = re.compile(r"^(\w+) (started|ended)$")
#: The version of what `turn_seen` records, in each decision of a seat's record
#: (``seenVersion``): 2 has structured field effects, the slot of a switch-in, every item
#: loss and switch nodes after the action that caused them.
SEEN_VERSION = 2
_NAMED = (
    re.compile(r"\(([^()]+)\)"),
    re.compile(r"blocked by (\S+)"),
    re.compile(r"absorbed by (\S+)"),
    re.compile(r"^p[12][ab] traced (\S+)"),
    re.compile(r"^p[12][ab] (\S+) blocked the drop"),
    re.compile(r"^p[12][ab] lost (\S+) "),
)


def _code(text: str) -> tuple[int, int]:
    return int(text[1]) - 1, "ab".index(text[2])


def _party(pos: Position) -> dict[tuple[int, str], Pokemon]:
    return {(s, identity(m)): m for s, side in enumerate(pos.sides) for m in side.pokemon}


def _active(pos: Position) -> dict[tuple[int, int], str]:
    out = {}
    for s, side in enumerate(pos.sides):
        for slot, mon in enumerate(side.active_pokemon()):
            if mon is not None:
                out[(s, slot)] = identity(mon)
    return out


@dataclass
class Seen:
    """What a stretch of the game showed, side-neutrally. ``nodes`` are in the order they
    happened; ``unordered`` are facts the game showed whose place in it is not known."""

    nodes: list[dict[str, Any]] = field(default_factory=list)
    unordered: list[dict[str, Any]] = field(default_factory=list)
    #: (side, identity) that came onto the field.
    entered: set[tuple[int, str]] = field(default_factory=set)
    #: What the nodes carry (`SEEN_VERSION`); 1: a log written before S2.
    version: int = 1


class _Reveals:
    """Reveals of items and abilities, each only where it is the Pokemon's original one."""

    def __init__(self, originals: Sequence[dict[str, SampledSet]]) -> None:
        self.originals = originals
        self.done: set[tuple[int, str, str]] = set()

    def effect(self, side: int, who: str, kind: str, value: str, *, consumed: bool = False
               ) -> dict[str, Any] | None:
        original = self.originals[side][who]
        want = original.item if kind == "item" else original.ability
        if not want or to_id(want) != value:
            return None
        if (side, who, kind) in self.done:
            # A reveal is recorded once; the loss of an item shown before is recorded too
            # (``again``: a record before S2 missed it, `cts_evidence_legacy` passes over it).
            if kind != "item" or not consumed or (side, who, "lost") in self.done:
                return None
            self.done.add((side, who, "lost"))
            return {"kind": kind, "side": side, "target": who, kind: value, "consumed": True,
                    "again": True}
        self.done.add((side, who, kind))
        if consumed:
            self.done.add((side, who, "lost"))
        return {"kind": kind, "side": side, "target": who, kind: value,
                **({"consumed": True} if consumed else {})}


def entry_reveals(
    pos: Position, before: Position | None, entered: Collection[tuple[int, str]], reveals: _Reveals,
) -> list[dict[str, Any]]:
    """The abilities the game announced for the Pokemon that came in (``entered``), read from
    the position they came into (``before``: the one they came from; None: the leads)."""
    out = []
    party = _party(pos)
    for key in sorted(entered):
        mon = party.get(key)
        if mon is None or mon.is_mega:
            continue
        side, who = key
        ability = to_id(reveals.originals[side][who].ability)
        announced = ability in _ENTRY_ANNOUNCED
        for table, now, then in (
            (_ENTRY_WEATHER, pos.field.weather, None if before is None else before.field.weather),
            (_ENTRY_TERRAIN, pos.field.terrain, None if before is None else before.field.terrain),
        ):
            if ability in table and now == table[ability] and then != now:
                announced = True
        if announced:
            got = reveals.effect(side, who, "ability", ability)
            if got is not None:
                out.append(got)
        # An item used up on entry (a Seed under its terrain, a White Herb after an
        # Intimidate, ...) is gone from the position it came into; the game showed it (S2).
        original_item = reveals.originals[side][who].item
        if original_item and not mon.item:
            got = reveals.effect(side, who, "item", to_id(original_item), consumed=True)
            if got is not None:
                out.append({**got, "entry": True})
    return out


def _field_effect(reg: Regulation, line: str) -> dict[str, Any] | None:
    """The structured ``field`` effect of one trace line (S2), or None. A weather or terrain
    coming up keeps the effect the records before S2 had (`cts_likelihood.legacy_field_change`);
    a side condition, a field-wide condition and an ending carry a ``scope`` those records
    never had."""
    if m := _WEATHER_TO.match(line):
        return {"kind": "field", "scope": "weather", "effect": to_id(m.group(1)), "active": True}
    if m := _TERRAIN_TO.match(line):
        return {"kind": "field", "scope": "terrain", "effect": to_id(m.group(1)), "active": True}
    if m := _SET.match(line):
        effect = to_id(m.group(1))
        scope = "terrain" if effect.endswith("terrain") else "weather"
        return {"kind": "field", "scope": scope, "effect": effect, "active": True}
    if m := _SIDE.match(line):
        return {"kind": "field", "scope": "side", "side": int(m.group(1)) - 1,
                "effect": to_id(m.group(3)), "active": m.group(2) == "+"}
    if m := _STARTED.match(line):
        effect = to_id(m.group(1))
        on = m.group(2) == "started"
        if effect == "none":
            return None
        move = reg.moves.get(effect)
        if effect.endswith("terrain"):
            scope = "terrain"
        elif move is not None and move.raw.get("pseudoWeather"):
            scope = "pseudo"
        elif effect in _WEATHERS:
            scope = "weather"
        else:
            return None
        return {"kind": "field", "scope": scope, "effect": effect, "active": on}
    return None


#: The weathers a ``x ended`` line names.
_WEATHERS = frozenset({"sunnyday", "raindance", "sandstorm", "snowscape", "hail", "desolateland",
                       "primordialsea", "deltastream"})


def _named_in(line: str) -> list[str]:
    out = []
    for pattern in _NAMED:
        for text in pattern.findall(line):
            out.append(to_id(text.rpartition(":")[2]))
    return out


def turn_seen(  # noqa: C901, PLR0912, PLR0915 - one pass over the turn's trace
    reg: Regulation,
    originals: Sequence[dict[str, SampledSet]],
    before: Position,
    after: Position,
    lines: Sequence[str],
    acts: Sequence[tuple[int, str]],
) -> Seen:
    """What one turn showed, from the two positions around it and the port's trace of it.

    A move is shown when its PP went down (a flinched or sleeping Pokemon's choice is not),
    in the trace's order. An item or ability is shown when the trace names it for a Pokemon
    that holds it, or its item changed. HP is followed line by line, and dropped for a
    Pokemon whose total does not come to its HP at the end (the trace does not carry every
    change), so no damage is read off a wrong number."""
    seen = Seen(version=SEEN_VERSION)
    reveals = _Reveals(originals)
    start, end = _party(before), _party(after)
    at = _active(before)
    used: dict[tuple[int, str], list[str]] = {}
    for key, mon in start.items():
        now = end.get(key)
        if now is None or mon.transformed or now.transformed:
            continue
        pp = {m.id: m.pp for m in mon.moves}
        used[key] = [m.id for m in now.moves if m.id in pp and m.pp < pp[m.id]]
    shown_moves: set[tuple[int, str, str]] = set()
    hp = {key: mon.hp for key, mon in start.items()}
    hp_effects: dict[tuple[int, str], list[dict[str, Any]]] = {}

    def holders(name: str, subject: tuple[int, int] | None, kind: str) -> tuple[int, str] | None:
        found = []
        for code, who in at.items():
            mon = start.get((code[0], who))
            now = end.get((code[0], who))
            values = {getattr(m, kind) for m in (mon, now) if m is not None}
            if name in {to_id(v) for v in values if v}:
                found.append((code, who))
        if subject is not None:
            mine = [(c, w) for c, w in found if c == subject]
            others = [(c, w) for c, w in found if c[0] != subject[0]]
            if name in _OTHERS:
                found = others
            elif mine:
                found = mine
            else:
                found = [(c, w) for c, w in found if c != subject]
        return (found[0][0][0], found[0][1]) if len(found) == 1 else None

    def read(line: str, effects: list[dict[str, Any]]) -> None:
        entered = _ENTERS.match(line)
        if entered:
            code = _code(entered.group(1))
            species = to_id(entered.group(2))
            who = next((identity(m) for m in after.sides[code[0]].pokemon
                        if species in (to_id(m.species), identity(m))), None)
            if who is None:
                return
            at[code] = who
            seen.entered.add((code[0], who))
            # Inside an action (U-turn, an Eject Button) the switch follows its hit: it is
            # placed after the action's node.
            pending.append({"kind": "switch", "side": code[0], "actor": who, "slot": code[1]})
            effects.extend(entry_reveals(after, before, [(code[0], who)], reveals))
            return
        subject = _code(m.group(1)) if (m := _SUBJECT.match(line)) else None
        who = None if subject is None else at.get(subject)
        if who is not None:
            key = (subject[0], who)
            target = {"side": subject[0], "target": who}
            if m := _HP.match(line):
                mon = start.get(key)
                if mon is not None:
                    amount = int(m.group(3)) * (1 if m.group(2) == "+" else -1)
                    hp[key] = max(0, min(mon.maxhp, hp[key] + amount))
                    # The cause is what the game announces with the change (a move, an item,
                    # the weather): `hp_evidence` reads fixed-fraction changes by it.
                    effect = {"kind": "hp", **target, "hp": hp[key], "maxhp": mon.maxhp,
                              "cause": to_id(m.group(4))}
                    effects.append(effect)
                    hp_effects.setdefault(key, []).append(effect)
            elif _FAINT.match(line):
                effects.append({"kind": "faint", **target})
            elif m := _STATUS.match(line):
                effects.append({"kind": "status", **target, "status": m.group(2)})
            elif m := _BOOST.match(line):
                effects.append({"kind": "stat-change", **target, "changes": {m.group(2): int(m.group(3))},
                                "to": int(m.group(4))})
            elif _PROTECTED.match(line):
                effects.append({"kind": "protected", **target})
        if (field_effect := _field_effect(reg, line)) is not None:
            effects.append(field_effect)
        elif line.startswith(("weather ->", "terrain ->")) or " set " in line:
            effects.append({"kind": "field"})
        for name in _named_in(line):
            if name in reg.moves or name in _SILENT:
                continue
            kind = "ability" if name in reg.abilities else "item" if name in reg.items else None
            if kind is None:
                continue
            holder = holders(name, subject, kind)
            if holder is None:
                continue
            now = end.get(holder)
            consumed = kind == "item" and now is not None and now.item is None
            got = reveals.effect(*holder, kind, name, consumed=consumed)
            if got is not None:
                effects.append(got)

    bounds = [int(a[0]) for a in acts] + [len(lines)]
    first = bounds[0] if acts else len(lines)
    pre: list[dict[str, Any]] = []
    pending: list[dict[str, Any]] = []

    def flush() -> None:
        seen.nodes.extend(pending)
        pending.clear()

    for line in lines[:first]:
        read(line, pre)
        flush()
    if pre:
        seen.nodes.append({"kind": "residual", "effects": pre})
    for k, (begin, label) in enumerate(acts):
        words = str(label).split()
        node: dict[str, Any] | None = None
        effects: list[dict[str, Any]] = []
        if words and words[0][:1] == "p" and len(words) >= 2:
            code = _code(words[0])
            who = at.get(code)
            # The port names a move as it is shown ("Fake Out") and a switch by party index.
            rest = " ".join(words[1:])
            if who is not None and rest == "mega":
                now = end.get((code[0], who))
                node = {"kind": "mega", "side": code[0], "actor": who,
                        "to": to_id(now.species) if now is not None else ""}
            elif who is not None and not rest.startswith("switch->"):
                move = to_id(rest)
                if move in used.get((code[0], who), ()):
                    node = {"kind": "action", "side": code[0], "actor": who, "move": move}
                    shown_moves.add((code[0], who, move))
        for line in lines[int(begin):bounds[k + 1]]:
            read(line, effects)
            if node is None:
                flush()
        if node is not None:
            node["effects"] = effects
            seen.nodes.append(node)
            for moved in pending:
                moved["within"] = True
        elif effects:
            seen.nodes.append({"kind": "residual", "effects": effects})
        flush()

    final = {key: mon.hp for key, mon in end.items()}
    for key, effects_of in hp_effects.items():
        if hp[key] != final.get(key):
            for effect in effects_of:
                effect["kind"] = "unread-hp"

    for key in sorted(used):
        side, who = key
        for move in used[key]:
            if (side, who, move) not in shown_moves:
                # Shown, but not where in the turn: no order is read from it.
                seen.unordered.append({"kind": "action", "side": side, "actor": who, "move": move,
                                       "from": "unordered", "effects": []})
    for key, mon in sorted(start.items()):
        now = end.get(key)
        if now is None:
            continue
        if mon.item and now.item != mon.item:
            got = reveals.effect(*key, "item", to_id(mon.item), consumed=now.item is None)
            if got is not None:
                seen.unordered.append(got)
        if now.is_mega and not mon.is_mega and not any(
                n["kind"] == "mega" and (n["side"], n["actor"]) == key for n in seen.nodes):
            seen.unordered.append({"kind": "mega", "side": key[0], "actor": key[1],
                                   "to": to_id(now.species)})
    for s, side in enumerate(after.sides):
        for mon in side.active_pokemon():
            if mon is not None:
                seen.entered.add((s, identity(mon)))
    return seen


# ----------------------------------------------------------------------------- a seat


def _side_name(side: int, viewer: int) -> str:
    return "ally" if side == viewer else "opponent"


def seen_to_json(seen: Seen) -> dict[str, Any]:
    return {"nodes": seen.nodes, "unordered": seen.unordered,
            "entered": sorted([int(s), str(w)] for s, w in seen.entered),
            **({"version": seen.version} if seen.version != 1 else {})}


def seen_from_json(data: dict[str, Any]) -> Seen:
    return Seen(nodes=list(data.get("nodes") or []), unordered=list(data.get("unordered") or []),
                entered={(int(s), str(w)) for s, w in data.get("entered") or []},
                version=int(data.get("version") or 1))


class CtsLog:
    """Every call a game's two seats received, in order (``--cts-log``): ``observe`` (a
    stretch's start position and what it showed, the same for both seats) and ``worlds`` (a
    seat reading its worlds at a position). `tools/belief_replay.py` feeds them to fresh seats
    under any belief, so a belief is judged offline on the games' own observations. Each
    position is stored once."""

    def __init__(self) -> None:
        self.positions: list[dict[str, Any]] = []
        self._index: dict[str, int] = {}
        self.events: list[dict[str, Any]] = []

    def _ref(self, pos: Position) -> int:
        data = pos.to_json()
        text = json.dumps(data, sort_keys=True)
        found = self._index.get(text)
        if found is None:
            found = self._index[text] = len(self.positions)
            self.positions.append(data)
        return found

    def observe(self, before: Position, seen: Seen) -> None:
        self.events.append({"kind": "observe", "pos": self._ref(before), "seen": seen_to_json(seen)})

    def worlds(self, side: int, pos: Position, bench_drop: str) -> None:
        self.events.append({"kind": "worlds", "side": side, "pos": self._ref(pos),
                            "benchDrop": bench_drop})

    def to_json(self) -> dict[str, Any]:
        return {"version": 1, "positions": self.positions, "events": self.events}


def merge_same_positions(items: Sequence[Determinization]) -> list[Determinization]:
    """``items`` with the ones whose positions are the same merged into the first of them,
    weights summed (the order of first appearance kept)."""
    merged: dict[str, int] = {}
    out: list[Determinization] = []
    for item in items:
        key = json.dumps(item.position.to_json(), sort_keys=True)
        k = merged.get(key)
        if k is None:
            merged[key] = len(out)
            out.append(item)
        else:
            one = out[k]
            out[k] = Determinization(one.position, one.species, one.slots, one.weight + item.weight,
                                     exact=one.exact)
    return out


class CtsSeat:
    """One seat's knowledge of the other side across a game."""

    def __init__(  # noqa: PLR0913 - the seat, the prior and its selection belief
        self, reg: Regulation, side: int, opponent_sheet: Sequence[SampledSet], settings: CtsSettings,
        *, bench_prior: BenchPrior | None = None, node: Any = None,  # noqa: ANN401
        belief: str | None = None, log: CtsLog | None = None, sp_belief: str | None = None,
    ) -> None:
        self.reg = reg
        self.side = side
        self.opp = 1 - side
        self.settings = settings
        self.node = node
        self.log = log
        #: ``cts``, or under an open sheet with hidden SP ``ots-sp`` / ``ots-nature-sp``
        #: (`CtsSettings.knowledge`).
        self.knowledge = settings.knowledge
        if settings.ots is None:
            #: How the seat reads the other side's sets (`cts_belief.belief_config`; the
            #: condition's ``cts_belief``, None: `cts_belief.DEFAULT_BELIEF` = v3).
            self.belief: Any = cts_belief.belief_config(belief)
            #: The seat's state for a v2 belief (`cts_belief.SeatBelief`): the six's field
            #: teams indexed once, the joint read of the last decision.
            self._seat_belief: Any = cts_belief.SeatBelief(reg, settings.prior, self.belief)
        else:
            from .ots_belief import OtsSeatBelief

            # The sheet is masked inside (only ``sp_belief=oracle`` keeps the true SP).
            self._seat_belief = OtsSeatBelief(reg, settings.prior, opponent_sheet, mode=settings.ots,
                                              config=sp_belief)
            #: `ots_belief.SpBeliefConfig` (the condition's ``sp_belief``, None: evidence).
            self.belief = self._seat_belief.config
        #: The six species of team preview, in the sheet's order: all that is known at start.
        self.six = [to_id(s.species) for s in opponent_sheet]
        # The true sets: read only to tell that an item or ability changed (`public_mon`),
        # and to attribute what the game announced (`turn_seen`). Never handed to a solver.
        self._originals = {to_id(s.species): s for s in opponent_sheet}
        self.bench_prior = bench_prior
        self.record: dict[str, Any] = {"foeSix": list(self.six), "decisions": []}
        self.seen: frozenset[str] = frozenset()
        self.leads: frozenset[str] | None = None
        self.timers = TimerBook()
        self._beliefs: tuple[int, dict[str, Any]] | None = None
        # A CTS seat cannot read a species the field lacks; a hidden-SP seat one no pool
        # pasted a spread of (its SP is the neutral one).
        unknown = ([s for s in self.six if s not in settings.prior.entries] if settings.ots is None
                   else [s for s in self.six if not settings.prior.spreads.get(s)])
        self.diag: dict[str, Any] = {
            "updates": 0, "unknownSpecies": unknown, "worlds": [], "types": [], "droppedWorlds": 0,
            "beliefMs": [],
        }

    # -- the belief
    def beliefs(self) -> dict[str, Any]:
        """`cts_belief.SpeciesCtsBelief` of each of the six, from what has been seen so far."""
        decisions = self.record["decisions"]
        if self._beliefs is not None and self._beliefs[0] == len(decisions):
            return self._beliefs[1]
        fallbacks = {sid: blank_set(self.reg, sid) for sid in self.six}
        started = time.perf_counter()
        out = self._seat_belief.read(
            self.record, self.six, fallbacks, particles=self.settings.particles, node=self.node)
        self.diag["beliefMs"].append((time.perf_counter() - started) * 1000.0)
        self._beliefs = (len(decisions), out)
        return out

    @property
    def joint(self) -> Any:  # noqa: ANN401
        """The last read's `cts_belief.JointRead` (v2's team-paste mixture), or None."""
        self.beliefs()
        return self._seat_belief.joint

    def _shown_abilities(self) -> set[str]:
        return {sid for sid, b in self.beliefs().items() if b.observed_ability}

    def best_sets(self) -> dict[str, SampledSet]:
        return {sid: b.candidates[0].sampled for sid, b in self.beliefs().items()}

    def view(self, pos: Position, sets: dict[str, SampledSet]) -> Position:
        return public_position(
            self.reg, pos, self.side, self._originals, sets, self.seen,
            abilities_shown=self._shown_abilities(), timers=self.timers,
        )

    # -- the worlds
    def bench_species(self, pos: Position, unseen: bool = False) -> list[tuple[str, float]]:
        """The other side's species that may stand on its bench, each with P(it does), from
        what is public: a seen Pokemon not on the field and not fainted is there for sure;
        with ``unseen`` an unseen one is there by its share of the unseen slots (the bench
        prior's selections where the seat has one, else even)."""
        side = pos.sides[self.opp]
        active = {identity(m) for m in side.active_pokemon() if m is not None}
        fainted = {identity(m) for m in side.pokemon if m.fainted}
        out = [(sid, 1.0) for sid in self.six
               if sid in self.seen and sid not in active and sid not in fainted]
        if not unseen:
            return out
        unseen = [sid for sid in self.six if sid not in self.seen]
        open_slots = max(0, len(side.pokemon) - len(self.seen & set(self.six)))
        if not unseen or open_slots == 0:
            return out
        share = {sid: min(1.0, open_slots / len(unseen)) for sid in unseen}
        if self.bench_prior is not None:
            shown = shown_species(pos, self.opp, seen_slots(pos, self.opp, self.seen))
            weights = self.bench_prior.weights(shown, self.leads)
            total = sum(weights.values())
            if total > 0.0:
                share = {sid: sum(w for key, w in weights.items() if sid in key) / total
                         for sid in unseen}
        return out + [(sid, share[sid]) for sid in unseen]

    def set_worlds(self, pos: Position, config: Any = None) -> list[tuple[float, dict[str, Any]]]:  # noqa: ANN401
        """The set worlds of a move read (`cts_belief.set_combos`): up to ``sheets`` (the
        belief's ``worlds`` where it names one) over the uncertain active Pokemon, and with
        the belief's ``bench`` over that many uncertain bench Pokemon too (``bench_unseen``:
        unseen ones among them). ``config`` (a `cts_belief.BeliefConfig`) stands in for the
        seat's own for those three knobs only (the replay's world variants)."""
        knobs = config if config is not None else self.belief
        beliefs = self.beliefs()
        active = [identity(m) for m in pos.sides[self.opp].active_pokemon()
                  if m is not None and not m.fainted]
        dims = int(getattr(knobs, "bench", 0) or 0)
        bench = self.bench_species(pos, bool(getattr(knobs, "bench_unseen", False))) if dims else ()
        return cts_belief.set_combos(
            active, beliefs, max_worlds=getattr(knobs, "worlds", None) or self.settings.sheets,
            joint=self._seat_belief.joint, bench=bench, bench_dims=dims,
            bench_extra=int(getattr(knobs, "bench_extra", 0) or 0))

    def worlds(self, pos: Position, bench_drop: str = "none", config: Any = None) -> list[Determinization]:  # noqa: ANN401
        """The positions this seat cannot tell apart, heaviest first, weights summing to 1:
        the set worlds (`set_worlds`: up to ``sheets``, branching over the uncertain active
        Pokemon) times every way of filling the unseen slots of each. ``config`` is
        `set_worlds`'s (the replay's world variants)."""
        if self.log is not None:
            self.log.worlds(self.side, pos, bench_drop)
        self.seen = seen_identities(pos, self.opp, self.seen)
        combos = self.set_worlds(pos, config)
        best = self.best_sets()
        items: list[Determinization] = []
        for weight, chosen in combos:
            sets = {**best, **{sid: c.sampled for sid, c in chosen.items()}}
            world = self.view(pos, sets)
            shown = seen_slots(world, self.opp, self.seen)
            weights = None
            if self.bench_prior is not None:
                weights = self.bench_prior.weights(
                    shown_species(world, self.opp, shown), self.leads) or None
            for item in completions(
                self.reg, world, self.opp, [sets[sid] for sid in self.six], seen=shown, weights=weights,
            ):
                items.append(Determinization(
                    item.position, item.species, (), float(weight) * item.weight, exact=True))
        total = sum(i.weight for i in items) or 1.0
        items = [Determinization(i.position, i.species, (), i.weight / total, exact=True) for i in items]
        if getattr(config if config is not None else self.belief, "bench", 0):
            # Worlds that differ only in a bench set give the same position in every
            # completion that leaves that Pokemon out: one type each, their weights summed.
            items = merge_same_positions(items)
        items = drop_light(items, bench_drop)
        items = sorted(items, key=lambda i: -i.weight)
        self.diag["worlds"].append(len(combos))
        self.diag["types"].append(len(items))
        return items

    # -- observations
    def _append(self, pos: Position | None, nodes: Sequence[dict[str, Any]], version: int = 1) -> None:
        timeline = []
        for node in nodes:
            out = dict(node)
            if "side" in out:
                out["side"] = _side_name(out["side"], self.side)
            effects = []
            for eff in node.get("effects", ()):
                if eff["kind"] == "unread-hp":
                    continue
                e = dict(eff)
                if "side" in e:
                    mine = e["side"] == self.side
                    e["side"] = _side_name(e["side"], self.side)
                    if e["kind"] == "hp":
                        value, maxhp = e.pop("hp"), e.pop("maxhp")
                        if mine:
                            e["hp"] = value
                        else:
                            e["hpPercent"] = displayed_percent(
                                value, maxhp, floor_rule=uses_floor_display(self.reg))
                effects.append(e)
            if "effects" in node:
                out["effects"] = effects
            timeline.append(out)
        decision: dict[str, Any] = {"timeline": timeline}
        if version >= 2:
            decision["seenVersion"] = version
        if pos is not None:
            view = self.view(pos, self.best_sets()).to_json()
            if self.side == 1:
                # The belief's readers take the other side to be side 1 of the record.
                view["sides"] = [view["sides"][1], view["sides"][0]]
                view["sides"][0]["id"], view["sides"][1]["id"] = "p1", "p2"
            decision["position"] = view
            floor_rule = uses_floor_display(self.reg)
            decision["boardDisplay"] = {"slots": {
                f"opp{slot}": {"species": identity(m),
                               "hpPercent": displayed_percent(m.hp, m.maxhp, floor_rule=floor_rule)}
                for slot, m in enumerate(pos.sides[self.opp].active_pokemon()) if m is not None
            }}
        self.record["decisions"].append(decision)
        self._beliefs = None

    def observe(self, before: Position, seen: Seen) -> None:
        """Adds a stretch of the game that began at ``before`` to the record."""
        if self.log is not None and self.side == 0:
            # Both seats are given every stretch: one copy is logged.
            self.log.observe(before, seen)
        self.seen = seen_identities(before, self.opp, self.seen) | {
            who for side, who in seen.entered if side == self.opp}
        self._append(before, seen.nodes, seen.version)
        if seen.unordered:
            self._append(None, seen.unordered, seen.version)
        self.diag["updates"] += 1

    def diagnostics(self) -> dict[str, Any]:
        beliefs = self.beliefs()
        worlds, types = self.diag["worlds"], self.diag["types"]
        evidence = [e for b in beliefs.values() for e in b.evidence]
        ms = self.diag["beliefMs"]
        return {
            "side": self.side,
            "belief": self.belief.name,
            **({"knowledge": self.knowledge} if self.knowledge != "cts" else {}),
            **({"beliefMsMean": round(float(np.mean(ms)), 3)} if ms and self.knowledge != "cts" else {}),
            "updates": self.diag["updates"],
            "seenSpecies": len(self.seen),
            "revealedMoves": sum(len(b.observed_moves) for b in beliefs.values()),
            "revealedItems": sum(1 for b in beliefs.values() if b.observed_item),
            "revealedAbilities": sum(
                1 for b in beliefs.values() if b.observed_ability or b.observed_mega_ability),
            "evidenceApplied": sum(1 for e in evidence if e.get("applied")),
            "decisions": len(types),
            "meanWorlds": round(float(np.mean(worlds)), 3) if worlds else 0.0,
            "meanTypes": round(float(np.mean(types)), 3) if types else 0.0,
            "maxTypes": max(types, default=0),
            "droppedWorlds": self.diag["droppedWorlds"],
            "unknownSpecies": self.diag["unknownSpecies"],
        }


def _declined(error: Exception) -> bool:
    """Whether the port declined a position (a rule it does not model), not a broken request.
    A read's root fill and a replacement node say so inside a fault ("the port refused ...")."""
    if isinstance(error, engine_client.EngineRefused):
        return True
    return isinstance(error, engine_client.EngineFault) and "the port refused" in str(error)


def _readable(seat: CtsSeat, items: list[Determinization], probe: Any) -> list[Determinization]:  # noqa: ANN401
    """``items`` less the worlds ``probe`` is declined on (counted), reweighted; None left is
    an empty list."""
    kept = []
    for item in items:
        try:
            probe(item)
        except (engine_client.EngineRefused, engine_client.EngineFault) as error:
            if not _declined(error):
                raise
            seat.diag["droppedWorlds"] += 1
            continue
        kept.append(item)
    total = sum(i.weight for i in kept) or 1.0
    return [Determinization(i.position, i.species, (), i.weight / total, exact=True) for i in kept]


# ----------------------------------------------------------------------------- the game


def _keys(actions: Sequence[SideAction]) -> list[tuple]:
    return [engine_deepen.world_key(a) for a in actions]


def cts_root_q(solved: Any) -> np.ndarray | None:  # noqa: ANN401 - humanplay.SolvedMove
    """Side 0's root matrix of a CTS read over (``solved.ours`` x ``solved.theirs``): each
    column of the other side averaged over the worlds that play it (a cell off a world's menu
    is a placeholder, not a value). NaN where no world does; None without a snapshot."""
    source = solved.q_source
    if not source or source[0] != "deepened":
        return None
    _kind, snapshot, weights, me = source
    if not snapshot or "prices" not in snapshot:
        return None
    own, other = (solved.ours, solved.theirs) if me == 0 else (solved.theirs, solved.ours)
    w = np.asarray(weights, dtype=np.float64)
    if w.sum() <= 0:
        return None
    w = w / w.sum()
    try:
        _eq, prices = engine_deepen._equilibrium(snapshot, w, len(own), len(other))  # noqa: SLF001
    except ValueError:
        return None
    if len(prices) != len(w):
        return None
    avail = snapshot.get("avail")
    total = np.zeros((len(own), len(other)))
    held = np.zeros(len(other))
    for k, price in enumerate(prices):
        on = np.ones(len(other)) if avail is None else np.asarray(avail[k], dtype=np.float64)
        total += w[k] * on * np.asarray(price, dtype=np.float64)
        held += w[k] * on
    mean = np.where(held > 0, total / np.where(held > 0, held, 1.0), np.nan)
    # Side 1's prices are the negated transpose of side 0's (`humanplay.root_q_of`).
    return mean if me == 0 else -mean.T


class SeatReads:
    """What a game whose seats read the other side through a `CtsSeat` shares: the leads and
    every stretch observed by each seat, a move read over the seat's worlds (`_seat_move`), a
    replacement and a mid-turn switch over them. ``cts_seats`` holds a seat per side, None for
    a side that reads otherwise (a person's, `HiddenSpHumanGame`)."""

    cts_seats: tuple[CtsSeat | None, CtsSeat | None]

    def _init_seats(self, cts_seats: tuple[CtsSeat | None, CtsSeat | None]) -> None:
        self.cts_seats = cts_seats
        self._led = False
        #: The last resumed turn of the current turn, with its trace (`_self_switch`).
        self._resumed: Any = None

    def _live_seats(self) -> list[CtsSeat]:
        return [seat for seat in self.cts_seats if seat is not None]


    def _observe_leads(self, pos: Position) -> None:
        if self._led:
            return
        self._led = True
        originals = self._originals_by_side()
        entered = {(s, who) for (s, _slot), who in _active(pos).items()}
        seen = Seen(entered=entered, version=SEEN_VERSION)
        seen.nodes.append({"kind": "residual", "effects": entry_reveals(
            pos, None, entered, _Reveals(originals))})
        for seat in self._live_seats():
            seat.leads = frozenset(who for s, who in entered if s == seat.opp)
            seat.observe(pos, seen)

    def _originals_by_side(self) -> list[dict[str, SampledSet]]:
        return [{to_id(s.species): s for s in self.sheets[side]} for side in (0, 1)]

    # -- moves
    def _seat_move(self, pos, spreads, recorded_shown):  # noqa: ANN001, ANN202, ARG002
        """`humanplay.HumanGame._agent_move` for a seat under a closed sheet. ``spreads`` (the
        true sheets' completions) is not read."""
        reg, agent, me = self.reg, self.agent, self.me
        you = 1 - me
        seat = self.cts_seats[me]
        started = time.perf_counter()
        items = seat.worlds(pos, agent.bench_drop)
        classes = len(items)
        counts = (humanplay.legal_count(reg, items[0].position, me),
                  humanplay.legal_count(reg, items[0].position, you), classes)
        plan = humanplay.plan_move(agent.seconds, agent.cores, *counts, form=agent.form,
                                   width_only=False, width=agent.width)
        limits = (plan.width, plan.width)
        legal = {a.to_choice(): a for a in side_actions(reg, pos, me)}
        menus = [rootmenus.vp_menus(reg, i.position, (i.position, i.position), limits) for i in items]
        # Our own menu is the heaviest world's ranking, held to what the game offers us.
        ours = [legal[a.to_choice()] for a in menus[0][me] if a.to_choice() in legal]
        ours = ours or list(legal.values())[:plan.width]
        other = [list(m[you]) for m in menus]
        if not ours or any(not o for o in other):
            return None
        menu_seconds = time.perf_counter() - started
        halt = None if agent.halt is None else humanplay.Halt(agent.halt)
        tally = humanplay.Tally()
        # The open game's budget (`HumanGame._agent_move`). A CTS root is M-SM's whatever is
        # left, so a move the rule leaves no deepening still has the least it deepens by.
        if agent.clock == "wall":
            cells = int(round(plan.budget_ms))
        else:
            cells = cells_for_seconds(
                max(plan.deepen_ms, humanplay.MIN_DEEPEN_MS) / 1000.0, agent.cores, form=agent.form)

        def budget_of() -> Any:  # noqa: ANN401
            if agent.clock == "wall":
                return WallBudget(ms=float(cells), start=started, stop=halt, gate=tally)
            return CountedBudget(cells=cells, prices=COSTS[agent.form, agent.cores], stop=halt, gate=tally)

        def solve(kept: Sequence[int]) -> humanplay.SolvedMove:
            chosen = [items[k] for k in kept]
            total = sum(i.weight for i in chosen)
            chosen = [Determinization(i.position, i.species, (), i.weight / total, exact=True)
                      for i in chosen]
            theirs = [other[k] for k in kept]
            side0, side1 = (ours, theirs[0]) if me == 0 else (theirs[0], ours)
            return humanplay.solve_move(
                reg, chosen[0].position, me, side0, side1, {you: chosen}, agent.leaf,
                budget=ChanceConfig.matrix(), exact=False, search_budget=budget_of(),
                levels=agent.max_levels, batch=agent.batch, discount=agent.discount,
                replace=agent.replace, knockouts=agent.knockouts, iterative=agent.iterative,
                decided=agent.decided, search="sm",
                sm={"batch": agent.sm_batch, "k0": agent.sm_k0, "anchor": agent.sm_anchor,
                    "prior": "vp", "vp_temp": agent.sm_vp_temp, "info_set": agent.sm_info_set,
                    "pipe": agent.sm_pipe, "oracle_free_ms": agent.sm_oracle_free_ms,
                    "oracle_ms": agent.sm_oracle_ms, "skip_done": agent.sm_skip_done,
                    "trees": agent.sm_trees, "async_oracle": agent.sm_async_oracle,
                    "lanes": agent.sm_lanes, "vloss": agent.sm_vloss,
                    "skip_min_live": agent.sm_skip_live, "skip_min_still": agent.sm_skip_still},
                other_by_world=theirs if len(chosen) > 1 else None,
            )

        try:
            try:
                solved = solve(range(len(items)))
            except (engine_client.EngineRefused, engine_client.EngineFault) as error:
                if not _declined(error):
                    raise
                kept = []
                for k in range(len(items)):
                    try:
                        solve([k])
                    except (engine_client.EngineRefused, engine_client.EngineFault) as one:
                        if not _declined(one):
                            raise
                        seat.diag["droppedWorlds"] += 1
                        continue
                    kept.append(k)
                if not kept or len(kept) == len(items):
                    raise
                solved = solve(kept)
        except EquilibriumError:
            return None
        self.last_solved = solved
        strategy, model, value = solved.strategy, solved.model, solved.value
        mine = solved.ours if me == 0 else solved.theirs
        theirs_union = solved.theirs if me == 0 else solved.ours
        index = _sample_index(self.rng, strategy)
        action = legal.get(mine[index].to_choice(), mine[index])
        self.last_read = (me, mine, theirs_union, strategy, model, None, False)
        took = time.perf_counter() - started
        braked = halt is not None and halt.stopped
        self.record.unmodelled.extend(solved.unmodelled)
        self.record.search_seconds[me] += took
        report = None if solved.deepened is None else solved.deepened.to_json()
        extra = {"plan": {**plan.to_json(), "clock": agent.clock, "deepenBudget": cells,
                          "exact": False, "classes": classes}}
        self.clock.append({
            "decision": len(self.record.decisions), "turn": pos.turn, "kind": "move",
            "budget": agent.seconds, "seconds": round(took, 4),
            "ratio": round(took / agent.seconds, 4) if agent.seconds > 0 else None,
            "menuSeconds": round(menu_seconds, 4), "width": plan.width, "rows": len(mine),
            "cols": len(theirs_union), "classes": classes, "worlds": seat.diag["worlds"][-1],
            "nodeCells": len(mine) * sum(len(o) for o in other),
            "predictedMs": round(plan.predicted_ms, 3), "deepenBudget": cells,
            "value0": round(float(value), 5), "spentUnits": round(tally.last, 3),
            **({"deepened": report} if report is not None else {}),
            **({"sm": got} if (got := humanplay.sm_counts(solved)) is not None else {}),
            **({"memoryStop": True} if braked else {}),
        })
        own_side = (mine, strategy.tolist()) if me == 0 else (theirs_union, model)
        foe_side = (theirs_union, model) if me == 0 else (mine, strategy.tolist())
        decision = Decision(
            turn=pos.turn, kind="move", position=pos.to_json(),
            own_actions=[a.to_choice() for a in own_side[0]],
            own_policy=[float(x) for x in own_side[1]],
            foe_actions=[a.to_choice() for a in foe_side[0]],
            foe_policy=[float(x) for x in foe_side[1]],
            search_value=value,
            own_chosen=action.to_choice() if me == 0 else None,
            foe_chosen=action.to_choice() if me == 1 else None,
            shown=recorded_shown,
            deepened=([report, None] if me == 0 else [None, report]) if report is not None else None,
        )
        return action, decision, extra

    # -- replacements
    def _replacement_mixture(self, pos, options, side, shown, leads):  # noqa: ANN001, ANN202, ARG002
        """`HumanGame._replacement_mixture` over the seat's worlds, on the seat's own leaf."""
        seat = self.cts_seats[side]
        if seat is None:
            return super()._replacement_mixture(pos, options, side, shown, leads)
        other = 1 - side
        mine = options[side]
        policy = [1.0]
        model = [1.0 / len(options[other])] * len(options[other])
        value = 0.5
        if len(mine) > 1 or len(options[other]) > 1:
            leaf = self._leaf_agent(side).leaf
            items = seat.worlds(pos, self._leaf_agent(side).bench_drop)

            def solve(chosen: list[Determinization]) -> Any:  # noqa: ANN401
                return replacenode.solve(self.reg, options, {other: chosen}, (leaf, leaf), sides=(side,))

            try:
                answers = solve(items)
            except (engine_client.EngineRefused, engine_client.EngineFault) as error:
                if not _declined(error):
                    raise
                items = _readable(seat, items, lambda one: solve([one]))
                if not items:
                    raise
                answers = solve(items)
            strategy, own_value, replies = answers[side]
            policy = strategy
            model = humanplay._averaged(replies, [i.weight for i in items])  # noqa: SLF001
            value = own_value if side == 0 else -own_value
        return policy, model, value

    def _replacement(self, pos, owed, seen, shown, leads, recorded_shown):  # noqa: ANN001, ANN202
        after = super()._replacement(pos, owed, seen, shown, leads, recorded_shown)
        reveals = _Reveals(self._originals_by_side())
        before = _active(pos)
        came = {(s, slot): who for (s, slot), who in _active(after).items() if before.get((s, slot)) != who}
        entered = {(s, who) for (s, _slot), who in came.items()}
        got = Seen(entered=entered, version=SEEN_VERSION)
        got.nodes = [{"kind": "switch", "side": s, "actor": who, "slot": slot}
                     for (s, slot), who in sorted(came.items())]
        got.nodes.append({"kind": "residual", "effects": entry_reveals(after, pos, entered, reveals)})
        for seat in self._live_seats():
            seat.observe(pos, got)
        return after

    # -- mid-turn switches
    def _self_switch(self, pause, hidden):  # noqa: ANN001, ANN202, ARG002
        """A mid-turn switch chosen by the chooser over its worlds, the other side's pending
        actions taken out of the turn it looks ahead in (it has not seen them)."""
        reg = self.reg
        # The true turn's alternatives: who chooses, from what, and (traced) what then happens.
        chooser, real = engine.ask(
            reg, lambda node: node.resume_alternatives(pause, full=True, events=True))
        if chooser is None or not real:
            return None
        started = time.perf_counter()
        other = 1 - chooser
        seat = self.cts_seats[chooser]
        if seat is None:
            raise AssertionError(f"side {chooser} has no seat to choose its mid-turn switch")
        leaf = self._leaf_agent(chooser).leaf
        state = pause.raw["state"]
        blind = engine_client.PortPause(
            probability=pause.probability, position=pause.position,
            raw={**pause.raw, "state": {
                **state, "remaining": [q for q in state["remaining"] if q["side"] != other]}},
        )
        options = [o.to_choice() for o, _resumed in real]
        items = seat.worlds(pause.position, self._leaf_agent(chooser).bench_drop)
        scored: list[tuple[float, list[float]]] = []

        def score(item: Determinization) -> None:
            _who, alternatives = engine.resume_alternatives(reg, blind, world=(item.position, other))
            plans = {o.to_choice(): engine.turn_leaves(reg, resumed) for o, resumed in alternatives}
            flat = [p for name in options for p in plans[name].positions]
            values = np.asarray(leaf(flat), dtype=np.float64) if flat else np.zeros(0)
            out, offset = [], 0
            for name in options:
                count = len(plans[name].positions)
                out.append(float(plans[name].value(values[offset:offset + count])))
                offset += count
            scored.append((item.weight, out))

        _readable(seat, items, score)
        if not scored:
            return None
        total = sum(w for w, _ in scored)
        scores = np.sum([np.asarray(v) * (w / total) for w, v in scored], axis=0)
        self.record.unmodelled.append(
            "mid-turn replacement chosen without the opponent's pending actions (closed sheet)")
        best = _record_self_switch(self.record, pause, chooser, options, scores, None)
        self.clock.append({
            "decision": len(self.record.decisions) - 1, "turn": pause.position.turn,
            "kind": "selfswitch", "seconds": round(time.perf_counter() - started, 4),
            "side": chooser,
        })
        resumed = real[best][1]
        self._resumed = resumed
        return resumed

    # -- the turn
    def _advance_turn(self, pos, chosen, hidden):  # noqa: ANN001, ANN202
        self._resumed = None
        advanced = super()._advance_turn(pos, chosen, hidden)
        if advanced is not None and self.drawn is not None:
            self._observe_turn(pos, chosen, advanced)
        return advanced

    def _observe_turn(self, pos: Position, chosen: Sequence[SideAction], after: Position) -> None:
        index, is_branch = self.drawn
        # The drawn outcome asked again for its trace: the draw is made, no rng is read.
        answer = engine.turn(self.reg, pos, list(chosen), ChanceConfig.exact(), select=index, events=True)
        lines: list[str] = []
        acts: list[tuple[int, str]] = []
        if is_branch:
            lines, acts = list(answer.events), list(answer.acts)
        elif answer.pause is not None:
            lines, acts = list(answer.pause.events), list(answer.pause.acts)
            if self._resumed is not None and self._resumed.outcomes is not None:
                final = after.to_json()
                landed = next((o for o in self._resumed.outcomes if o.position.to_json() == final), None)
                if landed is not None:
                    acts += [(start + len(lines), label) for start, label in landed.acts]
                    lines += list(landed.events)
        seen = turn_seen(self.reg, self._originals_by_side(), pos, after, lines, acts)
        for seat in self._live_seats():
            seat.observe(pos, seen)




class CtsGame(SeatReads, timematch.TimedGame):
    """`TimedGame` where each seat reads the other side through its own `CtsSeat` (a closed
    sheet, or an open one with the SP hidden)."""

    def __init__(self, *args: Any, cts_seats: tuple[CtsSeat, CtsSeat], **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(*args, **kwargs)
        self._init_seats(cts_seats)

    # -- moves
    def _agent_move(self, pos, spreads, recorded_shown, **ponder):  # noqa: ANN001, ANN003, ANN202
        self._observe_leads(pos)
        return super()._agent_move(pos, spreads, recorded_shown, **ponder)


    # -- AIVAT
    def _aivat_read(self, got: Any) -> dict[str, Any]:  # noqa: ANN401
        """The seat's menu and mixture (its own actions, exact), and its root matrix with the
        actions as `engine_deepen.world_key` names them: the other side's columns are actions
        of guessed sets, whose choice text does not name the same move as in the game."""
        solved = self.last_solved
        assert self.last_read is not None and solved is not None
        mine, strategy = self.last_read[1], self.last_read[3]
        q = cts_root_q(solved)
        return {
            "menu": [a.to_choice() for a in mine],
            "keys": _keys(mine),
            "p": np.asarray(strategy, dtype=np.float64),
            "drawn": got[0].to_choice(),
            "matrix": None if q is None else (_keys(solved.ours), _keys(solved.theirs), q),
        }

    def _saw_mixtures(self, pos: Position) -> None:
        """`TimedGame._saw_mixtures`, each matrix's rows and columns renamed to the choices of
        the two seats' real menus. Q is fixed by the two reads before any draw it corrects,
        so the term stays a martingale difference; what it cannot name it leaves out."""
        decision = len(self.record.decisions)
        reads = [self._aivat_reads.get(0), self._aivat_reads.get(1)]
        if reads[0] is None or reads[1] is None:
            luck.saw_mixtures(decision, pos.turn, [], [], [], [], ("", ""), [], status="fallback")
            return
        names = [dict(zip(r["keys"], r["menu"], strict=True)) for r in reads]
        matrices = []
        for read in reads:
            if read["matrix"] is None:
                continue
            rows, cols, q = read["matrix"]
            at_rows = [i for i, key in enumerate(rows) if key in names[0]]
            at_cols = [j for j, key in enumerate(cols) if key in names[1]]
            # A column or row no world of that read plays has no value (NaN): it goes.
            at_rows = [i for i in at_rows if not np.isnan(q[i, at_cols]).all()] if at_cols else []
            at_cols = [j for j in at_cols if not np.isnan(q[at_rows, j]).any()] if at_rows else []
            if at_rows and at_cols:
                matrices.append(([names[0][rows[i]] for i in at_rows],
                                 [names[1][cols[j]] for j in at_cols],
                                 q[np.ix_(at_rows, at_cols)]))
        luck.saw_mixtures(
            decision, pos.turn, reads[0]["menu"], reads[0]["p"], reads[1]["menu"], reads[1]["p"],
            (reads[0]["drawn"], reads[1]["drawn"]), matrices,
        )


class HiddenSpHumanGame(SeatReads, humanplay.HumanGame):
    """A person's game (`humanplay.HumanGame`) under an open sheet with the SP hidden
    (``tools/play_human.py --hidden-sp``): the agent reads the person's side through its
    `CtsSeat` (`ots_belief.OtsSeatBelief`), never their true SP or exact HP; the person's
    side is the person's own. The agent's move is one Bayesian M-SM root over the seat's
    worlds; pondering is not modelled (the person is asked as the read starts)."""

    def __init__(self, *args: Any, cts_seat: CtsSeat, **kwargs: Any) -> None:  # noqa: ANN401
        super().__init__(*args, **kwargs)
        seats: list[CtsSeat | None] = [None, None]
        seats[self.me] = cts_seat
        self._init_seats((seats[0], seats[1]))

    def _agent_move(self, pos, spreads, recorded_shown, *, asker=None, ready=None,  # noqa: ANN001, ANN202
                    replay=False, stop_at=None):  # noqa: ANN001, ARG002
        self._observe_leads(pos)
        if asker is not None:
            asker.start()
        return self._seat_move(pos, spreads, recorded_shown)

    def _self_switch(self, pause, hidden):  # noqa: ANN001, ANN202
        probe = engine.alternatives_encoded(self.reg, pause, want=[])
        if probe.chooser is None or not probe.options:
            return None
        if probe.chooser != self.me:
            return humanplay.HumanGame._self_switch(self, pause, hidden)
        return SeatReads._self_switch(self, pause, hidden)



# ----------------------------------------------------------------------------- selection


@dataclass
class SeatSelection:
    """One condition's K-sheet selection for one side."""

    entry: Any  # selection_cache.BookEntry
    info: dict[str, Any]


def solve_selection_seat(  # noqa: PLR0913 - the team, the six, the leaf and the stage
    reg: Regulation,
    team: Any,  # noqa: ANN401 - teams.Roster
    six: Sequence[str],
    settings: CtsSettings,
    evaluate: Any,  # noqa: ANN401
    leaf_name: str,
    *,
    seconds: float | None = None,
    sheets: Sequence[tuple[float, Sequence[SampledSet]]] | None = None,
) -> SeatSelection:
    """``team``'s selection against the ``six`` species it sees, over the prior's sheets
    (`FieldPrior.worlds`), or over ``sheets`` where given (an open sheet with the SP hidden:
    `ots_belief.OtsSeatBelief.sheets`). A sheet the port declines is left out (counted)."""
    species = [to_id(s) for s in six]
    fallbacks: list[str] = []
    if sheets is None:
        fixed = {i: blank_set(reg, s) for i, s in enumerate(species) if s not in settings.prior.entries}
        try:
            sheets = settings.prior.worlds(species, k=settings.sheets, fixed=fixed)
        except RankedError:
            try:
                sheets = settings.prior.worlds(species, k=settings.sheets, per_species=6, fixed=fixed)
            except RankedError as error:
                fallbacks.append(f"worlds: {error}"[:300])
                taken: set[str] = set()
                fallback_sets: list[SampledSet] = []
                clause = reg.meta.item_clause is not None
                for i, s in enumerate(species):
                    if i in fixed:
                        chosen_set = fixed[i]
                    else:
                        one = settings.prior.fill(s, species)
                        chosen_set = one.set
                        if clause and chosen_set.item and chosen_set.item in taken:
                            for idx, alt in enumerate(one.alternatives):
                                if alt.item is None or alt.item not in taken:
                                    chosen_set = settings.prior.choose(one, idx).set
                                    break
                            else:
                                chosen_set = replace(chosen_set, item=None)
                    if chosen_set.item:
                        taken.add(chosen_set.item)
                    fallback_sets.append(chosen_set)
                sheets = [(1.0, fallback_sets)]
    sheets = [(float(w), list(sets)) for w, sets in sheets]
    stage = settings.selection

    def solve(chosen: list, how: str) -> Any:  # noqa: ANN401
        total = sum(w for w, _ in chosen)
        return solve_ranked_cts(
            reg, team, [(w / total, s) for w, s in chosen], evaluate, leaf_name, stage=how,
            seconds=seconds if how == "sm" else None, key=f"{team.id}|cts")

    def attempt(chosen: list, how: str) -> Any:  # noqa: ANN401
        try:
            return solve(chosen, how)
        except (engine_client.EngineRefused, engine_client.EngineFault) as error:
            if not _declined(error):
                raise
            fallbacks.append(f"{how}: {error}"[:300])
            return None

    got = attempt(sheets, stage)
    if got is None and stage != "d1":
        got = attempt(sheets, "d1")
    if got is None:
        kept = [one for one in sheets if attempt([one], "d1") is not None]
        if not kept:
            raise RuntimeError(f"the port declined every sheet of the selection: {fallbacks[-1]}")
        got = solve(kept, "d1")
    entry, read = got
    return SeatSelection(entry, {
        "stage": read.stage, "sheets": len(entry.class_sets), "cells": read.cells,
        "seconds": round(read.seconds, 3), "value": round(float(entry.value), 5),
        "fallbacks": len(fallbacks),
    })


# ----------------------------------------------------------------------------- a pair


def _set_log(one: SampledSet) -> dict[str, Any]:
    return {"species": one.species, "ability": one.ability, "item": one.item,
            "nature": one.nature, "sp": dict(one.sp), "moves": list(one.moves)}


def sp_belief_of(condition: Any) -> str:  # noqa: ANN401
    """A hidden-SP condition's ``sp_belief`` (`ots_belief.sp_belief_config`'s name; None:
    `ots_belief.DEFAULT_SP_BELIEF`)."""
    from .ots_belief import sp_belief_config

    return sp_belief_config(getattr(condition, "sp_belief", None)).name


def play_pair(
    match: timematch.Match, pair: int, teams: tuple[Any, Any], games: tuple[int, ...] = (0, 1),
) -> list[dict[str, Any]]:
    """`timematch.play_pair` under a closed team sheet."""
    reg, settings = match.reg, match.cts
    size = reg.meta.picked_team_size
    six = (list(teams[0].sets), list(teams[1].sets))
    species = tuple([to_id(s.species) for s in side] for side in six)
    started = time.perf_counter()
    # One solve a (condition's leaf, side, prior as its belief reads it): the side's own team
    # against the other's species.
    solved: dict[tuple[Any, ...], SeatSelection] = {}

    ots = settings.ots is not None

    def solve_key(condition: Any) -> tuple[Any, ...]:  # noqa: ANN401
        if ots:
            return (match.solve_key(condition), sp_belief_of(condition))
        cfg = cts_belief.belief_config(getattr(condition, "cts_belief", None))
        return (match.solve_key(condition), cfg.spreads, cfg.marginal_variants)

    for condition in (match.tested, match.other):
        evaluate, leaf_name = match.leaf_of(condition)
        vp_model = match.vpq_of(condition)
        if ots:
            seat_settings = settings
        else:
            cfg = cts_belief.belief_config(getattr(condition, "cts_belief", None))
            seat_prior = cts_belief.prior_for(settings.prior, cfg)
            seat_settings = settings if seat_prior is settings.prior else replace(settings, prior=seat_prior)
        for side in (0, 1):
            key = (*solve_key(condition), side)
            if key in solved:
                continue
            sheets = None
            if ots:
                from .ots_belief import OtsSeatBelief

                # The other side's open sheet, its SP masked (`OtsSeatBelief`): K weighted sheets.
                sheets = OtsSeatBelief(reg, settings.prior, six[1 - side], mode=settings.ots,
                                       config=sp_belief_of(condition)).sheets(
                    settings.sheets, particles=settings.particles)
            with vpq.using(vp_model) if vp_model is not None else contextlib.nullcontext():
                solved[key] = solve_selection_seat(
                    reg, teams[side], species[1 - side], seat_settings, evaluate, leaf_name,
                    seconds=condition.selection_seconds, sheets=sheets,
                )
    selection_seconds = time.perf_counter() - started
    agent_side = pair % 2
    you = 1 - agent_side
    lines = []
    for game in games:
        tested_side = game
        conditions = (match.tested, match.other) if tested_side == 0 else (match.other, match.tested)
        seats = (match.agent(conditions[0]), match.agent(conditions[1]))
        mine = [solved[(*solve_key(conditions[side]), side)] for side in (0, 1)]
        picks = tuple(
            humanplay.agent_pick(mine[side].entry, 0, six[side], size,
                                 np.random.default_rng([match.seed, pair, 1, side]))
            for side in (0, 1)
        )
        log = CtsLog() if settings.log else None
        cts_seats = tuple(
            CtsSeat(reg, side, six[1 - side], settings, bench_prior=BenchPrior.of(
                mine[side].entry, 1, species[1 - side], epsilon=humanplay.BELIEF_EPSILON, temperature=1.0),
                belief=getattr(conditions[side], "cts_belief", None), log=log,
                sp_belief=sp_belief_of(conditions[side]) if ots else None)
            for side in (0, 1)
        )
        seat_vpqs = (match.vpq_of(conditions[0]), match.vpq_of(conditions[1]))

        def make_game(  # noqa: ANN202
            *args: Any, seats=seats, conditions=conditions, vpqs=seat_vpqs,  # noqa: ANN001, ANN401
            cts_seats=cts_seats, **kwargs: Any,  # noqa: ANN001, ANN401
        ):
            return CtsGame(*args, seats=seats, conditions=conditions, vpqs=vpqs,
                           adjudication=match.adjudication, transcript=match.transcript,
                           cts_seats=cts_seats, **kwargs)

        began = time.perf_counter()
        ledgering = (luck.collecting(match.aivat_evaluate, match.aivat_name or "reference")
                     if match.aivat else contextlib.nullcontext())
        with ledgering as ledger:
            payload, clock, played = humanplay.play(
                seats[agent_side], timematch.SeatPerson(None, you, None), teams,
                agent_side=agent_side, seed=match.seed, game_index=pair, max_turns=match.max_turns,
                loc=match.loc, make_game=make_game, picks=picks,
            )
        line = timematch.game_line(
            match, pair, game, teams, conditions, tested_side, payload, clock, played,
            seconds=time.perf_counter() - began, selection_seconds=selection_seconds,
            selection={conditions[side].name: mine[side].info for side in (0, 1)},
        )
        line["cts"] = {"seats": [
            {**seat.diagnostics(), "condition": conditions[seat.side].name,
             "selectionFallbacks": mine[seat.side].info["fallbacks"]}
            for seat in cts_seats
        ]}
        if ots:
            line["cts"]["knowledge"] = settings.knowledge
        if log is not None:
            line["ctsLog"] = {
                "sheets": [[_set_log(s) for s in side] for side in six],
                "picks": [list(p) for p in picks], **log.to_json(),
            }
        if ledger is not None:
            line["aivat"] = ledger.to_json(detail=match.aivat_detail)
        if match.transcript:
            line["transcript"] = timematch.transcript_of(payload, played)
            line["transcript"]["teamNames"] = [teams[0].name, teams[1].name]
        lines.append(line)
        del played
    return lines


def summarise(lines: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """``summary.json``'s ``cts``: the seats' diagnostics over the run, by condition."""
    out: dict[str, Any] = {}
    for line in lines:
        for seat in (line.get("cts") or {}).get("seats", ()):
            out.setdefault(seat["condition"], []).append(seat)
    keys = ("updates", "revealedMoves", "revealedItems", "revealedAbilities", "evidenceApplied",
            "meanWorlds", "meanTypes")
    return {
        name: {
            "seats": len(rows),
            **{k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys},
            "droppedWorlds": sum(r["droppedWorlds"] for r in rows),
            "selectionFallbacks": sum(r["selectionFallbacks"] for r in rows),
            "unknownSpecies": sorted({s for r in rows for s in r["unknownSpecies"]}),
        }
        for name, rows in out.items()
    }


__all__ = [
    "DEFAULT_PARTICLES",
    "DEFAULT_SHEETS",
    "SELECTION_STAGES",
    "CtsGame",
    "HiddenSpHumanGame",
    "SeatReads",
    "CtsLog",
    "CtsSeat",
    "CtsSettings",
    "arm_spec",
    "blank_set",
    "cts_root_q",
    "entry_reveals",
    "load_prior",
    "play_pair",
    "prior_path",
    "public_position",
    "seen_from_json",
    "seen_to_json",
    "solve_selection_seat",
    "sp_belief_of",
    "summarise",
    "team_key",
    "turn_seen",
    "without_moves",
    "without_teams",
]

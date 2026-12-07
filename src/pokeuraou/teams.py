"""Recorded teams, and the ordered selection of four from six.

A learned value function is only calibrated on the distribution it was trained on, so the
team distribution is not a detail -- it decides what the tool is valid for. Opponent teams
come from tournament standings (:mod:`pokeuraou.standings`, :mod:`pokeuraou.pool`); this
module holds what both read:

- **A roster**, which is a real team recorded exactly. Ours is transcribed from the game's
  own team-sheet and status screens, so every SP value and every final stat is the real
  one. :func:`verify_shown_stats` re-derives the stats and compares, which makes the file
  a regression test on the SP formula against the *game* rather than against Showdown.
  :func:`roster_from_data` applies the same checks to each team of a pool file.
- **The ordered selection**: :func:`all_selections` and :func:`pick_four_indices`.

What is deliberately absent is making a set up. A plausible-looking spread invented here
would flow into the value function and out again as a win probability, with nothing to
trace it back to, so a recorded member with a missing field stops at load.

Selection is 6 bring / 4 pick, and :func:`pick_four` draws uniformly from the six. That is
not the real distribution -- players pick for the matchup, and a uniform draw gives leads
nobody would lead with -- but it is the only choice that can be *stated*, and it covers all
ninety *ordered* selections (C(6,2) lead pairs x C(4,2) behind them) so the value function
is usable whichever four are brought and whichever two of them lead.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .oracle import TeamSet
from .priors import SampledSet
from .regulation import STAT_IDS, Regulation, load_regulation, repo_root, to_id
from .stats import nature_multipliers, stats_from_sp


class TeamError(ValueError):
    pass


def teams_dir() -> Path:
    return repo_root() / "configs" / "teams"


@dataclass(slots=True)
class Roster:
    """A real team, recorded exactly."""

    id: str
    name: str
    reg: Regulation
    sets: list[SampledSet]
    #: Per Pokemon, the final stats the game's own status screen showed, when recorded.
    shown_stats: list[dict[str, int] | None]
    source: dict[str, Any]

    def team_sets(self) -> list[TeamSet]:
        return [TeamSet.from_json(s.to_team_set_json(self.reg)) for s in self.sets]


def _sp(raw: dict[str, Any] | None, reg: Regulation, label: str) -> dict[str, int]:
    values = {stat: int((raw or {}).get(stat, 0)) for stat in STAT_IDS}
    if sum(values.values()) > reg.meta.sp_limit:
        raise TeamError(
            f"{label}: SP total {sum(values.values())} exceeds {reg.meta.sp_limit}"
        )
    over = [s for s, v in values.items() if v > reg.meta.sp_per_stat_max]
    if over:
        raise TeamError(
            f"{label}: {', '.join(over)} above the per-stat cap {reg.meta.sp_per_stat_max}"
        )
    return values


def _check_set(reg: Regulation, entry: dict[str, Any], label: str) -> None:
    species_id = to_id(entry["species"])
    species = reg.species.get(species_id)
    if species is None or not species.team_legal:
        raise TeamError(f"{label}: {entry['species']!r} is not team-legal in {reg.meta.format_id}")
    ability = entry.get("ability")
    if ability is not None and to_id(ability) not in {to_id(a) for a in species.abilities}:
        raise TeamError(
            f"{label}: {ability!r} is not an ability of {species.name} "
            f"({', '.join(species.abilities)}) -- a team sheet shows the *pre-mega* ability"
        )
    item = entry.get("item")
    if item and to_id(item) not in reg.items:
        raise TeamError(f"{label}: item {item!r} is not legal in {reg.meta.format_id}")
    nature = entry.get("nature")
    if nature and nature not in reg.natures:
        raise TeamError(f"{label}: nature {nature!r} is unknown")
    for move in entry.get("moves") or []:
        if to_id(move) not in reg.moves:
            raise TeamError(f"{label}: move {move!r} is not legal in {reg.meta.format_id}")


#: The fields a recorded member has to state. ``item`` has to be *present*, but ``null``
#: is a statement (holds nothing); every other one has to carry a value. ``sp`` may be
#: ``{}`` -- a 0-SP spread is a spread -- but not absent or null, which would be unrecorded.
_REQUIRED_VALUE = ("species", "ability", "nature", "moves")
_REQUIRED_KEY = ("item", "sp")


def _check_present(reg: Regulation, entry: dict[str, Any], label: str) -> None:
    """Stops on a missing field, naming it, before anything reads the member.

    A member with no nature used to load as ``nature='None'`` (``str(None)``) and fail only
    in ``nature_multipliers``, far from the file (IKA-137). Filling it in is not an option
    either: that would be the invented set the module docstring rules out.
    """
    for name in _REQUIRED_VALUE:
        value = entry.get(name)
        if value is None or value == "" or value == []:
            raise TeamError(
                f"{label}: field {name!r} is missing -- a recorded team has to state the {name}"
            )
    for name in _REQUIRED_KEY:
        if name not in entry or (name == "sp" and entry[name] is None):
            raise TeamError(
                f"{label}: field {name!r} is missing -- a recorded team has to state the {name}"
                + (" (null means no item)" if name == "item" else " ({} means 0 SP)")
            )
    moves = entry["moves"]
    if not isinstance(moves, list) or len(moves) > reg.meta.max_move_count:
        raise TeamError(
            f"{label}: field 'moves' has to be a list of 1 to {reg.meta.max_move_count} moves"
        )


def load_roster(path: str | Path) -> Roster:
    """Reads an exactly recorded team, validating every field against the regulation.

    Every field of every member is checked for presence first (:func:`_check_present`), so
    an incomplete member stops here with its team, index and field named.
    """
    file = Path(path)
    if not file.exists():
        file = teams_dir() / f"{path}.json"
    data = json.loads(file.read_text(encoding="utf-8"))
    return roster_from_data(data, default_id=file.stem, where=file.name)


def roster_from_data(
    data: dict[str, Any],
    *,
    default_id: str,
    where: str | None = None,
    reg: Regulation | None = None,
) -> Roster:
    """`load_roster` for a team that is not a file of its own (IKA-81).

    A pool file (`data/pool/regmc-matchupweb.json`) holds 65 teams in the roster's own
    member shape, and each has to pass the same checks a roster file does -- presence,
    legality, Species and Item Clause, the team size. ``data`` needs ``team`` and, unless
    ``reg`` is given, ``regulation``; ``default_id`` names the team when ``data`` has no
    ``id``, and ``where`` is what a size error calls it.
    """
    if reg is None:
        reg = load_regulation(str(data["regulation"]))
    where = where or default_id

    sets: list[SampledSet] = []
    shown: list[dict[str, int] | None] = []
    items: set[str] = set()
    species_seen: set[str] = set()
    for index, entry in enumerate(data["team"]):
        label = f"{data.get('id', default_id)}[{index}] {entry.get('species')}"
        _check_present(reg, entry, label)
        _check_set(reg, entry, label)
        species_id = to_id(entry["species"])
        base = reg.species[species_id].base_species
        if base in species_seen:
            raise TeamError(f"{label}: Species Clause -- {base} appears twice")
        species_seen.add(base)
        item_id = to_id(entry["item"]) if entry.get("item") else None
        if reg.meta.item_clause is not None and item_id and item_id in items:
            raise TeamError(f"{label}: Item Clause -- {item_id} appears twice")
        if item_id:
            items.add(item_id)
        sets.append(
            SampledSet(
                species=species_id,
                ability=to_id(entry["ability"]),
                item=item_id,
                nature=str(entry["nature"]),
                sp=_sp(entry.get("sp"), reg, label),
                moves=[to_id(m) for m in entry["moves"]],
            )
        )
        raw_shown = entry.get("shownStats")
        shown.append(
            {stat: int(raw_shown[stat]) for stat in STAT_IDS} if raw_shown else None
        )

    if len(sets) != reg.meta.team_size:
        raise TeamError(
            f"{where}: {len(sets)} Pokemon, but this regulation brings "
            f"{reg.meta.team_size}"
        )
    return Roster(
        id=str(data.get("id", default_id)),
        name=str(data.get("name", default_id)),
        reg=reg,
        sets=sets,
        shown_stats=shown,
        source=dict(data.get("source") or {}),
    )


def verify_shown_stats(roster: Roster) -> list[tuple[str, list[int], list[int]]]:
    """Recomputes each recorded Pokemon's stats and returns the mismatches.

    An empty list means our SP formula reproduces the numbers the game itself displayed --
    a check against the real thing, where every other stat test in this project compares
    against Showdown.
    """
    out: list[tuple[str, list[int], list[int]]] = []
    for entry, shown in zip(roster.sets, roster.shown_stats, strict=True):
        if shown is None:
            continue
        base = np.array(roster.reg.species[entry.species].base_stats, dtype=np.int64)
        got = stats_from_sp(
            roster.reg,
            base,
            np.array([[entry.sp[s] for s in STAT_IDS]], dtype=np.int64),
            nature_multipliers(roster.reg, [entry.nature]),
            level=roster.reg.meta.level,
        )[0].tolist()
        want = [shown[s] for s in STAT_IDS]
        if got != want:
            out.append((entry.species, got, want))
    return out


def pick_four(
    rng: np.random.Generator, six: list[SampledSet], size: int = 4
) -> list[SampledSet]:
    """Uniformly picks an *ordered* selection: the first two are the leads.

    Ordered because the first two start on the field, which makes them a different choice
    from the two behind them. Returning the four in party order instead -- which this used
    to do -- lets the team file decide the leads: only 6 of the 15 possible lead pairs ever
    appeared, and whichever two members were listed last could never lead at all. Since the
    turn-1 position *is* the selection, that put a systematic hole in exactly the part of
    the dataset the value function is meant to improve.

    Uniform is still not the real distribution -- a player picks for the matchup -- but it
    is the only rule statable without modelling selection, and it covers all 90 ordered
    selections so the value function is usable whichever one is brought. Solving selection
    is its own game and has the same shape as everything else here: a 90x90 simultaneous
    move whose cells are win probabilities, i.e. exactly what the value function supplies.
    """
    return [six[i] for i in pick_four_indices(rng, len(six), size)]


def pick_four_indices(
    rng: np.random.Generator, available: int, size: int = 4
) -> tuple[int, ...]:
    """The ordered selection as party indices, leads first.

    Separate from :func:`pick_four` so a caller can record *which* four were brought and in
    what order. Recovering that from the returned sets would mean matching by identity or by
    species, and an inverse that can be avoided should be.
    """
    if available < size:
        raise TeamError(f"cannot pick {size} from {available}")
    # Two independent uniform draws: which `size` come, and which two of those lead.
    chosen = [int(i) for i in rng.choice(available, size=size, replace=False)]
    leads = [int(i) for i in rng.choice(size, size=2, replace=False)]
    front = [chosen[i] for i in sorted(leads)]
    back = [chosen[i] for i in range(size) if i not in leads]
    return tuple(front + back)


def all_selections(team_size: int = 6, size: int = 4) -> list[tuple[int, ...]]:
    """Every ordered selection: leads first, then the bench.

    C(6,2) lead pairs x C(4,2) bench pairs = 90 for the standard bring-6-pick-4. Within a
    pair the order is not modelled: in doubles both leads are adjacent to both foes, and a
    replacement is chosen freely from the bench, so a pair is a set and this is the whole
    action space rather than a sample of it.
    """
    out: list[tuple[int, ...]] = []
    for front in itertools.combinations(range(team_size), 2):
        rest = [i for i in range(team_size) if i not in front]
        for back in itertools.combinations(rest, size - 2):
            out.append(tuple(front) + tuple(back))
    return out


__all__ = [
    "Roster",
    "TeamError",
    "all_selections",
    "load_roster",
    "pick_four",
    "pick_four_indices",
    "roster_from_data",
    "teams_dir",
    "verify_shown_stats",
]

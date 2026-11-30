"""What the opponent has not shown yet, and the positions it could be.

Champions shows open team sheets, so the opponent's *six* is public. Which **four** they
brought is not: two lead, and the other two arrive when they arrive. Counting it on
recorded games, **47.4% of all move decisions and 100% of opening decisions** were taken
by a search that had been handed the answer -- side 1's whole four sits in the position
from turn 1, and `narrow` enumerates switches to Pokemon nobody has seen.

:mod:`pokeuraou.belief` already does this job for the other hidden thing, the SP spread,
and the shape here is the same: enumerate what is consistent with what has been seen,
weight it, and let the caller average over it. The difference is that a spread is a number
the position carries and an unrevealed bench member is a *whole Pokemon*, so the
enumeration produces positions rather than particles.

## What is public and what is not

Public: the six on the sheet, that they brought four, and how many of those four are still
unseen -- the count is on the screen. So the uncertainty is exactly "which of the sheet
members we have not met are in those slots", and there are at most C(4,2) = 6 of them.
That is small enough to average over exactly rather than sample.

## Replacing an unseen Pokemon is lossless

A Pokemon that has never been active carries no state: full HP, no status, no boosts, no
volatiles, its moves at full PP. So a completion does not edit a Pokemon, it builds a
fresh one from the sheet -- the same call `position_from_sets` makes -- and the result is
a position that could really have arisen. Nothing downstream needs to know it was
substituted, and in particular the value function is shown a position of exactly the kind
it was trained on rather than a masked one it has never seen.

What this does *not* do is decide how to use the completions. Averaging a payoff matrix
over them is one answer, and the one a solver wants, since the mixture it reports should
be the mixture against the belief rather than against a guess; playing the most likely one
is another. This module only makes the set, and says what each member is worth.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace
from itertools import combinations
from typing import TYPE_CHECKING

from . import timing
from .position import Pokemon, Position, Side

if TYPE_CHECKING:  # pragma: no cover - imported for types only; selfplay imports us
    from .priors import SampledSet
    from .regulation import Regulation


@dataclass(frozen=True, slots=True)
class Determinization:
    """One way the unseen slots could be filled, and how much belief it carries."""

    position: Position
    #: Sheet species placed into `slots`, in that order. The identity of the guess, so a
    #: caller can report what it averaged over rather than only the average.
    species: tuple[str, ...]
    slots: tuple[int, ...]
    weight: float
    #: True when nothing was hidden, so this is the position itself. A caller that wants
    #: to know whether it is paying for uncertainty asks this rather than counting.
    exact: bool = False
    #: Each Pokemon of the completed side as (species id, base species id, slot), when the
    #: port made this completion (IKA-458 stage 3.4) and the caller need not read it.
    pk: tuple[tuple[str, str, int], ...] | None = None


def identity(mon: Pokemon) -> str:
    """Which Pokemon this is, in a form that outlives everything a battle does to it.

    Anything carried from one decision to the next is keyed on this, never on `slot`. The
    slot is a *party position*: `_do_switch` swaps the incoming and outgoing Pokemon's
    indices, as Showdown does, so a number written down on one turn names whoever is
    standing there on the next. Carried as numbers, a lead that went back to the bench at
    full HP sat under an index nobody had marked, and the belief forgot it had ever been
    out -- 15.8% of the move decisions and 23.6% of the replacements in `data/ika73/w12`,
    and the forgetting only ever ran one way, towards worlds without a Pokemon the
    opponent had already shown (IKA-117).

    Not `species` either: Mega Evolution, Stance Change, Disguise and Ice Face rewrite it
    mid-battle. The base species is fixed for the whole battle, and Species Clause -- one
    Pokemon per National Dex number, formes included -- makes it unique within a team.
    """
    from .regulation import to_id

    return to_id(mon.base_species)


def _shows_itself(mon: Pokemon) -> bool:
    """Whether the position alone says this Pokemon has been out."""
    return bool(
        mon.active_index is not None
        or mon.fainted
        or mon.hp != mon.maxhp
        or mon.status is not None
        or any(mon.boosts.values())
        or mon.volatiles
        or mon.is_mega
    )


def _identities_only(carried: Collection[str], name: str) -> None:
    """Refuses a carried set of party slots, the shape IKA-117 removed.

    The two are both small sets and a set of numbers is accepted by every operation a set
    of names is, so nothing downstream would notice the mix-up: it would simply forget
    again.
    """
    stray = [value for value in carried if not isinstance(value, str)]
    if stray:
        raise TypeError(
            f"`{name}` carries identities (see `identity`), not party slots: {stray!r}. "
            "`_do_switch` renumbers slots, so a slot carried across a turn names "
            "whoever stands there now."
        )


def seen_identities(
    position: Position, side_index: int, so_far: Collection[str] = frozenset()
) -> frozenset[str]:
    """Who that side has shown by the time this position is on the board.

    `so_far` is what the earlier decisions of the same game returned, because a Pokemon
    that came in and went back out is still known and the position alone no longer says
    so. This is the thing to carry across turns; turn it into this position's slots with
    :func:`seen_slots` at each decision.
    """
    _identities_only(so_far, "so_far")
    side = position.sides[side_index]
    return frozenset(so_far) | {identity(mon) for mon in side.pokemon if _shows_itself(mon)}


def seen_slots(
    position: Position, side_index: int, seen: Collection[str] = frozenset()
) -> frozenset[int]:
    """This position's slots holding a Pokemon that side has shown.

    `seen` is the carried :func:`seen_identities`; a caller that has not been tracking
    passes nothing and gets the conservative answer: everything the position itself gives
    away. The result is numbers in *this* position and is not to be carried to the next
    one -- that is what `seen` is for.

    Conservative means *over*-revealing. Treating a hidden Pokemon as seen costs only the
    thing this module exists to remove, and treating a seen one as hidden would have the
    search reason about a Pokemon the opponent has already shown -- a mistake that reads
    as a bad evaluation rather than as a bookkeeping bug.
    """
    _identities_only(seen, "seen")
    side = position.sides[side_index]
    return frozenset(
        mon.slot for mon in side.pokemon if _shows_itself(mon) or identity(mon) in seen
    )


def shown_species(
    position: Position, side_index: int, seen: frozenset[int]
) -> set[str]:
    """Species ids that side has revealed, with each Mega's base form alongside it.

    A Mega on the board is `charizardmegay` and its sheet entry is `charizard`, so
    matching on `species` alone leaves the base form available to fill a hidden slot and
    the belief gains completions holding a second copy of a Pokemon already out. With one
    Mega and two unseen slots that was 4 of 10 completions -- 40% of the mass on worlds
    Species Clause forbids -- and it never tripped `completions`' arity check, because an
    extra candidate makes the sheet look MORE able to explain the board, not less.
    `baseSpecies` arrives from Showdown as a display name, so both go through `to_id`.

    Lives here rather than inside `completions` because the weights that price those
    completions have to condition on the same set, and two spellings of "what has been
    seen" is how the belief and its weights come apart.
    """
    from .regulation import to_id

    out: set[str] = set()
    for mon in position.sides[side_index].pokemon:
        if mon.slot not in seen:
            continue
        # A transformed Pokemon wears the species it copied, which says nothing about its
        # own team: a Ditto that became our Garchomp does not rule out theirs (IKA-219).
        if not mon.transformed:
            out.add(to_id(mon.species))
        out.add(to_id(mon.base_species))
    return out


@timing.timed("completions")
def completions(
    reg: Regulation,
    position: Position,
    side_index: int,
    sheet: Sequence[SampledSet],
    *,
    seen: frozenset[int] | None = None,
    weights: dict[tuple[str, ...], float] | None = None,
) -> list[Determinization]:
    """Every position consistent with what has been seen of `side_index`'s team.

    `sheet` is that side's six. Members whose species is already on the board are the ones
    they brought and showed; the rest are the candidates, and the unseen slots are filled
    from them in every combination. The order within a combination is not a degree of
    freedom worth spending: two unseen bench slots are interchangeable until one of them
    is switched in, and the positions they produce differ only by a relabelling.

    `seen` is slots of *this* position, as :func:`seen_slots` gives them for the carried
    identities. Omitted, it is what the position alone reveals.

    `weights` prices the combinations, keyed by the sorted species tuple -- the opponent's
    selection equilibrium marginalised onto their back two is what should fill it. Missing
    or all-zero means uniform, which is the honest prior when no book is loaded.

    A side with nothing hidden returns the position itself, weight 1, `exact`. That is the
    52.6% of decisions where this costs nothing, and it is returned rather than special
    cased so a caller has one code path.
    """
    from .selfplay import _make_pokemon  # circular at module scope: selfplay imports us

    side = position.sides[side_index]
    shown = seen_slots(position, side_index) if seen is None else seen
    hidden = [mon.slot for mon in side.pokemon if mon.slot not in shown]
    if not hidden:
        return [Determinization(position, (), (), 1.0, exact=True)]

    from .regulation import to_id

    on_board = shown_species(position, side_index, shown)
    candidates = [entry for entry in sheet if to_id(entry.species) not in on_board]
    if len(candidates) < len(hidden):
        # The sheet cannot explain the board, so something upstream handed us the wrong
        # six. Every caller's fallback would be to carry on with the truth it already
        # holds, which is the leak this module exists to close; better to say so.
        raise ValueError(
            f"{len(hidden)} unseen slots on side {side_index} but only "
            f"{len(candidates)} sheet members unaccounted for"
        )

    made: list[Determinization] = []
    for choice in combinations(range(len(candidates)), len(hidden)):
        picked = [candidates[index] for index in choice]
        key = tuple(sorted(entry.species for entry in picked))
        made.append(
            Determinization(
                position=substitute(reg, position, side_index, hidden, picked, _make_pokemon),
                species=tuple(entry.species for entry in picked),
                slots=tuple(hidden),
                weight=float((weights or {}).get(key, 0.0)),
            )
        )
    total = sum(item.weight for item in made)
    if total <= 0.0:
        share = 1.0 / len(made)
        return [
            Determinization(item.position, item.species, item.slots, share) for item in made
        ]
    return [
        Determinization(item.position, item.species, item.slots, item.weight / total)
        for item in made
    ]


#: How an agent's belief treats the completions its bench prior barely weighs (IKA-283), as
#: one label per agent: ``none`` keeps every completion (what every game before it played),
#: ``w<P>`` drops those under P% of the weight, and ``m<P>`` keeps the heaviest until they
#: carry P% of it. Either way the heaviest completion stays -- it is the one the menu is
#: ranked from (`selfplay._menus.views`) -- and what is left is renormalised to sum to 1.
#:
#:     2026-09-25, IKA-279: in M-C generation the heaviest completion carries >= 0.95 on
#:     66% of hidden sides, and the completions under 5% hold 45% of all leaves. Dropping
#:     them moved the Bayesian solves' regret by 2e-5 on average (max 0.004).
#:
#:     2026-09-25, IKA-283: ``w5`` cuts M-C generation's leaves 25,946 -> 14,220 a game
#:     (-45%) and its CPU a game by 16% (1.14-1.19x the games a minute); the menus are the
#:     same (the ranking reads the heaviest completion). The board is in records/IKA-283.md.
#:     The default stays until a leaf taught by the cheaper pool is compared at equal cost.
DEFAULT_BENCH_DROP = "none"

_BENCH_DROP = re.compile(r"none|([wm])([0-9]+(?:\.[0-9]+)?)")


def parse_bench_drop(label: str) -> tuple[str, float]:
    """(rule, fraction) from a bench-drop label: ("none", 0), ("w", 0.05), ("m", 0.95).

    A label that is not one stops, and so does a percentage outside (0, 100).
    """
    got = _BENCH_DROP.fullmatch(label)
    if got is None:
        raise ValueError(f"bench drop {label!r} is not none, w<P> or m<P>")
    if label == "none":
        return "none", 0.0
    fraction = float(got.group(2)) / 100.0
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"bench drop {label!r}: the percentage must be in (0, 100)")
    return got.group(1), fraction


def drop_light(items: list[Determinization], label: str) -> list[Determinization]:
    """`items` less the completions `label` drops, the rest's weights renormalised.

    The same list object when nothing is dropped, so an agent that drops nothing -- the
    default, or a side whose completions all clear the bar -- plays the same bits as one
    that never asked. The heaviest completion, the first of equal maxima as the menu's
    `max` picks it, is always kept; the order of the rest is the enumeration's.
    """
    rule, fraction = parse_bench_drop(label)
    if rule == "none" or len(items) < 2:
        return items
    heaviest = max(range(len(items)), key=lambda i: items[i].weight)
    if rule == "w":
        kept = {i for i, item in enumerate(items) if item.weight >= fraction}
    else:
        # Heaviest first, enumeration order among equals (a stable sort).
        order = sorted(range(len(items)), key=lambda i: -items[i].weight)
        kept, mass = set(), 0.0
        for i in order:
            if mass >= fraction:
                break
            kept.add(i)
            mass += items[i].weight
    kept.add(heaviest)
    if len(kept) == len(items):
        return items
    total = sum(items[i].weight for i in kept)
    return [
        replace(item, weight=item.weight / total)
        for i, item in enumerate(items)
        if i in kept
    ]


def substitute(
    reg: Regulation,
    position: Position,
    side_index: int,
    slots: Sequence[int],
    sets: Sequence[SampledSet],
    make: Callable[[Regulation, int, SampledSet, int | None], Pokemon],
) -> Position:
    """The position with `slots` rebuilt from `sets`, everything else untouched."""
    original = position.sides[side_index]
    replacement = {
        slot: make(reg, slot, entry, None)
        for slot, entry in zip(slots, sets, strict=True)
    }
    mons = [replacement.get(mon.slot, mon).copy() for mon in original.pokemon]
    # Mega capability follows the species and the item, so it cannot be carried over from
    # a side that held a different Pokemon in that slot.
    side = Side(
        id=original.id,
        name=original.name,
        active=list(original.active),
        pokemon=mons,
        side_conditions=[effect.copy() for effect in original.side_conditions],
        slot_conditions=[
            [effect.copy() for effect in condition]
            for condition in original.slot_conditions
        ],
        mega_capable_slots=[
            mon.slot for mon in mons if reg.mega_target(mon.species, mon.item) is not None
        ],
        mega_used=original.mega_used,
    )
    sides = list(position.sides)
    sides[side_index] = side
    swapped = position.copy()
    swapped.sides = sides
    from . import engine_client

    # Held in the port as `position` with these Pokemon (IKA-350), not written whole.
    engine_client.note_completion(
        position,
        swapped,
        side_index,
        [index for index, mon in enumerate(original.pokemon) if mon.slot in replacement],
    )
    return swapped


__all__ = [
    "DEFAULT_BENCH_DROP",
    "Determinization",
    "completions",
    "drop_light",
    "identity",
    "parse_bench_drop",
    "seen_identities",
    "seen_slots",
    "shown_species",
    "substitute",
]

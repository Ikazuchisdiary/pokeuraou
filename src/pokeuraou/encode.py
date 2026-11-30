"""Turning a position into numbers, and the two properties that has to preserve.

This is the load-bearing half of the value function. A model can be retrained; an encoding
that quietly drops Speed or leaks the outcome produces a plausible-looking win probability
that means nothing, and nothing downstream would notice. So the module is written to make
two properties checkable rather than hoped for.

**The encoding is antisymmetric.** The game is zero-sum, so a position and the same
position viewed from the other side must give win probabilities summing to one. Rather than
hope a network learns that from data, :func:`mirror` swaps the side axis of every array,
and the model scores ``g(x) - g(mirror(x))``. The property then holds exactly, at
initialisation and after any amount of training, and :func:`Encoded.mirror` is what makes
it testable.

**The encoding is regulation-pinned.** Every categorical index is an offset into a
vocabulary built from the regulation dump, and the vocabulary's fingerprint is stored with
the weights. A model trained on M-B loaded against M-C is a silent disaster -- the same
integer means a different Pokemon -- so :class:`Vocabulary` refuses instead. The integers
come from a committed, append-only order (`configs/vocab/`, IKA-82), so a re-dump that adds
an id grows the tables at the end and a model trained before it still loads.

What is deliberately *not* here: anything the player could not see at decision time. The
recorded position carries both sides' spreads because self-play generated them, and that
is correct for a value function (the belief layer integrates our uncertainty outside it),
but nothing may come from later in the game. The features are read from one position object
and there is no access to the record that contains it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from . import timing
from .payoff import _decided
from .position import Position
from .regulation import STAT_IDS, Regulation, regulation_dir
from .stats import nature_multipliers, stats_from_sp

#: Volatiles the resolver can set, as an ordered vocabulary. Derived from the volatile ids
#: actually present across the generated games plus the ones the resolver adds by name
#: (Python's ``resolve.py`` when this was written; the port since IKA-212);
#: anything else lands in the ``other`` bucket, and :attr:`Encoded.unknown_volatiles`
#: counts it so the omission shows up as a number instead of as silence.
VOLATILES = (
    "stall",
    "partiallytrapped",
    "choicelock",
    "mustrecharge",
    "twoturnmove",
    "roost",
    "encore",
    "yawn",
    "perishsong",
    "imprison",
    "leechseed",
    "curse",
    "substitute",
    "stockpile",
    "taunt",
    "endure",
    "healblock",
    "disable",
    "confusion",
    "flashfire",
    "helpinghand",
    "followme",
    "protect",
    "pendingselfswitch",
    "pendingforceswitch",
    # Found by the `other`-bucket counter once the opponent pool became real tournament
    # teams. Neither appeared in the archetype-pool data at all, because that pool had no
    # Sneasler -- and Sneasler is in 26% of tournament teams. Unburden is not decoration:
    # it doubles Speed while the item is gone, so a value function that cannot see it is
    # guessing turn order for a quarter of the field.
    "unburden",
    "lockedmove",
    # Throat Chop's two-turn sound lock, added once the resolver started applying it. It
    # takes Parting Shot, Hyper Voice, Boomburst and Snarl away from the holder, so a value
    # function that cannot see it misprices the Incineroar mirror -- Throat Chop answering
    # Parting Shot is the whole point of that matchup.
    "throatchop",
)

#: Status conditions, in the order Showdown names them. Index 0 is "no status".
STATUSES = ("brn", "par", "slp", "frz", "psn", "tox")

BOOST_IDS = ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion")

WEATHERS = (
    "sunnyday",
    "raindance",
    "sandstorm",
    "snowscape",
    "hail",
    "desolateland",
    "primordialsea",
    "deltastream",
)
TERRAINS = ("electricterrain", "grassyterrain", "mistyterrain", "psychicterrain")
PSEUDO_WEATHERS = ("trickroom", "gravity", "magicroom", "wonderroom", "mudsport", "watersport")

SIDE_CONDITIONS = (
    "tailwind",
    "reflect",
    "lightscreen",
    "auroraveil",
    "safeguard",
    "mist",
    "luckychant",
    "stealthrock",
    "spikes",
    "toxicspikes",
    "stickyweb",
)
SLOT_CONDITIONS = ("wideguard", "quickguard", "craftyshield", "matblock", "healingwish", "lunardance")

#: IKA-425: state the canonical position carried and revision 2 did not read, appended at
#: the end of each block so every revision-2 column keeps its index. A model trained on
#: revision 2 reads the leading `Encoder.base_widths` columns and nothing else
#: (`value.ValueNet`), so it answers bit for bit as it did.
#:
#: * per Pokemon: sleep turns left (`statusCounter` under `slp`, / 3), the toxic stage
#:   (`statusCounter` under `tox`, / 8), Perish Song's count (/ 4), and two move ids
#:   carried as numbers -- the move the Pokemon is locked into and the move it used last.
#:   The ids are vocabulary integers in a float32 column (exact below 2**24); the net
#:   looks them up in its move embedding and never reads them as magnitudes. They are
#:   the last two columns (`MOVE_ID_FEATURES`).
#: * per side: turns left of Tailwind and the three screens (/ 8).
#: * field: turns left of Trick Room (/ 8).
STATE_MON_FEATURES = ("sleep_turns", "toxic_stage", "perish_turns", "locked_move_id", "last_move_id")
MOVE_ID_FEATURES = ("locked_move_id", "last_move_id")
STATE_SIDE_CONDITIONS = ("tailwind", "reflect", "lightscreen", "auroraveil")
STATE_PSEUDO_WEATHERS = ("trickroom",)
#: Where the locked move is read, first found wins: a charging move, a rampage, a choice
#: item, Encore -- each volatile's `move`. `position.ts` writes the same precedence into
#: `lockedMove` (twoturnmove, choicelock, encore), but the port's positions leave that
#: field empty, so the volatiles are what both encoders read.
LOCK_VOLATILES = ("twoturnmove", "lockedmove", "choicelock", "encore")

#: IKA-429: 縛り (binding), appended after the state columns -- whether an active Pokemon
#: can move before an opposing one and knock it out with one attack, from the port's damage
#: calculator (`rust/src/bind.rs`, which defines each number). Python has no calculator, so
#: `Encoder.encode_positions` asks the port for these columns (the `bind` request); the
#: training arrays come from the port's own encoder. Only the active Pokemon are paired, so
#: a bench row reads 0 here and stays a function of that Pokemon and the field.
#:
#: * per Pokemon: the foes it binds, the foes binding it (each a bind strength, the move
#:   going first times the share of rolls that knock out, summed over the foes and halved),
#:   and the same two for knock-outs regardless of who moves first.
#: * per side: how many foes are bound (halved), both foes bound (両縛り), the foes bound by
#:   a Pokemon that no foe binds back (halved), both foes bound by one Pokemon's one spread
#:   move, the share of rolls with which that move knocks out its user's partner, and
#:   whether the bound side has Wide Guard or a Fake Out that stops it.
BIND_MON_FEATURES = ("bind_out", "bind_in", "ko_out", "ko_in")
BIND_SIDE_FEATURES = (
    "foes_bound",
    "double_bind",
    "secure_bound",
    "spread_double",
    "spread_ally_ko",
    "spread_wide_guard",
    "spread_fake_out",
)

#: Stats are divided by this before they reach the network. Level 50 with 32 SP tops out
#: near 200 for a non-HP stat, so the scaled features sit in roughly [0.2, 1.4] -- the
#: point is only that the scale is fixed and stated, not fitted to a particular dataset.
STAT_SCALE = 200.0
HP_SCALE = 250.0

#: Turn number is clipped here before scaling. Games past this are rare and the network
#: has no reason to extrapolate; the clip is reported through the feature name list.
TURN_CLIP = 40.0

#: Raised whenever a column keeps its place and width but starts to mean something else.
#: The vocabulary fingerprint catches a renumbered species and `load_model` catches a
#: width that moved; neither can see a column that now reads a different fact, and a
#: cached encoding written before such a change would be trained on after it without a
#: word -- `tools/encode_dataset.py` keys its shards on this for that reason.
#:
#:   1  everything before 9/23
#:   2  IKA-121: `can_mega` and `mega_available` read the Pokemon's species and item,
#:      not `Side.mega_capable_slots` (a slot number, stale after the first switch)
#:
#: Not raised by IKA-82 (the append-only vocabulary order): the lists were written from
#: the sorted order of that day, so no existing id changed its integer and no column its
#: meaning. An id appended later is a new integer, which the vocabulary fingerprint --
#: also a shard key -- already sees. Nor by M-C's order being rewritten to begin with
#: M-B's (9/24): that renumbered M-C ids, not columns, the M-C fingerprint changed with
#: it (9616b72545058306 -> c2557340f3ed460f), and no M-C model or shard existed.
#:
#:   3  IKA-425: the state columns (`STATE_MON_FEATURES` and the two lists after it)
#:      appended to each block. No revision-2 column moved or changed meaning; the
#:      revision is raised because every cached shard lacks the new columns.
#:   4  IKA-429: the bind columns (`BIND_MON_FEATURES`, `BIND_SIDE_FEATURES`) appended to
#:      the Pokemon and side blocks, after the state columns. No revision-3 column moved.
ENCODING_REVISION = 4


@dataclass(frozen=True, slots=True)
class EncodingRules:
    """Which of two fixed defects an arm's leaf still carries, for measuring the fixes.

    Both default to the current rule. They exist so a match can put the rule a model was
    trained under against the rule the tree now uses, per arm (IKA-141): every model up to
    and including `value-gen11L` was trained on revision 1, and the only way to see what
    the two fixes do on the board is to play the old rule against the new one with the
    same net. They are not options anyone should generate or train with.

    The rules travel with the leaf, not with the process. A match worker plays both seats
    and both arms, so an environment variable could only ever set one rule for both.

    * `mega_from_slots` -- IKA-121 undone. `can_mega` reads `mon.slot in
      side.mega_capable_slots` and `mega_available` reads "that list is non-empty", as
      revision 1 did. The Rust encoder applies the same rule when the node request asks
      (`engine_client.fill_encoded(..., rules=...)`).
    * `patch_shares_side` -- IKA-119 undone. `beliefnode._patched` hands every completion
      the true position's side vector and copies the bench rows' `can_mega` from the
      completion's root without ANDing the leaf's `mega_used`.
    * `net_scores_ends` -- IKA-253 undone. A position the battle has ended in is scored by
      the net rather than as its result (`settle`). Not an encoding at all -- the arrays
      are the same -- but it belongs to the leaf in the same way, per arm.
    """

    mega_from_slots: bool = False
    patch_shares_side: bool = False
    net_scores_ends: bool = False

    @property
    def is_current(self) -> bool:
        return not (self.mega_from_slots or self.patch_shares_side or self.net_scores_ends)

    def label(self) -> str:
        """`new`, or which fixes are undone -- what a worker echoes and a record stores."""
        if self.is_current:
            return "new"
        parts = []
        if self.mega_from_slots:
            parts.append("old-can-mega")
        if self.patch_shares_side:
            parts.append("old-patch")
        if self.net_scores_ends:
            parts.append("old-ends")
        return "+".join(parts)

    def to_request(self) -> dict[str, bool]:
        """The part of a node request the Rust encoder reads (`rust/src/node.rs`)."""
        return {"megaFromSlots": self.mega_from_slots}


#: The rules a leaf with no encoder of its own is scored under.
CURRENT_RULES = EncodingRules()


def settle(values: np.ndarray, encoded: Encoded, rules: EncodingRules) -> int:
    """Replace every ended position's value by its result (IKA-253); how many ended.

    In place, and after the forward pass rather than instead of it: the ended rows stay in
    the batch, because a CUDA answer depends on how many rows were in the call, and taking
    rows out would move the other rows' last bits. So a position still in play gets the
    same number it got before, to the bit.

    `rules.net_scores_ends` leaves the net's number on them (the defect, for a match that
    measures the fix); the count is the same either way, so an echo can say the arm met
    ended leaves and what it did with them.
    """
    decided = encoded.decided
    if decided is None:
        return 0
    known = ~np.isnan(decided)
    count = int(known.sum())
    if count:
        timing.count("leaves.ended", count)
        if not rules.net_scores_ends:
            values[known] = decided[known]
    return count


def rules_of(leaf: Any) -> EncodingRules:  # noqa: ANN401
    """The encoding rules a leaf's encoder applies, however the leaf was handed over.

    What arrives at the search is a leaf object, a bound `from_encoded`, or an
    `_Objective` wrapping one; all three lead to an object with an `encoder`. Anything
    without one -- hp-share, a test's stand-in -- is scored under the current rules.
    """
    # `kept` holds every candidate alive, so a bound method's id cannot be reused mid-walk.
    pending, kept = [leaf], []
    while pending:
        candidate = pending.pop(0)
        if candidate is None or any(candidate is k for k in kept) or len(kept) > 8:
            continue
        kept.append(candidate)
        rules = getattr(getattr(candidate, "encoder", None), "rules", None)
        if isinstance(rules, EncodingRules):
            return rules
        pending += [getattr(candidate, "__self__", None), getattr(candidate, "from_encoded", None)]
    return CURRENT_RULES


@dataclass(frozen=True, slots=True)
class Vocabulary:
    """The integer meaning of every categorical feature, pinned to one regulation.

    Index 0 is reserved for "absent or unknown" in every table, so an item slot with no
    item and a species the dump does not know both encode as 0 rather than as some
    arbitrary neighbour.
    """

    format_id: str
    species: dict[str, int]
    abilities: dict[str, int]
    items: dict[str, int]
    moves: dict[str, int]
    types: tuple[str, ...]

    @property
    def sizes(self) -> dict[str, int]:
        return {
            "species": len(self.species) + 1,
            "ability": len(self.abilities) + 1,
            "item": len(self.items) + 1,
            "move": len(self.moves) + 1,
        }

    def fingerprint(self) -> str:
        """A digest of every vocabulary, stored with the weights.

        Two regulations that happen to have the same species *count* still map different
        ids to the same integer, so the check has to be over the mapping and not its size.
        """
        digest = hashlib.sha256()
        digest.update(self.format_id.encode())
        for name, table in (
            ("species", self.species),
            ("abilities", self.abilities),
            ("items", self.items),
            ("moves", self.moves),
        ):
            digest.update(name.encode())
            for key, index in sorted(table.items()):
                digest.update(f"{key}:{index}".encode())
        digest.update(",".join(self.types).encode())
        digest.update(",".join(VOLATILES).encode())
        return digest.hexdigest()[:16]


    def prefix(self, sizes: dict[str, int], format_id: str | None = None) -> Vocabulary:
        """The vocabulary as it stood when each table had `sizes` rows (index 0 included).

        With an append-only order this is exactly the vocabulary an older model was
        trained on, so its fingerprint is the one that model stored (`value.load_model`).

        `format_id` names the vocabulary as another regulation's: M-C's order begins with
        M-B's (`configs/vocab/`, `extends`), so M-C cut back to M-B's sizes and named M-B
        is M-B's vocabulary, fingerprint and all, when no integer M-B knows has moved.
        """
        def cut(table: dict[str, int], rows: int) -> dict[str, int]:
            return {k: i for k, i in table.items() if i < rows}

        return Vocabulary(
            format_id=format_id or self.format_id,
            species=cut(self.species, sizes["species"]),
            abilities=cut(self.abilities, sizes["ability"]),
            items=cut(self.items, sizes["item"]),
            moves=cut(self.moves, sizes["move"]),
            types=self.types,
        )


#: The tables with a committed order, as named in `configs/vocab/*.json`.
VOCAB_TABLES = ("species", "abilities", "items", "moves")


def vocab_order_path(dump: Path) -> Path:
    """`configs/vocab/<name>` for `configs/regulations/<name>` -- beside the dump's folder.

    Derived from the dump's own path, and `rust/src/reg.rs` derives it the same way, so a
    dump read from a scratch folder takes the order from that folder in both encoders.
    """
    return dump.parent.parent / "vocab" / dump.name


def read_vocab_order(path: Path, format_id: str | None = None) -> dict[str, list[str]] | None:
    """The committed order, or None when there is no file (see `build_vocabulary`)."""
    if not path.exists():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    if format_id is not None and doc.get("formatId") != format_id:
        raise ValueError(f"{path} is the order for {doc.get('formatId')}, not {format_id}")
    order = {t: list(doc[t]) for t in VOCAB_TABLES}
    for table, ids in order.items():
        if len(set(ids)) != len(ids):
            raise ValueError(f"{path}: {table} lists an id twice")
    return order


def read_vocab_extends(path: Path) -> dict[str, Any] | None:
    """The list's `extends` record -- the regulation it begins with, and how many ids.

    Only `tools/vocab_order.py` reads it (to check the prefix still holds). What lets a
    model trained on the base load is not this record but the fingerprint of the list cut
    back to that model's sizes (`Vocabulary.prefix`, `value.load_model`).
    """
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8")).get("extends")


def dump_ids(reg: Regulation) -> dict[str, list[str]]:
    return {
        "species": list(reg.species),
        "abilities": list(reg.abilities),
        "items": list(reg.items),
        "moves": list(reg.moves),
    }


def build_vocabulary(reg: Regulation) -> Vocabulary:
    """Vocabularies from the regulation dump, numbered by the committed order.

    The integer an id encodes as comes from `configs/vocab/<format_id>.json`, which is
    append-only (IKA-82, `tools/vocab_order.py`): a re-dump that adds an id adds a row at
    the end and moves no existing index, so a trained model still reads every id it knew.
    The lists were written from the ids sorted as they stood on 9/23, so every index and
    every fingerprint up to then is what sorting gave.

    Until then the integers came from sorting the dump's ids, and one new move renumbered
    the 240 that sort after it (IKA-136's `meteorassault`). An id the dump has and the
    order does not is refused rather than appended here, because an append in memory
    would be sorted among that day's other new ids and could land elsewhere the next time.
    A regulation with no committed order at all -- a test's hand-built one -- is numbered
    by sorting, as before.
    """
    source = reg.source or regulation_dir() / f"{reg.meta.format_id}.json"
    order = read_vocab_order(vocab_order_path(source), reg.meta.format_id)
    ids = dump_ids(reg)
    if order is None:
        order = {t: sorted(ids[t]) for t in VOCAB_TABLES}
    missing = {t: sorted(set(ids[t]) - set(order[t])) for t in VOCAB_TABLES}
    if any(missing.values()):
        named = "; ".join(f"{t}: {', '.join(v)}" for t, v in missing.items() if v)
        raise ValueError(
            f"{reg.meta.format_id}: the dump has ids the committed vocabulary order does "
            f"not ({named}); run `python tools/vocab_order.py --append` so they go at the "
            "end and no existing index moves"
        )
    species = {sid: i + 1 for i, sid in enumerate(order["species"])}
    abilities = {aid: i + 1 for i, aid in enumerate(order["abilities"])}
    items = {iid: i + 1 for i, iid in enumerate(order["items"])}
    moves = {mid: i + 1 for i, mid in enumerate(order["moves"])}
    types = tuple(sorted({t for sp in reg.species.values() for t in sp.types}))
    return Vocabulary(
        format_id=reg.meta.format_id,
        species=species,
        abilities=abilities,
        items=items,
        moves=moves,
        types=types,
    )


@dataclass(slots=True)
class Encoded:
    """One batch of positions as arrays, with the side axis kept explicit.

    Every per-Pokemon array has shape ``(B, 2, M, ...)`` where axis 1 is the side and M is
    the number of Pokemon a side brings to the field. Keeping the side axis rather than
    concatenating the two sides is what makes :meth:`mirror` a single flip, and therefore
    what makes the model's antisymmetry free.
    """

    species: np.ndarray  # (B, 2, M) int64
    ability: np.ndarray  # (B, 2, M) int64
    item: np.ndarray  # (B, 2, M) int64
    moves: np.ndarray  # (B, 2, M, 4) int64
    mon: np.ndarray  # (B, 2, M, F) float32
    mask: np.ndarray  # (B, 2, M) float32, 1 where a Pokemon is present
    side: np.ndarray  # (B, 2, S) float32
    field: np.ndarray  # (B, G) float32, side-independent only
    #: Volatiles encountered that :data:`VOLATILES` does not name, by id.
    unknown_volatiles: dict[str, int]
    #: (B,) float64: 1.0 / 0.0 / 0.5 where the battle is already over (side 0 won, lost,
    #: drew), NaN where it is not. Not a feature -- the net never sees it. A learned leaf
    #: writes it over the net's number (`settle`), as `payoff._decided` does for hp-share
    #: (IKA-253): the net was trained on decision points only, and put 0.54 on a certain
    #: loss. None (a training set, the server's copy) means "not known", and nothing is
    #: substituted.
    decided: np.ndarray | None = None

    def __len__(self) -> int:
        return int(self.species.shape[0])

    def mirror(self) -> Encoded:
        """The same positions with the two sides exchanged.

        ``field`` is untouched by construction: anything that belongs to one side lives in
        ``side``, so a mirrored position is a flip of axis 1 and nothing else. That is the
        whole reason the side axis is not folded into the feature vector.
        """
        return Encoded(
            species=self.species[:, ::-1],
            ability=self.ability[:, ::-1],
            item=self.item[:, ::-1],
            moves=self.moves[:, ::-1],
            mon=self.mon[:, ::-1],
            mask=self.mask[:, ::-1],
            side=self.side[:, ::-1],
            field=self.field,
            unknown_volatiles=dict(self.unknown_volatiles),
            decided=None if self.decided is None else 1.0 - self.decided,
        )

    def slice(self, index: np.ndarray) -> Encoded:
        return Encoded(
            species=self.species[index],
            ability=self.ability[index],
            item=self.item[index],
            moves=self.moves[index],
            mon=self.mon[index],
            mask=self.mask[index],
            side=self.side[index],
            field=self.field[index],
            unknown_volatiles=dict(self.unknown_volatiles),
            decided=None if self.decided is None else self.decided[index],
        )


def mon_feature_names(vocab: Vocabulary) -> tuple[str, ...]:
    """Every per-Pokemon numeric feature, in order.

    Exists so the width is derived from one list instead of from a hand-counted constant,
    and so a feature can be found by name when a trained model behaves oddly.
    """
    names = ["hp_fraction", "maxhp_scaled"]
    names += [f"stat_{s}" for s in STAT_IDS]
    names += [f"sp_{s}" for s in STAT_IDS]
    names += [f"boost_{b}" for b in BOOST_IDS]
    names += ["status_none"] + [f"status_{s}" for s in STATUSES]
    names += [
        "is_active",
        "active_slot_0",
        "active_slot_1",
        "fainted",
        "is_mega",
        "can_mega",
        "trapped",
        "newly_switched",
    ]
    names += [f"type_{t}" for t in vocab.types]
    names += [f"pp_fraction_{i}" for i in range(4)]
    names += [f"move_disabled_{i}" for i in range(4)]
    names += [f"volatile_{v}" for v in VOLATILES] + ["volatile_other"]
    names += list(STATE_MON_FEATURES)
    names += list(BIND_MON_FEATURES)
    return tuple(names)


def side_feature_names() -> tuple[str, ...]:
    names = [f"side_{c}" for c in SIDE_CONDITIONS]
    names += ["mega_used", "mega_available", "alive_fraction", "team_hp_fraction"]
    for slot in range(2):
        names += [f"slot{slot}_{c}" for c in SLOT_CONDITIONS]
    names += [f"side_{c}_turns" for c in STATE_SIDE_CONDITIONS]
    names += list(BIND_SIDE_FEATURES)
    return tuple(names)


def field_feature_names() -> tuple[str, ...]:
    names = ["weather_none"] + [f"weather_{w}" for w in WEATHERS] + ["weather_duration"]
    names += ["terrain_none"] + [f"terrain_{t}" for t in TERRAINS] + ["terrain_duration"]
    names += [f"pseudo_{p}" for p in PSEUDO_WEATHERS]
    names += ["turn_scaled", "turn_is_first"]
    names += [f"pseudo_{p}_turns" for p in STATE_PSEUDO_WEATHERS]
    return tuple(names)


def locked_move_of(mon: Any) -> str | None:  # noqa: ANN401
    """The move `LOCK_VOLATILES` names for this Pokemon, or None (IKA-425)."""
    for vid in LOCK_VOLATILES:
        effect = mon.volatile(vid)
        if effect is not None and effect.move:
            return effect.move
    return None


class _StatCache:
    """Live stats from SP, memoised.

    The network is given the actual stat line rather than left to infer it from the species
    embedding and the SP features. Speed decides turn order, which decides most of what
    happens next, and there is no reason to make a model rediscover an exact formula that
    is already tested against the game itself.
    """

    def __init__(self, reg: Regulation) -> None:
        self._reg = reg
        self._cache: dict[tuple[str, str, tuple[int, ...]], np.ndarray] = {}

    def get(self, species_id: str, nature: str, sp: tuple[int, ...]) -> np.ndarray:
        key = (species_id, nature, sp)
        found = self._cache.get(key)
        if found is None:
            species = self._reg.species.get(species_id)
            if species is None:
                found = np.zeros(6, dtype=np.float64)
            else:
                found = stats_from_sp(
                    self._reg,
                    np.array(species.base_stats, dtype=np.int64),
                    np.array([sp], dtype=np.int64),
                    nature_multipliers(self._reg, [nature]),
                    level=self._reg.meta.level,
                )[0].astype(np.float64)
            self._cache[key] = found
        return found


class Encoder:
    """Encodes positions, in the JSON form the self-play records carry."""

    def __init__(
        self,
        reg: Regulation,
        vocab: Vocabulary | None = None,
        rules: EncodingRules = CURRENT_RULES,
    ) -> None:
        if vocab is not None and vocab.format_id != reg.meta.format_id:
            raise ValueError(
                f"vocabulary is for {vocab.format_id} but the regulation is "
                f"{reg.meta.format_id}; the same integer would mean a different Pokemon"
            )
        self.reg = reg
        #: Current unless a match is measuring a fix (`EncodingRules`, IKA-141).
        self.rules = rules
        #: What this encoder's leaf was actually scored with, by road and rule: positions
        #: encoded here, leaves the port says it encoded under which `can_mega` rule, and
        #: completions patched with which side vector. A match worker prints it per arm,
        #: so the echo of a rule comes from where it was applied, not from a command line.
        self.used: dict[str, int] = {}
        self.vocab = vocab or build_vocabulary(reg)
        self.mons_per_side = reg.meta.picked_team_size
        self.mon_names = mon_feature_names(self.vocab)
        self.side_names = side_feature_names()
        self.field_names = field_feature_names()
        self._type_index = {t: i for i, t in enumerate(self.vocab.types)}
        self._volatile_index = {v: i for i, v in enumerate(VOLATILES)}
        self._stats = _StatCache(reg)

    @property
    def widths(self) -> dict[str, int]:
        return {
            "mon": len(self.mon_names),
            "side": len(self.side_names),
            "field": len(self.field_names),
        }

    @property
    def base_widths(self) -> dict[str, int]:
        """The widths of revision 2: the leading columns, without IKA-425's state ones."""
        state = self.state_widths
        return {
            "mon": state["mon"] - len(STATE_MON_FEATURES),
            "side": state["side"] - len(STATE_SIDE_CONDITIONS),
            "field": state["field"] - len(STATE_PSEUDO_WEATHERS),
        }

    @property
    def state_widths(self) -> dict[str, int]:
        """The widths of revision 3: the leading columns, without IKA-429's bind ones."""
        return {
            "mon": len(self.mon_names) - len(BIND_MON_FEATURES),
            "side": len(self.side_names) - len(BIND_SIDE_FEATURES),
            "field": len(self.field_names),
        }

    def encode(self, positions: list[dict[str, Any]]) -> Encoded:
        """Encodes positions in their JSON form.

        Converts to :class:`~pokeuraou.position.Position` and defers, so there is exactly
        one implementation of every field read. The conversion is only paid on the offline
        path -- reading a training set from JSONL -- where 51 seconds for 175,778 positions
        is not a number anyone waits on. The search calls :meth:`encode_positions`.
        """
        return self.encode_positions([Position.from_json(p) for p in positions])

    def note(self, what: str, count: int = 1) -> None:
        """Count one use of a rule under `what` (see `used`)."""
        self.used[what] = self.used.get(what, 0) + count

    @timing.timed("encode")
    def encode_positions(self, positions: list[Position], *, bind: bool = True) -> Encoded:
        """Encodes positions directly, which is the path the search uses.

        Reading the dataclass avoids building a nested dict per leaf, which was 64% of the
        per-leaf cost: 0.228 ms of `to_json` against 0.117 ms of encoding and 0.012 ms of
        forward pass.

        The bind columns (IKA-429) come from the port, one crossing for the call. `bind`
        False leaves them 0: for a caller that reads only bench rows (`beliefnode._patched`),
        where they are 0 anyway, or none of those columns.
        """
        n = len(positions)
        self.note(
            "python can_mega=" + ("slots" if self.rules.mega_from_slots else "holder"), n
        )
        m = self.mons_per_side
        species = np.zeros((n, 2, m), dtype=np.int64)
        ability = np.zeros((n, 2, m), dtype=np.int64)
        item = np.zeros((n, 2, m), dtype=np.int64)
        moves = np.zeros((n, 2, m, 4), dtype=np.int64)
        mon = np.zeros((n, 2, m, len(self.mon_names)), dtype=np.float32)
        mask = np.zeros((n, 2, m), dtype=np.float32)
        side = np.zeros((n, 2, len(self.side_names)), dtype=np.float32)
        field = np.zeros((n, len(self.field_names)), dtype=np.float32)
        unknown: dict[str, int] = {}
        decided = np.full(n, np.nan, dtype=np.float64)
        # A Pokemon object met again is copied from its first row (IKA-267): the selection
        # solve's 8,100 positions hold 48 different ones. `_row_key` says when that is safe.
        first: dict[tuple[int, bool, bool], int] = {}
        copy_to: list[int] = []
        copy_from: list[int] = []

        for b, position in enumerate(positions):
            if position.ended:
                decided[b] = _decided(position)
            self._encode_field(field[b], position)
            for s, one_side in enumerate(position.sides):
                self._encode_side(side[b, s], one_side)
                for p, one_mon in enumerate(one_side.pokemon[:m]):
                    mask[b, s, p] = 1.0
                    key = self._row_key(one_mon, one_side)
                    if key is not None:
                        row = (b * 2 + s) * m + p
                        seen = first.setdefault(key, row)
                        if seen != row:
                            copy_to.append(row)
                            copy_from.append(seen)
                            continue
                    species[b, s, p] = self.vocab.species.get(one_mon.species, 0)
                    ability[b, s, p] = self.vocab.abilities.get(one_mon.ability or "", 0)
                    item[b, s, p] = self.vocab.items.get(one_mon.item or "", 0)
                    for k, slot in enumerate(one_mon.moves[:4]):
                        moves[b, s, p, k] = self.vocab.moves.get(slot.id, 0)
                    self._encode_mon(mon[b, s, p], one_mon, one_side, unknown)
        if copy_to:
            for array in (species, ability, item, moves, mon):
                rows = array.reshape(n * 2 * m, *array.shape[3:])
                rows[copy_to] = rows[copy_from]
        if bind and n:
            # After the copies: a Pokemon's bind columns are its position's, not its row's.
            self._fill_bind(positions, mon, side)
        return Encoded(
            species=species,
            ability=ability,
            item=item,
            moves=moves,
            mon=mon,
            mask=mask,
            side=side,
            field=field,
            unknown_volatiles=unknown,
            decided=decided,
        )

    def _fill_bind(self, positions: list[Position], mon: np.ndarray, side: np.ndarray) -> None:
        """Write the port's bind columns into `mon` and `side` (IKA-429), in place.

        The columns read the active Pokemon, the field, the side conditions and how many
        of each side have fainted, and nothing else of the position (`bind.rs`). Positions
        that share all of those *objects* -- the selection solve's 8,100 openings are 900
        lead quartets, each with nine backs (`selfplay.positions_from_sets`) -- are asked
        for once. The key is object identity, held for this call, so it never joins two
        positions that differ.
        """
        from . import engine

        keys: dict[tuple, int] = {}
        which = np.empty(len(positions), dtype=np.int64)
        asked: list[Position] = []
        for b, position in enumerate(positions):
            key = (
                id(position.field),
                *(
                    (
                        tuple(one.active),
                        tuple(id(p) for p in one.active_pokemon()),
                        id(one.side_conditions),
                        sum(1 for p in one.pokemon if p.fainted),
                    )
                    for one in position.sides
                ),
            )
            found = keys.get(key)
            if found is None:
                found = keys[key] = len(asked)
                asked.append(position)
            which[b] = found
        mon_rows, side_rows = engine.bind_columns(self.reg, asked)
        k_mon, k_side = len(BIND_MON_FEATURES), len(BIND_SIDE_FEATURES)
        m = self.mons_per_side
        mon[..., mon.shape[-1] - k_mon :] = mon_rows.reshape(len(asked), 2, m, k_mon)[which]
        side[..., side.shape[-1] - k_side :] = side_rows.reshape(len(asked), 2, k_side)[which]

    # ------------------------------------------------------------------ pieces --

    def _encode_field(self, out: np.ndarray, position: Position) -> None:
        names = self.field_names
        state = position.field
        base = 0
        wid = state.weather
        out[base] = 1.0 if not wid else 0.0
        for i, name in enumerate(WEATHERS):
            out[base + 1 + i] = 1.0 if wid == name else 0.0
        out[base + 1 + len(WEATHERS)] = float(state.weather_duration or 0) / 8.0
        base += 2 + len(WEATHERS)

        tid = state.terrain
        out[base] = 1.0 if not tid else 0.0
        for i, name in enumerate(TERRAINS):
            out[base + 1 + i] = 1.0 if tid == name else 0.0
        out[base + 1 + len(TERRAINS)] = float(state.terrain_duration or 0) / 8.0
        base += 2 + len(TERRAINS)

        present = {effect.id for effect in state.pseudo_weather}
        for i, name in enumerate(PSEUDO_WEATHERS):
            out[base + i] = 1.0 if name in present else 0.0
        base += len(PSEUDO_WEATHERS)

        turn = float(position.turn)
        out[base] = min(turn, TURN_CLIP) / TURN_CLIP
        out[base + 1] = 1.0 if turn <= 1 else 0.0
        base += 2

        durations = {effect.id: effect.duration for effect in state.pseudo_weather}
        for i, name in enumerate(STATE_PSEUDO_WEATHERS):
            out[base + i] = float(durations.get(name) or 0) / 8.0
        base += len(STATE_PSEUDO_WEATHERS)
        assert base == len(names)

    def _encode_side(self, out: np.ndarray, side: Any) -> None:  # noqa: ANN401
        conditions = {c.id for c in side.side_conditions}
        base = 0
        for i, name in enumerate(SIDE_CONDITIONS):
            out[base + i] = 1.0 if name in conditions else 0.0
        base += len(SIDE_CONDITIONS)

        mons = side.pokemon
        alive = sum(1 for p in mons if not p.fainted)
        out[base] = 1.0 if side.mega_used else 0.0
        # Mega is a once-per-battle side resource, so "still has it" is a real feature of
        # the side and not of any one Pokemon. Who holds a stone is read off the Pokemon,
        # as `can_mega` below is, and not off `side.mega_capable_slots` (IKA-121). Its
        # emptiness never moves, so on 3,000 recorded games this is the same number.
        if self.rules.mega_from_slots:
            # Revision 1, kept only to be played against the fix (IKA-141).
            holder = bool(side.mega_capable_slots)
        else:
            holder = any(self._holds_mega_stone(p) for p in mons)
        out[base + 1] = 1.0 if not side.mega_used and holder else 0.0
        out[base + 2] = alive / max(len(mons), 1)
        total = sum(p.maxhp for p in mons) or 1
        out[base + 3] = sum(p.hp for p in mons) / total
        base += 4

        slots = side.slot_conditions
        for slot in range(2):
            ids = {c.id for c in slots[slot]} if slot < len(slots) else set()
            for i, name in enumerate(SLOT_CONDITIONS):
                out[base + i] = 1.0 if name in ids else 0.0
            base += len(SLOT_CONDITIONS)

        durations = {c.id: c.duration for c in side.side_conditions}
        for i, name in enumerate(STATE_SIDE_CONDITIONS):
            out[base + i] = float(durations.get(name) or 0) / 8.0
        base += len(STATE_SIDE_CONDITIONS)
        # The bind columns follow (`_fill_bind`).
        assert base + len(BIND_SIDE_FEATURES) == len(self.side_names)

    def _row_key(self, mon: Any, side: Any) -> tuple[int, bool, bool] | None:  # noqa: ANN401
        """What a Pokemon's row depends on besides the object itself, or None to encode it.

        The object, read during one call in which the caller holds every position (so an
        id is not reused), and the two things `_encode_mon` reads off the side: whether its
        mega is spent, and under revision 1 whether its slot is listed. A Pokemon with a
        volatile is always encoded, so `unknown` counts each of its unnamed ones.
        """
        if mon.volatiles or mon.unmodelled_volatiles:
            return None
        listed = self.rules.mega_from_slots and mon.slot in side.mega_capable_slots
        return (id(mon), bool(side.mega_used), bool(listed))

    def _holds_mega_stone(self, mon: Any) -> bool:  # noqa: ANN401
        """Whether this Pokemon holds the stone that megas it: its species and its item.

        The same test `actions.py` asks before it offers a mega move, so the feature and
        the legal moves cannot disagree. It used to be `mon.slot in side.mega_capable_slots`,
        and that list numbers party slots once, at the start of the game, while
        `_do_switch` renumbers `Pokemon.slot` on every switch -- so after the first switch
        involving a holder the flag stood on whoever took its old number. That was 24.9%
        of the (decision, side) pairs with the mega unspent in `data/ika73/w12` (IKA-121).
        """
        return self.reg.mega_target(mon.species, mon.item) is not None

    def _encode_mon(
        self,
        out: np.ndarray,
        mon: Any,  # noqa: ANN401
        side: Any,  # noqa: ANN401
        unknown: dict[str, int],
    ) -> None:
        maxhp = float(mon.maxhp) or 1.0
        base = 0
        out[base] = float(mon.hp) / maxhp
        out[base + 1] = maxhp / HP_SCALE
        base += 2

        sp = mon.sp or {}
        sp_tuple = tuple(int(sp.get(s, 0)) for s in STAT_IDS)
        stats = self._stats.get(mon.species, mon.nature or "Serious", sp_tuple)
        out[base : base + 6] = stats / STAT_SCALE
        base += 6
        out[base : base + 6] = np.array(sp_tuple, dtype=np.float32) / 32.0
        base += 6

        boosts = mon.boosts or {}
        for i, boost in enumerate(BOOST_IDS):
            out[base + i] = float(boosts.get(boost, 0)) / 6.0
        base += len(BOOST_IDS)

        status = mon.status
        out[base] = 1.0 if not status else 0.0
        for i, name in enumerate(STATUSES):
            out[base + 1 + i] = 1.0 if status == name else 0.0
        base += 1 + len(STATUSES)

        active_index = mon.active_index
        out[base + 0] = 1.0 if active_index is not None else 0.0
        out[base + 1] = 1.0 if active_index == 0 else 0.0
        out[base + 2] = 1.0 if active_index == 1 else 0.0
        out[base + 3] = 1.0 if mon.fainted else 0.0
        out[base + 4] = 1.0 if mon.is_mega else 0.0
        holds = (
            mon.slot in side.mega_capable_slots  # revision 1 (IKA-141 measures it)
            if self.rules.mega_from_slots
            else self._holds_mega_stone(mon)
        )
        out[base + 5] = (
            1.0
            if holds and not side.mega_used and not mon.is_mega
            else 0.0
        )
        # Showdown's own `trapped` verdict, true only at a root read from the oracle: the
        # resolver drops it at the end of every turn (IKA-175), as `endTurn` does. That
        # changed which positions carry a 1 here, not what a 1 means, and every generated
        # position -- all the training data -- has always read 0, so ENCODING_REVISION
        # stays where it was.
        out[base + 6] = 1.0 if mon.trapped else 0.0
        out[base + 7] = 1.0 if mon.newly_switched else 0.0
        base += 8

        for kind in mon.types:
            index = self._type_index.get(kind)
            if index is not None:
                out[base + index] = 1.0
        base += len(self.vocab.types)

        for i, slot in enumerate(mon.moves[:4]):
            out[base + i] = float(slot.pp) / max(float(slot.maxpp), 1.0)
            out[base + 4 + i] = 1.0 if slot.disabled else 0.0
        base += 8

        for volatile in mon.volatiles:
            index = self._volatile_index.get(volatile.id)
            if index is None:
                out[base + len(VOLATILES)] = 1.0
                unknown[volatile.id] = unknown.get(volatile.id, 0) + 1
            else:
                out[base + index] = 1.0
        for vid in mon.unmodelled_volatiles:
            out[base + len(VOLATILES)] = 1.0
            unknown[vid] = unknown.get(vid, 0) + 1
        base += len(VOLATILES) + 1

        # IKA-425's state columns (`STATE_MON_FEATURES`).
        counter = float(mon.status_counter or 0)
        out[base] = counter / 3.0 if status == "slp" else 0.0
        out[base + 1] = counter / 8.0 if status == "tox" else 0.0
        perish = mon.volatile("perishsong")
        out[base + 2] = float(perish.duration or 0) / 4.0 if perish is not None else 0.0
        locked = locked_move_of(mon)
        out[base + 3] = float(self.vocab.moves.get(locked, 0)) if locked else 0.0
        out[base + 4] = float(self.vocab.moves.get(mon.last_move, 0)) if mon.last_move else 0.0
        base += len(STATE_MON_FEATURES)
        # The bind columns follow (`_fill_bind`).
        assert base + len(BIND_MON_FEATURES) == len(self.mon_names)


__all__ = [
    "BOOST_IDS",
    "CURRENT_RULES",
    "ENCODING_REVISION",
    "LOCK_VOLATILES",
    "MOVE_ID_FEATURES",
    "SIDE_CONDITIONS",
    "STATE_MON_FEATURES",
    "STATE_PSEUDO_WEATHERS",
    "STATE_SIDE_CONDITIONS",
    "STATUSES",
    "VOCAB_TABLES",
    "VOLATILES",
    "Encoded",
    "Encoder",
    "EncodingRules",
    "Vocabulary",
    "build_vocabulary",
    "dump_ids",
    "field_feature_names",
    "locked_move_of",
    "mon_feature_names",
    "read_vocab_extends",
    "read_vocab_order",
    "rules_of",
    "settle",
    "side_feature_names",
    "vocab_order_path",
]

"""Sharing one resolution across completions, and the claim that lets it.

The claim is that an unrevealed benched Pokemon takes no part in a turn it is not switched
into, so the cells where none of them reaches the field resolve identically in every
completion and their leaves differ only in who is on the bench. If that is wrong -- a
mechanic that counts party members, a feature that reads the bench -- the payoffs stay
plausible and are wrong, and nothing downstream could notice.

So the test is the definition: `belief_payoffs` against a matrix per completion resolved
from scratch, every cell, exactly. Not almost: a payoff that differs in its last places is
an equilibrium that differs, and the whole point of this path is that it changes nothing
but the time.

It needs the Rust port, because the fast path is only taken when the port is there to be
compared against. Without it the test skips rather than passing vacuously -- a green run
on a machine where the code under test never executed is worse than a red one.
"""

from __future__ import annotations

import dataclasses
import os

import numpy as np
import pytest

from pokeuraou import engine_client
from pokeuraou.action_filter import narrow
from pokeuraou.actions import side_actions
from pokeuraou.beliefnode import _patched, belief_payoffs, reaches_bench
from pokeuraou.damage import register_mega_stones
from pokeuraou.encode import Encoder
from pokeuraou.engine import batched_payoff
from pokeuraou.hidden import completions
from pokeuraou.regulation import load_regulation, to_id
from pokeuraou.search import belief_solve
from pokeuraou.selfplay import position_from_sets
from pokeuraou.teams import load_roster

from ._port import ChanceConfig, resolve_turn
from ._served import leaf_of


@pytest.fixture(scope="module")
def setup():  # noqa: ANN201
    os.environ.setdefault("POKEURAOU_RUST_NODE", "1")
    if not engine_client.available():
        pytest.fail(f"no Rust binary at {engine_client.binary_path()}: the shared path needs the port")
    reg = load_regulation("gen9championsvgc2026regmb")
    register_mega_stones(reg)
    roster = load_roster("rizabanadohido")
    sheet = list(roster.sets)[:6]
    position = position_from_sets(reg, sheet[:4], sheet[:4])
    return reg, sheet, position


class _LeafScores:
    """A deterministic stand-in for the learned net, scored from the encoding.

    It scores `Encoded` rather than positions, because that is what the inference server is
    asked (`_Leaf` serves it from this process, `tests/_served.py`). The arithmetic is
    arbitrary and reproducible; what
    matters is that it reads every array the net reads, so a patch that missed one shows up.

    Until IKA-119 it read the six per-Pokemon arrays and not `side` or `field`, and for as
    long as that was so `_patched` handed every completion the true bench's side vector
    without a test noticing: a leaf that does not read an array cannot see a leak in it.
    """

    def from_encoded(self, encoded) -> np.ndarray:  # noqa: ANN001
        n = len(encoded)
        parts = (
            encoded.species.reshape(n, -1).sum(axis=1) * 0.7,
            encoded.ability.reshape(n, -1).sum(axis=1) * 0.3,
            encoded.item.reshape(n, -1).sum(axis=1) * 0.11,
            encoded.moves.reshape(n, -1).sum(axis=1) * 0.013,
            encoded.mon.reshape(n, -1).sum(axis=1).astype(np.float64) * 0.017,
            encoded.mask.reshape(n, -1).sum(axis=1).astype(np.float64) * 0.5,
            # Weighted by column, so two features that move in opposite directions between
            # completions cannot cancel the way they could in a plain sum.
            # Reduced row by row, not by a matrix product: the port's node and the definition
            # score different batches, and a product's summation order can depend on the
            # batch on another BLAS core (the Linux runner).
            (encoded.side.reshape(n, -1).astype(np.float64)
             * np.linspace(0.3, 1.7, encoded.side[0].size)).sum(axis=1),
            (encoded.field.reshape(n, -1).astype(np.float64)
             * np.linspace(0.2, 1.1, encoded.field.shape[1])).sum(axis=1),
        )
        raw = sum(parts)
        return 1.0 / (1.0 + np.exp(-(raw % 7.0) + 3.0))


def _Leaf(encoder: Encoder):  # noqa: ANN202, N802
    """The stand-in, served: a `RemoteValue` on an inference server of this process."""
    return leaf_of(_LeafScores(), encoder)


def _menus(reg, position, limit):  # noqa: ANN001, ANN202
    return (
        narrow(reg, position, 0, limit=limit).actions,
        narrow(reg, position, 1, limit=limit).actions,
    )


def test_the_shared_node_equals_a_matrix_per_completion(setup) -> None:  # noqa: ANN001
    reg, sheet, position = setup
    ours, theirs = _menus(reg, position, 10)
    leaf = _Leaf(Encoder(reg))
    budget = ChanceConfig.matrix()
    spreads = {
        0: completions(reg, position, 0, sheet),
        1: completions(reg, position, 1, sheet),
    }
    node = belief_payoffs(
        reg, position, ours, theirs, leaf, budget=budget, spreads=spreads
    )
    assert node.shared > 0, "the fast path did not run; the comparison would be vacuous"

    for side, items in spreads.items():
        built = node.matrices[1 - side]
        assert len(built) == len(items)
        for index, item in enumerate(items):
            expected, _notes = batched_payoff(
                reg, item.position, ours, theirs, leaf, budget=budget
            )
            np.testing.assert_allclose(
                built[index], expected, rtol=0, atol=1e-12,
                err_msg=f"side {side} completion {index} ({', '.join(item.species)})",
            )


def test_it_shares_most_of_the_node(setup) -> None:  # noqa: ANN001
    """If almost nothing is shared the path is correct and pointless, and a change that
    made it so would otherwise pass every other test here."""
    reg, sheet, position = setup
    ours, theirs = _menus(reg, position, 10)
    leaf = _Leaf(Encoder(reg))
    spreads = {
        0: completions(reg, position, 0, sheet),
        1: completions(reg, position, 1, sheet),
    }
    node = belief_payoffs(
        reg, position, ours, theirs, leaf, budget=ChanceConfig.matrix(), spreads=spreads
    )
    cells = len(ours) * len(theirs)
    per_completion = sum(len(items) for items in spreads.values()) * cells
    assert node.redone < 0.4 * per_completion, (
        f"{node.redone} of {per_completion} cell-resolutions repeated; "
        "the sharing is not paying for itself"
    )


def test_a_switch_into_a_hidden_slot_is_not_shared(setup) -> None:  # noqa: ANN001
    reg, sheet, position = setup
    ours, theirs = _menus(reg, position, 24)
    hidden = {0: (2, 3), 1: (2, 3)}
    mask = reaches_bench(reg, ours, theirs, hidden)
    # 1-based in the action, 0-based in the slot. Spelt out here because comparing them
    # directly is what the first version did, and the mask was wrong in both directions.
    wanted = [
        j for j, action in enumerate(theirs)
        if any(index - 1 in hidden[1] for index in action.switch_indices)
    ]
    assert wanted, "this position offers no switch into a hidden slot to test with"
    for j in wanted:
        assert mask[:, j].all(), f"column {j} switches into a hidden slot and was shared"


def test_nothing_hidden_costs_nothing(setup) -> None:  # noqa: ANN001
    """Every slot seen means one completion a side and the old node, unchanged."""
    reg, sheet, position = setup
    ours, theirs = _menus(reg, position, 8)
    leaf = _Leaf(Encoder(reg))
    seen = frozenset({0, 1, 2, 3})
    spreads = {
        side: completions(reg, position, side, sheet, seen=seen) for side in (0, 1)
    }
    node = belief_payoffs(
        reg, position, ours, theirs, leaf, budget=ChanceConfig.matrix(), spreads=spreads
    )
    expected, _notes = batched_payoff(
        reg, position, ours, theirs, leaf, budget=ChanceConfig.matrix()
    )
    for side in (0, 1):
        assert len(node.matrices[side]) == 1
        np.testing.assert_allclose(node.matrices[side][0], expected, rtol=0, atol=1e-12)


class _CountedScores(_LeafScores):
    """The same leaf, counting its forward passes: one per request the server answers."""

    def __init__(self) -> None:
        self.passes = 0

    def from_encoded(self, encoded) -> np.ndarray:  # noqa: ANN001
        self.passes += 1
        return super().from_encoded(encoded)


def _nothing_hidden(reg, position, sheet):  # noqa: ANN001, ANN202
    seen = frozenset({0, 1, 2, 3})
    spreads = {
        side: completions(reg, position, side, sheet, seen=seen) for side in (0, 1)
    }
    # What makes this case the one that was paid twice: each side's only completion is
    # the position itself, so both lists hold the same object.
    assert all(
        item.exact and item.position is position
        for items in spreads.values()
        for item in items
    )
    return spreads


def test_nothing_hidden_on_either_side_is_resolved_once(setup) -> None:  # noqa: ANN001
    """Both sides exact is one node, and it used to be resolved once per side (IKA-104).

    With nothing hidden on either side the two completions are the same `Position`, the same
    menus and the same leaf -- the port's fill, the forward pass and the fold done twice for
    the same numbers. The reference is the definition: one `batched_payoff` of the position,
    which both sides' matrices equal to the bit, and the port asks the server once for the
    node where the definition asks twice (once for each side's copy).

    The menus are not square, so a matrix handed to side 1 transposed could not pass for
    the one it replaces.
    """
    reg, sheet, position = setup
    ours, theirs = _menus(reg, position, 8)
    theirs = theirs[:6]
    assert len(ours) != len(theirs)
    budget = ChanceConfig.matrix()
    spreads = _nothing_hidden(reg, position, sheet)

    leaf = leaf_of(_CountedScores(), Encoder(reg))
    node = belief_payoffs(
        reg, position, ours, theirs, leaf, budget=budget, spreads=spreads
    )
    once = leaf.scores.passes
    assert once >= 1
    reference = leaf_of(_CountedScores(), Encoder(reg))
    expected, _notes = batched_payoff(reg, position, ours, theirs, reference, budget=budget)
    for side in (0, 1):
        # Oriented to side 0 on both sides, as `BeliefNode.matrices` always is:
        # `belief_solve` is what turns side 1's into its own game, not this.
        assert node.matrices[side][0].shape == (len(ours), len(theirs))
        np.testing.assert_allclose(
            node.matrices[side][0], expected, rtol=0, atol=1e-12, err_msg=f"side {side}"
        )
    assert reference.scores.passes == once, (once, reference.scores.passes)
    assert node.matrices[0][0] is not node.matrices[1][0], (
        "the two sides hold one array; a caller that edits its own would edit the other's"
    )
    # The port counts the one resolution of the position as the cells both sides share.
    assert node.shared + node.redone == 2 * len(ours) * len(theirs)


def test_the_node_both_sides_share_gives_each_what_its_own_would(setup) -> None:  # noqa: ANN001
    """One level up, where the orientation is used.

    Side 1 solves the negated transpose of the matrix it is handed, so what it must be
    handed is side 0's payoff exactly as side 0 gets it. `belief_solve` takes the shared
    node only when both sides hold the SAME leaf object; with two leaves it builds a node
    per side, which is the path that never shared anything. The two have to agree to the
    bit for both sides -- strategy, value and reply -- and the calls are counted so that
    the comparison cannot quietly become the second path against itself.

    `tests/test_hidden_search.py` checks nothing-hidden against `search` with
    `HP_SHARE.batch` on both sides, which is two bound methods and so never took the
    shared path this is about.
    """
    reg, sheet, position = setup
    ours, theirs = _menus(reg, position, 8)
    theirs = theirs[:6]
    budget = ChanceConfig.matrix()
    spreads = _nothing_hidden(reg, position, sheet)
    leaf = leaf_of(_CountedScores(), Encoder(reg))
    twin = leaf_of(_CountedScores(), Encoder(reg))

    shared = belief_solve(
        reg, position, ours, theirs, spreads, {0: leaf, 1: leaf}, budget=budget
    )
    assert leaf.scores.passes == 1, "one leaf for both sides did not take the shared node"
    apart = belief_solve(
        reg, position, ours, theirs, spreads, {0: leaf, 1: twin}, budget=budget
    )
    assert leaf.scores.passes == 2 and twin.scores.passes == 1, (
        "two leaves should have built a node per side"
    )
    for side, width in ((0, len(ours)), (1, len(theirs))):
        together, alone = shared[side], apart[side]
        assert together.strategy.shape == (width,)
        assert np.array_equal(together.strategy, alone.strategy), f"side {side}"
        assert together.value == alone.value, f"side {side}"
        assert len(together.replies) == len(alone.replies) == 1
        assert np.array_equal(together.replies[0], alone.replies[0]), f"side {side}"
    assert shared[1].value == pytest.approx(-shared[0].value)


# ------------------------------------------------------------------- IKA-119 --
#
# `_patched` overwrote the per-Pokemon rows of the hidden slots and left `side` as the true
# position's. Two side features read the bench -- `mega_available` (is there a stone on
# the side) and `team_hp_fraction` (the bench's max HP is in the denominator) -- so every
# completion was scored with the true bench's values. And the rows came from encoding the
# completion's *root*, so a bench holder's `can_mega` stayed 1 in a leaf where the side had
# mega evolved during the turn. Neither moved in the fixture above: no hidden candidate
# held a stone and nothing was damaged.

_ARRAYS = ("species", "ability", "item", "moves", "mon", "mask", "side", "field")


def _differences(got, want) -> dict[str, int]:  # noqa: ANN001
    """Every array, counted -- a check that reads only some of them is the one that missed."""
    return {
        name: int((getattr(got, name) != getattr(want, name)).sum())
        for name in _ARRAYS
        if not np.array_equal(getattr(got, name), getattr(want, name))
    }


def _pick(sheet, *species):  # noqa: ANN001, ANN002, ANN202
    names = [to_id(entry.species) for entry in sheet]
    return [sheet[names.index(name)] for name in species]


def _with_stone(reg, sheet, species, stone):  # noqa: ANN001, ANN202
    """The sheet with a second mega stone on it, as a two-stone sheet has (G25)."""
    names = [to_id(entry.species) for entry in sheet]
    index = names.index(species)
    assert reg.mega_target(sheet[index].species, stone) is not None, (species, stone)
    out = list(sheet)
    out[index] = dataclasses.replace(out[index], item=stone)
    return out


def test_a_patched_leaf_carries_its_own_side_vector(setup) -> None:  # noqa: ANN001
    """Charizard (the only stone) and Toxapex behind a Venusaur at half HP."""
    reg, sheet, _position = setup
    position = position_from_sets(
        reg,
        _pick(sheet, "incineroar", "sylveon", "garchomp", "venusaur"),
        _pick(sheet, "venusaur", "garchomp", "charizard", "toxapex"),
    )
    lead = position.sides[1].pokemon[position.sides[1].active[0]]
    lead.hp = lead.maxhp // 2
    encoder = Encoder(reg)
    reference = encoder.encode_positions([position])
    items = completions(reg, position, 1, sheet, seen=frozenset({0, 1}))
    own = [encoder.encode_positions([item.position]) for item in items]

    # The control: in this position both features depend on who is on the bench, so a
    # patch that left them alone has something to get wrong.
    for feature in ("mega_available", "team_hp_fraction"):
        k = encoder.side_names.index(feature)
        seen_values = {float(encoded.side[0, 1, k]) for encoded in own}
        assert len(seen_values) > 1, f"{feature} does not depend on the bench here"

    for item, want in zip(items, own, strict=True):
        got = _patched(reference, 1, item.slots, item, reg, position)
        assert not _differences(got, want), (
            f"{'+'.join(item.species)}: {_differences(got, want)}"
        )


def test_a_patched_leaf_knows_the_side_mega_evolved_this_turn(setup) -> None:  # noqa: ANN001
    """Venusaurite on the bench, and the active Charizard megas in the leaf."""
    reg, sheet, _position = setup
    sheet = _with_stone(reg, sheet, "venusaur", "venusaurite")
    position = position_from_sets(
        reg,
        _pick(sheet, "incineroar", "sylveon", "garchomp", "toxapex"),
        _pick(sheet, "charizard", "garchomp", "sylveon", "venusaur"),
    )

    def after_mega(root):  # noqa: ANN001, ANN202
        leaf = root.copy()
        leaf.sides[1].mega_used = True
        leaf.sides[1].pokemon[leaf.sides[1].active[0]].is_mega = True
        return leaf

    encoder = Encoder(reg)
    can_mega = encoder.mon_names.index("can_mega")
    reference = encoder.encode_positions([after_mega(position)])
    assert not position.sides[1].mega_used, "after_mega wrote into the root"
    items = completions(reg, position, 1, sheet, seen=frozenset({0, 1}))

    # The control: a root row does say "can still mega" for a bench Venusaur, so a leaf
    # row copied from the root is wrong there.
    stale = [
        item for item in items
        if any(
            encoder.encode_positions([item.position]).mon[0, 1, slot, can_mega]
            for slot in item.slots
        )
    ]
    assert stale, "no completion's root offers a bench mega; the leaf cannot differ"

    for item in items:
        got = _patched(reference, 1, item.slots, item, reg, position)
        want = encoder.encode_positions([after_mega(item.position)])
        assert not _differences(got, want), (
            f"{'+'.join(item.species)}: {_differences(got, want)}"
        )

    # IKA-105 leans on "the true bench, patched, is the reference itself". Before IKA-119
    # it was not whenever the side mega'd during the turn: the true Venusaur's row said it
    # could still mega. `completions` may order the two bench slots differently from the
    # truth (the order is not a degree of freedom), so rows are matched by species.
    true_bench = {to_id(mon.species) for mon in position.sides[1].pokemon[2:]}
    truth = [item for item in items if set(item.species) == true_bench]
    assert truth, f"the true bench {sorted(true_bench)} is not among the completions"
    assert truth[0] in stale, "the true bench offers no stale row; nothing to show"
    patched_truth = _patched(reference, 1, truth[0].slots, truth[0], reg, position)
    np.testing.assert_array_equal(patched_truth.side, reference.side)
    for slot in truth[0].slots:
        species = patched_truth.species[0, 1, slot]
        (same,) = np.flatnonzero(reference.species[0, 1] == species)
        np.testing.assert_array_equal(
            patched_truth.mon[0, 1, slot], reference.mon[0, 1, same], err_msg=str(species)
        )


def test_the_shared_node_equals_a_matrix_per_completion_with_a_mega_and_damage(
    setup,  # noqa: ANN001
) -> None:
    """The first test again, on a position where the side vector and a mega can move.

    Side 1 leads Charizard (stone) and a damaged Garchomp; the sheet carries a second stone
    on Venusaur, so half the completions hold one in the back. The mega is declared through
    the resolver, not written into a leaf by hand.
    """
    reg, sheet, _position = setup
    sheet = _with_stone(reg, sheet, "venusaur", "venusaurite")
    position = position_from_sets(
        reg,
        _pick(sheet, "incineroar", "sylveon", "garchomp", "toxapex"),
        _pick(sheet, "charizard", "garchomp", "sylveon", "venusaur"),
    )
    lead = position.sides[1].pokemon[position.sides[1].active[1]]
    lead.hp = lead.maxhp // 2
    ours, theirs = _menus(reg, position, 10)
    assert any(action.declares_mega for action in theirs), "side 1's menu has no mega"
    leaf = _Leaf(Encoder(reg))
    budget = ChanceConfig.matrix()
    spreads = {
        0: completions(reg, position, 0, sheet),
        1: completions(reg, position, 1, sheet),
    }
    node = belief_payoffs(
        reg, position, ours, theirs, leaf, budget=budget, spreads=spreads
    )
    assert node.shared > 0, "the fast path did not run; the comparison would be vacuous"

    for side, items in spreads.items():
        built = node.matrices[1 - side]
        for index, item in enumerate(items):
            expected, _notes = batched_payoff(
                reg, item.position, ours, theirs, leaf, budget=budget
            )
            np.testing.assert_allclose(
                built[index], expected, rtol=0, atol=1e-12,
                err_msg=f"side {side} completion {index} ({', '.join(item.species)})",
            )


def _patched_before_ika119(reference, side, slots, item, encoder):  # noqa: ANN001, ANN202
    """`_patched` as it was at 4524ec4^, verbatim but for taking the encoder as an argument."""
    from pokeuraou.encode import Encoded

    source = encoder.encode_positions([item.position])
    out = Encoded(
        species=reference.species.copy(),
        ability=reference.ability.copy(),
        item=reference.item.copy(),
        moves=reference.moves.copy(),
        mon=reference.mon.copy(),
        mask=reference.mask.copy(),
        side=reference.side,
        field=reference.field,
        unknown_volatiles=dict(reference.unknown_volatiles),
    )
    for slot in slots:
        out.species[:, side, slot] = source.species[0, side, slot]
        out.ability[:, side, slot] = source.ability[0, side, slot]
        out.item[:, side, slot] = source.item[0, side, slot]
        out.moves[:, side, slot] = source.moves[0, side, slot]
        out.mon[:, side, slot] = source.mon[0, side, slot]
        out.mask[:, side, slot] = source.mask[0, side, slot]
    return out


def test_the_old_patch_rule_is_the_pre_ika119_body(setup) -> None:  # noqa: ANN001
    """`EncodingRules(patch_shares_side=True)` is the old `_patched`, array for array (IKA-141).

    On the two positions the IKA-119 tests were built on, where the old body is wrong -- so
    the current body differs from it there, which is the control that this equality could
    have failed.
    """
    from pokeuraou.encode import EncodingRules

    reg, sheet, _position = setup
    old_rules = EncodingRules(patch_shares_side=True)
    stoned = _with_stone(reg, sheet, "venusaur", "venusaurite")
    damaged = position_from_sets(
        reg,
        _pick(sheet, "incineroar", "sylveon", "garchomp", "venusaur"),
        _pick(sheet, "venusaur", "garchomp", "charizard", "toxapex"),
    )
    lead = damaged.sides[1].pokemon[damaged.sides[1].active[0]]
    lead.hp = lead.maxhp // 2
    mega = position_from_sets(
        reg,
        _pick(stoned, "incineroar", "sylveon", "garchomp", "toxapex"),
        _pick(stoned, "charizard", "garchomp", "sylveon", "venusaur"),
    )
    megad = mega.copy()
    megad.sides[1].mega_used = True
    megad.sides[1].pokemon[megad.sides[1].active[0]].is_mega = True

    cases = [(damaged, damaged, sheet), (mega, megad, stoned)]
    differed = 0
    for root, leaf, used_sheet in cases:
        for rules in (EncodingRules(), EncodingRules(mega_from_slots=True)):
            encoder = Encoder(reg, rules=rules)
            reference = encoder.encode_positions([leaf])
            for item in completions(reg, root, 1, used_sheet, seen=frozenset({0, 1})):
                old = _patched(
                    reference, 1, item.slots, item, reg, root, encoder, dataclasses.replace(
                        rules, patch_shares_side=True
                    )
                )
                want = _patched_before_ika119(reference, 1, item.slots, item, encoder)
                assert not _differences(old, want), (rules, item.species)
                assert old.side is reference.side, "the old body shared the side vector"
                new = _patched(reference, 1, item.slots, item, reg, root, encoder, rules)
                differed += bool(_differences(new, want))
    assert old_rules.patch_shares_side
    assert differed, "the old and new bodies agree on every case; nothing was compared"


# ------------------------------------------------------------------- IKA-139 --
#
# Every test above starts from a turn-1 position built by hand. On recorded mid-game
# positions (`data/ika73/w12` games 0-9, `scratchpad/fastpath_refused.py`) the fast path
# differed from `_per_completion` in 44 of 444 matrices, 1,429 cells, until IKA-121 and
# IKA-119 landed; after them in none (`scratchpad/ika139_patched_vs_scratch.py` compares
# the patched leaves with the port's own, feature by feature). The position here is built
# the way those were: a turn played through the resolver, so it is turn 2, both sides are
# damaged, side 1's slots were renumbered by a switch and one of its bench members has
# been seen and gone back out (seen by species, IKA-117), and side 0 can still mega into a
# leaf while a stone waits among its hidden candidates.


class _SlotScores:
    """Every element of every array with a weight of its own.

    `_Leaf` sums the per-Pokemon arrays, so two bench rows that traded places, or a feature
    that moved up in one row and down in another, pass it. Reduced row by row rather than
    by a matrix product: the fast path and the definition score different batches, and a
    product's summation order may depend on the batch (a `flat @ w` version of this leaf
    differed in the 1e-22 place on 242 cells whose inputs were identical).
    """

    def __init__(self) -> None:
        self._weights: dict[tuple[str, int], np.ndarray] = {}

    def _w(self, name: str, size: int) -> np.ndarray:
        key = (name, size)
        if key not in self._weights:
            self._weights[key] = (
                np.random.default_rng([139, len(name), size]).normal(size=size) * 0.01
            )
        return self._weights[key]

    def from_encoded(self, encoded) -> np.ndarray:  # noqa: ANN001
        n = len(encoded)
        raw = np.zeros(n, dtype=np.float64)
        for name in _ARRAYS:
            flat = getattr(encoded, name).reshape(n, -1).astype(np.float64)
            raw += (flat * self._w(name, flat.shape[1])).sum(axis=1)
        return 1.0 / (1.0 + np.exp(-raw))


def _SlotLeaf(encoder: Encoder):  # noqa: ANN202, N802
    """The slot-by-slot stand-in, served."""
    return leaf_of(_SlotScores(), encoder)


@pytest.fixture(scope="module")
def midgame(setup):  # noqa: ANN001, ANN201
    reg, sheet, _position = setup
    sheet = _with_stone(reg, sheet, "venusaur", "venusaurite")
    root = position_from_sets(
        reg,
        _pick(sheet, "charizard", "garchomp", "sylveon", "venusaur"),
        _pick(sheet, "incineroar", "garchomp", "toxapex", "sylveon"),
    )
    legal = [{a.to_choice(): a for a in side_actions(reg, root, s)} for s in (0, 1)]
    # Heat Wave and Earthquake into Incineroar going out for Toxapex.
    chosen = [legal[0]["move 1, move 1"], legal[1]["switch 3, move 1"]]
    turn = resolve_turn(reg, root, chosen, budget=ChanceConfig.matrix())
    position = max(turn.branches, key=lambda branch: branch.probability).position

    shown = [
        {to_id(mon.species) for mon in side.pokemon if mon.active_index is not None}
        for side in root.sides
    ]
    seen = []
    for s, side in enumerate(position.sides):
        shown[s] |= {to_id(m.species) for m in side.pokemon if m.active_index is not None}
        seen.append(frozenset(m.slot for m in side.pokemon if to_id(m.species) in shown[s]))
    ours, theirs = _menus(reg, position, 10)
    if not any(action.declares_mega for action in ours):
        ours = [*ours, next(a for a in side_actions(reg, position, 0) if a.declares_mega)]

    # What makes it a mid-game position, asserted so that a change to the resolver or the
    # roster cannot quietly turn this back into turn 1.
    assert position.turn == 2
    back = position.sides[1].pokemon
    assert to_id(back[0].species) == "toxapex" and back[0].slot == 0, "no renumbering"
    out = next(m for m in back if to_id(m.species) == "incineroar")
    assert out.active_index is None and out.hp == out.maxhp and out.slot in seen[1], (
        "the switched-out Incineroar should be seen only by tracking, not by the position"
    )
    assert any(m.hp < m.maxhp for m in position.sides[0].pokemon)
    assert any(m.hp < m.maxhp for m in position.sides[1].pokemon)
    assert not position.sides[0].mega_used
    spreads = {s: completions(reg, position, s, sheet, seen=seen[s]) for s in (0, 1)}
    assert spreads[0][0].slots == (2, 3) and len(spreads[1][0].slots) == 1
    return reg, position, ours, theirs, spreads, sheet, seen


def _node_mismatches(reg, position, ours, theirs, spreads, leaf):  # noqa: ANN001, ANN202
    budget = ChanceConfig.matrix()
    node = belief_payoffs(reg, position, ours, theirs, leaf, budget=budget, spreads=spreads)
    assert node.shared > 0, "the fast path did not run; the comparison would be vacuous"
    wrong: dict[str, int] = {}
    for side, items in spreads.items():
        for index, item in enumerate(items):
            expected, _notes = batched_payoff(
                reg, item.position, ours, theirs, leaf, budget=budget
            )
            off = int((np.abs(node.matrices[1 - side][index] - expected) > 1e-12).sum())
            if off:
                wrong[f"side {side} completion {index} ({'+'.join(item.species)})"] = off
    return wrong


def test_a_midgame_shared_node_equals_a_matrix_per_completion(midgame) -> None:  # noqa: ANN001
    reg, position, ours, theirs, spreads, _sheet, _seen = midgame
    wrong = _node_mismatches(reg, position, ours, theirs, spreads, _SlotLeaf(Encoder(reg)))
    assert not wrong, f"cells further than 1e-12 apart: {wrong}"


def test_a_midgame_patched_leaf_equals_the_ports_own_leaf(midgame) -> None:  # noqa: ANN001
    """The inputs rather than the payoffs: for every shared cell, each patched leaf against
    the port's leaf of the same cell resolved on the completion, every array, exactly."""
    reg, position, ours, theirs, spreads, _sheet, _seen = midgame
    budget = ChanceConfig.matrix()
    port = engine_client.node_for(reg)
    reference = port.fill_encoded(position, ours, theirs, budget)
    hidden = {side: items[0].slots for side, items in spreads.items()}
    dirty = reaches_bench(reg, ours, theirs, hidden)
    for i, j, _root in reference.folded:
        dirty[i, j] = True
    compared = 0
    for side, items in spreads.items():
        for item in items:
            got = _patched(reference.encoded, side, item.slots, item, reg, position)
            own = port.fill_encoded(item.position, ours, theirs, budget)
            theirs_spans = {(i, j): (ix, w) for i, j, ix, w in own.spans}
            for i, j, indices, weights in reference.spans:
                if dirty[i, j] or not weights:
                    continue
                other, other_weights = theirs_spans[(i, j)]
                assert list(other_weights) == list(weights), (i, j)
                for a, b in zip(indices, other, strict=True):
                    compared += 1
                    diff = {
                        name: int(
                            (getattr(got, name)[a] != getattr(own.encoded, name)[b]).sum()
                        )
                        for name in _ARRAYS
                    }
                    diff = {name: n for name, n in diff.items() if n}
                    assert not diff, (
                        f"side {side} {'+'.join(item.species)} cell ({i}, {j}): {diff}"
                    )
    assert compared > 0


# `test_a_cell_the_port_refuses_is_resolved_per_completion` and its `_with_feint` node stood
# here until IKA-212. They held the road IKA-139 fixed -- a cell the port refused, filled in
# Python per completion -- and had skipped since IKA-208 (the port refuses no move a game
# meets) and held nothing since IKA-209, when a refused cell stopped being filled here and
# started raising (`engine.raise_refused`, tests/test_port_only.py). The two tests below used
# the same node only as a node with shared and dirty cells; they take the mid-game node as it
# is now.


def _plain(midgame):  # noqa: ANN001, ANN202
    reg, position, ours, theirs, spreads, _sheet, _seen = midgame
    return reg, position, ours, theirs, spreads


# ------------------------------------------------------------------- IKA-105 --
#
# The node's leaves used to be scored a forward pass per completion for the shared cells,
# and per completion again for the dirty ones -- the port's leaves in one and the cells it
# refused, resolved in Python, in another: 17.74 passes a `move.hidden` decision in
# shipping generation (IKA-98). They are one batch now, and each completion reads its own
# rows back by where its block starts. A block read from the wrong start is a payoff that
# is some other completion's and still looks like a payoff.


class _CountedSlotScores(_SlotScores):
    def __init__(self) -> None:
        super().__init__()
        self.passes = 0

    def from_encoded(self, encoded) -> np.ndarray:  # noqa: ANN001
        self.passes += 1
        return super().from_encoded(encoded)


def test_a_hidden_node_is_scored_in_one_forward_pass(midgame) -> None:  # noqa: ANN001
    """Every completion's shared rows and its dirty cells from the port all go through one
    request to the server, and the node still equals the definition (a matrix per
    completion, `batched_payoff` on the same server)."""
    reg, position, ours, theirs, spreads, _sheet, _seen = midgame
    leaf = leaf_of(_CountedSlotScores(), Encoder(reg))
    node = belief_payoffs(
        reg, position, ours, theirs, leaf, budget=ChanceConfig.matrix(), spreads=spreads
    )
    assert node.shared > 0 and node.redone > 0, "no shared or no dirty cell; nothing batched"
    assert leaf.scores.passes == 1, leaf.scores.passes
    wrong = _node_mismatches(reg, position, ours, theirs, spreads, _SlotLeaf(Encoder(reg)))
    assert not wrong, f"cells further than 1e-12 apart: {wrong}"


def test_the_node_can_differ_from_the_definition(midgame) -> None:  # noqa: ANN001
    """The control that the equality tests can fail: another server's values give other
    matrices, so a comparison between two servers is not vacuous."""
    reg, position, ours, theirs, spreads, _sheet, _seen = midgame
    budget = ChanceConfig.matrix()
    one = belief_payoffs(
        reg, position, ours, theirs, _SlotLeaf(Encoder(reg)), budget=budget, spreads=spreads
    )
    other = belief_payoffs(
        reg, position, ours, theirs, _Leaf(Encoder(reg)), budget=budget, spreads=spreads
    )
    assert not np.array_equal(one.matrices[0][0], other.matrices[0][0])




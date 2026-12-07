"""Phase E-3c: the selection store keyed on the two sheets' contents, not the pool.

What these tests hold:

- **`team_content_hash`** reads what a solve reads: the same for the same sheet under another
  id or pool index, different when any species, ability, item, nature, SP or move (or the
  party order) changes;
- **one entry per unordered pair**: ``(A, B)`` and ``(B, A)`` share one content key and one
  stored solve, the other chair reading it transposed and the same chair bit-identically;
- **a changed pool keeps its unchanged pairs**: adding, reordering or perturbing teams solves
  only the pairs that contain a new or changed sheet, and every reused pair is also written
  to the Rust-shared index store in its own layout (``<lo:03d>-<hi:03d>.json``);
- a content file of another leaf stops the run, and an index file without a content file
  (a Rust worker's) is copied into the content store.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from itertools import combinations_with_replacement

import numpy as np
import pytest

from pokeuraou.damage import register_mega_stones
from pokeuraou.pool import load_pool
from pokeuraou.poolplay import SolvedSelections
from pokeuraou.selection_cache import BookEntry, pair_cache_key, team_content_hash

from .test_poolplay import _stub, _variants, _write_pool

LEAF = "value:stub"


@pytest.fixture(scope="module")
def pool(tmp_path_factory):  # noqa: ANN001, ANN201
    path = _write_pool(tmp_path_factory.mktemp("pool") / "p.json", _variants())
    loaded = load_pool(path)
    register_mega_stones(loaded.reg)
    return loaded


def _renamed(team, new_id):  # noqa: ANN001, ANN202
    out = copy.deepcopy(team)
    out.id = new_id
    out.name = f"renamed {new_id}"
    return out


def _with_member(team, slot, new_id, **changes):  # noqa: ANN001, ANN003, ANN202
    out = _renamed(team, new_id)
    out.sets[slot] = dataclasses.replace(out.sets[slot], **changes)
    return out


def _pairs(n: int) -> list[tuple[int, int]]:
    return list(combinations_with_replacement(range(n), 2))


def _solver(pool, teams, tmp_path, name, *, tag="sha|" + LEAF, content="content"):  # noqa: ANN001, ANN202
    return SolvedSelections(
        pool.reg, teams, _stub, model=LEAF, store=tmp_path / name, tag=tag,
        content_store=None if content is None else tmp_path / content, leaf_tag=LEAF,
    )


# ------------------------------------------------------------------------ the hash


def test_the_hash_is_the_sheet_not_its_id_or_index(pool) -> None:  # noqa: ANN001
    a = pool.teams[0]
    h = team_content_hash(a)
    assert len(h) == 16 and int(h, 16) >= 0
    assert team_content_hash(a) == h
    assert team_content_hash(_renamed(a, "elsewhere")) == h
    # Zeros in SP are not a different sheet.
    spelled = copy.deepcopy(a)
    spelled.sets[0] = dataclasses.replace(
        spelled.sets[0], sp={k: v for k, v in spelled.sets[0].sp.items() if v != 0}
    )
    assert team_content_hash(spelled) == h
    # Three different sheets of the pool, three hashes; the rotated one differs by order only.
    assert len({team_content_hash(t) for t in pool.teams}) == 3


@pytest.mark.parametrize(
    "change",
    [
        {"species": "pikachu"},
        {"ability": "static"},
        {"item": "leftovers"},
        {"nature": "Quirky"},
        {"sp": {"hp": 1}},
        {"moves": ["protect", "tackle", "growl", "leer"]},
    ],
    ids=lambda c: next(iter(c)),
)
def test_any_field_of_any_member_changes_the_hash(pool, change) -> None:  # noqa: ANN001
    a = pool.teams[0]
    for slot in (0, 5):
        assert team_content_hash(_with_member(a, slot, a.id, **change)) != team_content_hash(a)


def test_the_pair_key_is_unordered_and_says_which_chair(pool) -> None:  # noqa: ANN001
    a, b = pool.teams[0], pool.teams[2]
    ab, ab_t = pair_cache_key(a, b, LEAF)
    ba, ba_t = pair_cache_key(b, a, LEAF)
    assert ab == ba and ab_t != ba_t
    lo, hi = sorted((team_content_hash(a), team_content_hash(b)))
    assert ab == f"{lo}-{hi}"
    assert ab_t == (team_content_hash(a) > team_content_hash(b))
    mirror, flag = pair_cache_key(a, _renamed(a, "x"), LEAF)
    assert mirror == f"{team_content_hash(a)}-{team_content_hash(a)}" and flag is False
    with pytest.raises(ValueError, match="leaf_tag"):
        pair_cache_key(a, b, "")


# ------------------------------------------------------------------- one stored solve


def test_both_seatings_share_one_stored_solve(pool, tmp_path) -> None:  # noqa: ANN001
    first = _solver(pool, pool.teams, tmp_path, "s1")
    ab = first.entry(0, 2)
    assert first.solves == 1
    assert len(list((tmp_path / "content").glob("*.json"))) == 1

    # A pool holding the same two sheets the other way round, under other ids.
    flipped = [_renamed(pool.teams[2], "B"), _renamed(pool.teams[0], "A")]
    second = _solver(pool, flipped, tmp_path, "s2")
    ba = second.entry(0, 1)
    assert second.solves == 0 and second.content_loaded == 1
    assert np.array_equal(ba.our_strategy, ab.their_strategies[0])
    assert np.array_equal(ba.their_strategies[0], ab.our_strategy)
    assert ba.value == 1.0 - ab.value
    assert ba.key == "B|A" and ba.player == "renamed A"
    # The same chair again (other ids, other index store) reads the solve bit for bit.
    same = [_renamed(pool.teams[0], "A"), _renamed(pool.teams[2], "B")]
    third = _solver(pool, same, tmp_path, "s3")
    again = third.entry(0, 1)
    assert third.solves == 0
    assert json.dumps({**again.to_json(), "key": "", "player": ""}) == json.dumps(
        {**ab.to_json(), "key": "", "player": ""}
    )
    assert len(list((tmp_path / "content").glob("*.json"))) == 1


def test_a_changed_pool_solves_only_the_pairs_of_changed_sheets(pool, tmp_path) -> None:  # noqa: ANN001
    old = _solver(pool, pool.teams, tmp_path, "old", tag="sha-old|" + LEAF)
    for lo, hi in _pairs(3):
        old.canonical(lo, hi)
    assert old.solves == 6
    by_content = {
        (team_content_hash(pool.teams[lo]), team_content_hash(pool.teams[hi])): old.canonical(lo, hi)
        for lo, hi in _pairs(3)
    }

    # Reordered, renamed, one sheet perturbed (an item) and one sheet added (a move).
    t0, t1, t2 = pool.teams
    perturbed = _with_member(t2, 1, "t2-new", item="leftovers")
    added = _with_member(t0, 3, "t3", moves=[*t0.sets[3].moves[:3], "protect"])  # Detect -> Protect
    new_teams = [_renamed(t1, "n0"), perturbed, _renamed(t0, "n2"), added]
    new = _solver(pool, new_teams, tmp_path, "new", tag="sha-new|" + LEAF)
    for lo, hi in _pairs(4):
        new.canonical(lo, hi)
    changed = {1, 3}
    expected_solves = sum(1 for lo, hi in _pairs(4) if {lo, hi} & changed)
    assert new.solves == expected_solves == 7
    assert new.content_loaded == 3  # (n0,n0), (n0,n2), (n2,n2): every unchanged pair
    assert new.solved_pairs == {(lo, hi) for lo, hi in _pairs(4) if {lo, hi} & changed}

    for lo, hi in _pairs(4):
        if {lo, hi} & changed:
            continue
        hr, hc = team_content_hash(new_teams[lo]), team_content_hash(new_teams[hi])
        got = new.canonical(lo, hi)
        if (hr, hc) in by_content:
            assert got.value == by_content[(hr, hc)].value
            assert np.array_equal(got.our_strategy, by_content[(hr, hc)].our_strategy)
        else:
            want = by_content[(hc, hr)]
            assert got.value == 1.0 - want.value
            assert np.array_equal(got.our_strategy, want.their_strategies[0])
        # Written to the Rust-shared index store in its own layout and tag.
        data = json.loads((tmp_path / "new" / f"{lo:03d}-{hi:03d}.json").read_bytes())
        assert data["tag"] == "sha-new|" + LEAF
        assert data["pair"] == [lo, hi]
        assert data["teams"] == [new_teams[lo].id, new_teams[hi].id]
        assert BookEntry.from_json(data["entry"]).value == got.value


def test_seeding_fills_a_new_pools_index_store_before_any_worker_runs(pool, tmp_path) -> None:  # noqa: ANN001
    first = _solver(pool, pool.teams, tmp_path, "first")
    for lo, hi in _pairs(3):
        first.canonical(lo, hi)
    reordered = [_renamed(pool.teams[i], f"r{i}") for i in (2, 0, 1)]
    seeding = _solver(pool, reordered, tmp_path, "seeded", tag="sha-r|" + LEAF)
    assert seeding.seed_index_from_content(_pairs(3)) == 6
    assert seeding.solves == 0
    assert sorted(p.name for p in (tmp_path / "seeded").glob("*.json")) == [
        f"{lo:03d}-{hi:03d}.json" for lo, hi in _pairs(3)
    ]
    assert seeding.seed_index_from_content(_pairs(3)) == 0  # already there
    # A plain index-store reader (no content store), as the Rust worker is, solves nothing.
    reader = _solver(pool, reordered, tmp_path, "seeded", tag="sha-r|" + LEAF, content=None)
    for lo, hi in _pairs(3):
        reader.canonical(lo, hi)
    assert reader.solves == 0 and reader.loaded == 6


def test_an_index_file_without_a_content_file_is_copied_into_it(pool, tmp_path) -> None:  # noqa: ANN001
    plain = _solver(pool, pool.teams, tmp_path, "store", content=None)
    plain.entry(0, 1)
    assert not (tmp_path / "content").exists()
    with_content = _solver(pool, pool.teams, tmp_path, "store")
    entry = with_content.entry(0, 1)
    assert with_content.solves == 0 and with_content.loaded == 1
    key, _ = pair_cache_key(pool.teams[0], pool.teams[1], LEAF)
    stored = json.loads((tmp_path / "content" / f"{key}.json").read_bytes())
    assert stored["rowHash"] == team_content_hash(pool.teams[0])
    assert BookEntry.from_json(stored["entry"]).value == entry.value


def test_a_content_file_of_another_leaf_stops_the_run(pool, tmp_path) -> None:  # noqa: ANN001
    _solver(pool, pool.teams, tmp_path, "a").entry(0, 1)
    other = SolvedSelections(
        pool.reg, pool.teams, _stub, store=tmp_path / "b", tag="sha|value:other",
        content_store=tmp_path / "content", leaf_tag="value:other",
    )
    with pytest.raises(ValueError, match="another leaf"):
        other.entry(1, 0)
    with pytest.raises(ValueError, match="leaf_tag"):
        SolvedSelections(pool.reg, pool.teams, _stub, content_store=tmp_path / "c")
    with pytest.raises(ValueError, match="disagrees with tag"):
        SolvedSelections(
            pool.reg, pool.teams, _stub, store=tmp_path / "d", tag="sha|value:a",
            content_store=tmp_path / "content", leaf_tag="value:b",
        )


def test_corrupt_row_hash_is_refused(pool, tmp_path) -> None:  # noqa: ANN001
    _solver(pool, pool.teams, tmp_path, "a").entry(0, 1)
    key, _ = pair_cache_key(pool.teams[0], pool.teams[1], LEAF)
    path = tmp_path / "content" / f"{key}.json"
    data = json.loads(path.read_bytes())
    data["rowHash"] = "deadbeefdeadbeef"
    path.write_bytes(json.dumps(data).encode("utf-8"))
    reader = _solver(pool, pool.teams, tmp_path, "b")
    with pytest.raises(ValueError, match="rowHash"):
        reader.entry(0, 1)


def test_mirror_read_from_duplicate_sheet_stays_symmetric(pool, tmp_path) -> None:  # noqa: ANN001
    dup = [pool.teams[0], _renamed(pool.teams[0], "copy")]
    first = _solver(pool, dup, tmp_path, "dup")
    # Distinct indices (0, 1) with identical sheets write the content file h-h.
    first.canonical(0, 1)
    # Tamper with column strategy to simulate an asymmetric equilibrium between duplicate entries.
    key, _ = pair_cache_key(dup[0], dup[1], LEAF)
    cpath = tmp_path / "content" / f"{key}.json"
    data = json.loads(cpath.read_bytes())
    data["entry"]["theirStrategies"] = [[0.0] * len(data["entry"]["ourStrategy"])]
    data["entry"]["theirStrategies"][0][-1] = 1.0
    cpath.write_bytes(json.dumps(data).encode("utf-8"))
    mirror = _solver(pool, [pool.teams[0]], tmp_path, "mirror")
    got = mirror.canonical(0, 0)
    assert mirror.solves == 0 and mirror.content_loaded == 1
    assert np.array_equal(got.their_strategies[0], got.our_strategy)
    assert np.array_equal(got.their_ev_loss[0], got.our_ev_loss)


def test_backfill_content_from_index_copies_rust_style_files(pool, tmp_path) -> None:  # noqa: ANN001
    plain = _solver(pool, pool.teams, tmp_path, "rust_store", content=None)
    for lo, hi in _pairs(3):
        plain.canonical(lo, hi)
    assert not (tmp_path / "content").exists()
    backfiller = _solver(pool, pool.teams, tmp_path, "rust_store")
    assert backfiller.backfill_content_from_index(_pairs(3)) == 6
    assert backfiller.backfill_content_from_index(_pairs(3)) == 0
    assert len(list((tmp_path / "content").glob("*.json"))) == 6


# ------------------------------------------------------------------- chair names


def test_row_and_col_name_the_two_chairs(pool) -> None:  # noqa: ANN001
    entry = SolvedSelections(pool.reg, pool.teams, _stub).entry(0, 2)
    assert entry.row_selections is entry.selections
    assert entry.col_selections is entry.selections
    assert entry.row_strategy is entry.our_strategy
    assert entry.col_strategy is entry.their_strategies[0]
    two = dataclasses.replace(entry, their_strategies=entry.their_strategies * 2)
    with pytest.raises(ValueError, match="spread classes"):
        _ = two.col_strategy

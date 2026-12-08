"""The held-out games stay put as a pool grows, and a held-out team is never trained on.

Two ways an offline number stopped being comparable between generations:

- the split shuffled the ids present, so appending a generation moved old games between
  training and validation (`rng.permutation` for the value, `rng.choice` for the policy and
  Q, which did not even agree with each other);
- a split by game leaves every team on both sides, so the number says nothing about a team
  the net has not seen.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch", reason="the dataset needs the optional learn group")

from pokeuraou.encode import Encoder  # noqa: E402
from pokeuraou.value import (  # noqa: E402
    holdout_game_mask,
    load_holdout_pool,
    sheet_species_table,
    split_by_team_pool,
    split_views_by_game,
    stable_hash_holdout,
    team_pool_hits,
    team_pool_split,
)

from .test_concat_datasets import shard  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _held(dataset, holdout: float, seed: int, method: str = "hash") -> set[int]:
    _train, val = dataset.split_by_game(holdout, seed, method=method)
    return set(dataset.game[val].tolist())


def test_appending_games_moves_no_earlier_game() -> None:
    small = shard(3000, games=1000, foe_names=("x",), outcome=1.0)
    large = shard(6000, games=2000, foe_names=("x",), outcome=1.0)
    for seed in (0, 1, 7):
        before = _held(small, 0.15, seed)
        after = _held(large, 0.15, seed)
        assert before == {g for g in after if g < 1000}
        assert 100 < len(before) < 200 and 230 < len(after) < 370
    # The control: the old split does move them.
    old = _held(small, 0.15, 0, "permutation")
    assert old != {g for g in _held(large, 0.15, 0, "permutation") if g < 1000}


def test_the_split_is_pinned() -> None:
    """The assignment is part of every later comparison, so it may not drift."""
    held = np.flatnonzero(stable_hash_holdout(np.arange(100), 0.15, 0)).tolist()
    assert held == PINNED
    assert held != np.flatnonzero(stable_hash_holdout(np.arange(100), 0.15, 1)).tolist()


PINNED = [1, 4, 18, 25, 27, 43, 47, 54, 58, 70, 73, 75, 84, 86, 95]


def test_permutation_is_the_old_split() -> None:
    dataset = shard(120, games=24, foe_names=("x",), outcome=1.0)
    games = np.arange(24, dtype=np.int32)
    np.random.default_rng(5).shuffle(games)
    assert _held(dataset, 0.25, 5, "permutation") == set(games[int(24 * 0.75) :].tolist())
    ids = np.repeat(np.arange(24), 3)
    chosen = np.random.default_rng(5).choice(np.arange(24), size=6, replace=False)
    _train, held = split_views_by_game(ids, 0.25, 5, method="permutation")
    assert set(ids[held].tolist()) == set(chosen.tolist())
    with pytest.raises(ValueError, match="split method"):
        dataset.split_by_game(0.25, 5, method="random")


@pytest.mark.parametrize("seed", range(20))
def test_a_tiny_pool_has_both_sides(seed: int) -> None:
    dataset = shard(12, games=4, foe_names=("x",), outcome=1.0)
    for holdout in (0.25, 0.001, 0.999):
        train, val = dataset.split_by_game(holdout, seed)
        assert len(train) and len(val) and len(train) + len(val) == 12
    # Asking for nothing or everything is not overridden.
    assert len(dataset.split_by_game(0.0, seed)[1]) == 0
    assert len(dataset.split_by_game(1.0, seed)[0]) == 0


def _tool(name: str):
    spec = importlib.util.spec_from_file_location(f"{name}_holdout", ROOT / "tools" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_value_policy_and_q_hold_out_the_same_games() -> None:
    value = shard(1200, games=400, foe_names=("x",), outcome=1.0)
    held = _held(value, 0.15, 3)
    # The views cover only some of the games (full searches), a few each, in any order.
    ids = np.random.default_rng(0).permutation(np.repeat(np.arange(0, 400, 3), 2))
    for module, name in ((_tool("train_vpq"), "PolicyData"), (_tool("q_train"), "Views")):
        views = object.__new__(getattr(module, name))
        views.meta = {"game": ids}
        train, val = views.split(0.15, 3)
        assert set(ids[val].tolist()) == held & set(ids.tolist())
        assert not set(ids[train].tolist()) & held
    assert np.array_equal(holdout_game_mask(value.game, 0.15, 3), np.isin(value.game, list(held)))


# ---------------------------------------------------------------------------
# team-disjoint

SIX_A = ["Venusaur", "Charizard", "Blastoise", "Pikachu", "Gengar", "Garchomp"]
SIX_B = ["Dragonite", "Tyranitar", "Gyarados", "Snorlax", "Scizor", "Metagross"]
SIX_C = ["Aggron", "Absol", "Gardevoir", "Sableye", "Mawile", "Manectric"]


@pytest.fixture(scope="module")
def encoder(reg):
    return Encoder(reg)


def _team(names: list[str]) -> list[dict]:
    return [{"species": n} for n in names]


def _species(encoder, sides: list[tuple[list[str], list[str]]]) -> np.ndarray:
    vocab = encoder.vocab.species
    return np.array(
        [[[vocab[n.lower()] for n in side] for side in pair] for pair in sides], dtype=np.int16
    )


def test_battle_formes_read_as_the_team_sheet(encoder) -> None:
    table, vocab = sheet_species_table(encoder), encoder.vocab.species
    for forme, base in (("venusaurmega", "venusaur"), ("aegislashblade", "aegislash")):
        assert table[vocab[forme]] == vocab[base]
    for own in ("rotomwash", "ninetalesalola", "venusaur"):
        assert table[vocab[own]] == vocab[own]


def _games(encoder):
    a, b, c = SIX_A, SIX_B, SIX_C
    # game 0: A against C, with a mega in the second row; 1: C against B; 2: C against C;
    # 3: A against B; 4: C against a side with three of A's species and one outside.
    rows = [
        (0, (a[:4], c[:4])),
        (0, (["VenusaurMega", *a[1:4]], c[:4])),
        (1, (c[:4], b[2:])),
        (2, (c[2:], c[:4])),
        (3, (a[2:], b[:4])),
        (4, (c[:4], [*a[:3], b[0]])),
    ]
    return np.array([g for g, _ in rows]), _species(encoder, [s for _, s in rows])


def test_a_held_out_team_is_never_trained_on(encoder) -> None:
    game, species = _games(encoder)
    pool = [_team(SIX_A), _team(SIX_B)]
    hits = team_pool_hits(species, pool, encoder)
    assert hits.tolist() == [
        [True, False], [True, False], [False, True], [False, False], [True, True], [False, False]
    ]
    any_ = team_pool_split(game, species, pool, encoder, mode="any")
    assert set(game[any_.val]) == {0, 1, 3} and set(game[any_.train]) == {2, 4}
    assert any_.dropped_games == 0
    both = team_pool_split(game, species, pool, encoder, mode="both")
    assert set(game[both.val]) == {3} and set(game[both.train]) == {2, 4}
    assert (both.dropped_games, both.dropped_rows) == (2, 3)
    for split in (any_, both):
        assert not team_pool_hits(species[split.train], pool, encoder).any()
        assert not set(game[split.train]) & set(game[split.val])
    # One matching row holds the whole game out, whatever its other rows read as.
    mixed = _species(encoder, [(SIX_C[:4], SIX_C[2:]), (SIX_A[:4], SIX_C[:4])])
    assert len(team_pool_split(np.array([9, 9]), mixed, pool, encoder).val) == 2
    with pytest.raises(ValueError, match="mode"):
        team_pool_split(game, species, pool, encoder, mode="either")
    with pytest.raises(ValueError, match="nosuchmon"):
        team_pool_hits(species, [_team(["nosuchmon"])], encoder)


def test_a_transformed_ditto_still_reads_as_its_team(encoder) -> None:
    ditto = [{"species": n} for n in SIX_A[:5]] + [{"species": "Ditto", "ability": "imposter"}]
    foe = SIX_C[:4]
    # Ditto turned into the opposing Aggron; then a side with a stranger the foe lacks.
    species = _species(encoder, [([*SIX_A[:3], foe[0]], foe), ([*SIX_A[:3], SIX_B[0]], foe)])
    assert team_pool_hits(species, [ditto], encoder).tolist() == [[True, False], [False, False]]
    # The control: without Imposter the copied species is just a stranger.
    assert not team_pool_hits(species, [_team([*SIX_A[:5], "Ditto"])], encoder).any()


def test_the_dataset_helper_and_the_pool_file(encoder, tmp_path) -> None:
    game, species = _games(encoder)
    dataset = shard(len(game), games=1, foe_names=("x",), outcome=1.0)
    dataset.game = game
    dataset.encoded.species = species
    path = tmp_path / "held.json"
    data = {"id": "held", "teams": [{"id": "a", "team": _team(SIX_A)}]}
    path.write_bytes(json.dumps(data).encode())
    teams, info = load_holdout_pool(path)
    assert (info["id"], info["teams"]) == ("held", 1)
    train, val = split_by_team_pool(dataset, teams, encoder)
    assert set(game[val]) == {0, 3} and set(game[train]) == {1, 2, 4}


# ---------------------------------------------------------------------------
# the tool


def test_train_vpq_holds_out_a_pool(reg, tmp_path) -> None:
    from pokeuraou import vpq
    from pokeuraou.damage import register_mega_stones
    from pokeuraou.teams import load_roster
    from pokeuraou.value import load_dataset, save_dataset

    from .test_vpq import _dataset, _shard

    register_mega_stones(reg)
    encoder = Encoder(reg)
    tool = _tool("train_vpq")
    shards = _shard(reg, encoder, tmp_path / "shards")
    data = _dataset(reg, encoder, tmp_path / "data.npz")
    # Both fixtures play one roster against itself; give the odd games other species, so
    # the pool holding that roster out leaves them to train on.
    others = [encoder.vocab.species[n.lower()] for n in SIX_C[:4]]
    dataset = load_dataset(data, packed=False)
    species = np.array(dataset.encoded.species)
    species[dataset.game % 2 == 1] = others
    dataset.encoded.species = species
    save_dataset(data, dataset, {})
    with np.load(shards / "shard-000000.npz") as z:
        arrays = {k: z[k].copy() for k in z.files}
    arrays["enc_species"][arrays["game"] % 2 == 1] = others
    np.savez(shards / "shard-000000.npz", **arrays)

    roster = load_roster("rizabanadohido")
    pool = tmp_path / "held.json"
    team = [{"species": s.species} for s in roster.sets]
    pool.write_bytes(json.dumps({"id": "held", "teams": [{"team": team}]}).encode())
    common = [
        "--shards", str(shards), "--data", str(data), "--epochs", "1", "--batch", "4",
        "--policy-batch", "2", "--device", "cpu", "--holdout-pool", str(pool),
    ]
    out = tmp_path / "vpq.pt"
    tool.main([*common, "--out", str(out)])
    held = vpq.load_vpq(out).meta["holdout"]
    assert held["pool"]["id"] == "held"
    assert (held["value"]["heldGames"], held["value"]["trainGames"]) == (4, 4)
    assert (held["value"]["heldRows"], held["value"]["trainRows"]) == (12, 12)
    assert (held["policy"]["heldRows"], held["policy"]["trainRows"]) == (4, 4)
    # A pool that leaves nothing on one side stops the run.
    team = [{"species": n} for n in SIX_B]
    pool.write_bytes(json.dumps({"id": "none", "teams": [{"team": team}]}).encode())
    with pytest.raises(SystemExit, match="held-out"):
        tool.main([*common, "--out", str(tmp_path / "x.pt")])

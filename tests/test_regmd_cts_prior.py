"""Reg M-D CTS prior: the field per regulation, a smoothed set prior, rule-guaranteed reads.

Every fixture here is synthetic (no ``data/``): Limitless rows and Reportworm dumps in the
APIs' own shapes, written to ``tmp_path``. They exercise the rules, not real teams.

- **the field is the regulation's own.** M-D reads the cached Limitless sheets of the events
  its pool lists (a title-only fallback without one), M-C its Reportworm file, and a compact
  ``<format_id>-field.json.gz`` overrides either; M-D never gets M-B's ladder usage or M-C's
  learned-id list.
- **no set is impossible.** A six sharing 5 of 6 with a dominant team still leaves every other
  field set and a marginal set positive probability; a set nobody played, once seen, is read.
- **only the rules exclude.** A status move rules out Assault Vest; two moves in one stay rule
  out the Choice items, and a switch, a faint or an item change restarts the count.
- **worlds branch over the live variants.** One uncertain species with four live sets gives
  four worlds whose weights sum to 1.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from pokeuraou import cts_belief, priors, rankedentry
from pokeuraou.priors import SampledSet
from pokeuraou.rankedentry import (
    REG_MC,
    REG_MD,
    FieldPrior,
    Observation,
    Smoothing,
    spread_label,
)
from pokeuraou.regulation import load_regulation, regulation_dir, to_id
from pokeuraou.standings import (
    Standings,
    TeamMember,
    TournamentTeam,
    classify_limitless_title,
    load_limitless_standings,
)
from pokeuraou.teams import Roster


@pytest.fixture(scope="module")
def md():  # noqa: ANN201
    if not (regulation_dir() / f"{REG_MD}.json").exists():
        pytest.skip("Reg M-D regulation dump missing")
    return load_regulation(REG_MD)


# ------------------------------------------------------------------------------ fixtures

#: Six distinct-base M-D species with legal-looking sheets (moves exist in the dump).
SIX = [
    (
        "Heatran",
        "Assault Vest",
        "Flash Fire",
        ["Heat Wave", "Earth Power", "Flash Cannon", "Eruption"],
        "Modest",
    ),
    (
        "Rillaboom",
        "Miracle Seed",
        "Grassy Surge",
        ["Fake Out", "Grassy Glide", "Wood Hammer", "Protect"],
        "Adamant",
    ),
    (
        "Incineroar",
        "Sitrus Berry",
        "Intimidate",
        ["Fake Out", "Flare Blitz", "Knock Off", "Parting Shot"],
        "Careful",
    ),
    ("Tatsugiri", "Focus Sash", "Commander", ["Draco Meteor", "Muddy Water", "Icy Wind", "Protect"], "Timid"),
    ("Dondozo", "Leftovers", "Unaware", ["Wave Crash", "Order Up", "Earthquake", "Protect"], "Adamant"),
    ("Whimsicott", "Mental Herb", "Prankster", ["Moonblast", "Tailwind", "Encore", "Protect"], "Timid"),
]


def _row(name: str, item: str, ability: str, attacks: list[str], nature: str) -> dict[str, Any]:
    return {
        "id": to_id(name),
        "name": name,
        "item": item,
        "ability": ability,
        "attacks": attacks,
        "nature": nature,
        "tera": None,
    }


def _write(path: Path, data: Any) -> None:  # noqa: ANN401
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(data) + "\n").encode("utf-8"))


def _limitless_cache(root: Path) -> Path:
    """Two cached events: ``ev-md`` (title says M-D, two valid sheets and one broken) and
    ``ev-mc`` (title says M-C, one sheet)."""
    cache = root / "standings" / "limitless-regmd"
    deck = [_row(*m) for m in SIX]
    alt = [_row(*m) for m in SIX]
    alt[0] = _row(
        "Heatran", "Life Orb", "Flash Fire", ["Heat Wave", "Earth Power", "Protect", "Eruption"], "Modest"
    )
    broken = [_row(*m) for m in SIX[:5]]
    _write(
        cache / "ev-md.details.json",
        {
            "id": "ev-md",
            "name": "Weekly Reg M-D #1",
            "date": "2026-12-03T18:00:00.000Z",
            "format": "CUSTOM",
            "phases": [{"phase": 2, "type": "SINGLE_BRACKET", "rounds": 1}],
        },
    )
    _write(
        cache / "ev-md.standings.json",
        [
            {"name": "A", "player": "a", "placing": 1, "record": {"wins": 5, "losses": 0}, "decklist": deck},
            {"name": "B", "player": "b", "placing": 3, "record": {"wins": 3, "losses": 2}, "decklist": alt},
            {
                "name": "C",
                "player": "c",
                "placing": 4,
                "record": {"wins": 1, "losses": 4},
                "decklist": broken,
            },
        ],
    )
    _write(
        cache / "ev-mc.details.json",
        {"id": "ev-mc", "name": "Weekly Reg M-C #9", "date": "2026-12-03T18:00:00.000Z", "format": "M-C"},
    )
    _write(
        cache / "ev-mc.standings.json",
        [
            {"name": "D", "player": "d", "placing": 1, "record": {"wins": 4, "losses": 1}, "decklist": deck},
        ],
    )
    return cache


def _pool_file(
    root: Path, name: str, regulation: str, team: list[dict[str, Any]], tournaments: list[str] | None = None
) -> None:
    data: dict[str, Any] = {"id": name, "regulation": regulation, "teams": [{"id": "t0", "team": team}]}
    if tournaments is not None:
        data["source"] = {"tournaments": [{"id": t} for t in tournaments]}
    _write(root / "pool" / f"{name}.json", data)


# ------------------------------------------------------------------------------ the field per regulation


def test_md_reads_the_limitless_events_its_pool_lists(md, tmp_path) -> None:  # noqa: ANN001
    _limitless_cache(tmp_path)
    # The pool lists only the M-C-titled event: the pool's verdict wins over the title.
    _pool_file(tmp_path, "regmd-limitless", REG_MD, [], tournaments=["ev-mc"])
    prior = FieldPrior.load(md, data_dir=tmp_path)
    assert prior.event_file == "limitless-regmd"
    assert len(prior.standings.teams) == 1 and prior.standings.teams[0].player == "ev-mc:d"
    # Without a pool listing, only an event whose title names M-D is read.
    (tmp_path / "pool" / "regmd-limitless.json").unlink()
    prior = FieldPrior.load(md, data_dir=tmp_path)
    assert {t.player for t in prior.standings.teams} == {"ev-md:a", "ev-md:b"}
    assert any(r.startswith("size") for r in prior.standings.rejected.values())
    heatran = prior.belief("heatran").candidates()
    assert {c.item for c in heatran} == {"assaultvest", "lifeorb"}
    winner = next(t for t in prior.standings.teams if t.player == "ev-md:a")
    assert winner.made_cut and winner.wins == 5
    assert classify_limitless_title({"name": "Reg MD Cup", "date": "2026-12-03"}, "2026-12-02")[0] == "md"


def test_limitless_loader_reads_named_events_and_refuses_an_empty_field(md, tmp_path) -> None:  # noqa: ANN001
    cache = _limitless_cache(tmp_path)
    both = load_limitless_standings(cache, md, tournament_ids=["ev-md", "ev-mc", "ev-gone"])
    assert len(both.teams) == 3 and "ev-gone:*" in both.rejected
    with pytest.raises(FileNotFoundError):
        FieldPrior.load(md, data_dir=tmp_path / "nothing")


def test_a_compact_field_file_and_mc_reportworm_dump_are_read(md, reg, tmp_path) -> None:  # noqa: ANN001
    def dump(path: Path, regulation_species: list[tuple[str, str, str, list[str], str]]) -> None:
        team = [
            {
                "code": to_id(n),
                "name": n,
                "itemcode": to_id(i),
                "ability": a,
                "moves": [{"name": m} for m in mv],
                "nature": nat,
            }
            for n, i, a, mv, nat in regulation_species
        ]
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8", newline="\n") as handle:
            json.dump(
                {
                    "event": {"name": "Synthetic Regional", "format": "M"},
                    "standings": {"p1": {"name": "P1", "place": 1, "team": team, "record": {"w": 7, "l": 1}}},
                },
                handle,
            )

    dump(tmp_path / "standings" / f"{REG_MD}-field.json.gz", SIX)
    prior = FieldPrior.load(md, data_dir=tmp_path)
    assert prior.event_file == f"{REG_MD}-field.json.gz" and prior.standings.event == "Synthetic Regional"
    mc_six = [m for m in SIX if to_id(m[0]) in reg.species and reg.species[to_id(m[0])].team_legal]
    if len(mc_six) == 6:
        dump(tmp_path / "standings" / rankedentry.FIELD_SOURCES[REG_MC][1], mc_six)
        assert FieldPrior.load(reg, data_dir=tmp_path).standings.event == "Synthetic Regional"


def test_spreads_come_from_the_regulation_pools_and_skip_imputed_ones(md, tmp_path) -> None:  # noqa: ANN001
    _limitless_cache(tmp_path)
    pasted = {"species": "Heatran", "nature": "Modest", "sp": {"hp": 32, "spa": 32, "spe": 2}}
    imputed = {
        "species": "Heatran",
        "nature": "Modest",
        "sp": {"spa": 32, "spe": 32, "hp": 2},
        "spSource": "neutral",
    }
    _pool_file(tmp_path, "regmd-limitless", REG_MD, [pasted, imputed], tournaments=["ev-md"])
    prior = FieldPrior.load(md, data_dir=tmp_path)
    assert prior.spreads["heatran"] == [("Modest", (32, 0, 0, 32, 0, 2))]
    assert "regmd-limitless" in (prior.pool_id or "")


def test_md_never_reads_mb_usage(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "gen9championsvgc2026regmb-1760.json.gz").write_bytes(b"")
    monkeypatch.setattr(priors, "priors_dir", lambda: tmp_path)
    assert priors.find_cached_chaos(REG_MD) is None
    # M-C's named fallback is kept, and can be turned off.
    assert priors.find_cached_chaos(REG_MC).name.startswith("gen9championsvgc2026regmb")
    assert priors.find_cached_chaos(REG_MC, fallback=False) is None
    (raw / f"{REG_MD}-1760.json.gz").write_bytes(b"")
    assert priors.find_cached_chaos(REG_MD).name.startswith(REG_MD)


def test_md_learned_ids_have_their_own_cache(tmp_path) -> None:  # noqa: ANN001
    mc_cache = tmp_path / rankedentry.LEARNED_CACHE
    mc_cache.parent.mkdir(parents=True)
    mc_cache.write_bytes(json.dumps({"species": ["a"], "moves": [], "items": [], "abilities": []}).encode())
    assert rankedentry.learned_cache(REG_MD) != rankedentry.LEARNED_CACHE
    # M-D does not read M-C's list: with no M-D cache it tries its own sources.
    with pytest.raises(FileNotFoundError):
        rankedentry.load_learned_ids(tmp_path, format_id=REG_MD)
    md_cache = tmp_path / rankedentry.learned_cache(REG_MD)
    md_cache.write_bytes(json.dumps({"species": ["b"], "moves": [], "items": [], "abilities": []}).encode())
    assert rankedentry.load_learned_ids(tmp_path, format_id=REG_MD).species == frozenset({"b"})
    assert rankedentry.load_learned_ids(tmp_path).species == frozenset({"a"})


# ------------------------------------------------------------------------------ the smoothed prior


def _member(
    md,
    species: str,
    item: str | None,
    moves: list[str],
    nature: str = "Modest",  # noqa: ANN001
    ability: str | None = None,
) -> TeamMember:
    return TeamMember(
        species=species,
        ability=ability or to_id(md.species[species].abilities[0]),
        item=item,
        nature=nature,
        moves=tuple(moves),
    )


def _standings(teams: list[list[TeamMember]]) -> Standings:
    return Standings(
        event="Synthetic",
        event_format=REG_MD,
        player_count=len(teams),
        teams=[
            TournamentTeam(
                player=f"p{i}",
                place=i,
                country="",
                wins=0,
                losses=0,
                made_cut=False,
                phase_two=False,
                members=tuple(t),
            )
            for i, t in enumerate(teams)
        ],
    )


def _heatran_standings(md, kinds) -> Standings:  # noqa: ANN001
    return _standings([[_member(md, "heatran", item, moves)] for item, moves in kinds])


def _heatran_belief(md, kinds):  # noqa: ANN001, ANN202
    return FieldPrior(md, _heatran_standings(md, kinds), None).belief("heatran")


HEATRAN_AV = ("assaultvest", ["heatwave", "earthpower", "flashcannon", "eruption"])
HEATRAN_LO = ("lifeorb", ["heatwave", "earthpower", "protect", "eruption"])
HEATRAN_SHUCA = ("shucaberry", ["heatwave", "earthpower", "protect", "willowisp"])
HEATRAN_SCARF = ("choicescarf", ["heatwave", "earthpower", "flashcannon", "eruption"])


@pytest.fixture(scope="module")
def field(md):  # noqa: ANN001, ANN201
    """A dominant six (12 copies, Heatran on Assault Vest) and 10 other teams holding Heatran
    with only the species in common: Life Orb 6, Shuca 4."""
    core = ["rillaboom", "incineroar", "tatsugiri", "dondozo", "whimsicott"]
    others = ["garchomp", "kingambit", "sneasler", "basculegion", "primarina"]
    teams = []
    for _ in range(12):
        teams.append(
            [_member(md, "heatran", *HEATRAN_AV)] + [_member(md, s, None, ["protect"]) for s in core]
        )
    for i in range(10):
        kind = HEATRAN_LO if i < 6 else HEATRAN_SHUCA
        teams.append([_member(md, "heatran", *kind), _member(md, others[i % 5], None, ["protect"])])
    return SimpleNamespace(prior=FieldPrior(md, _standings(teams), None), core=core)


def test_five_of_six_shared_still_leaves_every_set_possible(field) -> None:  # noqa: ANN001
    six = ["heatran", *field.core[:4], "garchomp"]  # 5 of the dominant six
    belief = field.prior.belief("heatran", six)
    # The control: the hard tier keeps only the dominant team's set.
    assert {m.item for m in belief.members} == {"assaultvest"} and belief.overlap == 5
    post = belief.posterior()
    items = post.item_probs()
    assert max(items, key=items.get) == "assaultvest"
    assert items["lifeorb"] > 0.01 and items["shucaberry"] > 0.005
    assert post.marginal_mass >= 0.0 and abs(sum(s.prob for s in post.sets) - 1.0) < 1e-9
    # The closer the six to the dominant team, the more its set leads.
    loose = field.prior.belief("heatran", ["heatran"]).posterior().item_probs()
    assert items["assaultvest"] > loose["assaultvest"]
    assert loose["lifeorb"] > items["lifeorb"]


def test_a_set_nobody_played_is_read_once_seen(field) -> None:  # noqa: ANN001
    belief = field.prior.belief("heatran", ["heatran", *field.core])
    prior_post = belief.posterior()
    assert prior_post.marginal_mass > 0.0  # a marginal set has mass before anything is seen
    seen = belief.observe(Observation(item="choicescarf", moves=frozenset({"heatwave"})))
    assert seen.members == ()  # no field team played it
    post = seen.posterior()
    assert post.field_mass == 0.0 and abs(post.marginal_mass - 1.0) < 1e-9
    top = post.sets[0]
    assert top.source == "marginal" and top.candidate.item == "choicescarf"
    assert "heatwave" in top.candidate.moves and len(top.candidate.moves) == 4
    # A rare move nobody listed is carried into the set too.
    odd = belief.observe(Observation(moves=frozenset({"stealthrock"}))).posterior()
    assert odd.sets and all("stealthrock" in s.candidate.moves for s in odd.sets)


# ------------------------------------------------------------------------------ rule-guaranteed exclusions


def test_a_status_move_rules_out_assault_vest_and_two_moves_the_choice_items(field, md) -> None:  # noqa: ANN001
    belief = field.prior.belief("heatran")
    status = belief.observe(Observation(used_status_move=True))
    assert all(m.item != "assaultvest" for m in status.members) and status.members
    assert "assaultvest" not in status.posterior().item_probs()
    scarf = _heatran_belief(md, [HEATRAN_SCARF, HEATRAN_SCARF, HEATRAN_LO])
    locked = scarf.observe(Observation(distinct_moves_in_stay=2))
    assert {m.item for m in locked.members} == {"lifeorb"}
    assert scarf.observe(Observation(distinct_moves_in_stay=1)).members == scarf.members
    # Klutz suppresses the item: neither rule holds for it.
    klutz = Observation(used_status_move=True, distinct_moves_in_stay=2)
    assert klutz.allows("klutz", "choicescarf") and not klutz.allows("flashfire", "choicescarf")
    assert not Observation(excluded_abilities=frozenset({"flashfire"})).allows("flashfire", None)


def test_when_every_field_set_is_ruled_out_a_set_is_built_from_the_marginals(md) -> None:  # noqa: ANN001
    belief = _heatran_belief(md, [HEATRAN_AV, HEATRAN_AV, HEATRAN_SCARF])
    seen = belief.observe(
        Observation(moves=frozenset({"protect", "heatwave"}), used_status_move=True, distinct_moves_in_stay=2)
    )
    assert seen.members == ()
    post = seen.posterior()
    assert post.sets and abs(sum(s.prob for s in post.sets) - 1.0) < 1e-9
    for one in post.sets:
        assert one.candidate.item not in {"assaultvest", "choicescarf", "choiceband", "choicespecs"}
        assert {"protect", "heatwave"} <= set(one.candidate.moves)
    prior = FieldPrior(md, _heatran_standings(md, [HEATRAN_AV, HEATRAN_AV, HEATRAN_SCARF]), None)
    got = cts_belief.build_species_belief(
        md,
        prior,
        "heatran",
        ["heatran"],
        obs_dict={"moves": ["protect", "heatwave"], "usedStatusMove": True, "distinctMovesInStay": 2},
    )
    assert got.candidates and got.candidates[0].source == "marginal"
    assert got.candidates[0].sampled.item not in {"assaultvest", "choicescarf"}
    assert {"assaultvest", "choicescarf"} <= set(got.excluded_items)
    assert any("出現率" in n for n in got.notes)


def _action(actor: str, move: str, side: str = "opponent", effects: list | None = None) -> dict[str, Any]:
    return {"kind": "action", "side": side, "actor": actor, "move": move, "effects": effects or []}


def _turns(*timelines: list[dict[str, Any]]) -> dict[str, Any]:
    return {"decisions": [{"timeline": list(t)} for t in timelines]}


def test_the_stay_count_rules_out_choice_and_a_switch_restarts_it(md) -> None:  # noqa: ANN001
    def read(match: dict[str, Any]) -> dict[str, Any]:
        return cts_belief.extract_turn_observations(match, md, len(match["decisions"]))["heatran"]

    stayed = read(_turns([_action("heatran", "earthpower")], [_action("heatran", "heatwave")]))
    assert stayed["distinctMovesInStay"] == 2 and not stayed["usedStatusMove"]
    switched = _turns(
        [_action("heatran", "earthpower")],
        [{"kind": "switch", "side": "opponent", "actor": "heatran", "direction": "in"}],
        [_action("heatran", "heatwave")],
    )
    assert read(switched)["distinctMovesInStay"] == 1
    out = _turns(
        [
            _action(
                "heatran",
                "earthpower",
                effects=[{"kind": "switch-out", "side": "opponent", "target": "heatran"}],
            )
        ],
        [_action("heatran", "heatwave")],
    )
    assert read(out)["distinctMovesInStay"] == 1
    # A Knock Off from our side may have taken the item: counters freeze permanently (neither
    # further distinct moves nor a subsequent Status move rule out Choice / Assault Vest).
    knocked = _turns(
        [_action("heatran", "earthpower")],
        [_action("incineroar", "knockoff", side="player")],
        [_action("heatran", "heatwave")],
        [_action("heatran", "flashcannon")],
        [_action("heatran", "protect")],
    )
    ko_obs = read(knocked)
    assert ko_obs["distinctMovesInStay"] == 1
    assert not ko_obs["usedStatusMove"]
    # Revealed Assault Vest + Status move (e.g. after item removal) must never exclude itself.
    av_obs = Observation(item="assaultvest", used_status_move=True, distinct_moves_in_stay=3)
    assert "assaultvest" not in av_obs.ruled_out_items()
    # Sleep Talk / Copycat calling a second move on the same turn must not break Choice lock.
    called = _turns(
        [_action("heatran", "sleeptalk"), _action("heatran", "heatwave")],
    )
    called_obs = read(called)
    assert called_obs["distinctMovesInStay"] == 1
    assert "heatwave" in called_obs["moves"]
    copycat = _turns(
        [_action("heatran", "copycat"), _action("heatran", "earthpower")],
    )
    copycat_obs = read(copycat)
    assert copycat_obs["distinctMovesInStay"] == 1
    assert "earthpower" not in copycat_obs["moves"]
    # Magic Room suppresses items: moves under it count for nothing.
    room = _turns(
        [{"kind": "field", "side": None, "effect": "magicroom", "active": True}],
        [_action("heatran", "earthpower")],
        [_action("heatran", "heatwave")],
    )
    assert read(room)["distinctMovesInStay"] == 0
    # A switch the record missed: the next turn's position shows Heatran off the field.
    missed = _turns([_action("heatran", "earthpower")], [_action("heatran", "heatwave")])
    missed["decisions"][1]["position"] = {
        "sides": [{}, {"active": [0, 1], "pokemon": [{"species": "Rillaboom"}, {"species": "Incineroar"}]}]
    }
    assert read(missed)["distinctMovesInStay"] == 1
    missed["decisions"][1]["position"]["sides"][1]["pokemon"][0] = {"species": "Heatran"}
    assert read(missed)["distinctMovesInStay"] == 2  # still on the field: the stay holds
    repeat = read(_turns([_action("heatran", "heatwave")], [_action("heatran", "heatwave")]))
    assert repeat["distinctMovesInStay"] == 1
    status = read(_turns([_action("heatran", "protect")]))
    assert status["usedStatusMove"]
    # Causal: a decision reads only the turns before it.
    first = cts_belief.extract_turn_observations(
        _turns([_action("heatran", "earthpower")], [_action("heatran", "heatwave")]), md, 1
    )["heatran"]
    assert first["distinctMovesInStay"] == 1 and first["moves"] == ["earthpower"]


def test_item_and_ability_triggers_are_revealed(md) -> None:  # noqa: ANN001
    match = _turns(
        [
            _action(
                "incineroar",
                "fakeout",
                side="player",
                effects=[
                    {
                        "kind": "status",
                        "side": "opponent",
                        "target": "heatran",
                        "status": "brn",
                        "from": "[from] item: Flame Orb",
                    },
                    {
                        "kind": "stat-change",
                        "side": "opponent",
                        "target": "porygon2",
                        "changes": {"spa": 1},
                        "from": "ability: Download",
                    },
                    {"kind": "ability", "side": "opponent", "target": "tatsugiri", "ability": "Commander"},
                    {"kind": "ability", "side": "opponent", "target": "dondozo", "ability": "Unaware"},
                    {
                        "kind": "item",
                        "side": "opponent",
                        "target": "garchomp",
                        "item": "Focus Sash",
                        "consumed": True,
                    },
                    {
                        "kind": "item",
                        "side": "opponent",
                        "target": "kingambit",
                        "item": "Weakness Policy",
                        "consumed": True,
                    },
                ],
            ),
        ]
    )
    got = cts_belief.extract_turn_observations(match, md, 1)
    assert got["heatran"]["item"] == "flameorb"
    if "porygon2" in md.species:
        assert got["porygon2"]["ability"] == "download"
    assert got["tatsugiri"]["ability"] == "commander" and got["dondozo"]["ability"] == "unaware"
    assert got["garchomp"]["item"] == "focussash" and got["garchomp"]["itemConsumed"]
    assert got["kingambit"]["item"] == "weaknesspolicy"
    toxic = _turns(
        [
            {
                "kind": "status",
                "side": "opponent",
                "target": "heatran",
                "status": "tox",
                "source": "item: Toxic Orb",
            }
        ]
    )
    assert cts_belief.extract_turn_observations(toxic, md, 1)["heatran"]["item"] == "toxicorb"
    # [of] source tags belong to the other Pokemon (e.g. Rocky Helmet / Rough Skin), never the victim.
    foreign = _turns(
        [
            _action(
                "rillaboom",
                "woodhammer",
                effects=[
                    {
                        "kind": "damage",
                        "side": "opponent",
                        "target": "rillaboom",
                        "from": "[from] item: Rocky Helmet|[of] p1a: Amoonguss",
                    },
                    {
                        "kind": "damage",
                        "side": "opponent",
                        "target": "rillaboom",
                        "from": "[from] ability: Rough Skin",
                        "of": "p1a: Garchomp",
                    },
                ],
            )
        ]
    )
    f_obs = cts_belief.extract_turn_observations(foreign, md, 1)["rillaboom"]
    assert f_obs["item"] is None
    assert f_obs["ability"] is None


def test_cluster_sets_keeps_distinct_natures_and_klutz_keeps_choice(md) -> None:  # noqa: ANN001
    from pokeuraou.rankedentry import Candidate, WeightedSet

    moves = ("heatwave", "earthpower", "flashcannon", "protect")
    a = WeightedSet(
        Candidate(ability="flashfire", item="lifeorb", nature="Modest", moves=moves, count=5),
        0.5,
        "field",
    )
    b = WeightedSet(
        Candidate(ability="flashfire", item="lifeorb", nature="Quiet", moves=moves, count=5),
        0.5,
        "field",
    )
    clustered = cts_belief._cluster_sets([a, b])  # noqa: SLF001
    assert len(clustered) == 2
    assert {c.nature for c, _p, _s in clustered} == {"Modest", "Quiet"}

    # Klutz candidate keeps Choice Scarf even when distinctMovesInStay >= 2 and obs_ability is None.
    klutz_moves = ("fakeout", "switcheroo", "encore", "protect")
    klutz_cand = Candidate(ability="klutz", item="choicescarf", nature="Jolly", moves=klutz_moves, count=3)
    if "lopunny" in md.species:
        obs_obj = Observation(used_status_move=True, distinct_moves_in_stay=2)
        sampled = cts_belief._candidate_to_sampled(  # noqa: SLF001
            md, None, "lopunny", klutz_cand, ["fakeout", "encore"], None, None, False,
            ruled_out_items=sorted(obs_obj.ruled_out_items(klutz_cand.ability)),
        )
        assert sampled.item == "choicescarf"


# ------------------------------------------------------------------------------ SP archetypes


def test_spread_archetypes_keep_several_kinds_with_weights(md) -> None:  # noqa: ANN001
    sets = (
        [("heatran", "Modest", (4, 0, 0, 32, 0, 30))] * 3  # fast
        + [("heatran", "Modest", (32, 0, 16, 16, 2, 0))] * 2  # bulky
        + [("heatran", "Quiet", (32, 0, 2, 32, 0, 0))]
    )  # trick room (other nature)
    prior = FieldPrior(md, _heatran_standings(md, [HEATRAN_AV]), None, spread_sets=sets)
    kinds = prior.spread_archetypes("heatran", "Modest")
    labels = [k.label for k in kinds]
    assert labels[:2] == ["fast", "bulky"] and "neutral" in labels
    assert abs(sum(k.weight for k in kinds) - 1.0) < 1e-9 and kinds[0].weight > kinds[1].weight
    assert spread_label(md, (32, 0, 2, 32, 0, 0), "Quiet") == "trickroom"
    assert [k.label for k in prior.spread_archetypes("heatran", "Quiet")][0] == "trickroom"
    bare = FieldPrior(md, _heatran_standings(md, [HEATRAN_AV]), None).spread_archetypes("heatran", "Modest")
    assert [(k.label, k.weight) for k in bare] == [("neutral", 1.0)]
    got = cts_belief.build_species_belief(md, prior, "heatran", ["heatran"])
    assert got.candidates[0].spreads and got.to_json()["candidates"][0]["spreads"]


# ------------------------------------------------------------------------------ worlds


def _md_set(md, species: str, item: str | None, moves: list[str], nature: str = "Modest") -> SampledSet:  # noqa: ANN001
    return SampledSet(
        species=species,
        ability=to_id(md.species[species].abilities[0]),
        item=item,
        nature=nature,
        sp={"hp": 32, "spa": 32, "spe": 2},
        moves=list(moves),
    )


class _Loc:
    def species(self, sid: str) -> str:
        return sid

    def item(self, iid: str) -> str:
        return iid

    def move(self, mid: str) -> str:
        return mid


def test_worlds_branch_over_the_live_md_variants(md) -> None:  # noqa: ANN001
    from pokeuraou.selfplay import _opening

    heatran = [HEATRAN_AV] * 4 + [("heatranite", HEATRAN_LO[1])] * 3 + [HEATRAN_LO] * 2 + [HEATRAN_SHUCA] * 2
    rilla = [("assaultvest", ["fakeout", "grassyglide", "woodhammer", "uturn"])] * 3 + [
        ("miracleseed", ["fakeout", "grassyglide", "woodhammer", "protect"])
    ] * 2
    tatsu = (
        [("tatsugirinite", ["dracometeor", "muddywater", "icywind", "protect"])] * 2
        + [("focussash", ["dracometeor", "muddywater", "icywind", "protect"])] * 2
        + [("choicescarf", ["dracometeor", "muddywater", "icywind", "dragonpulse"])]
    )
    teams = (
        [[_member(md, "heatran", i, m)] for i, m in heatran]
        + [[_member(md, "rillaboom", i, m, nature="Adamant")] for i, m in rilla]
        + [[_member(md, "tatsugiri", i, m, nature="Timid")] for i, m in tatsu]
    )
    prior = FieldPrior(md, _standings(teams), None)
    foe = [
        _md_set(md, "heatran", "assaultvest", HEATRAN_AV[1]),
        _md_set(md, "rillaboom", "assaultvest", ["fakeout", "grassyglide", "woodhammer", "uturn"], "Adamant"),
        _md_set(md, "tatsugiri", "focussash", ["dracometeor", "muddywater", "icywind", "protect"], "Timid"),
        _md_set(
            md, "incineroar", "sitrusberry", ["fakeout", "flareblitz", "knockoff", "partingshot"], "Careful"
        ),
    ]
    own = [
        _md_set(md, "garchomp", "lifeorb", ["earthquake", "rockslide", "dragonclaw", "protect"], "Jolly"),
        _md_set(
            md, "kingambit", "blackglasses", ["kowtowcleave", "suckerpunch", "ironhead", "protect"], "Adamant"
        ),
        _md_set(md, "whimsicott", "mentalherb", ["moonblast", "tailwind", "encore", "protect"], "Timid"),
        _md_set(md, "dondozo", "leftovers", ["wavecrash", "orderup", "earthquake", "protect"], "Adamant"),
    ]
    pos = _opening(md, own, foe)
    six = [s.species for s in foe]
    beliefs = {
        sid: cts_belief.build_species_belief(md, prior, sid, six)
        for sid in ("heatran", "rillaboom", "tatsugiri")
    }
    assert len(beliefs["heatran"].candidates) == 4
    roster = Roster(id="foe", name="foe", reg=md, sets=foe, shown_stats=[None] * len(foe), source={})
    active = [m.base_species for m in pos.sides[1].active_pokemon() if m is not None]
    worlds = cts_belief.build_cts_worlds(md, pos, roster, beliefs, loc=_Loc())
    assert 1 < len(worlds) <= 4
    assert abs(sum(w.weight for w in worlds) - 1.0) < 1e-9
    assert len({w.label for w in worlds}) == len(worlds)
    for w in worlds:
        for mon in w.position.sides[1].pokemon:
            assert mon.base_species in {s.species for s in foe}
    # One uncertain active species alone: its four live variants are four worlds.
    single = {active[0]: beliefs[active[0]]}
    alone = cts_belief.build_cts_worlds(md, pos, roster, single, loc=_Loc())
    assert len(alone) == min(4, len(beliefs[active[0]].candidates))
    assert abs(sum(w.weight for w in alone) - 1.0) < 1e-9
    # The old cap still holds when asked for.
    assert len(cts_belief.build_cts_worlds(md, pos, roster, beliefs, loc=_Loc(), max_worlds=2)) == 2
    assert Smoothing().marginal_mass > 0

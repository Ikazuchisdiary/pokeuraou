"""A pasted team against six species: the ranked-match entry (IKA-407, stage 1a of IKA-404).

A ranked match shows only the opponent's species. The solver wants both full sheets, so the
opponent's sets are *estimated* here and every estimate says where it came from:

* **The set** is the tournament field's most common one for the species: ability, item,
  nature and four moves as one set (what a team sheet shows). The field is one event, the
  Baltimore Regional (`data/standings/2027-baltimore.json.gz`, every entry that validates in
  M-C), and nothing else: the screen and the record say so. When the commonest whole set is
  rare (fewer than `WHOLE_MIN` members hold it) the parts are taken one by one -- the commonest
  nature, item, ability and the four most played moves -- and it says "part by part".
* **The spread** (SP) is not in the standings (a team sheet blanks it). It is the commonest
  spread of the same species in the pool of pasted teams (`regmc-matchupweb`), the same
  nature first; with none, a neutral one made from the base stats under the regulation's
  own total and per-stat cap. That one is labelled provisional ("仮の配分").
* **Any field can be overwritten**, and the three commonest whole sets are offered as one-tap
  alternatives. Nothing here mixes sets (a mixture is stage 2 of IKA-404).

The field is per regulation (`FIELD_SOURCES`): M-C's is the Baltimore Regional (Reportworm),
M-D's the cached Limitless open team sheets; a compact ``<format_id>-field.json.gz`` in
Reportworm's shape overrides either. The spreads come from the regulation's own pools
(``configs/shipped.json``) plus the shipped default pools as a reference.

`SetBelief.posterior` is the smoothed read the CTS solver uses (`cts_belief`): every field
team weighs by how much of the opponent's six it shares, decaying smoothly, blended with the
species-wide sets and a small factorised component built from the species' item, ability
and move marginals, so a ladder set the field never played keeps positive probability.
`Observation` rules sets out only on rule-guaranteed contradictions (a status move rules
out Assault Vest; two different moves in one stay rule out the Choice items).

An id the value function never trained on (`LearnedIds`) is listed on the set: the leaf reads
its row as noise, and the screen says so rather than hiding it. A species the field never
shows is refused (`UnknownSpecies`), not guessed.

Why this is allowed to make a set up at all, when `teams.py` rules a made-up spread out: the
ranked match gives nothing else, the user decided it (10/1), and the made-up part is
labelled wherever it appears, down to the solve's own `notes`.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .pool import Pool
from .priors import SampledSet
from .regulation import STAT_IDS, Regulation, repo_root, to_id
from .selection_cache import BookEntry
from .standings import Standings, TeamMember, load_limitless_standings, load_standings
from .teams import Roster, TeamError, roster_from_data

REG_MB = "gen9championsvgc2026regmb"
REG_MC = "gen9championsvgc2026regmc"
REG_MD = "gen9championsvgc2026regmd"
#: Where each regulation's tournament field is read from, under ``data/standings``:
#: ``("reportworm", file)`` a `standings.load_standings` dump, ``("limitless", dir)`` the
#: raw responses ``tools/fetch_limitless_regmd.py`` caches. A ``<format_id>-field.json.gz``
#: (Reportworm's shape) in the same directory takes precedence over either.
FIELD_SOURCES: dict[str, tuple[str, str]] = {
    REG_MB: ("reportworm", "2026-worlds.json.gz"),
    REG_MC: ("reportworm", "2027-baltimore.json.gz"),
    REG_MD: ("limitless", "limitless-regmd"),
}
#: M-C's event (the default `opponent_roster` source tag).
EVENT_FILE = FIELD_SOURCES[REG_MC][1]
#: A whole set is used when at least this many members of the species hold it.
WHOLE_MIN = 3
#: A species' sets are read from the field teams sharing the most of the opponent's six, down
#: to the first tier that holds at least this many members of the species.
TIER_MIN = 10
#: How many whole sets are offered as one-tap alternatives.
ALTERNATIVES = 3
#: A species this fast is given its second spread slot as Speed, a slower one as HP.
FAST_BASE_SPEED = 60
LEARNED_CACHE = "ranked/learned-ids-regmc.json"
#: The encoded training sets the leaf learned from: the M-C games, and the M-B games its
#: warm start came from (the latter by names, through M-B's own vocabulary).
LEARNED_SOURCES = (
    ("selfplay-mc0123-encoded.npz", REG_MC),
    ("selfplay-gen11L-encoded.npz", REG_MB),
)
#: Other regulations' training sets: M-D's own games, then the M-C chain it was warm-started
#: from (by names, through each set's own vocabulary).
LEARNED_SOURCES_BY_FORMAT: dict[str, tuple[tuple[str, str], ...]] = {
    REG_MD: (("selfplay-md1-encoded.npz", REG_MD), *LEARNED_SOURCES),
}

#: Items a rule-guaranteed observation can rule out (`Observation.ruled_out_items`).
CHOICE_ITEMS = frozenset({"choiceband", "choicespecs", "choicescarf"})
#: An ability that suppresses the holder's item, and with it the Choice lock and Assault
#: Vest's ban on status moves: neither deduction holds for a holder that may have it.
ITEM_SUPPRESSING_ABILITIES = frozenset({"klutz"})


class RankedError(ValueError):
    """What the person can fix: the message is shown on the screen as it is."""


class UnknownSpecies(RankedError):
    """The field shows no member of this species, so there is nothing to estimate from."""


def data_dir() -> Path:
    return repo_root() / "data"


_default_data_dir = data_dir


# ----------------------------------------------------------------------------- the paste


def _paste_tool() -> Any:  # noqa: ANN401
    """`tools/fetch_pastes.py` as a module: its reading of a Showdown export is the one the
    pool was built with, and the control compares against the pool."""
    name = "pokeuraou_tool_fetch_pastes"
    found = sys.modules.get(name)
    if found is not None:
        return found
    path = repo_root() / "tools" / "fetch_pastes.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


@dataclass(slots=True)
class PasteResult:
    """A pasted team: the roster when it is complete and legal, else what is wrong."""

    roster: Roster | None
    #: ``{member, writtenAs, field, reason}`` as `fetch_pastes.build_team` reports them.
    problems: list[dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


def roster_from_paste(
    reg: Regulation, text: str, *, team_id: str = "mine", name: str = "あなた"
) -> PasteResult:
    """The pasted Showdown export as a roster, by the pool importer's reading.

    A problem anywhere (a missing nature, an illegal move, five Pokemon) gives no roster, as the
    importer excludes a team whole. A paste with no SP line is read as 0 SP and says so: the
    solver reads real stats, so the person should know the spread was not given.
    """
    tool = _paste_tool()
    members, problems = tool.build_team(reg, text)
    warnings: list[str] = []
    if members and all(not m["sp"] for m in members):
        warnings.append("貼り付けに配分（EVs の行）が無いので、配分は全部 0 として読みます")
    elif any(not m["sp"] for m in members):
        names = ", ".join(m["writtenAs"] for m in members if not m["sp"])
        warnings.append(f"配分が無いので 0 として読みます: {names}")
    if problems:
        return PasteResult(None, problems, warnings)
    try:
        roster = roster_from_data(
            {"regulation": reg.meta.format_id, "id": team_id, "name": name, "team": members,
             "source": {"kind": "paste"}},
            default_id=team_id, reg=reg,
        )
    except TeamError as exc:
        return PasteResult(
            None, [{"member": None, "writtenAs": None, "field": "team", "reason": str(exc)}],
            warnings,
        )
    return PasteResult(roster, [], warnings)


# ----------------------------------------------------------------------------- learned ids


@dataclass(frozen=True, slots=True)
class LearnedIds:
    """The ids the value function saw in training (by name, for each kind)."""

    species: frozenset[str]
    moves: frozenset[str]
    items: frozenset[str]
    abilities: frozenset[str]
    sources: tuple[str, ...] = ()

    def missing(self, one: SampledSet) -> list[tuple[str, str]]:
        """(kind, id) of what in this set the leaf never trained on."""
        out: list[tuple[str, str]] = []
        if one.species not in self.species:
            out.append(("species", one.species))
        out += [("move", m) for m in one.moves if m not in self.moves]
        if one.item and one.item not in self.items:
            out.append(("item", one.item))
        if one.ability and one.ability not in self.abilities:
            out.append(("ability", one.ability))
        return out

    def to_json(self) -> dict[str, Any]:
        return {
            "species": sorted(self.species), "moves": sorted(self.moves),
            "items": sorted(self.items), "abilities": sorted(self.abilities),
            "sources": list(self.sources),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> LearnedIds:
        return cls(
            species=frozenset(data["species"]), moves=frozenset(data["moves"]),
            items=frozenset(data["items"]), abilities=frozenset(data["abilities"]),
            sources=tuple(data.get("sources", ())),
        )


def _ids_in_npz(path: Path, format_id: str) -> dict[str, set[str]]:
    """The names behind the vocabulary indices that occur in one encoded training set.

    One array at a time (the largest, the moves, is ~2 GB), indices through the vocabulary the
    set was encoded with (its meta says which); 0 is "absent" and names nothing.
    """
    from .encode import build_vocabulary
    from .regulation import load_regulation

    vocab = build_vocabulary(load_regulation(format_id))
    tables = {"species": vocab.species, "ability": vocab.abilities,
              "item": vocab.items, "moves": vocab.moves}
    out: dict[str, set[str]] = {k: set() for k in tables}
    with np.load(path, allow_pickle=True) as z:
        meta = json.loads(str(z["meta_json"]))
        if meta.get("format_id") != format_id:
            raise RankedError(f"{path.name} was encoded for {meta.get('format_id')}, not {format_id}")
        for key, table in tables.items():
            by_index = {index: name for name, index in table.items()}
            for index in np.unique(z[key]):
                if int(index) > 0 and int(index) in by_index:
                    out[key].add(by_index[int(index)])
    return out


def learned_cache(format_id: str | None = None) -> str:
    """The cache path (under ``data``) of one regulation's learned ids; M-C's by default."""
    if format_id is None or format_id == REG_MC:
        return LEARNED_CACHE
    return f"ranked/learned-ids-{format_id}.json"


def learned_sources(format_id: str | None = None) -> tuple[tuple[str, str], ...]:
    """The encoded training sets behind one regulation's leaf; M-C's by default."""
    if format_id is None or format_id == REG_MC:
        return tuple(LEARNED_SOURCES)
    if format_id not in LEARNED_SOURCES_BY_FORMAT:
        raise RankedError(f"{format_id} の学習データの一覧がありません")
    return LEARNED_SOURCES_BY_FORMAT[format_id]


def build_learned_ids(root: Path | None = None, *, format_id: str | None = None) -> LearnedIds:
    """The union of the ids in `learned_sources` (reads the big encoded files once)."""
    root = root or data_dir()
    union: dict[str, set[str]] = {"species": set(), "ability": set(), "item": set(), "moves": set()}
    used: list[str] = []
    for filename, source_format in learned_sources(format_id):
        found = _ids_in_npz(root / filename, source_format)
        for key, names in found.items():
            union[key] |= names
        used.append(f"{filename} ({source_format}): " + ", ".join(f"{k} {len(v)}" for k, v in found.items()))
    return LearnedIds(
        species=frozenset(union["species"]), moves=frozenset(union["moves"]),
        items=frozenset(union["item"]), abilities=frozenset(union["ability"]),
        sources=tuple(used),
    )


def load_learned_ids(root: Path | None = None, *, source_root: Path | None = None,
                     format_id: str | None = None) -> LearnedIds:
    """The cache at `learned_cache` (``format_id``'s, M-C's by default); built from the
    encoded sets (in ``source_root``, default ``root``) and written when absent. Each
    regulation has its own cache, so M-D never reads M-C's list as its own."""
    root = root or data_dir()
    cache = root / learned_cache(format_id)
    if cache.exists():
        return LearnedIds.from_json(json.loads(cache.read_text(encoding="utf-8")))
    learned = build_learned_ids(source_root or root, format_id=format_id)
    cache.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(learned.to_json(), ensure_ascii=False, indent=1) + "\n"
    cache.write_bytes(text.encode("utf-8"))
    return learned


# ----------------------------------------------------------------------------- the estimate


@dataclass(frozen=True, slots=True)
class Candidate:
    """One whole set the field played, and how many members held it."""

    ability: str | None
    item: str | None
    nature: str
    moves: tuple[str, ...]
    count: int


@dataclass(frozen=True, slots=True)
class Observation:
    """What has been seen of one opponent member in play: moves it used, the item it showed
    (or consumed), the ability that activated. `SetBelief.observe` drops the sets that
    cannot have produced it (stage 1b, IKA-408, feeds these in).

    Every exclusion is rule-guaranteed, never "not seen yet": ``used_status_move`` (an
    Assault Vest holder cannot select one), ``distinct_moves_in_stay`` (two different moves
    without leaving the field are impossible under a Choice lock; the caller resets the
    count on a switch, a faint or any item change), and the explicit ``excluded_items`` /
    ``excluded_abilities``. A holder that may have Klutz is exempt from the item rules."""

    moves: frozenset[str] = frozenset()
    item: str | None = None
    ability: str | None = None
    used_status_move: bool = False
    distinct_moves_in_stay: int = 0
    excluded_items: frozenset[str] = frozenset()
    excluded_abilities: frozenset[str] = frozenset()

    def merged(self, other: Observation) -> Observation:
        return Observation(
            self.moves | other.moves, other.item or self.item, other.ability or self.ability,
            used_status_move=self.used_status_move or other.used_status_move,
            distinct_moves_in_stay=max(self.distinct_moves_in_stay, other.distinct_moves_in_stay),
            excluded_items=self.excluded_items | other.excluded_items,
            excluded_abilities=self.excluded_abilities | other.excluded_abilities,
        )

    def ruled_out_items(self, ability: str | None = None) -> frozenset[str]:
        """The items no holder with ``ability`` can have produced this with."""
        if ability in ITEM_SUPPRESSING_ABILITIES:
            out = set(self.excluded_items)
        else:
            out = set(self.excluded_items)
            if self.used_status_move:
                out.add("assaultvest")
            if self.distinct_moves_in_stay >= 2:
                out |= CHOICE_ITEMS
        if self.item is not None:
            out.discard(self.item)
        return frozenset(out)

    def allows(self, ability: str | None, item: str | None) -> bool:
        """Whether a holder of ``ability`` and ``item`` survives the hard exclusions."""
        if ability is not None and ability in self.excluded_abilities:
            return False
        return item is None or item not in self.ruled_out_items(ability)

    def consistent(self, member: TeamMember) -> bool:
        if not self.moves <= set(member.moves):
            return False
        if self.item is not None and member.item != self.item:
            return False
        if not self.allows(member.ability, member.item):
            return False
        # A field record whose ability is the mega forme's is unknown here: it cannot rule out.
        return self.ability is None or member.ability in (None, self.ability)


@dataclass(frozen=True, slots=True)
class Smoothing:
    """The hierarchical prior over one species' whole sets (`SetBelief.posterior`).

    A field team sharing ``k`` of the opponent's ``K`` species weighs
    ``overlap_decay ** (K - k)``: no hard tier, so the teams nearest the opponent's lead
    without silencing the rest. The context counts are Dirichlet-smoothed towards the
    species-wide distribution with ``species_strength`` pseudo-teams, and
    ``marginal_mass`` of the prior goes to sets built factor by factor from the species'
    item, ability, nature and move marginals (``marginal_variants`` of them, by item), so an
    unseen combination is never impossible. ``floor`` is the pseudo-count an unseen value
    of one factor gets when an observation names it."""

    overlap_decay: float = 0.4
    #: Three pseudo-teams: even 12 copies of one six leave the species' other sets ~5%.
    species_strength: float = 3.0
    marginal_mass: float = 0.05
    marginal_variants: int = 2
    floor: float = 0.5


@dataclass(frozen=True, slots=True)
class WeightedSet:
    """One whole set of the smoothed posterior.

    ``source`` is "field" (a set field teams played; ``count`` of them) or "marginal" (built
    from the species' marginals and every observation, ``count`` 0). ``weight`` is the
    effective number of field teams behind it (overlap-weighted)."""

    candidate: Candidate
    prob: float
    source: str
    weight: float = 0.0


@dataclass(frozen=True, slots=True)
class SetPosterior:
    """Every set consistent with what was seen, with probabilities summing to 1."""

    species: str
    sets: tuple[WeightedSet, ...]
    #: The posterior mass on field sets and on marginal (factorised) ones.
    field_mass: float
    marginal_mass: float
    #: How many field members are consistent with what was seen.
    consistent: int
    #: The probability of what was seen under the prior (the mass the sets kept before
    #: renormalising; `joint_posterior` and a v2 belief's soft factors multiply theirs in, in
    #: their own units). A v2 belief's team-paste mixture divides by it (`cts_belief.JointRead`).
    evidence: float = 1.0

    def item_probs(self) -> dict[str | None, float]:
        out: dict[str | None, float] = {}
        for one in self.sets:
            out[one.candidate.item] = out.get(one.candidate.item, 0.0) + one.prob
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], str(kv[0]))))

    def ability_probs(self) -> dict[str | None, float]:
        out: dict[str | None, float] = {}
        for one in self.sets:
            out[one.candidate.ability] = out.get(one.candidate.ability, 0.0) + one.prob
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], str(kv[0]))))

    def move_probs(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for one in self.sets:
            for move in one.candidate.moves:
                out[move] = out.get(move, 0.0) + one.prob
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def _set_key(member: TeamMember) -> tuple[str | None, str | None, str, tuple[str, ...]]:
    return (member.ability, member.item, member.nature, tuple(sorted(member.moves)))


@dataclass(frozen=True, slots=True)
class SetBelief:
    """The field's sets for one species, read for one opposing six.

    ``members`` are the field members of the species that stand behind the estimate: those of
    the teams sharing the most of the six with the opponent's, down to the first tier with
    enough of them (`TIER_MIN`). ``overlap`` is that tier's number of shared species (1: every
    team with the species, the composition not used), ``tiers`` how many field teams share
    exactly k of the six, and ``seen`` what has been observed. The candidates are the whole
    sets in ``members`` with their counts; `observe` returns the belief with the members an
    observation rules out removed, so a read of the set is never made from what was seen
    not to be."""

    species: str
    members: tuple[TeamMember, ...]
    overlap: int
    tiers: tuple[tuple[int, int], ...]
    seen: Observation = Observation()
    #: Every field member of the species with how many of the six its team shares: the
    #: prior `posterior` reads (``members`` is the legacy hard tier of it). Never narrowed,
    #: so the prior's marginals stay those of the field, not of what is left.
    field: tuple[tuple[TeamMember, int], ...] = ()
    #: How many species the six holds (``K`` of `Smoothing`).
    six_size: int = 1
    smoothing: Smoothing = Smoothing()
    #: The species' max move count (4 in every Champions regulation).
    max_moves: int = 4

    def observe(self, obs: Observation) -> SetBelief:
        """The belief with what ``obs`` rules out removed from ``members``. The smoothed
        `posterior` still answers when nothing in the field survives: its marginal sets carry
        every observation."""
        merged = self.seen.merged(obs)
        return replace(self, members=tuple(m for m in self.members if merged.consistent(m)), seen=merged)

    def _entries(self) -> tuple[tuple[TeamMember, int], ...]:
        if self.field:
            return self.field
        # A belief built by hand (no field): its members, all at the top overlap.
        return tuple((m, self.six_size) for m in self.members)

    def posterior(self) -> SetPosterior:
        """The smoothed posterior over whole sets given ``seen`` (see `Smoothing`).

        Prior: ``(1 - eps) * P_field(s) + eps * P_marginal(s)``, where ``P_field`` is the
        overlap-weighted, species-smoothed share of the field members holding ``s``.
        Conditioning keeps the field sets consistent with ``seen`` at their prior mass, and
        the marginal component at ``eps`` times the probability, under independent factors,
        that a set shows what was seen and none of what is ruled out. That mass is spread over
        sets that carry every observed fact, the rest filled with the commonest allowed parts.
        """
        cfg = self.smoothing
        entries = self._entries()
        n = len(entries)
        if n == 0:
            return SetPosterior(self.species, (), 0.0, 0.0, 0)
        seen = self.seen
        weights = [cfg.overlap_decay ** max(0, self.six_size - k) for _m, k in entries]
        n_ctx = sum(weights)
        alpha = cfg.species_strength
        denom = n_ctx + alpha
        per = [(w + alpha / n) / denom for w in weights] if denom > 0.0 else [1.0 / n] * n

        field_p: dict[tuple[Any, ...], float] = {}
        field_w: dict[tuple[Any, ...], float] = {}
        field_n: Counter[tuple[Any, ...]] = Counter()
        consistent: dict[tuple[Any, ...], bool] = {}
        item_p: dict[str | None, float] = {}
        ability_p: dict[str, float] = {}
        nature_p: dict[str, float] = {}
        move_p: dict[str, float] = {}
        n_consistent = 0
        for (member, _k), w, p in zip(entries, weights, per, strict=True):
            key = _set_key(member)
            field_p[key] = field_p.get(key, 0.0) + p
            field_w[key] = field_w.get(key, 0.0) + w
            field_n[key] += 1
            ok = seen.consistent(member)
            consistent[key] = ok
            n_consistent += int(ok)
            item_p[member.item] = item_p.get(member.item, 0.0) + p
            if member.ability:
                ability_p[member.ability] = ability_p.get(member.ability, 0.0) + p
            nature_p[member.nature] = nature_p.get(member.nature, 0.0) + p
            for move in member.moves:
                move_p[move] = move_p.get(move, 0.0) + p

        eps = min(max(cfg.marginal_mass, 0.0), 1.0)
        mass: dict[tuple[Any, ...], float] = {
            key: (1.0 - eps) * p for key, p in field_p.items() if consistent[key]
        }
        sources: dict[tuple[Any, ...], str] = dict.fromkeys(mass, "field")

        def smoothed(p: float, values: int) -> float:
            return (n * p + cfg.floor) / (n + cfg.floor * (values + 1))

        if eps > 0.0:
            for key, m_mass in self._marginal_sets(seen, item_p, ability_p, nature_p, move_p,
                                                   smoothed):
                if key in mass:
                    mass[key] += eps * m_mass
                else:
                    mass[key] = eps * m_mass
                    sources[key] = "marginal"
        total = sum(mass.values())
        if total <= 0.0:
            return SetPosterior(self.species, (), 0.0, 0.0, n_consistent)
        ranked = sorted(mass.items(), key=lambda kv: (-kv[1], str(kv[0])))
        sets = tuple(
            WeightedSet(
                Candidate(key[0], key[1], key[2], key[3], field_n.get(key, 0)),
                value / total, sources[key], field_w.get(key, 0.0),
            )
            for key, value in ranked
        )
        field_mass = sum(one.prob for one in sets if one.source == "field")
        return SetPosterior(self.species, sets, field_mass, 1.0 - field_mass, n_consistent,
                            evidence=total)

    def _marginal_sets(
        self,
        seen: Observation,
        item_p: dict[str | None, float],
        ability_p: dict[str, float],
        nature_p: dict[str, float],
        move_p: dict[str, float],
        smoothed: Callable[[float, int], float],
    ) -> list[tuple[tuple[Any, ...], float]]:
        """The factorised component conditioned on ``seen``: ``(set key, mass)`` pairs whose
        masses sum to the component's likelihood of ``seen``."""

        def top(table: dict[Any, float]) -> list[Any]:
            return [k for k, _v in sorted(table.items(), key=lambda kv: (-kv[1], str(kv[0])))]

        # The ability: the one seen, else the commonest one not ruled out.
        if seen.ability is not None:
            ability: str | None = seen.ability
            like = smoothed(ability_p.get(ability, 0.0), len(ability_p))
        else:
            allowed = [a for a in top(ability_p) if a not in seen.excluded_abilities]
            ability = allowed[0] if allowed else None
            like = max(1.0 - sum(v for a, v in ability_p.items() if a in seen.excluded_abilities),
                       smoothed(0.0, len(ability_p)))
        for move in seen.moves:
            like *= min(1.0, smoothed(move_p.get(move, 0.0), 1))
        # The items: the one seen, else the commonest ones the rules leave.
        ruled_out = seen.ruled_out_items(ability)
        if seen.item is not None:
            items: list[str | None] = [seen.item]
            like *= smoothed(item_p.get(seen.item, 0.0), len(item_p))
            item_share = {seen.item: 1.0}
        else:
            items = [i for i in top(item_p) if i not in ruled_out][: max(1, self.smoothing.marginal_variants)]
            if not items:
                items = [None]
            like *= max(1.0 - sum(v for i, v in item_p.items() if i in ruled_out),
                        smoothed(0.0, len(item_p)))
            shares = {i: item_p.get(i, 0.0) for i in items}
            total = sum(shares.values())
            item_share = {i: (v / total if total > 0 else 1.0 / len(items)) for i, v in shares.items()}
        nature = top(nature_p)[0] if nature_p else "Serious"
        moves = [m for m in sorted(seen.moves)][: self.max_moves]
        for move in top(move_p):
            if len(moves) >= self.max_moves:
                break
            if move not in moves:
                moves.append(move)
        key_moves = tuple(sorted(moves))
        return [((ability, item, nature, key_moves), like * item_share[item]) for item in items]

    def candidates(self) -> list[Candidate]:
        """Every whole set among the members, commonest first (ties by name, so it is fixed)."""
        counts = Counter((m.ability, m.item, m.nature, tuple(sorted(m.moves))) for m in self.members)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], str(kv[0])))
        return [Candidate(a, i, n, mv, c) for (a, i, n, mv), c in ranked]

    def teams_in_tier(self) -> int:
        return sum(n for k, n in self.tiers if k >= self.overlap)


@dataclass(slots=True)
class OpponentSet:
    """One opponent member as estimated, with where each part came from."""

    set: SampledSet
    #: "whole" | "part" | "candidate" | "override" | "manual"
    kind: str
    #: Members behind the estimate (the belief's tier), and how many hold the chosen whole set.
    species_n: int
    whole_n: int
    alternatives: tuple[Candidate, ...]
    #: "pool-nature" | "pool-species" | "neutral" | "override"
    sp_source: str
    #: How many pool sets the spread was the commonest of (0 for neutral and overrides).
    sp_n: int
    notes: list[str] = field(default_factory=list)
    overridden: tuple[str, ...] = ()
    #: What the estimate was read from: `FieldPrior.estimate` of it again, after an observation.
    belief: SetBelief | None = None

    @property
    def sp_provisional(self) -> bool:
        return self.sp_source == "neutral"


def neutral_spread(reg: Regulation, species_id: str) -> dict[str, int]:
    """A spread from the base stats alone, inside the regulation's total and per-stat cap.

    The stronger attacking stat gets the cap, Speed the next cap when the species is fast
    enough to want it (else HP), and what is left goes to HP (Defense when HP is taken).
    Made up and labelled so; not a claim about what anyone plays.
    """
    base = dict(zip(STAT_IDS, reg.species[species_id].base_stats, strict=True))
    cap, total = reg.meta.sp_per_stat_max, reg.meta.sp_limit
    out = dict.fromkeys(STAT_IDS, 0)
    attack = "atk" if base["atk"] >= base["spa"] else "spa"
    out[attack] = min(cap, total)
    left = total - out[attack]
    second = "spe" if base["spe"] >= FAST_BASE_SPEED else "hp"
    out[second] = min(cap, left)
    left -= out[second]
    rest = "hp" if second != "hp" else "def"
    out[rest] = min(cap, left)
    return out


def check_spread(reg: Regulation, sp: dict[str, int]) -> dict[str, int]:
    """The spread as ints in stat order, or a `RankedError` naming the rule it breaks."""
    out = {}
    for stat in STAT_IDS:
        value = sp.get(stat, 0)
        if isinstance(value, bool) or int(value) != value or int(value) < 0:
            raise RankedError(f"配分 {stat} は 0 以上の整数です")
        out[stat] = int(value)
    if sum(out.values()) > reg.meta.sp_limit:
        raise RankedError(f"配分の合計 {sum(out.values())} が上限 {reg.meta.sp_limit} を超えています")
    over = [s for s, v in out.items() if v > reg.meta.sp_per_stat_max]
    if over:
        raise RankedError(f"配分 {', '.join(over)} が 1 つの上限 {reg.meta.sp_per_stat_max} を超えています")
    return out


@dataclass(frozen=True, slots=True)
class SpreadArchetype:
    """One plausible kind of spread for a species: the commonest spread of its kind.

    ``label``: "fast" (Speed near the cap), "trickroom" (no Speed with a Speed-lowering
    nature), "bulky" (half the total or more in HP and the defences), "balanced" (the
    rest) or "neutral" (`neutral_spread`, made up). ``weight`` is the kind's share of the
    pool spreads read (``count``), the neutral one's a small fixed share."""

    label: str
    sp: dict[str, int]
    weight: float
    count: int
    source: str


#: The share the made-up neutral spread keeps beside real pool spreads.
NEUTRAL_SPREAD_WEIGHT = 0.05


def spread_label(reg: Regulation, sp: Sequence[int], nature: str) -> str:
    """The archetype of one spread (in `STAT_IDS` order) under ``nature``."""
    values = dict(zip(STAT_IDS, (int(v) for v in sp), strict=True))
    found = reg.natures.get(nature)
    minus = getattr(found, "minus", None)
    if values["spe"] == 0 and minus == "spe":
        return "trickroom"
    if values["spe"] >= 0.75 * reg.meta.sp_per_stat_max:
        return "fast"
    if values["hp"] + values["def"] + values["spd"] >= reg.meta.sp_limit / 2:
        return "bulky"
    return "balanced"


def spread_pool_names(format_id: str) -> list[str]:
    """The pools the spreads are read from: the regulation's own (``pool``, then
    ``expandedPool`` in ``configs/shipped.json``), its reference pools (``spreadPools``),
    then the shipped default ones' (spreads do not depend on the regulation; a newer one's
    pools mostly fill theirs from the older pools by rule, and carry ``spSource``, so its
    pasted spreads are in the reference pools). A regulation the registry does not list
    reads the default ones only."""
    from .shipped import for_regulation, has_regulation

    names: list[str] = []
    own = for_regulation(format_id) if has_regulation(format_id) else {}
    base = for_regulation()
    for name in (own.get("pool"), own.get("expandedPool"), *(own.get("spreadPools") or ()),
                 base.get("pool"), base.get("expandedPool"), *(base.get("spreadPools") or ())):
        if name and str(name) not in names:
            names.append(str(name))
    return names


def _team_spread_key(team: Sequence[dict[str, Any]]) -> tuple[Any, ...]:
    """A pasted team's identity for spreads: its six (species, nature, spread)."""
    return tuple(sorted(
        (to_id(str(m.get("species") or "")), str(m.get("nature") or ""),
         tuple(int((m.get("sp") or {}).get(stat, 0)) for stat in STAT_IDS))
        for m in team))


def spread_sets_from_teams(
    reg: Regulation, teams: Sequence[Sequence[dict[str, Any]]], seen: set[tuple[Any, ...]] | None = None,
    *, with_items: bool = False,
) -> tuple[list[Any], int]:
    """``(species, nature, spread)`` of every pasted set of ``teams`` (each a list of pool
    set dicts: ``species``, ``nature``, ``sp``, maybe ``spSource``), and how many teams were
    read (``with_items``: ``(species, nature, spread, item_id)``, the item as ``to_id`` reads
    it, ``""`` when the paste has none). A team already in ``seen`` (the same six spreads: one
    paste in two pools) is read once. A set carrying ``spSource`` had its spread filled in by
    rule (a copy of another pool's commonest one, or a neutral one), not pasted, so it is no
    evidence and is skipped."""
    out: list[Any] = []
    seen = set() if seen is None else seen
    read = 0
    for team in teams:
        key = _team_spread_key(team)
        if key in seen:
            continue
        seen.add(key)
        read += 1
        for mon in team:
            if mon.get("spSource"):
                continue
            species_id = to_id(str(mon.get("species") or ""))
            if species_id not in reg.species:
                continue
            sp = mon.get("sp") or {}
            row = (species_id, str(mon.get("nature") or ""), tuple(int(sp.get(stat, 0)) for stat in STAT_IDS))
            out.append((*row, to_id(str(mon.get("item") or ""))) if with_items else row)
    return out, read


def _spread_sets_from_pool_files(
    reg: Regulation, paths: Sequence[Path], *, with_items: bool = False,
) -> tuple[list[Any], list[str], int]:
    """``(species, nature, spread)`` of every pasted set in the pool files that exist
    (`spread_sets_from_teams`, ``with_items`` as there; a team two pools share is read once)."""
    out: list[Any] = []
    used: list[str] = []
    teams = 0
    seen: set[tuple[Any, ...]] = set()
    for path in paths:
        if not path.exists():
            continue
        data = json.loads(path.read_bytes().decode("utf-8"))
        used.append(path.stem)
        got, read = spread_sets_from_teams(
            reg, [team.get("team") or () for team in data.get("teams") or ()], seen,
            with_items=with_items)
        out += got
        teams += read
    return out, used, teams


def spread_pool_paths(root: Path, format_id: str,
                      spread_pools: Sequence[str | Path] | None = None) -> list[Path]:
    """The files the spreads are read from: ``spread_pools`` (a pool name is
    ``<root>/pool/<name>.json``, a path is itself), else `spread_pool_names`."""
    names = spread_pool_names(format_id) if spread_pools is None else list(spread_pools)
    out = []
    for name in names:
        text = str(name)
        is_path = isinstance(name, Path) or text.endswith(".json") or "/" in text or "\\" in text
        out.append(Path(name) if is_path else root / "pool" / f"{text}.json")
    return out


def _pool_tournament_ids(root: Path, format_id: str) -> list[str] | None:
    """The Limitless events the regulation's pools were built from (their
    ``source.tournaments``): the fetch tool's own M-D verdicts. ``None`` when no pool says."""
    from .shipped import for_regulation, has_regulation

    if not has_regulation(format_id):
        return None
    own = for_regulation(format_id)
    ids: list[str] = []
    for name in (own.get("expandedPool"), own.get("pool")):
        path = root / "pool" / f"{name}.json"
        if not name or not path.exists():
            continue
        data = json.loads(path.read_bytes().decode("utf-8"))
        if data.get("regulation") != format_id:
            continue
        for row in (data.get("source") or {}).get("tournaments") or ():
            if row.get("id") and str(row["id"]) not in ids:
                ids.append(str(row["id"]))
    return ids or None


class FieldPrior:
    """What one tournament field and the pool of pasted teams say about each species."""

    def __init__(self, reg: Regulation, standings: Standings, pool: Pool | None,
                 *, event_file: str = EVENT_FILE,
                 spread_sets: Sequence[tuple[Any, ...]] = (),
                 pool_label: str | None = None, pool_teams: int | None = None,
                 smoothing: Smoothing | None = None) -> None:
        self.reg = reg
        self.standings = standings
        self.event_file = event_file
        self.smoothing = smoothing or Smoothing()
        self.members: dict[str, list[TeamMember]] = {}
        #: per species, (index of the field team, member): the composition read needs the team.
        self.entries: dict[str, list[tuple[int, TeamMember]]] = {}
        self.team_species: list[frozenset[str]] = []
        for index, team in enumerate(standings.teams):
            self.team_species.append(frozenset(team.species))
            for member in team.members:
                self.members.setdefault(member.species, []).append(member)
                self.entries.setdefault(member.species, []).append((index, member))
        self.spreads: dict[str, list[tuple[str, tuple[int, ...]]]] = {}
        #: The item id behind each ``spreads`` row (same species, same order; ``""`` unknown):
        #: only the opt-in ``(species, item, nature)`` tier reads it (`ots_belief.sp_distribution`).
        self.spread_items: dict[str, list[str]] = {}
        self.pool_id = pool.id if pool is not None else pool_label
        self.pool_teams = len(pool.teams) if pool is not None else 0
        for roster in (pool.teams if pool is not None else ()):
            for one in roster.sets:
                self.spreads.setdefault(one.species, []).append(
                    (one.nature, tuple(int(one.sp.get(s, 0)) for s in STAT_IDS))
                )
                self.spread_items.setdefault(one.species, []).append(to_id(str(one.item or "")))
        for row in spread_sets:
            species_id, nature, sp = row[0], row[1], row[2]
            self.spreads.setdefault(species_id, []).append((nature, tuple(sp)))
            self.spread_items.setdefault(species_id, []).append(str(row[3]) if len(row) > 3 else "")
        if pool_teams is not None:
            self.pool_teams += pool_teams

    def spread_set_rows(self) -> list[tuple[str, str, tuple[int, ...], str]]:
        """Every pasted spread as ``(species, nature, spread, item_id)``: what `__init__`'s
        ``spread_sets`` takes, so a filtered copy of the prior keeps the items."""
        return [(sid, nature, sp, item)
                for sid, have in self.spreads.items()
                for (nature, sp), item in zip(have, self.spread_item_ids(sid), strict=True)]

    def spread_item_ids(self, species_id: str) -> list[str]:
        """The item id of each of the species' ``spreads`` rows (``""``: unknown), padded to
        their number (a view that dropped the items keeps the rows)."""
        have = self.spreads.get(species_id, ())
        items = list(self.spread_items.get(species_id, ()))[: len(have)]
        return items + [""] * (len(have) - len(items))

    @classmethod
    def load(cls, reg: Regulation, root: Path | None = None, *,
             data_dir: Path | None = None, field_path: Path | None = None,
             spread_pools: Sequence[str | Path] | None = None,
             spread_teams: Sequence[Sequence[dict[str, Any]]] | None = None) -> FieldPrior:
        """The field of ``reg``'s own regulation (`FIELD_SOURCES`, or a compact
        ``<format_id>-field.json.gz``) with the spreads of its pools (`spread_pool_names`).

        ``spread_pools`` names the pools (names under ``<data>/pool``, or paths) read for
        spreads instead (an empty list: none, every spread neutral); ``spread_teams`` (pool
        set dicts per team) are read on top, e.g. one half of the players of a split.

        A regulation with no field file raises `FileNotFoundError` (the caller reports "no
        tournament data"); it never reads another regulation's field. ``field_path`` names
        the field instead: a Limitless cache directory, or a Reportworm-shaped file."""
        root = Path(data_dir or root or _default_data_dir())
        format_id = reg.meta.format_id
        standings_root = root / "standings"
        compact = standings_root / f"{format_id}-field.json.gz"
        if field_path is not None:
            field_path = Path(field_path)
            if field_path.is_dir():
                standings = load_limitless_standings(
                    field_path, reg, tournament_ids=_pool_tournament_ids(root, format_id)
                )
            else:
                standings = load_standings(field_path, reg)
            event_file = field_path.name
        elif compact.exists():
            standings, event_file = load_standings(compact, reg), compact.name
        else:
            source = FIELD_SOURCES.get(format_id)
            if source is None:
                raise FileNotFoundError(2, f"no tournament field for {format_id}", str(compact))
            kind, rel = source
            path = standings_root / rel
            if kind == "reportworm":
                standings = load_standings(path, reg)
            elif kind == "limitless":
                standings = load_limitless_standings(
                    path, reg, tournament_ids=_pool_tournament_ids(root, format_id)
                )
            else:
                raise ValueError(f"unknown field source kind {kind!r} for {format_id}")
            event_file = rel
        sets, used, teams = _spread_sets_from_pool_files(
            reg, spread_pool_paths(root, format_id, spread_pools), with_items=True)
        if spread_teams:
            got, read = spread_sets_from_teams(reg, spread_teams, with_items=True)
            sets, teams = sets + got, teams + read
            used.append("teams")
        return cls(reg, standings, None, event_file=event_file, spread_sets=sets,
                   pool_label="+".join(used) or None, pool_teams=teams)

    # -- what the field shows
    def species_ids(self) -> list[str]:
        return sorted(self.members)

    def source_line(self) -> str:
        s = self.standings
        return (f"{s.event}（{s.event_format}）の {len(s.teams):,} チームの実際の型から、"
                "相手の編成に近い構築ほど重く見て推定しています。ほかの大会は使っていません。")

    def short_line(self) -> str:
        """The one sentence on the estimate's band."""
        name = self.standings.event.split(" ")[0]
        return f"{name} の大会 {len(self.standings.teams):,} チームの型から推定しています"

    def spread_line(self) -> str:
        return ("配分（SP）は大会の公開シートに載らないので、"
                + (f"貼り付けで集めた {self.pool_teams} 構築（{self.pool_id or 'Match Up Web'}）にある"
                   "同じ種族の配分を使い、"
                   if self.pool_teams else "")
                + "それも無い種族は「仮の配分」にします。")

    def belief(self, species_id: str, composition: Sequence[str] | None = None,
               *, tier_min: int = TIER_MIN, smoothing: Smoothing | None = None) -> SetBelief:
        """The field's sets for the species, read for the opposing six ``composition``.

        Every field team holding the species shares some of the six with it; ``members`` (the
        point estimate's) come from the teams sharing the most, down to the first tier (6
        shared, at least 5, ...) that holds ``tier_min`` members of the species, and from all
        of them when none does. Without a composition every team shares just the species: the
        species' marginal. The belief also carries every member with its overlap (``field``),
        which `SetBelief.posterior` weighs smoothly instead of cutting at a tier.
        """
        entries = self.entries.get(species_id)
        if not entries:
            raise UnknownSpecies(
                f"{self.reg.species[species_id].name if species_id in self.reg.species else species_id}"
                f" は {self.standings.event} に出ていないので、型を推定できません。型を手で入れてください"
            )
        six = frozenset(composition or ()) | {species_id}
        shared = [len(self.team_species[index] & six) for index, _m in entries]
        exact = Counter(shared)
        overlap, held = 1, 0
        for k in range(min(len(six), max(exact)), 0, -1):
            held += exact.get(k, 0)
            if held >= tier_min:
                overlap = k
                break
        members = tuple(m for (_i, m), k in zip(entries, shared, strict=True) if k >= overlap)
        return SetBelief(
            species_id, members, overlap, tuple(sorted(exact.items(), reverse=True)),
            field=tuple((m, k) for (_i, m), k in zip(entries, shared, strict=True)),
            six_size=len(six), smoothing=smoothing or self.smoothing,
            max_moves=self.reg.meta.max_move_count,
        )

    def candidates(self, species_id: str, composition: Sequence[str] | None = None) -> list[Candidate]:
        return self.belief(species_id, composition).candidates()

    def _ability_mode(self, species_id: str) -> str | None:
        known = Counter(m.ability for m in self.members.get(species_id, ()) if m.ability)
        return sorted(known.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] if known else None

    def _build(self, species_id: str, c: Candidate, kind: str, *, belief: SetBelief, whole_n: int,
               alternatives: tuple[Candidate, ...], notes: list[str]) -> OpponentSet:
        ability = c.ability
        if ability is None:
            # The field's record is the mega forme's ability, which a sheet does not show.
            ability = self._ability_mode(species_id) or self.reg.species[species_id].abilities[0]
            notes.append(f"特性は大会データに無い（メガ後の特性の記録）ので {to_id(ability)} にしました")
        sp, source, n = self._spread(species_id, c.nature)
        built = SampledSet(
            species=species_id, ability=to_id(ability), item=c.item, nature=c.nature, sp=sp,
            moves=list(c.moves),
        )
        return OpponentSet(built, kind, len(belief.members), whole_n, alternatives, source, n, notes,
                           belief=belief)

    def _spread(self, species_id: str, nature: str) -> tuple[dict[str, int], str, int]:
        have = self.spreads.get(species_id, [])
        for label, pick in (("pool-nature", [s for nat, s in have if nat == nature]),
                            ("pool-species", [s for _nat, s in have])):
            if pick:
                counts = Counter(pick)
                top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                return dict(zip(STAT_IDS, top, strict=True)), label, len(pick)
        return neutral_spread(self.reg, species_id), "neutral", 0

    def spread_archetypes(self, species_id: str, nature: str | None = None,
                          *, max_kinds: int = 4) -> list[SpreadArchetype]:
        """The plausible kinds of spread for the species, heaviest first.

        The pool spreads with the same nature (else every pool spread of the species) are
        grouped by `spread_label`; each kind gives its commonest spread and its share. The
        neutral spread is appended at `NEUTRAL_SPREAD_WEIGHT` (alone at 1 when the pool has
        nothing), so a reader never sees one fixed spread as certain."""
        have = self.spreads.get(species_id, [])
        same = [s for nat, s in have if nature is not None and nat == nature]
        pick, source = (same, "pool-nature") if same else ([s for _n, s in have], "pool-species")
        neutral = neutral_spread(self.reg, species_id)
        if not pick:
            return [SpreadArchetype("neutral", neutral, 1.0, 0, "neutral")]
        kinds: dict[str, Counter[tuple[int, ...]]] = {}
        for sp in pick:
            kinds.setdefault(spread_label(self.reg, sp, nature or ""), Counter())[sp] += 1
        total = len(pick)
        out = []
        for label, counts in kinds.items():
            top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            n = sum(counts.values())
            out.append(SpreadArchetype(label, dict(zip(STAT_IDS, top, strict=True)),
                                       (1.0 - NEUTRAL_SPREAD_WEIGHT) * n / total, n, source))
        out.sort(key=lambda a: (-a.weight, a.label))
        out = out[: max(1, max_kinds - 1)]
        if all(a.sp != neutral for a in out):
            out.append(SpreadArchetype("neutral", neutral, NEUTRAL_SPREAD_WEIGHT, 0, "neutral"))
        norm = sum(a.weight for a in out)
        return [replace(a, weight=a.weight / norm) for a in out]

    def estimate(self, belief: SetBelief) -> OpponentSet:
        """The estimate from a belief: the commonest whole set, or part by part when rare.

        After `SetBelief.observe` the same call gives the read of what is left; a belief that
        an observation emptied has no read (`RankedError`)."""
        species_id = belief.species
        if not belief.members:
            raise RankedError("見たことと合う型が大会データにありません")
        ranked = belief.candidates()
        alternatives = tuple(ranked[:ALTERNATIVES])
        top = ranked[0]
        if top.count >= WHOLE_MIN:
            return self._build(species_id, top, "whole", belief=belief, whole_n=top.count,
                               alternatives=alternatives, notes=[])
        found = belief.members
        nature = Counter(m.nature for m in found)
        item = Counter(m.item for m in found)
        ability = Counter(m.ability for m in found if m.ability)
        moves = Counter(mv for m in found for mv in m.moves)

        def mode(counter: Counter[Any]) -> Any:  # noqa: ANN401
            return sorted(counter.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]

        picked = sorted(moves.items(), key=lambda kv: (-kv[1], kv[0]))[: self.reg.meta.max_move_count]
        mixed = Candidate(
            mode(ability) if ability else None, mode(item), mode(nature),
            tuple(sorted(m for m, _n in picked)), 0,
        )
        return self._build(
            species_id, mixed, "part", belief=belief, whole_n=0, alternatives=alternatives,
            notes=[f"最頻の型でも {top.count} 体なので、部分ごとの最頻を組み合わせました"],
        )

    def fill(self, species_id: str, composition: Sequence[str] | None = None,
             *, tier_min: int = TIER_MIN) -> OpponentSet:
        """The estimate for one species of the opposing six ``composition``."""
        return self.estimate(self.belief(species_id, composition, tier_min=tier_min))

    def choose(self, one: OpponentSet, index: int) -> OpponentSet:
        """The index-th alternative as the set (its spread re-chosen for its nature)."""
        if not 0 <= index < len(one.alternatives) or one.belief is None:
            raise RankedError(f"候補は {len(one.alternatives)} 個です")
        return self._build(
            one.set.species, one.alternatives[index], "candidate", belief=one.belief,
            whole_n=one.alternatives[index].count, alternatives=one.alternatives, notes=[],
        )

    def worlds(
        self, species_ids: Sequence[str], *, k: int = 4, per_species: int = 3,
        composition: Sequence[str] | None = None, fixed: dict[int, SampledSet] | None = None,
        tier_min: int = TIER_MIN,
    ) -> list[tuple[float, list[SampledSet]]]:
        """Phase C-1: up to ``k`` whole opposing sheets with their weights, heaviest first,
        summing to 1: each species' ``per_species`` likeliest sets of its smoothed posterior
        (`SetBelief.posterior`, renormalised), crossed, the sheets the Item Clause forbids left
        out, weighed by the product. ``fixed`` holds the sets of the six given by hand (an
        override or a typed set), each its species' only set. K-sheet selection
        (`selection.solve_selection_cts`) reads the game over them."""
        import itertools

        six = list(composition if composition is not None else species_ids)
        options: list[list[tuple[float, SampledSet]]] = []
        for index, species_id in enumerate(species_ids):
            if fixed is not None and index in fixed:
                options.append([(1.0, fixed[index])])
                continue
            belief = self.belief(species_id, six, tier_min=tier_min)
            ranked = sorted(belief.posterior().sets, key=lambda s: -s.prob)[: max(1, per_species)]
            picked = [
                (float(one.prob), self._build(species_id, one.candidate, "candidate", belief=belief,
                                              whole_n=one.candidate.count, alternatives=(), notes=[]).set)
                for one in ranked
            ]
            mass = sum(p for p, _ in picked) or 1.0
            options.append([(p / mass, s) for p, s in picked])
        clause = self.reg.meta.item_clause is not None
        sheets: list[tuple[float, list[SampledSet]]] = []
        for combo in itertools.product(*options):
            items = [s.item for _p, s in combo if s.item]
            if clause and len(items) != len(set(items)):
                continue
            weight = float(np.prod([p for p, _s in combo]))
            if weight > 0.0:
                sheets.append((weight, [s for _p, s in combo]))
        if not sheets:
            raise RankedError("持ち物の重複しない型の組み合わせがありません（上書きしてください）")
        sheets.sort(key=lambda kv: -kv[0])
        sheets = sheets[: max(1, k)]
        total = sum(w for w, _ in sheets)
        return [(w / total, s) for w, s in sheets]

    def fill_team(self, species_ids: Sequence[str], composition: Sequence[str] | None = None,
                  *, tier_min: int = TIER_MIN) -> tuple[list[OpponentSet], list[str]]:
        """The species' estimates and what is wrong with them as a team (clauses; the count
        of six is the caller's, which may hold some back for a hand entry).

        A second holder of an item already taken moves to its first alternative with another
        item, so the six is one the Item Clause allows; when none has, the clash is reported.
        """
        reg = self.reg
        problems: list[str] = []
        out: list[OpponentSet] = []
        taken: set[str] = set()
        six = list(composition if composition is not None else species_ids)
        for species_id in species_ids:
            one = self.fill(species_id, six, tier_min=tier_min)
            item = one.set.item
            if item and item in taken and reg.meta.item_clause is not None:
                for index, alt in enumerate(one.alternatives):
                    if alt.item and alt.item not in taken or alt.item is None:
                        was = reg.items[item].name
                        one = self.choose(one, index)
                        one.notes.append(f"持ち物 {was} が重複するので、候補 {index + 1} の型にしました")
                        break
                else:
                    problems.append(f"持ち物 {reg.items[item].name} が重複しています（上書きしてください）")
            if one.set.item:
                taken.add(one.set.item)
            out.append(one)
        bases = [reg.species[o.set.species].base_species for o in out]
        doubled = sorted({b for b in bases if bases.count(b) > 1})
        if doubled:
            problems.append(f"同じ種族が 2 体います: {', '.join(doubled)}")
        return out, problems


# ----------------------------------------------------------------------------- joint item x spread


#: Likelihood floors (Phase B-2A): an observation's probability ``p`` under a candidate is
#: read as ``eps * u + (1 - eps) * p``, a mixture with an observation the model cannot
#: explain (an unmodelled effect, a misread bar): ``eps`` of observations are taken to be such
#: noise, and ``u`` is the chance of the outcome under it (uniform over the outcomes the
#: observation could have had). No single observation zeroes a candidate.
SPEED_EPS = 0.01
DAMAGE_EPS = 0.02

#: (item, ability, nature): what a speed or damage observation can tell sets apart by.
SetKey = tuple[str | None, str | None, str]


@dataclass(frozen=True, slots=True)
class JointCandidate:
    """One (item, ability, nature, SP archetype) the observations are scored against.

    ``ability`` is the set's (None for a field record that kept only the Mega's ability);
    ``eval_ability`` is the one the engine is given for it. ``prior`` is the archetype's
    weight within its (item, ability, nature)."""

    item: str | None
    ability: str | None
    nature: str
    sp: tuple[int, ...]
    label: str
    prior: float
    eval_ability: str | None = None
    #: Pool spreads behind the archetype (`SpreadArchetype.count`).
    count: int = 0

    @property
    def set_key(self) -> SetKey:
        return (self.item, self.ability, self.nature)

    def request(self) -> dict[str, Any]:
        """The candidate as `ctsLikelihood` reads it."""
        return {"item": self.item, "ability": self.eval_ability or self.ability or "",
                "nature": self.nature or "Serious", "sp": list(self.sp)}


@dataclass(frozen=True, slots=True)
class JointPosterior:
    """`SetPosterior` reweighted by speed and damage likelihoods, with the spread read.

    ``posterior`` holds the same sets, each scaled by its (item, ability, nature)'s
    likelihood marginalised over SP archetypes and renormalised. ``spreads`` gives, per
    (item, ability, nature), every archetype with its posterior weight within the key;
    ``joint`` every (candidate, probability) over all sets, heaviest first."""

    species: str
    posterior: SetPosterior
    spreads: dict[SetKey, tuple[tuple[JointCandidate, float], ...]]
    joint: tuple[tuple[JointCandidate, float], ...]
    #: Per observation: (lowest, highest) raw probability over the candidates it was read for,
    #: or None when no candidate could read it.
    ranges: tuple[tuple[float, float] | None, ...] = ()
    #: Per (item, ability, nature): the observations' likelihood, archetypes summed under
    #: their prior weights, in units where the likeliest candidate is 1.
    key_like: dict[SetKey, float] = field(default_factory=dict)

    def sp_probs(self) -> dict[str, float]:
        """The archetype labels' posterior probability over every set."""
        out: dict[str, float] = {}
        for cand, prob in self.joint:
            out[cand.label] = out.get(cand.label, 0.0) + prob
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))

    def best_spread(self, key: SetKey) -> JointCandidate | None:
        found = self.spreads.get(key)
        return max(found, key=lambda kv: (kv[1], kv[0].prior))[0] if found else None


def joint_candidates(
    posterior: SetPosterior,
    archetypes_for: Callable[[str], Sequence[SpreadArchetype]],
    ability_fallback: str | None = None,
) -> list[JointCandidate]:
    """Every (item, ability, nature) of ``posterior``'s sets crossed with its nature's SP
    archetypes, each key once (moves do not change a Speed or a damage roll)."""
    out: list[JointCandidate] = []
    seen: set[SetKey] = set()
    for one in posterior.sets:
        c = one.candidate
        key = (c.item, c.ability, c.nature)
        if key in seen:
            continue
        seen.add(key)
        for arch in archetypes_for(c.nature):
            out.append(JointCandidate(
                c.item, c.ability, c.nature, tuple(int(arch.sp.get(s, 0)) for s in STAT_IDS),
                arch.label, float(arch.weight), eval_ability=c.ability or ability_fallback,
                count=int(arch.count),
            ))
    return out


def joint_posterior(
    posterior: SetPosterior,
    candidates: Sequence[JointCandidate],
    raw: np.ndarray,
    eps: Sequence[float],
    noise: Sequence[float] | None = None,
) -> JointPosterior:
    """``posterior`` updated by the observations' raw probabilities.

    ``raw`` is ``(observations, candidates)``; NaN where an observation could not be read for
    a candidate (it then says nothing of it). Each observation's probability is mixed with
    noise, ``eps * u + (1 - eps) * p`` (``u`` from ``noise``, 1 when not given), the mixed
    values multiply across observations, the archetypes of one (item, ability, nature) are
    summed under their prior weights, and each set's probability is scaled by its key's sum
    and renormalised."""
    n = len(candidates)
    raw = np.asarray(raw, dtype=np.float64).reshape(-1, n) if n else np.zeros((0, 0))
    floors = np.asarray(list(eps), dtype=np.float64).reshape(-1, 1)
    if raw.shape[0] != floors.shape[0]:
        raise ValueError(f"{raw.shape[0]} observations but {floors.shape[0]} floors")
    noise_u = (np.ones_like(floors) if noise is None
               else np.asarray(list(noise), dtype=np.float64).reshape(-1, 1))
    ranges: list[tuple[float, float] | None] = []
    valid_rows = np.zeros(raw.shape[0], dtype=bool)
    for k, row in enumerate(raw):
        if n and not np.isnan(row).any():
            valid_rows[k] = True
            ranges.append((float(row.min()), float(row.max())))
        else:
            ranges.append(None)
    # Any partially-failed row is skipped for every candidate so summary and posterior agree.
    clean = np.where(valid_rows[:, None], raw, np.nan) if raw.shape[0] else raw
    floored = np.where(np.isnan(clean), 1.0,
                       floors * noise_u + (1.0 - floors) * np.clip(clean, 0.0, 1.0))
    log_like = np.log(floored).sum(axis=0) if raw.shape[0] else np.zeros(n)
    log_like -= float(log_like.max()) if n else 0.0
    like = np.exp(log_like)

    by_key: dict[SetKey, list[int]] = {}
    for i, cand in enumerate(candidates):
        by_key.setdefault(cand.set_key, []).append(i)
    key_like: dict[SetKey, float] = {}
    spreads: dict[SetKey, tuple[tuple[JointCandidate, float], ...]] = {}
    for key, idx in by_key.items():
        weights = np.array([candidates[i].prior for i in idx]) * like[idx]
        total = float(weights.sum())
        key_like[key] = total
        share = weights / total if total > 0 else np.full(len(idx), 1.0 / len(idx))
        spreads[key] = tuple(sorted(((candidates[i], float(s)) for i, s in zip(idx, share, strict=True)),
                                    key=lambda kv: (-kv[1], kv[0].label)))
    scaled = [(one, one.prob * key_like.get((one.candidate.item, one.candidate.ability,
                                              one.candidate.nature), 1.0))
              for one in posterior.sets]
    total = sum(v for _o, v in scaled)
    evidence = posterior.evidence * total
    if total <= 0.0:
        scaled = [(one, one.prob) for one in posterior.sets]
        total = sum(v for _o, v in scaled) or 1.0
        evidence = posterior.evidence
    # Stable on ties: sets the evidence cannot tell apart keep the prior's order.
    ranked = sorted(scaled, key=lambda kv: -kv[1])
    sets = tuple(replace(one, prob=v / total) for one, v in ranked)
    field_mass = sum(one.prob for one in sets if one.source == "field")
    new_post = replace(posterior, sets=sets, field_mass=field_mass, marginal_mass=1.0 - field_mass,
                       evidence=evidence)
    key_prob: dict[SetKey, float] = {}
    for one in sets:
        k = (one.candidate.item, one.candidate.ability, one.candidate.nature)
        key_prob[k] = key_prob.get(k, 0.0) + one.prob
    joint = sorted(
        ((cand, key_prob.get(key, 0.0) * share) for key, rows in spreads.items() for cand, share in rows),
        key=lambda kv: (-kv[1], str(kv[0].item), str(kv[0].ability), kv[0].nature, kv[0].label),
    )
    return JointPosterior(posterior.species, new_post, spreads, tuple(joint), tuple(ranges),
                          key_like=key_like)


def blank_set(reg: Regulation, species_id: str) -> OpponentSet:
    """A species the field does not show: its first ability, no item, neutral spread, no moves.

    The person has to enter the moves, so this is not solvable until they have."""
    found = reg.species[species_id]
    one = SampledSet(
        species=species_id, ability=to_id(found.abilities[0]), item=None, nature="Hardy",
        sp=neutral_spread(reg, species_id), moves=[],
    )
    return OpponentSet(one, "manual", 0, 0, (), "neutral", 0,
                       ["大会データに無い種族です。技・持ち物・性格・配分を入れてください"])


def apply_override(reg: Regulation, one: OpponentSet, patch: dict[str, Any]) -> OpponentSet:
    """A set with the person's fields replacing the estimate's. ``patch`` has any of
    ``ability`` ``item`` (``""``: none) ``nature`` ``moves`` ``sp``; what it names is
    validated as a roster member is, and listed in ``overridden``."""
    cur = one.set
    species = reg.species[cur.species]
    ability, item, nature = cur.ability, cur.item, cur.nature
    moves, sp = list(cur.moves), dict(cur.sp)
    changed = list(one.overridden)
    sp_source, sp_n = one.sp_source, one.sp_n

    def mark(name: str) -> None:
        if name not in changed:
            changed.append(name)

    if "ability" in patch:
        ability = to_id(patch["ability"])
        if ability not in {to_id(a) for a in species.abilities}:
            raise RankedError(f"{patch['ability']} は {species.name} の特性ではありません")
        mark("ability")
    if "item" in patch:
        item = to_id(patch["item"]) or None
        if item is not None and item not in reg.items:
            raise RankedError(f"持ち物 {patch['item']} はこの規則で使えません")
        mark("item")
    if "nature" in patch:
        if patch["nature"] not in reg.natures:
            raise RankedError(f"性格 {patch['nature']} を知りません")
        nature = str(patch["nature"])
        mark("nature")
    if "moves" in patch:
        moves = [to_id(m) for m in patch["moves"] if to_id(m)]
        if not 1 <= len(moves) <= reg.meta.max_move_count:
            raise RankedError(f"技は 1〜{reg.meta.max_move_count} 個です")
        if len(set(moves)) != len(moves):
            raise RankedError("同じ技が 2 回あります")
        bad = [m for m in moves if m not in reg.moves]
        if bad:
            raise RankedError(f"技 {', '.join(bad)} はこの規則で使えません")
        mark("moves")
    if "sp" in patch:
        sp = check_spread(reg, {**cur.sp, **patch["sp"]})
        sp_source, sp_n = "override", 0
        mark("sp")
    built = SampledSet(species=cur.species, ability=ability, item=item, nature=nature, sp=sp, moves=moves)
    return replace(one, set=built, kind="override" if one.kind != "manual" else "manual",
                   sp_source=sp_source, sp_n=sp_n, overridden=tuple(changed))


def opponent_roster(reg: Regulation, sets: Sequence[SampledSet], *, name: str = "相手（推定）",
                    event: str = EVENT_FILE) -> Roster:
    """The estimated six as the roster `humanplay.solve_entry` takes."""
    if len(sets) != reg.meta.team_size:
        raise RankedError(f"{len(sets)} 体です。{reg.meta.team_size} 体が要ります")
    for index, one in enumerate(sets):
        if not one.moves:
            raise RankedError(f"{index + 1} 体目（{reg.species[one.species].name}）の技がありません")
    return Roster(
        id="ranked-opponent", name=name, reg=reg, sets=[replace(s, moves=list(s.moves)) for s in sets],
        shown_stats=[None] * len(sets), source={"kind": "estimated", "event": event},
    )


# ----------------------------------------------------------------------------- the selection


def solve_ranked(
    reg: Regulation, mine: Roster, opponent: Roster, evaluate: Callable[..., Any], model: str,
    **kwargs: Any,  # noqa: ANN401
) -> BookEntry:
    """The selection of the pasted team against the estimated six: `humanplay.solve_entry`,
    unchanged, with the pasted team as the row player."""
    from .humanplay import solve_entry

    return solve_entry(reg, (mine, opponent), evaluate, model, **kwargs)


def solve_ranked_cts(
    reg: Regulation, mine: Roster, sheets: Sequence[tuple[float, Sequence[SampledSet]]],
    evaluate: Callable[..., Any], model: str, *, stage: str = "sm", seconds: float | None = None,
    key: str = "cts", player: str = "", **kwargs: Any,  # noqa: ANN401
) -> tuple[BookEntry, Any]:
    """Phase C-1: the selection of the pasted team against K weighted opposing sheets
    (`FieldPrior.worlds`), Bayesian over them, in the port (`selection.solve_selection_cts`:
    depth 1, then with ``stage="sm"`` an M-SM rectangle on the VPQ arm; no worker process). The
    entry's classes are the sheets; its ``model`` names the read. Also the read's report."""
    from .selection import SpreadClass, book_entry, solve_selection_cts

    classes = [SpreadClass(weight=float(w), sets=tuple(s), label=f"sheet{k}")
               for k, (w, s) in enumerate(sheets)]
    analysis, read = solve_selection_cts(reg, mine.sets, classes, evaluate, stage=stage, seconds=seconds,
                                         **kwargs)
    label = f"{model}+cts[{len(classes)}x{read.stage}]"
    return book_entry(analysis, key=key, player=player, model=label), read


def selection_summary(entry: BookEntry, reg: Regulation, mine: Sequence[SampledSet],
                      theirs: Sequence[SampledSet], loc: Any = None, *, top: int = 8) -> dict[str, Any]:  # noqa: ANN401
    """What the screen shows of a solved selection: both sides' selections by probability, how
    often each member is brought and led, and the value (our win probability)."""

    def name(one: SampledSet) -> str:
        return loc.species(one.species) if loc is not None else reg.species[one.species].name

    def side(six: Sequence[SampledSet], strategy: np.ndarray) -> dict[str, Any]:
        probs = np.asarray(strategy, dtype=np.float64)
        order = np.argsort(-probs, kind="stable")
        bring = [0.0] * len(six)
        lead = [0.0] * len(six)
        for sel, p in zip(entry.selections, probs, strict=True):
            for position, index in enumerate(sel):
                bring[index] += float(p)
                if position < 2:
                    lead[index] += float(p)
        return {
            "members": [{"species": name(s), "id": s.species, "bring": bring[i], "lead": lead[i]}
                        for i, s in enumerate(six)],
            "selections": [
                {"leads": [name(six[i]) for i in entry.selections[j][:2]],
                 "back": [name(six[i]) for i in entry.selections[j][2:]],
                 "indices": list(entry.selections[j]), "p": float(probs[j])}
                for j in order[:top] if probs[j] > 1e-9
            ],
        }

    # Several sheets (Phase C-1): the other side's selections at the sheets' weights.
    theirs_strategy = entry.their_strategies[0]
    if len(entry.their_strategies) > 1:
        w = np.asarray(entry.class_weights, dtype=np.float64)
        theirs_strategy = sum(float(wk) / float(w.sum()) * np.asarray(y, dtype=np.float64)
                              for wk, y in zip(w, entry.their_strategies, strict=True))
    return {
        "value": float(entry.value),
        "mine": side(mine, entry.our_strategy),
        "theirs": side(theirs, theirs_strategy),
        "seconds": float(entry.seconds),
        "model": entry.model,
        "notes": list(entry.notes),
    }

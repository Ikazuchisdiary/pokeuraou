"""True open team sheets with hidden SP (Wave 2, Project #2): one seat's read of the other
side's SP allocations (and, optionally, natures) from a public team sheet.

In Pokemon Champions an open team sheet (OTS) shows each Pokemon's species, item, ability,
four moves **and nature**; only the SP allocation (0..32 a stat, 66 in all, Reg M-D) is
hidden. So the default mode is ``sp`` (nature shown, SP hidden); ``nature+sp`` hides the
nature too and reads it from the tournament field, for a format that shows less.

`OtsSeatBelief` holds, per opposing species, a short list of **SP hypotheses** (nature, SP):

- the SP of one (species, nature) come from the field prior's pasted spreads
  (`rankedentry.FieldPrior.spreads`, S0): a Dirichlet backoff from (species, nature) to the
  species and from the species to its `neutral_spread` (``NATURE_PSEUDO`` /
  ``SPECIES_PSEUDO`` pseudo-counts), the ``hypotheses`` heaviest kept. On the honest player
  split of the Match Up Web pastes (60 eval teams scored against the other 21 players' 60)
  it puts the exact SP first for 80.3% of the Pokemon (`FieldPrior.spread_archetypes` 79.4%),
  in its top 4 for 84.7% (83.3%) and the Speed stat right for 86.7% (85.6%). An extra
  (species, nature, item) tier changed none of the three on that sparse pool (360 Pokemon)
  and used to be off by default on that sparse pool (360 Pokemon). With the wide VGCPastes
  pools shipped, ``+item`` (`SpBeliefConfig.item`) and ``+hp`` (`SpBeliefConfig.hp`) are on
  in `DEFAULT_SP_BELIEF` (``evidence+hp+item``): the sheet's item is public, so a
  (species, item, nature) tier sits above (species, nature) in the backoff (`ITEM_PSEUDO`)
  and separates, say, an Assault Vest set from a Choice Scarf one of the same species and
  nature;
- in ``nature+sp`` mode the natures are the field's posterior given the sheet's item,
  ability and moves (`FieldPrior.belief` observed), the ``MAX_NATURES`` likeliest, each
  crossed with its own SP hypotheses.

What the seat believes (``sp_belief=``, `sp_belief_config`):

- ``evidence`` (with ``+hp+item`` in `DEFAULT_SP_BELIEF`): the hypotheses reweighted by the
  Speed, damage and fixed-fraction HP evidence the game has shown
  (`cts_likelihood.extract_match_evidence`, ``midturn`` reading by default, scored by the Rust
  engine; `rankedentry.joint_posterior` is the update);
- ``prior``: the hypotheses at their prior weights, never updated;
- ``neutral``: all mass on the neutral spread (with the sheet's nature in ``sp`` mode, the
  field's likeliest one in ``nature+sp`` mode): the lower bound;
- ``oracle``: all mass on the true (nature, SP), through the very same hidden-SP path (the
  displayed HP, the worlds, the selection over sheets): the null control. Only this
  belief ever reads the sheet's true SP or nature; every other one is given a copy of the
  sheet with them masked out at construction.

`read` answers as `cts_belief.SeatBelief.read` does (`cts_belief.SpeciesCtsBelief` per
species, candidates heaviest first), so a `ctsmatch.CtsSeat` builds its worlds with
`cts_belief.set_combos` and its positions with `ctsmatch.public_position` unchanged;
`sheets` gives the K weighted sheets of the selection solve.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from . import sp_augment
from .cts_belief import CtsCandidateSet, SpeciesCtsBelief
from .cts_likelihood import EVIDENCE_READINGS, evidence_json
from .priors import SampledSet
from .rankedentry import (
    Candidate,
    FieldPrior,
    JointCandidate,
    Observation,
    RankedError,
    SetPosterior,
    UnknownSpecies,
    WeightedSet,
    check_spread,
    joint_posterior,
    neutral_spread,
    spread_label,
)
from .regulation import STAT_IDS, Regulation, to_id
from .stats import nature_multipliers, stats_from_sp

#: ``--ots-hidden``: what the sheet hides. ``sp`` (Champions: the nature is shown) or
#: ``nature+sp``.
OTS_MODES = ("sp", "nature+sp")
DEFAULT_MODE = "sp"
#: A `ctsmatch.CtsSeat`'s knowledge by mode (what a game line and a kifu's ``format`` say).
KNOWLEDGE = {"sp": "ots-sp", "nature+sp": "ots-nature-sp"}
#: ``sp_belief=``'s kinds; `DEFAULT_SP_BELIEF` when a condition leaves it out.
SP_BELIEFS = ("evidence", "prior", "oracle", "neutral")
DEFAULT_SP_BELIEF = "evidence+hp+item"
#: The SP hypotheses kept per (species, nature) before the evidence reweights them.
DEFAULT_HYPOTHESES = 8
#: The Dirichlet backoff's pseudo-counts: (species, nature) towards the species, the species
#: towards its neutral spread (measured on the player split, `ots_belief` docstring).
NATURE_PSEUDO = 0.25
SPECIES_PSEUDO = 0.5
#: ``+item``: the (species, item, nature) tier's pseudo-count towards (species, nature) (``itemp<x>``).
ITEM_PSEUDO = 0.5
#: ``nature+sp``: the natures kept per species, and the least probability one needs.
MAX_NATURES = 3
MIN_NATURE_PROB = 0.02
#: ``hp``'s noise floor per fixed-fraction HP change (`hp_evidence`): a change put down to the
#: wrong cause costs a hypothesis at most a factor of 1/eps.
DEFAULT_HP_EPS = 0.02


def parse_mode(text: str | None) -> str:
    """``sp`` or ``nature+sp`` (``nature-sp`` and ``nature_sp`` read as the latter)."""
    value = (text or DEFAULT_MODE).strip().lower().replace("-", "+").replace("_", "+")
    if value not in OTS_MODES:
        raise ValueError(f"an OTS hidden mode is one of {OTS_MODES}, not {text!r}")
    return value


@dataclass(frozen=True)
class SpBeliefConfig:
    """How a hidden-SP seat reads the other side's SP (``sp_belief=``).

    ``kind`` is one of `SP_BELIEFS`; ``evidence`` the reading of the Speed and damage
    evidence (`cts_likelihood.EVIDENCE_READINGS`); ``hypotheses`` the SP hypotheses kept per
    (species, nature)."""

    name: str = "evidence"
    kind: str = "evidence"
    evidence: str = "midturn"
    hypotheses: int = DEFAULT_HYPOTHESES
    #: Also score the fixed-fraction HP changes the per cent display showed (`hp_evidence`).
    hp: bool = False
    #: Their noise floor (`rankedentry.joint_posterior`'s ``eps``, noise 1).
    hp_eps: float = DEFAULT_HP_EPS
    #: Read an end-of-turn change without a recorded cause from the public state (records
    #: from before `ctsmatch.turn_seen` kept causes; `hp_evidence.extract_hp_evidence`).
    hp_infer: bool = False
    #: Leave unscored a fixed change right after a hit (`hp_evidence` docstring).
    hp_fresh: bool = False
    #: The mass of the basis spreads (`basis_spreads`) mixed into each nature's SP prior (0:
    #: none, the pasted spreads alone).
    basis: float = 0.0
    #: Add the (species, item, nature) tier above (species, nature) in the SP prior's backoff
    #: (``item``; `sp_distribution`'s ``item``). Off: the prior is exactly as before.
    item: bool = False
    #: Its pseudo-count towards the (species, nature) read (``itemp<x>``).
    item_pseudo: float = ITEM_PSEUDO
    #: Drop SP hypotheses that put points in an attacking stat the sheet's moves never use
    #: (``moves``; `sp_augment.dead_offense_stats`). Off: the prior is exactly as before.
    moves: bool = False


def sp_belief_config(spec: str | SpBeliefConfig | None) -> SpBeliefConfig:
    """A ``sp_belief=`` spec: ``evidence``, ``prior``, ``oracle`` or ``neutral``, then
    ``+``-joined knobs: ``ev_<reading>`` (``guard`` / ``midturn`` / ``legacy``), ``h<N>`` (the
    hypotheses kept per nature), ``hp`` (score the fixed-fraction HP changes), ``hpinfer``
    (``hp``, and read an end-of-turn change without a recorded cause from the public state),
    ``hpfresh`` (``hp``, but not a change right after a hit), ``hpeps<x>`` (their floor, e.g.
    ``hpeps0.02``), ``basis<x>`` (the basis spreads' mass, e.g. ``basis0.05``), ``item`` (an
    extra (species, item, nature) tier in the SP prior) and ``itemp<x>`` (``item``, with
    pseudo-count ``x`` > 0, e.g. ``itemp1``) and ``moves`` (drop spreads that
    invest in an attack the sheet's moves never use). None is `DEFAULT_SP_BELIEF`."""
    if isinstance(spec, SpBeliefConfig):
        return spec
    text = (spec or DEFAULT_SP_BELIEF).strip().lower()
    tokens = [t for t in text.split("+") if t]
    if not tokens or tokens[0] not in SP_BELIEFS:
        raise ValueError(f"an SP belief is one of {SP_BELIEFS} with +knobs, not {spec!r}")
    cfg = SpBeliefConfig(name=text, kind=tokens[0])
    for token in tokens[1:]:
        if token.startswith("ev_"):
            mode = token[3:]
            if mode not in EVIDENCE_READINGS:
                raise ValueError(f"{token!r} in SP belief {spec!r}: evidence is one of {EVIDENCE_READINGS}")
            cfg = replace(cfg, evidence=mode)
        elif token.startswith("h") and token[1:].isdigit() and int(token[1:]) >= 1:
            cfg = replace(cfg, hypotheses=int(token[1:]))
        elif token == "hp":
            cfg = replace(cfg, hp=True)
        elif token == "hpinfer":
            cfg = replace(cfg, hp=True, hp_infer=True)
        elif token == "hpfresh":
            cfg = replace(cfg, hp=True, hp_fresh=True)
        elif token.startswith("hpeps") and _fraction(token[5:]) is not None:
            cfg = replace(cfg, hp_eps=_fraction(token[5:]))
        elif token.startswith("basis") and _fraction(token[5:]) is not None:
            cfg = replace(cfg, basis=_fraction(token[5:]))
        elif token == "item":
            cfg = replace(cfg, item=True)
        elif token == "moves":
            cfg = replace(cfg, moves=True)
        elif token.startswith("itemp") and _positive(token[5:]) is not None:
            cfg = replace(cfg, item=True, item_pseudo=_positive(token[5:]))
        else:
            raise ValueError(f"unknown knob {token!r} in SP belief {spec!r} "
                             "(ev_<reading>, h<N>, hp, hpinfer, hpfresh, hpeps<x>, basis<x>, item, itemp<x>, "
                             "moves)")
    return cfg


def _fraction(text: str) -> float | None:
    """A knob's value in [0, 1), or None."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if 0.0 <= value < 1.0 else None


def _positive(text: str) -> float | None:
    """A knob's value above 0, or None."""
    try:
        value = float(text)
    except ValueError:
        return None
    return value if value > 0.0 and math.isfinite(value) else None


@dataclass(frozen=True, slots=True)
class SpHypothesis:
    """One (nature, SP) an opposing Pokemon may hold, with its prior probability."""

    nature: str
    sp: tuple[int, ...]
    prior: float
    #: `rankedentry.spread_label` of the SP under the nature.
    label: str
    #: Where the SP came from: ``pool-item``, ``pool-nature``, ``pool-species``, ``neutral``,
    #: ``basis`` or ``oracle``.
    source: str

    def sp_dict(self) -> dict[str, int]:
        return dict(zip(STAT_IDS, self.sp, strict=True))


def canonical_nature(reg: Regulation, nature: str | None) -> str:
    """The regulation's own spelling of a nature (a field may write ``modest``), or ``""``."""
    if not nature:
        return ""
    names = {to_id(k): k for k in reg.natures if k[:1].isupper()}
    return names.get(to_id(nature), nature)


def _legal(reg: Regulation, sp: tuple[int, ...]) -> bool:
    try:
        check_spread(reg, dict(zip(STAT_IDS, sp, strict=True)))
    except RankedError:
        return False
    return True


def sp_distribution(
    reg: Regulation, prior: FieldPrior | None, species_id: str, nature: str,
    *, hypotheses: int = DEFAULT_HYPOTHESES, item: str | None = None, item_pseudo: float = ITEM_PSEUDO,
    moves: Sequence[str] = (),
) -> list[tuple[tuple[int, ...], float, str]]:
    """(SP, probability, source) of one (species, nature), heaviest first, summing to 1: the
    pasted spreads of the species with that nature, backed off to the species' and to its
    neutral spread (Dirichlet, `NATURE_PSEUDO` and `SPECIES_PSEUDO`); spreads outside the
    regulation's bounds (`rankedentry.check_spread`) are never kept.

    ``item`` (an item id; None: off, the read above exactly) adds a tier on top: the pasted
    spreads with that nature *and* item, backed off to the (species, nature) read with
    ``item_pseudo`` pseudo-counts, so an item with no paste leaves (species, nature) as is.

    ``moves`` (empty: off, the read above exactly) drops every spread that puts points in an
    attacking stat the moves never use (`sp_augment.dead_offense_stats`) from every tier,
    the neutral spread's pseudo-count included. When nothing survives the read is the
    unfiltered one."""
    dead = sp_augment.dead_offense_stats(reg, moves) if moves else frozenset()
    if dead:
        out = _sp_distribution(reg, prior, species_id, nature, hypotheses, item, item_pseudo, dead)
        if out:
            return out
    return _sp_distribution(reg, prior, species_id, nature, hypotheses, item, item_pseudo, frozenset())


def _sp_distribution(
    reg: Regulation, prior: FieldPrior | None, species_id: str, nature: str,
    hypotheses: int, item: str | None, item_pseudo: float, dead: frozenset[str],
) -> list[tuple[tuple[int, ...], float, str]]:
    idx = [STAT_IDS.index(k) for k in dead]

    def ok(sp: tuple[int, ...]) -> bool:
        return all(sp[i] == 0 for i in idx)

    neutral = tuple(neutral_spread(reg, species_id)[k] for k in STAT_IDS)
    nature = canonical_nature(reg, nature)
    have = [(canonical_nature(reg, nat), tuple(int(v) for v in sp))
            for nat, sp in (prior.spreads.get(species_id, ()) if prior is not None else ())]
    items = prior.spread_item_ids(species_id) if prior is not None and item else []
    if item:
        rows = [(nat, sp, itm) for (nat, sp), itm in zip(
            have, items or [""] * len(have), strict=True) if _legal(reg, sp) and ok(sp)]
        have = [(nat, sp) for nat, sp, _itm in rows]
        item_sps = Counter(sp for nat, sp, itm in rows if nat == nature and itm == item)
    else:
        have = [(nat, sp) for nat, sp in have if _legal(reg, sp) and ok(sp)]
        item_sps = Counter()
    species = Counter(sp for _nat, sp in have)
    same = Counter(sp for nat, sp in have if nat == nature)
    n_species, n_same = sum(species.values()), sum(same.values())
    p_species = {sp: (species.get(sp, 0) + SPECIES_PSEUDO * (sp == neutral)) / (n_species + SPECIES_PSEUDO)
                 for sp in ({*species, neutral} if ok(neutral) else {*species})}
    p = {sp: (same.get(sp, 0) + NATURE_PSEUDO * p_species.get(sp, 0.0)) / (n_same + NATURE_PSEUDO)
         for sp in {*same, *p_species}}
    if item_sps:
        n_item = sum(item_sps.values())
        p = {sp: (item_sps.get(sp, 0) + item_pseudo * p.get(sp, 0.0)) / (n_item + item_pseudo)
             for sp in {*item_sps, *p}}
    ranked = sorted(p.items(), key=lambda kv: (-kv[1], kv[0]))[: max(1, hypotheses)]
    if not ranked:
        return []
    total = sum(v for _sp, v in ranked) or 1.0
    out = []
    for sp, v in ranked:
        source = ("pool-item" if item_sps.get(sp) else "pool-nature" if same.get(sp)
                  else "pool-species" if species.get(sp) else "neutral")
        out.append((sp, v / total, source))
    return out


#: The basis spreads kept per nature (`basis_spreads`).
BASIS_KEEP = 12


def basis_spreads(
    reg: Regulation, nature: str, *, keep: int = BASIS_KEEP, moves: Sequence[str] = (),
) -> list[tuple[tuple[int, ...], float]]:
    """Standard spreads a player may paste that no pool shows (``basis<x>``): two stats at the
    per-stat cap and the rest in a third (32/32/2 in Reg M-D), each weighted by how well it
    suits the nature (its raised stat capped x4; HP or Speed capped x2 each; the rest in HP,
    Defense or Sp. Def x2; nothing in its lowered stat, never both attacks capped), the
    ``keep`` heaviest, summing to 1. ``moves`` drops the spreads that invest in an attack the
    moves never use (`sp_augment.dead_offense_stats`), unless that leaves none."""
    cap, total = reg.meta.sp_per_stat_max, reg.meta.sp_limit
    rest = total - 2 * cap
    nat = reg.natures.get(canonical_nature(reg, nature))
    plus = nat.plus if nat is not None else None
    minus = nat.minus if nat is not None else None
    if rest < 0 or rest > cap:
        return []
    out: dict[tuple[int, ...], float] = {}
    for a in range(len(STAT_IDS)):
        for b in range(a + 1, len(STAT_IDS)):
            pair = {STAT_IDS[a], STAT_IDS[b]}
            if minus in pair or pair == {"atk", "spa"}:
                continue
            for c in range(len(STAT_IDS)):
                if c in (a, b) or (rest and STAT_IDS[c] == minus):
                    continue
                sp = [0] * len(STAT_IDS)
                sp[a] = sp[b] = cap
                sp[c] = rest
                w = 1.0
                w *= 4.0 if plus in pair else 1.0
                w *= 2.0 if "hp" in pair else 1.0
                w *= 2.0 if "spe" in pair else 1.0
                w *= 2.0 if STAT_IDS[c] in ("hp", "def", "spd") else 1.0
                key = tuple(sp)
                if _legal(reg, key):
                    out[key] = max(out.get(key, 0.0), w)
    dead = sp_augment.dead_offense_stats(reg, moves) if moves else frozenset()
    if dead:
        idx = [STAT_IDS.index(k) for k in dead]
        alive = {sp: w for sp, w in out.items() if all(sp[i] == 0 for i in idx)}
        out = alive or out
    ranked = sorted(out.items(), key=lambda kv: (-kv[1], kv[0]))[: max(0, keep)]
    norm = sum(w for _sp, w in ranked) or 1.0
    return [(sp, w / norm) for sp, w in ranked]


def nature_distribution(
    reg: Regulation, prior: FieldPrior | None, sheet: SampledSet, six: Sequence[str],
) -> list[tuple[str, float]]:
    """``nature+sp``: the natures a Pokemon of this sheet (species, item, ability, moves) may
    have, heaviest first, summing to 1: the field's posterior given the sheet, else the
    pasted spreads' natures of the species, else a guess from the moves' categories."""
    sid = to_id(sheet.species)
    table: dict[str, float] = {}
    if prior is not None and sid in prior.entries:
        try:
            belief = prior.belief(sid, [to_id(s) for s in six]).observe(Observation(
                moves=frozenset(to_id(m) for m in sheet.moves),
                item=to_id(sheet.item) if sheet.item else None,
                ability=to_id(sheet.ability) if sheet.ability else None))
            for one in belief.posterior().sets:
                if one.candidate.nature:
                    nat = canonical_nature(reg, one.candidate.nature)
                    table[nat] = table.get(nat, 0.0) + one.prob
        except (UnknownSpecies, RankedError):
            table = {}
    if not table and prior is not None:
        for nat, _sp in prior.spreads.get(sid, ()):
            if nat:
                nat = canonical_nature(reg, nat)
                table[nat] = table.get(nat, 0.0) + 1.0
    if not table:
        from .cts_belief import _fit_spread_for_moves

        nat, _sp = _fit_spread_for_moves(reg, None, sid, None, [to_id(m) for m in sheet.moves])
        table = {canonical_nature(reg, nat): 1.0}
    ranked = sorted(table.items(), key=lambda kv: (-kv[1], kv[0]))
    total = sum(v for _n, v in ranked) or 1.0
    kept = [(n, v / total) for n, v in ranked if v / total >= MIN_NATURE_PROB][:MAX_NATURES] or [
        (ranked[0][0], 1.0)]
    total = sum(v for _n, v in kept)
    return [(n, v / total) for n, v in kept]


def _public(sheet: SampledSet, mode: str, reg: Regulation) -> SampledSet:
    """The sheet as the other side sees it: the SP masked (the neutral spread stands in), the
    nature too in ``nature+sp`` mode."""
    sid = to_id(sheet.species)
    return replace(sheet, sp=neutral_spread(reg, sid),
                   nature=canonical_nature(reg, sheet.nature) if mode == "sp" else "")


class OtsSeatBelief:
    """One seat's read of the other side's hidden SP (and natures) under an open team sheet.

    ``sheet`` is the other side's whole OTS (six `SampledSet`). It is masked at construction
    (`_public`): only ``sp_belief=oracle`` keeps the true (nature, SP), as its one hypothesis."""

    def __init__(
        self, reg: Regulation, prior: FieldPrior | None, sheet: Sequence[SampledSet], *,
        mode: str = DEFAULT_MODE, config: str | SpBeliefConfig | None = None,
    ) -> None:
        self.reg = reg
        self.prior = prior
        self.mode = parse_mode(mode)
        self.config = sp_belief_config(config)
        self.knowledge = KNOWLEDGE[self.mode]
        self.public = {to_id(s.species): _public(s, self.mode, reg) for s in sheet}
        self.six = [to_id(s.species) for s in sheet]
        self._oracle = (
            {to_id(s.species): (s.nature, tuple(int(s.sp.get(k, 0)) for k in STAT_IDS)) for s in sheet}
            if self.config.kind == "oracle" else {})
        #: `cts_belief.SeatBelief`'s: no team-paste mixture under an open sheet.
        self.joint = None
        self.factors: dict[str, list[Any]] = {}
        self._hypotheses: dict[str, list[SpHypothesis]] = {}
        #: The last read's whole posterior per species (every hypothesis, heaviest first: what
        #: an offline replay scores), the observations it applied and the time it took.
        self.last_rows: dict[str, list[tuple[SpHypothesis, float]]] = {}
        self.last_ms = 0.0
        self.evidence_applied = 0
        #: Of those, the fixed-fraction HP changes (`hp_evidence`), in all and per species.
        self.hp_applied = 0
        self.last_hp: dict[str, int] = {}

    # -- the prior
    def hypotheses(self, sid: str) -> list[SpHypothesis]:
        """Species ``sid``'s (nature, SP) hypotheses at their prior weights, heaviest first."""
        got = self._hypotheses.get(sid)
        if got is not None:
            return got
        reg, cfg, public = self.reg, self.config, self.public[sid]
        if cfg.kind == "oracle":
            nature, sp = self._oracle[sid]
            got = [SpHypothesis(nature, sp, 1.0, spread_label(reg, sp, nature), "oracle")]
        else:
            natures = ([(public.nature, 1.0)] if self.mode == "sp"
                       else nature_distribution(reg, self.prior, public, self.six))
            if cfg.kind == "neutral":
                nature = natures[0][0]
                sp = tuple(neutral_spread(reg, sid)[k] for k in STAT_IDS)
                got = [SpHypothesis(nature, sp, 1.0, spread_label(reg, sp, nature), "neutral")]
            else:
                got = []
                for nature, p_nature in natures:
                    item = to_id(public.item) if cfg.item and public.item else None
                    moves = list(public.moves) if cfg.moves else ()
                    rows = {sp: (p_sp, source) for sp, p_sp, source in sp_distribution(
                        reg, self.prior, sid, nature, hypotheses=cfg.hypotheses, item=item,
                        item_pseudo=cfg.item_pseudo, moves=moves)}
                    if cfg.basis > 0.0:
                        mixed = {sp: ((1.0 - cfg.basis) * p, src) for sp, (p, src) in rows.items()}
                        for sp, w in basis_spreads(reg, nature, moves=moves):
                            p, src = mixed.get(sp, (0.0, "basis"))
                            mixed[sp] = (p + cfg.basis * w, src)
                        rows = mixed
                    for sp, (p_sp, source) in rows.items():
                        got.append(SpHypothesis(nature, sp, p_nature * p_sp,
                                                spread_label(reg, sp, nature), source))
                got.sort(key=lambda h: (-h.prior, h.nature, h.sp))
        self._hypotheses[sid] = got
        return got

    def sampled(self, sid: str, hyp: SpHypothesis) -> SampledSet:
        """The sheet of ``sid`` with ``hyp``'s nature and SP."""
        return replace(self.public[sid], nature=hyp.nature, sp=hyp.sp_dict())

    # -- the update
    def posterior(
        self, sid: str, evidence: Sequence[Any] | None, node: Any = None,  # noqa: ANN401
        hp_steps: Sequence[Any] | None = None,
    ) -> tuple[list[tuple[SpHypothesis, float]], Any, Any]:
        """``sid``'s hypotheses with their posterior probabilities (heaviest first, summing to
        1), the `rankedentry.JointPosterior` and the engine's scores (None without evidence).
        ``hp_steps`` (`hp_evidence.HpStep`) add a row per fixed-fraction HP change."""
        hyps = self.hypotheses(sid)
        hp_fixed = any(s.kind == "fixed" for s in hp_steps or ())
        if (not evidence and not hp_fixed) or len(hyps) < 2 or self.config.kind != "evidence":
            return [(h, h.prior) for h in hyps], None, None
        from .cts_likelihood import score

        public = self.public[sid]
        item = to_id(public.item) if public.item else None
        ability = to_id(public.ability) if public.ability else None
        by_nature: dict[str, float] = {}
        for h in hyps:
            by_nature[h.nature] = by_nature.get(h.nature, 0.0) + h.prior
        sets = tuple(
            WeightedSet(Candidate(ability, item, nature, tuple(sorted(public.moves)), 0), mass, "field")
            for nature, mass in sorted(by_nature.items(), key=lambda kv: (-kv[1], kv[0])))
        posterior = SetPosterior(sid, sets, 1.0, 0.0, len(sets))
        cands = [JointCandidate(item, ability, h.nature, h.sp, h.label, h.prior / by_nature[h.nature],
                                eval_ability=ability) for h in hyps]
        scored = score(self.reg, list(evidence or ()), cands, node)
        raw, eps, noise = scored.raw, list(scored.eps), list(scored.noise)
        if hp_fixed:
            from .hp_evidence import hp_rows

            maxhps = [int(stat_line(self.reg, sid, h.nature, h.sp)[0]) for h in hyps]
            rows, fixed = hp_rows(self.reg, list(hp_steps or ()), maxhps, fresh_only=self.config.hp_fresh)
            raw = np.vstack([raw.reshape(-1, len(cands)), rows])
            eps += [self.config.hp_eps] * len(fixed)
            noise += [1.0] * len(fixed)
        joint = joint_posterior(posterior, cands, raw, eps, noise)
        prob = {(c.nature, c.sp): p for c, p in joint.joint}
        out = [(h, float(prob.get((h.nature, h.sp), 0.0))) for h in hyps]
        total = sum(p for _h, p in out) or 1.0
        out = sorted(((h, p / total) for h, p in out), key=lambda hp: (-hp[1], -hp[0].prior, hp[0].sp))
        return out, joint, scored

    def read(  # noqa: PLR0913 - `cts_belief.SeatBelief.read`'s signature
        self, record: dict[str, Any], six: Sequence[str],
        fallbacks: dict[str, SampledSet] | None = None, *, particles: int,
        node: Any = None,  # noqa: ANN401
        overrides: dict[str, dict[str, Any]] | None = None,  # noqa: ARG002
        fallback_sheets: dict[str, dict[str, Any]] | None = None,  # noqa: ARG002
    ) -> dict[str, SpeciesCtsBelief]:
        """Each of ``six``'s `cts_belief.SpeciesCtsBelief` from ``record`` (a seat's record,
        everything before its last decision): the sheet's item, ability and moves (and
        nature in ``sp`` mode) as observed facts, the ``particles`` likeliest (nature, SP)
        as its candidates."""
        started = time.perf_counter()
        evidence: dict[str, list[Any]] = {}
        skipped: list[dict[str, Any]] = []
        if self.config.kind == "evidence" and record.get("decisions"):
            from .cts_likelihood import extract_match_evidence

            evidence, skipped = extract_match_evidence(
                record, self.reg, len(record["decisions"]), mode=self.config.evidence)
        hp: dict[str, list[Any]] = {}
        if self.config.kind == "evidence" and self.config.hp and record.get("decisions"):
            from .hp_evidence import extract_hp_evidence

            hp = extract_hp_evidence(record, self.reg, len(record["decisions"]), infer=self.config.hp_infer)
        out: dict[str, SpeciesCtsBelief] = {}
        applied = 0
        self.hp_applied = 0
        for sid in six:
            if sid not in self.public:
                continue
            ev = evidence.get(sid)
            rows, joint, scored = self.posterior(sid, ev, node, hp.get(sid))
            self.last_rows[sid] = rows
            self.last_hp[sid] = 0
            if joint is not None:
                applied += sum(1 for r in joint.ranges if r is not None)
                self.last_hp[sid] = sum(1 for r in joint.ranges[len(ev or ()):] if r is not None)
                self.hp_applied += self.last_hp[sid]
            out[sid] = self._species(sid, rows, particles, ev, joint, scored,
                                     [s for s in skipped if s.get("species") == sid])
        self.evidence_applied = applied
        self.last_ms = (time.perf_counter() - started) * 1000.0
        del fallbacks
        return out

    def _species(  # noqa: PLR0913
        self, sid: str, rows: list[tuple[SpHypothesis, float]], particles: int,
        evidence: Sequence[Any] | None, joint: Any, scored: Any,  # noqa: ANN401
        skipped: list[dict[str, Any]],
    ) -> SpeciesCtsBelief:
        public = self.public[sid]
        kept = rows[: max(1, particles)]
        candidates = [
            CtsCandidateSet(
                index=k, prob=float(p), count=0, sampled=self.sampled(sid, h), source=f"ots-{h.source}",
                spreads=[{"label": h.label, "sp": h.sp_dict(), "weight": round(float(p), 4),
                          "prior": round(h.prior, 4), "nature": h.nature}],
            )
            for k, (h, p) in enumerate(kept)
        ]
        labels: dict[str, float] = {}
        for h, p in rows:
            labels[h.label] = labels.get(h.label, 0.0) + p
        moves = [to_id(m) for m in public.moves]
        return SpeciesCtsBelief(
            species=sid, overlap_tier=0, prior_count=len(rows), consistent_count=len(rows),
            observed_moves=moves,
            observed_ability=to_id(public.ability) if public.ability else None,
            observed_item=to_id(public.item) if public.item else None,
            observed_mega=False, override_active=False, candidates=candidates,
            move_probs=[{"id": m, "prob": 1.0, "confirmed": True} for m in moves],
            item_probs=([{"id": to_id(public.item), "prob": 1.0, "confirmed": True}] if public.item else []),
            ability_probs=([{"id": to_id(public.ability), "prob": 1.0, "confirmed": True}]
                           if public.ability else []),
            other_prob=max(0.0, 1.0 - sum(c.prob for c in candidates)),
            notes=[],
            sp_probs=[{"label": k, "prob": round(v, 4)}
                      for k, v in sorted(labels.items(), key=lambda kv: (-kv[1], kv[0]))],
            joint=[{"nature": h.nature, "sp": h.sp_dict(), "label": h.label, "prob": round(float(p), 4)}
                   for h, p in rows[:8]],
            evidence=(evidence_json(list(evidence), scored, joint.ranges if joint is not None else ())
                      if evidence and scored is not None else []),
            evidence_skipped=list(skipped),
        )

    # -- the selection
    def sheets(self, k: int, *, particles: int | None = None) -> list[tuple[float, list[SampledSet]]]:
        """The ``k`` heaviest whole sheets of the six (in the sheet's order) at the prior
        weights, summing to 1: each species' ``particles`` likeliest hypotheses crossed. Exact
        top-``k`` of a product of independent factors: a beam of ``k`` loses none."""
        beam: list[tuple[float, list[SampledSet]]] = [(1.0, [])]
        for sid in self.six:
            hyps = self.hypotheses(sid)[: particles or len(self.hypotheses(sid))]
            total = sum(h.prior for h in hyps) or 1.0
            grown = [(w * h.prior / total, [*sets, self.sampled(sid, h)]) for w, sets in beam for h in hyps]
            grown.sort(key=lambda ws: -ws[0])
            beam = grown[: max(1, k)]
        total = sum(w for w, _s in beam) or 1.0
        return [(w / total, sets) for w, sets in beam]


def build_match_ots_belief(
    match: dict[str, Any], reg: Regulation, dec_idx: int, *,
    prior: FieldPrior | None = None, mode: str | None = None, belief: str | None = None,
    particles: int = 4, node: Any = None,  # noqa: ANN401
) -> dict[str, SpeciesCtsBelief]:
    """A kifu's hidden-SP read at decision ``dec_idx`` (`analysis`'s ``ots-sp`` branch): the
    opponent's sheet is the record's (``teamSheets[1].sheet``; its SP never read), the
    evidence only what was seen before ``dec_idx``. ``mode`` None reads the record's format
    (``ots-nature-sp``: natures hidden too)."""
    from .cts_belief import load_field_prior
    from .regulation import to_id as _id

    if mode is None:
        mode = "nature+sp" if match.get("format") == KNOWLEDGE["nature+sp"] else "sp"
    fp = prior if prior is not None else load_field_prior(reg.meta.format_id)[0]
    sheet_rows = (match.get("teamSheets") or [{}, {}])[1].get("sheet") or []
    sheet = []
    for m in sheet_rows:
        sid = _id(str(m.get("species") or ""))
        if sid not in reg.species:
            continue
        sheet.append(SampledSet(
            species=sid, ability=_id(str(m.get("ability") or "")),
            item=_id(str(m["item"])) if m.get("item") else None,
            nature=str(m.get("nature") or "Serious"), sp=neutral_spread(reg, sid),
            moves=[_id(str(x)) for x in m.get("moves") or ()]))
    seat = OtsSeatBelief(reg, fp, sheet, mode=mode, config=belief)
    record = {**match, "decisions": list((match.get("decisions") or [])[: max(0, dec_idx)])}
    return seat.read(record, [s.species for s in sheet], particles=particles, node=node)


def stat_line(
    reg: Regulation, species_id: str, nature: str, sp: dict[str, int] | Sequence[int],
) -> np.ndarray:
    """The level-50 stats (`STAT_IDS` order) of a species under a nature and SP."""
    values = [int(sp.get(k, 0)) for k in STAT_IDS] if isinstance(sp, dict) else [int(v) for v in sp]
    base = np.array(reg.species[species_id].base_stats, dtype=np.int64)
    return stats_from_sp(reg, base, np.array([values], dtype=np.int64),
                         nature_multipliers(reg, [nature or "Serious"]), level=50)[0]


__all__ = [
    "DEFAULT_HYPOTHESES",
    "DEFAULT_MODE",
    "DEFAULT_SP_BELIEF",
    "ITEM_PSEUDO",
    "KNOWLEDGE",
    "OTS_MODES",
    "SP_BELIEFS",
    "OtsSeatBelief",
    "SpBeliefConfig",
    "SpHypothesis",
    "build_match_ots_belief",
    "canonical_nature",
    "nature_distribution",
    "parse_mode",
    "sp_belief_config",
    "sp_distribution",
    "stat_line",
]

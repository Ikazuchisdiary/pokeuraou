"""Convert a `pokecam-kifu` JSON (from video extraction or pokemon_cam export) into a
`pokeuraou` `GameRecord` JSONL line that `tools/analyze.py --record` can open directly.

Supports both CTS (closed team sheets -- the default for ranked video recordings) and OTS
(open team sheets -- Paste / Roster JSON for tournaments or friendlies):

* **CTS mode** fills unseen opponent fields (ability, item, nature, SP, remaining moves)
  from the regulation's usage prior (`data/priors/`) and pool (`data/pool/`), then
  overrides every field observed in the kifu (moves used, revealed ability/item, Mega
  Evolution). Two analysis perspectives are available:
  - ``live`` (default): each turn's opponent knowledge reflects only what had been shown up
    to that turn, with unseen bench members left for `pokeuraou`'s hidden-bench belief.
  - ``postgame``: everything observed by the end of the match is revealed from turn 1.
* **OTS mode** takes a PokePaste or Roster JSON for the opponent and uses it verbatim.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .actions import side_actions
from .pool import find_pool, load_pool
from .position import Effect, Field, MoveSlot, Pokemon, Position, Side
from .priors import MetagamePrior, SampledSet, find_cached_chaos, load_chaos
from .regulation import STAT_IDS, Regulation, to_id
from .selfplay import _set_json
from .stats import nature_multipliers, stats_from_sp
from .teams import Roster, roster_from_data
from .video_kifu import RegulationDict

# ----------------------------------------------------------------------------- Team / Paste loaders

_PASTE_STAT_MAP = {"HP": "hp", "Atk": "atk", "Def": "def", "SpA": "spa", "SpD": "spd", "Spe": "spe"}


def parse_pokepaste(text: str, reg: Regulation) -> list[SampledSet]:
    """Parse a Showdown / PokePaste team text into `SampledSet` entries."""
    blocks = [b.strip() for b in re.split(r"\r?\n\s*\r?\n", text.strip()) if b.strip()]
    out: list[SampledSet] = []
    for block in blocks:
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if not lines:
            continue
        head = lines[0]
        item: str | None = None
        if "@" in head:
            head, raw_item = head.split("@", 1)
            item_id = to_id(raw_item.strip())
            item = item_id if item_id in reg.items else None
        # Strip gender (M)/(F) and nickname "Nick (Species)"
        head = re.sub(r"\s*\([MF]\)\s*$", "", head.strip())
        paren = re.search(r"\(([^()]+)\)\s*$", head)
        species_raw = paren.group(1) if paren else head
        species_id = to_id(species_raw)
        if species_id not in reg.species:
            raise ValueError(f"unknown species in paste: {species_raw!r}")
        sp_obj = reg.species[species_id]

        ability = to_id(sp_obj.abilities[0]) if sp_obj.abilities else ""
        nature = "Serious"
        sp = {k: 0 for k in STAT_IDS}
        moves: list[str] = []

        for line in lines[1:]:
            if line.startswith("Ability:"):
                ab = to_id(line.split(":", 1)[1].strip())
                if ab in reg.abilities:
                    ability = ab
            elif line.startswith("EVs:") or line.startswith("SPs:"):
                is_ev = line.startswith("EVs:")
                body = line.split(":", 1)[1]
                for part in body.split("/"):
                    m = re.match(r"\s*(\d+)\s+(HP|Atk|Def|SpA|SpD|Spe)\s*$", part.strip())
                    if m:
                        val = int(m.group(1))
                        stat = _PASTE_STAT_MAP[m.group(2)]
                        # Convert EV (0..252) -> Champions SP (0..32)
                        sp[stat] = min(32, (val + 4) // 8 if val > 0 else 0) if is_ev else min(32, val)
            elif line.endswith("Nature"):
                nat = line.split()[0].strip()
                if nat in reg.natures:
                    nature = nat
            elif line.startswith("-"):
                mv = to_id(line[1:].strip())
                if mv in reg.moves and mv not in moves:
                    moves.append(mv)
        if not moves:
            moves = ["protect"] if "protect" in reg.moves else [next(iter(reg.moves))]
        out.append(
            SampledSet(species=species_id, ability=ability, item=item, nature=nature, sp=sp, moves=moves[:4])
        )
    return out


def load_pokecam_party(path: Path, reg: Regulation) -> Roster:
    """Load a `pokemon_cam` party export (JSON array of `PartyPokemon` or wrapper dict)."""
    rdict = RegulationDict(reg)
    raw = json.loads(path.read_bytes().decode("utf-8"))
    entries = raw.get("party", raw) if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        raise ValueError(f"unsupported party JSON in {path}")
    sets: list[SampledSet] = []
    for entry in entries:
        sp_raw = entry.get("speciesNameEn") or entry.get("species") or entry.get("name") or ""
        sid = rdict.match_species(str(sp_raw))
        if not sid or sid not in reg.species:
            raise ValueError(f"cannot resolve species {sp_raw!r} in {path}")
        sp_obj = reg.species[sid]
        ab_raw = entry.get("ability") or ""
        ab = rdict.match_ability(str(ab_raw)) or (to_id(sp_obj.abilities[0]) if sp_obj.abilities else "")
        item_raw = entry.get("item") or ""
        item = rdict.match_item(str(item_raw)) if item_raw else None
        nature = str(entry.get("nature") or "Serious")
        if nature not in reg.natures:
            nature = "Serious"
        bonus = entry.get("statBonus") or entry.get("sp") or {}
        sp = {k: max(0, min(32, int(bonus.get(k, 0)))) for k in STAT_IDS}
        moves: list[str] = []
        for mv_raw in entry.get("moves") or []:
            mid = rdict.match_move(str(mv_raw))
            if mid and mid not in moves:
                moves.append(mid)
        if not moves:
            moves = ["protect"] if "protect" in reg.moves else [next(iter(reg.moves))]
        sets.append(SampledSet(species=sid, ability=ab, item=item, nature=nature, sp=sp, moves=moves[:4]))
    return Roster(
        id=path.stem,
        name=path.stem,
        reg=reg,
        sets=sets,
        shown_stats=[None] * len(sets),
        source={"kind": "pokemon_cam"},
    )


def load_team_any(path: Path, reg: Regulation) -> Roster:
    """Load a team from any supported format: pokeuraou Roster JSON, pokemon_cam party JSON, or PokePaste."""
    text = path.read_bytes().decode("utf-8")
    stripped = text.lstrip()
    if stripped.startswith("{") or stripped.startswith("["):
        data = json.loads(text)
        if isinstance(data, dict) and "team" in data:
            return roster_from_data(data, default_id=path.stem, where=str(path), reg=reg)
        return load_pokecam_party(path, reg)
    sets = parse_pokepaste(text, reg)
    return Roster(
        id=path.stem,
        name=path.stem,
        reg=reg,
        sets=sets,
        shown_stats=[None] * len(sets),
        source={"kind": "pokepaste"},
    )


# ----------------------------------------------------------------------------- CTS set completion


class PriorCompleter:
    """Fills unknown CTS set fields from the pool and Smogon chaos usage prior."""

    def __init__(self, reg: Regulation, *, pool_name: str = "regmc-matchupweb") -> None:
        self.reg = reg
        self.prior: MetagamePrior | None = None
        chaos = find_cached_chaos(reg.meta.format_id)
        if chaos is not None:
            self.prior = load_chaos(chaos, reg)
        # Pool sets indexed by species id (gives realistic Champions Reg M-C movesets & megas)
        self.pool_sets: dict[str, list[SampledSet]] = {}
        try:
            pool = load_pool(find_pool(pool_name), reg=reg)
            for team in pool.teams:
                for s in team.sets:
                    self.pool_sets.setdefault(s.species, []).append(s)
        except (FileNotFoundError, OSError, ValueError):
            pass

    def _base_species(self, sid: str) -> str:
        sp = self.reg.species.get(sid)
        if sp is not None and sp.is_mega and sp.changes_from:
            return to_id(sp.changes_from)
        return sid

    def _mega_stone_for(self, base_sid: str) -> str | None:
        for iid, item in self.reg.items.items():
            if item.mega_stone and base_sid in {to_id(k) for k in item.mega_stone}:
                return iid
        return None

    def complete_set(
        self,
        species_id: str,
        *,
        observed_moves: Sequence[str] = (),
        observed_ability: str | None = None,
        observed_item: str | None = None,
        observed_mega: bool = False,
        target_max_hp: int | None = None,
    ) -> SampledSet:
        """Build a legal `SampledSet` matching all observed facts and filling gaps from priors."""
        base_sid = self._base_species(species_id)
        if base_sid not in self.reg.species:
            raise ValueError(f"species {species_id!r} not in {self.reg.meta.format_id}")
        sp_obj = self.reg.species[base_sid]

        # 1. Start from best matching pool template if available
        template: SampledSet | None = None
        candidates = self.pool_sets.get(base_sid, [])
        if candidates:
            obs_mv_set = set(observed_moves)

            def score(cand: SampledSet) -> tuple[int, int, int]:
                mv_hits = len(obs_mv_set & set(cand.moves))
                item_hit = (
                    1
                    if (observed_item and cand.item == observed_item)
                    else (
                        1
                        if (
                            observed_mega
                            and cand.item
                            and self.reg.items.get(cand.item)
                            and self.reg.items[cand.item].mega_stone
                        )
                        else 0
                    )
                )
                ab_hit = 1 if (observed_ability and cand.ability == observed_ability) else 0
                return (mv_hits, item_hit, ab_hit)

            template = max(candidates, key=score)

        # 2. Fall back to Smogon chaos prior
        sp_prior = self.prior.species.get(base_sid) if self.prior is not None else None

        if template is not None:
            ability = template.ability
            item = template.item
            nature = template.nature
            sp = dict(template.sp)
            moves = list(template.moves)
        elif sp_prior is not None:
            ability = next(iter(sp_prior.abilities), to_id(sp_obj.abilities[0]))
            raw_item = next(iter(sp_prior.items), None)
            item = raw_item if (raw_item and raw_item in self.reg.items) else None
            top = sp_prior.top_spreads(1)
            if top:
                nature, spread_vals, _w = top[0]
                sp = {k: int(v) for k, v in zip(STAT_IDS, spread_vals, strict=True)}
            else:
                nature = "Serious"
                sp = {k: 0 for k in STAT_IDS}
            moves = [m for m in list(sp_prior.moves)[:4] if m in self.reg.moves]
        else:
            ability = to_id(sp_obj.abilities[0]) if sp_obj.abilities else ""
            item = None
            nature = "Serious"
            sp = {"hp": 20, "atk": 0, "def": 10, "spa": 16, "spd": 10, "spe": 10}
            moves = ["protect"] if "protect" in self.reg.moves else [next(iter(self.reg.moves))]

        # 3. Override with observed facts (strictly keeping legal pre-mega abilities/items)
        legal_abs = {to_id(a) for a in sp_obj.abilities}
        if observed_ability and observed_ability in legal_abs:
            ability = observed_ability
        elif ability not in legal_abs and sp_obj.abilities:
            ability = to_id(sp_obj.abilities[0])

        if observed_item and observed_item in self.reg.items:
            item = observed_item
        elif observed_mega and (
            not item or not (self.reg.items.get(item) and self.reg.items[item].mega_stone)
        ):
            stone = self._mega_stone_for(base_sid)
            if stone:
                item = stone

        # Merge observed moves to the front while keeping up to 4 unique legal moves
        merged_moves: list[str] = []
        for mv in list(observed_moves) + moves:
            if mv in self.reg.moves and mv not in merged_moves:
                merged_moves.append(mv)
            if len(merged_moves) == 4:
                break
        if not merged_moves:
            merged_moves = ["protect"] if "protect" in self.reg.moves else [next(iter(self.reg.moves))]

        # Adjust HP SP if exact ally maxhp was observed from the video
        if target_max_hp is not None:
            base_hp = sp_obj.base_stats[0]
            # Level 50 Champions formula: floor((2*base + 31)/2) + 60 + hp_sp
            zero_hp = (2 * base_hp + 31) // 2 + 60
            needed_sp = target_max_hp - zero_hp
            if 0 <= needed_sp <= self.reg.meta.sp_per_stat_max:
                sp["hp"] = needed_sp
                # Keep total SP <= sp_limit
                overflow = sum(sp.values()) - self.reg.meta.sp_limit
                if overflow > 0:
                    for stat in ("spd", "def", "atk", "spa", "spe"):
                        take = min(sp[stat], overflow)
                        sp[stat] -= take
                        overflow -= take
                        if overflow <= 0:
                            break

        return SampledSet(
            species=base_sid,
            ability=ability,
            item=item,
            nature=nature if nature in self.reg.natures else "Serious",
            sp=sp,
            moves=merged_moves,
        )


# ----------------------------------------------------------------------------- Position reconstruction


def _calc_max_hp(reg: Regulation, s: SampledSet) -> int:
    sp_obj = reg.species[s.species]
    base = np.array(sp_obj.base_stats, dtype=np.int64)
    spread = np.array([[s.sp.get(k, 0) for k in STAT_IDS]], dtype=np.int64)
    stats = stats_from_sp(reg, base, spread, nature_multipliers(reg, [s.nature]), level=reg.meta.level)
    return int(stats[0, 0])


def _make_pokemon(reg: Regulation, slot_idx: int, s: SampledSet) -> Pokemon:
    sp_obj = reg.species[s.species]
    maxhp = _calc_max_hp(reg, s)
    moves = [MoveSlot(id=m, pp=reg.moves[m].start_pp, maxpp=reg.moves[m].start_pp) for m in s.moves]
    return Pokemon(
        slot=slot_idx,
        species=s.species,
        base_species=s.species,
        types=sp_obj.types,
        ability=s.ability,
        nature=s.nature,
        moves=moves,
        hp=maxhp,
        maxhp=maxhp,
        level=reg.meta.level,
        item=s.item,
        base_item=s.item,
        sp=dict(s.sp),
    )


def _apply_mega(reg: Regulation, mon: Pokemon) -> None:
    if mon.is_mega:
        return
    target = reg.mega_target(mon.species, mon.item) if hasattr(reg, "mega_target") else None
    if target is None:
        # Fallback: find any mega forme whose changes_from matches mon.base_species
        for sid, sp in reg.species.items():
            if sp.is_mega and sp.changes_from and to_id(sp.changes_from) == mon.base_species:
                target = sid
                break
    if target and target in reg.species:
        msp = reg.species[target]
        mon.species = target
        mon.types = msp.types
        if msp.abilities:
            mon.ability = to_id(msp.abilities[0])
        mon.is_mega = True


def _percent_to_hp(pct: int, maxhp: int) -> int:
    if pct <= 0:
        return 0
    if pct >= 100:
        return maxhp
    return max(1, min(maxhp, int(round(maxhp * pct / 100.0))))


def _ensure_four(
    reg: Regulation,
    selected: Sequence[str],
    roster_six: Sequence[SampledSet],
) -> list[SampledSet]:
    """Order 4 SampledSets: observed/selected first, padded from the 6-mon roster to length 4."""
    by_sp = {s.species: s for s in roster_six}
    picked: list[SampledSet] = []
    seen: set[str] = set()
    for sid in selected:
        if sid in by_sp and sid not in seen:
            picked.append(by_sp[sid])
            seen.add(sid)
        if len(picked) == 4:
            return picked
    for s in roster_six:
        if s.species not in seen:
            picked.append(s)
            seen.add(s.species)
        if len(picked) == 4:
            return picked
    # Pad with legal dummy species from regulation if kifu saw < 4 and no 6-mon roster was given
    for sid, sp in reg.species.items():
        if sp.team_legal and not sp.is_mega and sid not in seen:
            picked.append(
                SampledSet(
                    species=sid,
                    ability=to_id(sp.abilities[0]) if sp.abilities else "",
                    item=None,
                    nature="Serious",
                    sp={k: 0 for k in STAT_IDS},
                    moves=["protect"] if "protect" in reg.moves else [next(iter(reg.moves))],
                )
            )
            seen.add(sid)
        if len(picked) == 4:
            break
    return picked


def _build_roster_six(
    reg: Regulation,
    completer: PriorCompleter,
    species_list: Sequence[str],
    observed: dict[str, dict[str, Any]],
    *,
    max_hp_map: dict[str, int] | None = None,
    name: str,
    roster_id: str,
) -> Roster:
    """Build a 6-member Roster from observed species + CTS prior completion."""
    seen: list[str] = []
    for sid in list(species_list) + list(observed.keys()):
        base = completer._base_species(sid)
        if base in reg.species and reg.species[base].team_legal and base not in seen:
            seen.append(base)
    # Pad to 6 if opponent had unseen bench members and no --foe-six was supplied
    for sid, sp in reg.species.items():
        if len(seen) >= 6:
            break
        if sp.team_legal and not sp.is_mega and sid not in seen:
            seen.append(sid)
    sets = []
    for sid in seen[:6]:
        obs = observed.get(sid) or {}
        sets.append(
            completer.complete_set(
                sid,
                observed_moves=obs.get("moves") or (),
                observed_ability=obs.get("ability"),
                observed_item=obs.get("item"),
                observed_mega=bool(obs.get("mega")),
                target_max_hp=(max_hp_map or {}).get(sid),
            )
        )
    return Roster(
        id=roster_id,
        name=name,
        reg=reg,
        sets=sets,
        shown_stats=[None] * len(sets),
        source={"kind": "cts-inferred"},
    )


def _best_choice_string(
    reg: Regulation,
    pos: Position,
    side_idx: int,
    turn_events: Sequence[dict[str, Any]],
) -> str | None:
    """Best-effort reconstruction of the Showdown choice string played on this turn."""
    side_name = "ally" if side_idx == 0 else "opponent"
    side = pos.sides[side_idx]
    actives = side.active_pokemon()
    # Map species -> first move used this turn
    used_move: dict[str, tuple[str, bool]] = {}
    mega_used_by: set[str] = set()
    for ev in turn_events:
        if ev.get("side") != side_name:
            continue
        sp = ev.get("species")
        if not sp:
            continue
        if ev["kind"] == "mega":
            mega_used_by.add(sp)
        elif ev["kind"] == "move" and sp not in used_move and ev.get("move"):
            used_move[sp] = (ev["move"], sp in mega_used_by)

    legal = side_actions(reg, pos, side_idx)
    if not legal or not used_move:
        return None

    # Score each legal SideAction by how many active slots match the observed move + mega
    best_action = None
    best_score = 0
    for act in legal:
        score = 0
        for slot_i, mon in enumerate(actives):
            if mon is None or slot_i >= len(act.slots):
                continue
            obs = used_move.get(mon.base_species)
            if obs is None:
                continue
            mv_id, did_mega = obs
            sa = act.slots[slot_i]
            if getattr(sa, "move_id", None) == mv_id:
                score += 10
                if bool(getattr(sa, "mega", False)) == did_mega:
                    score += 2
        if score > best_score:
            best_score = score
            best_action = act
    return best_action.to_choice() if best_action is not None else None


def kifu_to_record(
    kifu: dict[str, Any],
    reg: Regulation,
    *,
    own_roster: Roster | None = None,
    foe_roster: Roster | None = None,
    view: str = "live",
    pool_name: str = "regmc-matchupweb",
    label: str | None = None,
) -> dict[str, Any]:
    """Convert a `pokecam-kifu` dict into a `pokeuraou` `GameRecord` JSON dict.

    The returned dict includes inline ``teamSheets`` so `tools/analyze.py --record` can load
    it directly without the teams needing to live in a prebuilt pool.
    """
    if view not in ("live", "postgame"):
        raise ValueError(f"view must be 'live' or 'postgame', got {view!r}")

    completer = PriorCompleter(reg, pool_name=pool_name)
    notes: list[str] = list(kifu.get("warnings") or [])

    ally_info = kifu.get("ally") or {}
    foe_info = kifu.get("opponent") or {}
    ally_obs_all = ally_info.get("observed") or {}
    foe_obs_all = foe_info.get("observed") or {}

    # 1. Build 6-member rosters for both sides
    if own_roster is None:
        own_roster = _build_roster_six(
            reg,
            completer,
            ally_info.get("six") or ally_info.get("seen") or [],
            ally_obs_all,
            max_hp_map=ally_info.get("maxHp") or {},
            name="自分(推定)",
            roster_id="kifu-own",
        )
        notes.append("味方パーティ未指定のため、棋譜と使用率から仮補完しました（--own-team で厳密指定可）")

    foe_is_ots = foe_roster is not None
    if foe_roster is None:
        foe_roster = _build_roster_six(
            reg,
            completer,
            foe_info.get("six") or foe_info.get("seen") or [],
            foe_obs_all,
            name="相手(CTS推定)",
            roster_id="kifu-foe",
        )
        if len(foe_info.get("six") or []) < 6:
            notes.append(
                f"相手6体が未確定（観測 {len(foe_info.get('seen') or [])} 体）。"
                "--foe-six で6体指定すると裏の推定精度が上がります"
            )
        notes.append("相手シートは CTS モード（使用率仮定＋観測上書き）")

    # 2. Pick ordered 4-member teams (leads first)
    turns = kifu.get("turns") or []
    t1_slots = (turns[0].get("boardStart") or {}).get("slots") or {} if turns else {}
    ally_leads = [
        t1_slots[k]["species"]
        for k in ("ally_left", "ally_right")
        if k in t1_slots and t1_slots[k].get("species")
    ]
    foe_leads = [
        t1_slots[k]["species"]
        for k in ("opp_left", "opp_right")
        if k in t1_slots and t1_slots[k].get("species")
    ]

    ally_pick_species = list(ally_leads)
    for idx in ally_info.get("pick") or []:
        if 0 <= idx < len(own_roster.sets):
            sp = own_roster.sets[idx].species
            if sp not in ally_pick_species:
                ally_pick_species.append(sp)
    for sp in ally_info.get("seen") or []:
        if sp not in ally_pick_species:
            ally_pick_species.append(sp)

    foe_pick_species = list(foe_leads)
    for sp in foe_info.get("seen") or []:
        if sp not in foe_pick_species:
            foe_pick_species.append(sp)

    own_four = _ensure_four(reg, ally_pick_species, own_roster.sets)
    foe_four = _ensure_four(reg, foe_pick_species, foe_roster.sets)

    # 3. Walk turns, maintaining live battle state & building canonical Position per turn
    own_mons = [_make_pokemon(reg, i, s) for i, s in enumerate(own_four)]
    foe_mons = [_make_pokemon(reg, i, s) for i, s in enumerate(foe_four)]
    own_by_sp = {m.base_species: m for m in own_mons}
    foe_by_sp = {m.base_species: m for m in foe_mons}

    own_side = Side(id="p1", name=own_roster.name, active=[0, 1], pokemon=own_mons, slot_conditions=[[], []])
    foe_side = Side(id="p2", name=foe_roster.name, active=[0, 1], pokemon=foe_mons, slot_conditions=[[], []])
    for side_obj in (own_side, foe_side):
        side_obj.mega_capable_slots = [
            m.slot
            for m in side_obj.pokemon
            if m.item and reg.items.get(m.item) and reg.items[m.item].mega_stone
        ]
    for i in (0, 1):
        own_mons[i].active_index = i
        foe_mons[i].active_index = i

    field_state = Field()
    own_shown: set[str] = {m.base_species for m in own_mons[:2]}
    foe_shown: set[str] = {m.base_species for m in foe_mons[:2]}
    endured_exact_one: set[tuple[int, str]] = set()
    decisions: list[dict[str, Any]] = []

    def sync_active(side_obj: Side, left_sp: str | None, right_sp: str | None) -> None:
        by_sp = {m.base_species: m for m in side_obj.pokemon}
        for m in side_obj.pokemon:
            m.active_index = None
        new_active: list[int | None] = [None, None]
        for slot_i, sp in enumerate((left_sp, right_sp)):
            if sp and sp in by_sp:
                mon = by_sp[sp]
                new_active[slot_i] = mon.slot
                mon.active_index = slot_i
        # Keep previous active if OCR missed one slot
        for slot_i in (0, 1):
            if new_active[slot_i] is None:
                prev_idx = side_obj.active[slot_i]
                if prev_idx is not None and not side_obj.pokemon[prev_idx].fainted:
                    new_active[slot_i] = prev_idx
                    side_obj.pokemon[prev_idx].active_index = slot_i
        side_obj.active = new_active

    def set_side_cond(side_obj: Side, cid: str, active: bool, duration: int | None = None) -> None:
        side_obj.side_conditions = [c for c in side_obj.side_conditions if c.id != cid]
        if active:
            side_obj.side_conditions.append(Effect(id=cid, duration=duration))

    for turn_obj in turns:
        t_num = int(turn_obj.get("turn", len(decisions) + 1))
        board = turn_obj.get("boardStart") or {}
        slots = board.get("slots") or {}

        # Sync active Pokemon and observed HP from the select-screen snapshot
        sync_active(
            own_side,
            (slots.get("ally_left") or {}).get("species"),
            (slots.get("ally_right") or {}).get("species"),
        )
        sync_active(
            foe_side,
            (slots.get("opp_left") or {}).get("species"),
            (slots.get("opp_right") or {}).get("species"),
        )

        for key, side_obj in (
            ("ally_left", own_side),
            ("ally_right", own_side),
            ("opp_left", foe_side),
            ("opp_right", foe_side),
        ):
            sinfo = slots.get(key)
            if not sinfo:
                continue
            sp = sinfo.get("species")
            by_sp = own_by_sp if side_obj is own_side else foe_by_sp
            mon = by_sp.get(sp or "")
            if mon is None:
                continue
            if side_obj is own_side:
                own_shown.add(mon.base_species)
                if "hp" in sinfo and sinfo["hp"] is not None:
                    mon.hp = min(mon.maxhp, max(0, int(sinfo["hp"])))
                    mon.fainted = mon.hp <= 0
            else:
                foe_shown.add(mon.base_species)
                if "hpPercent" in sinfo and sinfo["hpPercent"] is not None:
                    pct = int(sinfo["hpPercent"])
                    if pct == 1 and (1, mon.base_species) in endured_exact_one:
                        mon.hp = 1
                    else:
                        mon.hp = _percent_to_hp(pct, mon.maxhp)
                        if pct > 1:
                            endured_exact_one.discard((1, mon.base_species))
                    mon.fainted = mon.hp <= 0

        # Sync field banner (authoritative remaining turns!)
        for fb in board.get("fieldBanner") or []:
            eff = fb.get("effect")
            rem = fb.get("remaining")
            if eff == "tailwind":
                if own_side.has_side_condition("tailwind"):
                    set_side_cond(own_side, "tailwind", True, rem or 4)
                elif foe_side.has_side_condition("tailwind"):
                    set_side_cond(foe_side, "tailwind", True, rem or 4)
                else:
                    set_side_cond(own_side, "tailwind", True, rem or 4)
            elif eff == "trickroom":
                field_state.pseudo_weather = [p for p in field_state.pseudo_weather if p.id != "trickroom"]
                field_state.pseudo_weather.append(Effect(id="trickroom", duration=rem or 5))
            elif eff in ("sunnyday", "raindance", "sandstorm", "snow"):
                field_state.weather = eff
                field_state.weather_duration = rem or 5
            elif eff in ("electricterrain", "grassyterrain", "mistyterrain", "psychicterrain"):
                field_state.terrain = eff
                field_state.terrain_duration = rem or 5

        pos = Position(
            format=reg.meta.format_id,
            sides=[own_side.copy(), foe_side.copy()],
            turn=t_num,
            field=field_state.copy(),
            request_state="move",
        )

        turn_events = turn_obj.get("events") or []
        own_chosen = _best_choice_string(reg, pos, 0, turn_events)
        foe_chosen = _best_choice_string(reg, pos, 1, turn_events)

        shown_snapshot = (
            [sorted(m.base_species for m in own_mons), sorted(m.base_species for m in foe_mons)]
            if view == "postgame"
            else [sorted(own_shown), sorted(foe_shown)]
        )
        decisions.append(
            {
                "turn": t_num,
                "kind": "move",
                "position": pos.to_json(),
                "ownActions": [],
                "ownPolicy": [],
                "foeActions": [],
                "foePolicy": [],
                "searchValue": None,
                "ownChosen": own_chosen,
                "foeChosen": foe_chosen,
                "shownIdentities": shown_snapshot,
            }
        )

        # Advance battle state through this turn's events for the next turn
        for ev in turn_events:
            kind = ev.get("kind")
            side_name = ev.get("side")
            sp = ev.get("species")
            side_obj = own_side if side_name == "ally" else (foe_side if side_name == "opponent" else None)
            by_sp = own_by_sp if side_obj is own_side else (foe_by_sp if side_obj is foe_side else {})
            mon = by_sp.get(sp or "")

            if kind == "mega" and side_obj is not None and mon is not None:
                _apply_mega(reg, mon)
                side_obj.mega_used = True
            elif kind == "move" and mon is not None and ev.get("move"):
                mv_id = ev["move"]
                mon.last_move = mv_id
                mon.active_move_actions += 1
                ms = mon.move_slot(mv_id)
                if ms is not None and ms.pp > 0:
                    ms.pp -= 1
                    ms.used = True
            elif kind == "stat-change" and mon is not None:
                for st, delta in (ev.get("changes") or {}).items():
                    nxt = max(-6, min(6, mon.boosts.get(st, 0) + int(delta)))
                    if nxt == 0:
                        mon.boosts.pop(st, None)
                    else:
                        mon.boosts[st] = nxt
            elif kind == "status" and mon is not None:
                mon.status = ev.get("status")
            elif kind == "type-change" and mon is not None and ev.get("types"):
                mon.types = tuple(ev["types"])
            elif kind == "item" and mon is not None:
                if ev.get("consumed"):
                    mon.item = None
                elif ev.get("item"):
                    mon.item = ev["item"]
            elif kind == "endured" and side_obj is not None and mon is not None:
                mon.hp = 1
                mon.fainted = False
                endured_exact_one.add((0 if side_obj is own_side else 1, mon.base_species))
            elif kind == "faint" and mon is not None:
                mon.hp = 0
                mon.fainted = True
                mon.active_index = None
                mon.boosts.clear()
                mon.volatiles.clear()
                if side_obj is not None:
                    endured_exact_one.discard((0 if side_obj is own_side else 1, mon.base_species))
            elif kind == "switch" and side_obj is not None and mon is not None:
                if ev.get("direction") == "in":
                    mon.active_move_actions = 0
                    mon.newly_switched = False
                    if side_obj is own_side:
                        own_shown.add(mon.base_species)
                    else:
                        foe_shown.add(mon.base_species)
                elif ev.get("direction") == "out":
                    mon.boosts.clear()
                    mon.volatiles.clear()
                    mon.types = reg.species[mon.species].types
            elif kind == "field":
                eff = ev.get("effect")
                active = bool(ev.get("active", True))
                if eff == "tailwind" and side_obj is not None:
                    set_side_cond(side_obj, "tailwind", active, 4 if active else None)
                elif eff in ("reflect", "lightscreen", "auroraveil") and side_obj is not None:
                    set_side_cond(side_obj, eff, active, 5 if active else None)
                elif eff == "trickroom":
                    field_state.pseudo_weather = [
                        p for p in field_state.pseudo_weather if p.id != "trickroom"
                    ]
                    if active:
                        field_state.pseudo_weather.append(Effect(id="trickroom", duration=5))
            elif kind == "hp-observed" and mon is not None:
                if side_obj is own_side and ev.get("hp") is not None:
                    mon.hp = min(mon.maxhp, max(0, int(ev["hp"])))
                elif side_obj is foe_side and ev.get("hpPercent") is not None:
                    mon.hp = _percent_to_hp(int(ev["hpPercent"]), mon.maxhp)

        # Decrement timed field/side durations at end of turn (overridden next turn if banner is visible)
        for side_obj in (own_side, foe_side):
            kept = []
            for cond in side_obj.side_conditions:
                if cond.duration is not None:
                    if cond.duration > 1:
                        kept.append(Effect(id=cond.id, duration=cond.duration - 1))
                else:
                    kept.append(cond)
            side_obj.side_conditions = kept

    result_map = {"win": 1.0, "lose": 0.0}
    outcome = result_map.get(str(kifu.get("result") or ""))

    mode_tag = "OTS" if foe_is_ots else f"CTS/{'実戦視点' if view == 'live' else '事後公開'}"
    source_name = label or str(kifu.get("sourceVideo") or "video")
    return {
        "kind": "pokecam-record",
        "label": f"{source_name} ({mode_tag})",
        "regulation": reg.meta.format_id,
        "information": "open" if view == "postgame" else "hidden-bench",
        "human": {"side": 0},
        "gameIndex": 0,
        "outcome": outcome,
        "turns": len(decisions),
        "leads": [ally_leads[:2], foe_leads[:2]],
        "teamSheets": [
            {
                "id": own_roster.id,
                "name": own_roster.name,
                "sheet": [_set_json(reg, s) for s in own_roster.sets],
            },
            {
                "id": foe_roster.id,
                "name": foe_roster.name,
                "sheet": [_set_json(reg, s) for s in foe_roster.sets],
            },
        ],
        "ownTeam": [_set_json(reg, s) for s in own_four],
        "foeTeam": [_set_json(reg, s) for s in foe_four],
        "decisions": decisions,
        "notes": notes,
    }


def _party_entries_to_roster(
    entries: Sequence[dict[str, Any]], reg: Regulation, *, name: str = "pokemon_cam"
) -> Roster:
    rdict = RegulationDict(reg)
    sets: list[SampledSet] = []
    for entry in entries:
        sp_raw = entry.get("speciesNameEn") or entry.get("species") or entry.get("name") or ""
        sid = rdict.match_species(str(sp_raw))
        if not sid or sid not in reg.species:
            continue
        sp_obj = reg.species[sid]
        ab_raw = entry.get("ability") or ""
        ab = rdict.match_ability(str(ab_raw)) or (to_id(sp_obj.abilities[0]) if sp_obj.abilities else "")
        item_raw = entry.get("item") or ""
        item = rdict.match_item(str(item_raw)) if item_raw else None
        nature = str(entry.get("nature") or "Serious")
        if nature not in reg.natures:
            nature = "Serious"
        bonus = entry.get("statBonus") or entry.get("sp") or {}
        sp = {k: max(0, min(32, int(bonus.get(k, 0)))) for k in STAT_IDS}
        moves: list[str] = []
        for mv_raw in entry.get("moves") or []:
            mid = rdict.match_move(str(mv_raw))
            if mid and mid not in moves:
                moves.append(mid)
        if not moves:
            moves = ["protect"] if "protect" in reg.moves else [next(iter(reg.moves))]
        sets.append(
            SampledSet(species=sid, ability=ab, item=item, nature=nature, sp=sp, moves=moves[:4])
        )
    return Roster(
        id=to_id(name) or "pokecam",
        name=name,
        reg=reg,
        sets=sets,
        shown_stats=[None] * len(sets),
        source={"kind": "pokemon_cam"},
    )


_CAM_WEATHER = {"Sun": "sunnyday", "Rain": "raindance", "Sand": "sandstorm", "Snow": "snow"}
_CAM_TERRAIN = {
    "Electric": "electricterrain",
    "Grassy": "grassyterrain",
    "Misty": "mistyterrain",
    "Psychic": "psychicterrain",
}
_CAM_STATUS = {"BRN": "brn", "PSN": "psn", "PAR": "par", "SLP": "slp", "FRZ": "frz"}


def pokecam_live_to_record(
    payload: dict[str, Any],
    reg: Regulation,
    *,
    pool_name: str = "regmc-matchupweb",
) -> dict[str, Any]:
    """Convert a live snapshot pushed by `pokemon_cam` (`POST /api/live`) into a GameRecord."""
    if payload.get("kind") == "pokecam-kifu":
        return kifu_to_record(payload, reg, pool_name=pool_name)

    rdict = RegulationDict(reg)
    completer = PriorCompleter(reg, pool_name=pool_name)
    notes: list[str] = []

    party_raw = payload.get("party") or []
    own_roster = _party_entries_to_roster(party_raw, reg, name="自分(PokéCam)")
    if len(own_roster.sets) < 4:
        raise ValueError("味方パーティが 4 体未満です（pokemon_cam のパーティタブで登録してください）")

    # Opponent roster: OTS paste if supplied, else CTS completion from visible + candidate info
    foe_ots_text = str(payload.get("foeOtsText") or "").strip()
    foe_is_ots = False
    foe_roster: Roster | None = None
    if foe_ots_text:
        ots_sets = parse_pokepaste(foe_ots_text, reg)
        if len(ots_sets) >= 4:
            foe_roster = Roster(
                id="pokecam-ots",
                name="相手(OTS)",
                reg=reg,
                sets=ots_sets[:6],
                shown_stats=[None] * min(len(ots_sets), 6),
                source={"kind": "pokepaste"},
            )
            foe_is_ots = True

    opps_raw = payload.get("opponents") or []
    allies_raw = payload.get("allies") or []

    foe_species_order: list[str] = []
    foe_obs: dict[str, dict[str, Any]] = {}
    foe_active_sps: list[str] = []
    foe_seen_sps: list[str] = []
    for o in opps_raw:
        sp_raw = o.get("speciesNameEn") or o.get("nameGuess") or o.get("name") or ""
        sid = rdict.match_species(str(sp_raw))
        if not sid:
            continue
        base_sid = completer._base_species(sid)
        if base_sid not in foe_species_order:
            foe_species_order.append(base_sid)
        moves = [m for mv in (o.get("moves") or []) if (m := rdict.match_move(str(mv)))]
        ab = rdict.match_ability(str(o.get("ability") or "")) if o.get("ability") else None
        it = rdict.match_item(str(o.get("item") or "")) if o.get("item") else None
        foe_obs[base_sid] = {
            "species": base_sid,
            "moves": moves,
            "ability": ab,
            "item": it,
            "mega": bool(o.get("isMega")),
        }
        if o.get("isActive"):
            if base_sid not in foe_active_sps:
                foe_active_sps.append(base_sid)
            if base_sid not in foe_seen_sps:
                foe_seen_sps.append(base_sid)
        elif o.get("seen") and base_sid not in foe_seen_sps:
            foe_seen_sps.append(base_sid)

    if foe_roster is None:
        foe_roster = _build_roster_six(
            reg,
            completer,
            foe_species_order,
            foe_obs,
            name="相手(CTS推定)",
            roster_id="pokecam-foe",
        )
        notes.append("相手シートは CTS モード（使用率仮定＋画面観測上書き）")

    # Resolve ally active & selection
    ally_active_sps: list[str] = []
    ally_selected_sps: list[str] = []
    for a in allies_raw:
        sp_raw = a.get("speciesNameEn") or a.get("nameGuess") or a.get("name") or ""
        sid = rdict.match_species(str(sp_raw))
        if not sid:
            continue
        base_sid = completer._base_species(sid)
        if a.get("isActive") and base_sid not in ally_active_sps:
            ally_active_sps.append(base_sid)
        if base_sid not in ally_selected_sps:
            ally_selected_sps.append(base_sid)
    for sp_raw in payload.get("allySelectionSpecies") or []:
        sid = rdict.match_species(str(sp_raw))
        if sid:
            base_sid = completer._base_species(sid)
            if base_sid not in ally_selected_sps:
                ally_selected_sps.append(base_sid)

    own_four = _ensure_four(reg, ally_active_sps + ally_selected_sps, own_roster.sets)
    foe_four = _ensure_four(reg, foe_active_sps + foe_seen_sps + foe_species_order, foe_roster.sets)

    own_mons = [_make_pokemon(reg, i, s) for i, s in enumerate(own_four)]
    foe_mons = [_make_pokemon(reg, i, s) for i, s in enumerate(foe_four)]
    own_by_sp = {m.base_species: m for m in own_mons}
    foe_by_sp = {m.base_species: m for m in foe_mons}

    own_side = Side(id="p1", name=own_roster.name, active=[0, 1], pokemon=own_mons, slot_conditions=[[], []])
    foe_side = Side(id="p2", name=foe_roster.name, active=[0, 1], pokemon=foe_mons, slot_conditions=[[], []])
    for side_obj in (own_side, foe_side):
        side_obj.mega_capable_slots = [
            m.slot
            for m in side_obj.pokemon
            if m.item and reg.items.get(m.item) and reg.items[m.item].mega_stone
        ]

    # Apply live HP / boosts / status / mega / active state to both sides
    for raw_list, side_obj, by_sp, is_ally in (
        (allies_raw, own_side, own_by_sp, True),
        (opps_raw, foe_side, foe_by_sp, False),
    ):
        for m in side_obj.pokemon:
            m.active_index = None
        actives: list[int | None] = []
        for entry in raw_list:
            sp_raw = entry.get("speciesNameEn") or entry.get("nameGuess") or entry.get("name") or ""
            sid = rdict.match_species(str(sp_raw))
            if not sid:
                continue
            mon = by_sp.get(completer._base_species(sid))
            if mon is None:
                continue
            if entry.get("isMega"):
                _apply_mega(reg, mon)
                side_obj.mega_used = True
            if is_ally and entry.get("hpActual") is not None:
                mon.hp = min(mon.maxhp, max(0, int(entry["hpActual"])))
            elif entry.get("hpPercent") is not None:
                pct = int(round(float(entry["hpPercent"])))
                mon.hp = _percent_to_hp(1 if (pct == 0 and entry.get("isActive")) else pct, mon.maxhp)
            mon.fainted = mon.hp <= 0
            st = _CAM_STATUS.get(str(entry.get("statusCondition") or ""))
            mon.status = st
            boosts = entry.get("boosts") or {}
            mon.boosts = {
                k: int(v)
                for k, v in boosts.items()
                if k in ("atk", "def", "spa", "spd", "spe") and int(v) != 0
            }
            if entry.get("types"):
                mon.types = tuple(str(t) for t in entry["types"])
            if entry.get("isActive") and not mon.fainted and len(actives) < 2:
                mon.active_index = len(actives)
                actives.append(mon.slot)
        while len(actives) < 2:
            nxt = next((m for m in side_obj.pokemon if m.active_index is None and not m.fainted), None)
            if nxt is None:
                actives.append(None)
            else:
                nxt.active_index = len(actives)
                actives.append(nxt.slot)
        side_obj.active = actives

    # Apply field & side conditions
    fld_raw = payload.get("field") or {}
    tw_raw = payload.get("tailwind") or {}
    field_state = Field()
    w = _CAM_WEATHER.get(str(fld_raw.get("weather") or ""))
    if w:
        field_state.weather = w
        field_state.weather_duration = 5
    ter = _CAM_TERRAIN.get(str(fld_raw.get("terrain") or ""))
    if ter:
        field_state.terrain = ter
        field_state.terrain_duration = 5
    if fld_raw.get("isTrickRoom"):
        field_state.pseudo_weather.append(Effect(id="trickroom", duration=5))
    if tw_raw.get("ally"):
        own_side.side_conditions.append(Effect(id="tailwind", duration=4))
    if tw_raw.get("opponent"):
        foe_side.side_conditions.append(Effect(id="tailwind", duration=4))
    for key, cid, target_side in (
        ("allyReflect", "reflect", own_side),
        ("allyLightScreen", "lightscreen", own_side),
        ("allyAuroraVeil", "auroraveil", own_side),
        ("opponentReflect", "reflect", foe_side),
        ("opponentLightScreen", "lightscreen", foe_side),
        ("opponentAuroraVeil", "auroraveil", foe_side),
    ):
        if fld_raw.get(key):
            target_side.side_conditions.append(Effect(id=cid, duration=5))

    turn_num = max(1, int(payload.get("turn") or 1))
    pos = Position(
        format=reg.meta.format_id,
        sides=[own_side, foe_side],
        turn=turn_num,
        field=field_state,
        request_state="move",
    )
    own_shown = sorted(m.base_species for m in own_mons)
    foe_shown = sorted(
        set(foe_seen_sps) | {m.base_species for m in foe_side.active_pokemon() if m is not None}
    )
    mode_tag = "OTS" if foe_is_ots else "CTS/ライブ"
    return {
        "kind": "pokecam-live",
        "label": f"PokéCam ライブ ({mode_tag})",
        "regulation": reg.meta.format_id,
        "information": "hidden-bench",
        "human": {"side": 0},
        "gameIndex": 0,
        "outcome": None,
        "turns": turn_num,
        "leads": [
            [m.base_species for m in own_side.active_pokemon() if m is not None],
            [m.base_species for m in foe_side.active_pokemon() if m is not None],
        ],
        "teamSheets": [
            {
                "id": own_roster.id,
                "name": own_roster.name,
                "sheet": [_set_json(reg, s) for s in own_roster.sets],
            },
            {
                "id": foe_roster.id,
                "name": foe_roster.name,
                "sheet": [_set_json(reg, s) for s in foe_roster.sets],
            },
        ],
        "ownTeam": [_set_json(reg, s) for s in own_four],
        "foeTeam": [_set_json(reg, s) for s in foe_four],
        "decisions": [
            {
                "turn": turn_num,
                "kind": "move",
                "position": pos.to_json(),
                "ownActions": [],
                "ownPolicy": [],
                "foeActions": [],
                "foePolicy": [],
                "searchValue": None,
                "ownChosen": None,
                "foeChosen": None,
                "shownIdentities": [own_shown, foe_shown],
            }
        ],
        "notes": notes,
    }


def write_record_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """Write GameRecord JSONL as LF UTF-8 bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    path.write_bytes(lines.encode("utf-8"))


__all__ = [
    "PriorCompleter",
    "kifu_to_record",
    "load_pokecam_party",
    "load_team_any",
    "parse_pokepaste",
    "pokecam_live_to_record",
    "write_record_jsonl",
]

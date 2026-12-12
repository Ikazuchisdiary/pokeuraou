"""Strategic coach: an exact counterfactual decomposition of one decision's root game.

A coach bundle (``CoachTurnBundle``, plain JSON) holds a decision's root game in one normal
form, whatever read produced it (the Bayesian M-SM CTS root, separately read CTS worlds,
an OTS-SP read, hidden-bench completions or one exact world):

* ``K`` opponent worlds with weights ``w_k`` (summing to 1), each with its own position;
* our menu ``ours`` (``m`` rows) and the union of the opponent's menus ``theirs``
  (``n`` columns), with ``avail[k, j]`` saying whether world ``k`` plays column ``j``;
* ``P[k, i, j]``: our win probability when we play row ``i`` and world ``k`` plays ``j``;
* our equilibrium mixture ``x`` and each world's reply ``y_k`` (zero off ``avail[k]``).

Every number `explain_turn_coach` reports is a sum of terms of that one game, so the parts
(per world, per opponent column, per category) add up to the whole exactly. Nothing is
estimated outside it; the turn facts come from the engine (`studio_api.simulate_what_if`).
"""

from __future__ import annotations

import base64
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .names import Localiser, localiser
from .position import Position
from .regulation import Regulation

COACH_SCHEMA = "pokeuraou-coach-v1"

#: Moves a column counts as a Protect-like line (`categoryBreakdown` ``foeProtect``).
PROTECT_MOVES = frozenset({
    "protect", "detect", "spikyshield", "kingsshield", "banefulbunker", "silktrap",
    "burningbulwark", "wideguard", "quickguard", "endure",
})
#: The categories `actionReadBreakEven.categories` reports, with their labels.
CATEGORY_LABELS = {"switch": "相手の交代択", "protect": "相手のまもる系択"}

#: A turn simulator: (reg, position dict, own choice, foe choice, loc, own side) -> outcome.
Simulator = Callable[..., dict[str, Any]]


def normalize_choice(text: str) -> str:
    """A choice string as `humanplay.parse_choice` compares it (whitespace around commas)."""
    return ", ".join(" ".join(part.split()) for part in str(text).strip().split(","))


def encode_prices(prices: np.ndarray) -> str:
    """``(K, m, n)`` prices as base64 little-endian float64."""
    arr = np.ascontiguousarray(np.asarray(prices, dtype="<f8"))
    return base64.b64encode(arr.tobytes()).decode("ascii")


def decode_prices(b64: str, k: int, m: int, n: int) -> np.ndarray:
    flat = np.frombuffer(base64.b64decode(b64), dtype="<f8")
    if flat.size != k * m * n:
        raise ValueError(f"pricesB64 holds {flat.size} values, not {k}x{m}x{n}")
    return flat.reshape(k, m, n).astype(np.float64)


def sets_of(pos: Position, side: int) -> dict[str, dict[str, Any]]:
    """Each Pokemon of ``side`` in ``pos`` by base species: its set as the position holds it."""
    out: dict[str, dict[str, Any]] = {}
    for mon in pos.sides[side].pokemon:
        out[mon.base_species] = {
            "item": mon.item or mon.base_item,
            "ability": mon.ability,
            "nature": mon.nature,
            "sp": dict(mon.sp),
            "moves": [ms.id for ms in mon.moves],
        }
    return out


# ----------------------------------------------------------------------------- building a bundle


@dataclass
class CoachWorldInput:
    """One opponent world as a bundle builder takes it."""

    label: str
    weight: float
    position: Position
    tags: list[str] = field(default_factory=list)


def make_bundle(
    *,
    side: int,
    turn: int,
    ours: Sequence[str],
    theirs: Sequence[str],
    strategy: Sequence[float] | np.ndarray,
    worlds: Sequence[CoachWorldInput],
    prices: np.ndarray,
    foe_strategies: np.ndarray,
    avail: np.ndarray | None = None,
    foe_choices: Sequence[Sequence[str | None]] | None = None,
    played_choice: str | None = None,
    foe_played_choice: str | None = None,
    source: str = "",
) -> dict[str, Any]:
    """A `CoachTurnBundle` dict. ``prices`` is ``(K, m, n)`` in ``side``'s win probability;
    ``foe_strategies`` ``(K, n)``; ``foe_choices[k][j]`` world ``k``'s own string for column
    ``j`` (None: ``theirs[j]``). Weights, ``x`` and each ``y_k`` (on ``avail[k]``) are
    normalised here."""
    k_n, m, n = len(worlds), len(ours), len(theirs)
    p = np.asarray(prices, dtype=np.float64)
    if p.shape != (k_n, m, n):
        raise ValueError(f"prices are {p.shape}, not {(k_n, m, n)}")
    on = np.ones((k_n, n), dtype=bool) if avail is None else np.asarray(avail, dtype=bool)
    if on.shape != (k_n, n):
        raise ValueError(f"avail is {on.shape}, not {(k_n, n)}")
    w = np.asarray([max(0.0, float(wd.weight)) for wd in worlds], dtype=np.float64)
    if k_n == 0 or w.sum() <= 0:
        raise ValueError("a coach bundle needs at least one world of positive weight")
    w = w / w.sum()
    x = np.maximum(np.asarray(strategy, dtype=np.float64).reshape(-1), 0.0)
    if x.size != m or x.sum() <= 0:
        raise ValueError(f"strategy has {x.size} entries summing to {x.sum()}, menu {m}")
    x = x / x.sum()
    ys = np.where(on, np.maximum(np.asarray(foe_strategies, dtype=np.float64), 0.0), 0.0)
    if ys.shape != (k_n, n):
        raise ValueError(f"foe strategies are {ys.shape}, not {(k_n, n)}")
    for k in range(k_n):
        tot = ys[k].sum()
        if tot > 0:
            ys[k] /= tot
        elif on[k].any():
            ys[k] = on[k] / on[k].sum()
    you = 1 - side
    out_worlds = []
    for k, wd in enumerate(worlds):
        fc = list(foe_choices[k]) if foe_choices is not None else [None] * n
        out_worlds.append({
            "label": wd.label,
            "weight": float(w[k]),
            "tags": list(wd.tags),
            "sets": sets_of(wd.position, you),
            "position": wd.position.to_json(),
            "avail": [bool(a) for a in on[k]],
            "foeStrategy": [float(v) for v in ys[k]],
            "foeChoices": [c if c is not None and c != theirs[j] else None for j, c in enumerate(fc)],
        })
    value = float(sum(w[k] * float(x @ np.where(on[k], p[k], 0.0) @ ys[k]) for k in range(k_n)))
    return {
        "schema": COACH_SCHEMA,
        "side": int(side),
        "turn": int(turn),
        "source": source,
        "ours": [str(c) for c in ours],
        "theirs": [str(c) for c in theirs],
        "strategy": [float(v) for v in x],
        "value": value,
        "playedChoice": normalize_choice(played_choice) if played_choice else None,
        "foePlayedChoice": normalize_choice(foe_played_choice) if foe_played_choice else None,
        "worlds": out_worlds,
        "pricesB64": encode_prices(p),
    }


def _legal_by_choice(reg: Regulation, pos: Position, side: int) -> dict[str, Any]:
    from .actions import side_actions

    return {a.to_choice(): a for a in side_actions(reg, pos, side)}


def union_columns(
    reg: Regulation, positions: Sequence[Position], menus: Sequence[Sequence[str]], you: int,
) -> tuple[list[str], list[list[str | None]], list[dict[str, int]]]:
    """The union of per-world menus by `engine_deepen.world_key` (moves by id, switches by
    species), first seen first: the union's strings, each world's own string per column,
    and each world's string -> column map."""
    from .engine_deepen import world_key

    keys: dict[tuple, int] = {}
    theirs: list[str] = []
    per_world: list[dict[int, str]] = []
    index_of: list[dict[str, int]] = []
    for pos, menu in zip(positions, menus, strict=True):
        legal = _legal_by_choice(reg, pos, you)
        mine: dict[int, str] = {}
        idx: dict[str, int] = {}
        for ch in menu:
            act = legal.get(ch)
            key = world_key(act) if act is not None else ("raw", ch)
            if key not in keys:
                keys[key] = len(theirs)
                theirs.append(ch)
            mine[keys[key]] = ch
            idx[ch] = keys[key]
        per_world.append(mine)
        index_of.append(idx)
    foe_choices = [[mine.get(j) for j in range(len(theirs))] for mine in per_world]
    return theirs, foe_choices, index_of


def _strings_by_key(
    reg: Regulation, positions: Sequence[Position], theirs: Sequence[str], avail: np.ndarray, you: int,
) -> list[list[str | None]]:
    """Each world's own string for the union's columns (a CTS root's union came from the
    first world that offers each column, `engine_deepen.union_menus`)."""
    from .engine_deepen import world_key

    legal = [_legal_by_choice(reg, pos, you) for pos in positions]
    by_key = [{world_key(a): ch for ch, a in lg.items()} for lg in legal]
    out: list[list[str | None]] = [[None] * len(theirs) for _ in positions]
    for j, ch in enumerate(theirs):
        first = next((k for k in range(len(positions)) if avail[k, j]), 0)
        act = legal[first].get(ch)
        if act is None:
            continue
        key = world_key(act)
        for k in range(len(positions)):
            if avail[k, j]:
                out[k][j] = by_key[k].get(key, ch)
    return out


def bundle_from_world_game(
    reg: Regulation,
    *,
    side: int,
    turn: int,
    worlds: Sequence[Any],  # cts_belief.CtsWorld
    game: Any,  # cts_belief.WorldGame
    world_results: Sequence[Any],  # analysis.Result
    played_choice: str | None = None,
    foe_played_choice: str | None = None,
) -> dict[str, Any]:
    """Path B: worlds read one by one and solved together (`cts_belief.solve_world_game`).
    A world whose completions were solved as types is held as its averaged matrix and its
    completions' mixed reply."""
    you = 1 - side
    positions = [w.position for w in worlds]
    theirs, foe_choices, index_of = union_columns(
        reg, positions, [list(r.theirs) for r in world_results], you)
    k_n, m, n = len(worlds), len(game.rows), len(theirs)
    prices = np.zeros((k_n, m, n))
    ys = np.zeros((k_n, n))
    avail = np.zeros((k_n, n), dtype=bool)
    for k, r in enumerate(world_results):
        mat = np.asarray(game.world_mats[k], dtype=np.float64)
        yk = np.asarray(game.col_strategies[k], dtype=np.float64)
        for jj, ch in enumerate(r.theirs):
            j = index_of[k][ch]
            prices[k, :, j] = mat[:, jj]
            ys[k, j] += yk[jj]
            avail[k, j] = True
    inputs = [CoachWorldInput(w.label, float(game.weights[k]), w.position, list(w.diff_tags))
              for k, w in enumerate(worlds)]
    return make_bundle(
        side=side, turn=turn, ours=game.rows, theirs=theirs, strategy=game.eq.row_strategy,
        worlds=inputs, prices=prices, foe_strategies=ys, avail=avail, foe_choices=foe_choices,
        played_choice=played_choice, foe_played_choice=foe_played_choice, source="cts-worlds",
    )


def bundle_from_q_source(
    reg: Regulation,
    *,
    side: int,
    turn: int,
    ours: Sequence[str],
    theirs: Sequence[str],
    strategy: Sequence[float] | np.ndarray,
    q_source: tuple[Any, ...],
    worlds: Sequence[CoachWorldInput],
    match_by_key: bool = False,
    played_choice: str | None = None,
    foe_played_choice: str | None = None,
) -> dict[str, Any]:
    """Paths A and C: a read's root (`humanplay.SolvedMove.q_source`) over its worlds.

    ``("deepened", snapshot, weights, me)``: the port's root prices in ``me``'s orientation
    (side 1's win probability is ``1 + p``), ``x``, each world's ``ys`` and ``avail``.
    ``("node", mats, weights)``: the depth-1 node's matrices in side 0's units, each world's
    reply solved here (`solve_bayesian`). ``worlds`` are the root's types in order;
    ``match_by_key`` maps a column to each world's own string by `world_key` (CTS worlds,
    whose move slots differ), else the column's string stands in every world."""
    kind = q_source[0]
    m, n = len(ours), len(theirs)
    if kind == "deepened":
        from . import engine_deepen

        _kind, snapshot, weights, me = q_source
        if me != side:
            raise ValueError(f"the root was read from side {me}, not {side}")
        if not snapshot or "prices" not in snapshot:
            raise ValueError("the root snapshot has no prices")
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        eq, mats = engine_deepen._equilibrium(snapshot, w, m, n)  # noqa: SLF001
        prices = np.stack([np.asarray(p, dtype=np.float64) if me == 0 else 1.0 + np.asarray(p)
                           for p in mats])
        ys = np.stack([np.asarray(y, dtype=np.float64) for y in eq.col_strategies])
        raw_avail = snapshot.get("avail")
        avail = (np.asarray(raw_avail, dtype=bool) if raw_avail is not None
                 else np.ones((len(w), n), dtype=bool))
        x = np.asarray(snapshot.get("x", strategy), dtype=np.float64)
        source = "deepened"
    elif kind == "node":
        from .equilibrium import solve_bayesian

        _kind, built, weights = q_source
        w = np.asarray(weights, dtype=np.float64)
        w = w / w.sum()
        mats0 = [np.asarray(mt, dtype=np.float64) for mt in built]
        prices = np.stack([mt if side == 0 else 1.0 - mt.T for mt in mats0])
        eq = solve_bayesian(list(prices), w)
        ys = np.stack([np.asarray(y, dtype=np.float64) for y in eq.col_strategies])
        avail = np.ones((len(w), n), dtype=bool)
        x = np.asarray(strategy, dtype=np.float64)
        source = "node"
    else:
        raise ValueError(f"unknown root source {kind!r}")
    if prices.shape != (len(worlds), m, n):
        raise ValueError(f"root prices are {prices.shape}, not {(len(worlds), m, n)}")
    foe_choices = (_strings_by_key(reg, [wd.position for wd in worlds], theirs, avail, 1 - side)
                   if match_by_key else None)
    return make_bundle(
        side=side, turn=turn, ours=ours, theirs=theirs, strategy=x, worlds=worlds,
        prices=prices, foe_strategies=ys, avail=avail, foe_choices=foe_choices,
        played_choice=played_choice, foe_played_choice=foe_played_choice, source=source,
    )


def cts_world_summaries(
    reg: Regulation, bundle: dict[str, Any], *, loc: Localiser | None = None,
) -> list[dict[str, Any]]:
    """``analysis.ctsWorlds`` rows from a bundle: each world's equilibrium win rate, the
    played row's there, and its most likely reply."""
    game = CoachGame.from_bundle(bundle)
    loc_obj = loc or localiser(reg, "ja")
    played_i = game.ours.index(game.played) if game.played in game.ours else None
    rows = []
    for k, wd in enumerate(game.worlds):
        pk = np.where(game.avail[k], game.P[k], 0.0)
        yk = game.Y[k]
        j = int(np.argmax(yk))
        ch = game.foe_choice(k, j)
        rows.append({
            "label": wd.get("label", ""),
            "weight": round(float(game.w[k]), 4),
            "winRate": round(float(game.x @ pk @ yk), 4),
            **({"playedWinRate": round(float(pk[played_i] @ yk), 4)} if played_i is not None else {}),
            "topFoeChoice": ch,
            "topFoeLabel": _label(reg, game.position(k), 1 - game.side, ch, loc_obj),
            "topFoeProb": round(float(yk[j]), 4),
        })
    return rows


# ----------------------------------------------------------------------------- reading a bundle


@dataclass
class CoachGame:
    """A bundle decoded to arrays."""

    side: int
    turn: int
    ours: list[str]
    theirs: list[str]
    x: np.ndarray
    w: np.ndarray
    P: np.ndarray  # noqa: N815 - the game's matrix
    Y: np.ndarray  # noqa: N815
    avail: np.ndarray
    worlds: list[dict[str, Any]]
    played: str | None
    foe_played: str | None
    _positions: dict[int, Position] = field(default_factory=dict, repr=False)

    @classmethod
    def from_bundle(cls, bundle: dict[str, Any]) -> CoachGame:
        try:
            ours = [str(c) for c in bundle["ours"]]
            theirs = [str(c) for c in bundle["theirs"]]
            worlds = list(bundle["worlds"])
            k_n, m, n = len(worlds), len(ours), len(theirs)
            if not k_n or not m or not n:
                raise ValueError("a coach bundle needs worlds, rows and columns")
            prices = decode_prices(str(bundle["pricesB64"]), k_n, m, n)
            w = np.asarray([float(wd["weight"]) for wd in worlds], dtype=np.float64)
            avail = np.asarray([[bool(a) for a in wd["avail"]] for wd in worlds], dtype=bool)
            ys = np.asarray([[float(v) for v in wd["foeStrategy"]] for wd in worlds], dtype=np.float64)
            x = np.asarray([float(v) for v in bundle["strategy"]], dtype=np.float64)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"not a coach bundle: {exc}") from exc
        if avail.shape != (k_n, n) or ys.shape != (k_n, n) or x.shape != (m,):
            raise ValueError("a coach bundle's arrays do not match its menus")
        if w.sum() <= 0:
            raise ValueError("a coach bundle's world weights sum to zero")
        ys = np.where(avail, ys, 0.0)
        played = bundle.get("playedChoice")
        foe_played = bundle.get("foePlayedChoice")
        return cls(
            side=int(bundle.get("side", 0)), turn=int(bundle.get("turn", 0)), ours=ours,
            theirs=theirs, x=x / max(x.sum(), 1e-12), w=w / w.sum(), P=prices, Y=ys, avail=avail,
            worlds=worlds, played=normalize_choice(played) if played else None,
            foe_played=normalize_choice(foe_played) if foe_played else None,
        )

    @property
    def masked(self) -> np.ndarray:
        """``P`` with the columns a world does not play zeroed."""
        return np.where(self.avail[:, None, :], self.P, 0.0)

    def world_ev(self) -> np.ndarray:
        """``(K, m)``: each row's value in each world against that world's reply."""
        return np.einsum("kij,kj->ki", self.masked, self.Y)

    def row_ev(self) -> np.ndarray:
        return self.w @ self.world_ev()

    @property
    def value(self) -> float:
        return float(self.row_ev() @ self.x)

    def position(self, k: int) -> Position:
        if k not in self._positions:
            self._positions[k] = Position.from_json(self.worlds[k]["position"])
        return self._positions[k]

    def foe_choice(self, k: int, j: int) -> str:
        own = (self.worlds[k].get("foeChoices") or [None] * len(self.theirs))
        got = own[j] if j < len(own) else None
        return str(got) if got else self.theirs[j]


def _label(reg: Regulation, pos: Position, side: int, choice: str, loc: Localiser) -> str:
    from .match_store import _choice_label_ja

    return _choice_label_ja(reg, pos, side, choice, loc)


def action_tags(reg: Regulation, pos: Position, side: int, choice: str) -> list[str]:
    """``switch`` / ``protect`` / ``mega`` / ``attack`` for a choice of ``side`` at ``pos``
    (empty when it does not parse there)."""
    from .actions import MoveAction, SwitchAction, side_actions
    from .humanplay import parse_choice

    try:
        act = parse_choice(choice, side_actions(reg, pos, side))
    except ValueError:
        return []
    tags: list[str] = []
    if any(isinstance(sa, SwitchAction) for sa in act.slots):
        tags.append("switch")
    if any(isinstance(sa, MoveAction) and sa.move_id in PROTECT_MOVES for sa in act.slots):
        tags.append("protect")
    if any(isinstance(sa, MoveAction) and sa.mega for sa in act.slots):
        tags.append("mega")
    if "switch" not in tags and "protect" not in tags:
        tags.append("attack")
    return tags


@dataclass
class Decomposition:
    """Hand B against baseline A, cell by cell (raw, unrounded)."""

    i_b: int
    pi_a: np.ndarray
    p_a: np.ndarray  # (K, n): A's payoff against each column
    p_b: np.ndarray  # (K, n)
    delta_cell: np.ndarray  # (K, n), zero off avail
    delta_world: np.ndarray  # (K,)
    contrib: np.ndarray  # (K, n)
    ev_delta: float


def decompose(game: CoachGame, i_b: int, pi_a: np.ndarray) -> Decomposition:
    """``EV(B) - EV(A) = sum_k w_k sum_j y_k[j] (P_B[k, j] - P_A[k, j])``, every term kept."""
    p_a = np.einsum("i,kij->kj", pi_a, game.P)
    p_b = game.P[:, i_b, :]
    delta_cell = np.where(game.avail, p_b - p_a, 0.0)
    delta_world = np.einsum("kj,kj->k", game.Y, delta_cell)
    contrib = game.w[:, None] * game.Y * delta_cell
    return Decomposition(i_b, pi_a, p_a, p_b, delta_cell, delta_world, contrib,
                         float(game.w @ delta_world))


def linear_break_even(delta_s: float, delta_not_s: float) -> tuple[str, float | None, bool]:
    """Where ``p * delta_s + (1 - p) * delta_not_s`` crosses zero on ``[0, 1]``: the
    direction (``at_least``: B overtakes when ``p`` is at least the root), the root, and
    whether it lies in ``[0, 1]``."""
    direction = "at_least" if delta_s > delta_not_s else "at_most"
    if abs(delta_s - delta_not_s) <= 1e-9:
        return direction, None, False
    p_star = -delta_not_s / (delta_s - delta_not_s)
    if 0.0 <= p_star <= 1.0:
        return direction, p_star, True
    return direction, None, False


def subset_break_even(game: CoachGame, dec: Decomposition, members: Sequence[int]) -> dict[str, Any] | None:
    """The belief break-even of a set of worlds ``S``: the weight on ``S`` (the rest scaled in
    proportion) at which B and A are worth the same. None when ``w_S`` is 0 or 1."""
    mask = np.zeros(len(game.w), dtype=bool)
    mask[list(members)] = True
    w_s = float(game.w[mask].sum())
    if w_s <= 1e-12 or w_s >= 1.0 - 1e-12:
        return None
    delta_s = float(game.w[mask] @ dec.delta_world[mask]) / w_s
    delta_not = float(game.w[~mask] @ dec.delta_world[~mask]) / (1.0 - w_s)
    direction, p_star, feasible = linear_break_even(delta_s, delta_not)
    return {"currentWeight": w_s, "deltaS": delta_s, "deltaNotS": delta_not,
            "direction": direction, "breakEvenWeight": p_star, "feasible": feasible}


def column_break_even(game: CoachGame, dec: Decomposition, j: int) -> dict[str, Any] | None:
    """How often the opponent must play column ``j`` (every world that offers it moving
    ``alpha`` of its reply onto it, the rest held in proportion) for B to catch A."""
    k_j = game.avail[:, j]
    w_j = float(game.w[k_j].sum())
    if w_j <= 1e-9:
        return None
    cur = float(game.w[k_j] @ game.Y[k_j, j])
    gain = float(game.w[k_j] @ (dec.delta_cell[k_j, j] - dec.delta_world[k_j]))
    if_played = float(game.w[k_j] @ dec.delta_cell[k_j, j]) / w_j
    if dec.ev_delta >= -1e-6:
        alpha, feasible, prob = 0.0, True, cur
    elif gain > 1e-9 and -dec.ev_delta / gain <= 1.0:
        alpha = -dec.ev_delta / gain
        feasible, prob = True, (1.0 - alpha) * cur + alpha * w_j
    else:
        alpha, feasible, prob = None, False, None
    return {"column": j, "currentProb": cur, "availableMass": w_j, "gain": gain,
            "payoffDeltaIfPlayed": if_played, "alpha": alpha, "breakEvenProb": prob,
            "feasible": feasible}


def _r(v: float | None, nd: int = 4) -> float | None:
    return None if v is None else round(float(v), nd)


def _resolve_baseline(
    game: CoachGame, v: np.ndarray, baseline: str,
) -> tuple[str, np.ndarray, int, int | None]:
    """(kind, pi_A, representative row, the row when A is one row)."""
    m = len(game.ours)
    spec = (baseline or "best").strip()
    if spec in ("", "best"):
        i_best = int(np.argmax(v + 1e-9 * game.x))
        return "best", np.eye(m)[i_best], i_best, i_best
    if spec == "equilibrium":
        rep = max(range(m), key=lambda i: (game.x[i], v[i]))
        return "equilibrium", game.x.copy(), rep, None
    want = normalize_choice(spec)
    if want not in game.ours:
        raise ValueError(f"baseline {spec!r} は候補手にありません")
    i_a = game.ours.index(want)
    return "choice", np.eye(m)[i_a], i_a, i_a


def _pick_candidate(game: CoachGame, v: np.ndarray, candidate: str | None) -> int:
    if candidate is not None and str(candidate).strip():
        want = normalize_choice(candidate)
        if want not in game.ours:
            raise ValueError(f"candidateChoice {candidate!r} は候補手にありません")
        return game.ours.index(want)
    if game.played in game.ours:
        return game.ours.index(game.played)
    i_best = int(np.argmax(v + 1e-9 * game.x))
    others = [i for i in range(len(game.ours)) if i != i_best]
    if not others:
        return 0
    return max(others, key=lambda i: (game.x[i], v[i]))


def _choice_rows(game: CoachGame, v: np.ndarray) -> list[tuple[int, float]]:
    """Rows sorted as the choices list shows them, with each row's EV loss."""
    value = float(v @ game.x)
    rows = [(i, max(0.0, value - float(v[i]))) for i in range(len(game.ours))]
    rows.sort(key=lambda t: (-float(game.x[t[0]]), t[1]))
    return rows


def choices_table(reg: Regulation, bundle: dict[str, Any], *, loc: Localiser | None = None) -> dict[str, Any]:
    """Every row of a bundle's menu: its equilibrium probability, EV, EV loss, rank, grade."""
    from .match_store import _grade_played_move

    game = CoachGame.from_bundle(bundle)
    loc_obj = loc or localiser(reg, "ja")
    v = game.row_ev()
    pos0 = game.position(0)
    choices = []
    for rank, (i, loss) in enumerate(_choice_rows(game, v), start=1):
        choices.append({
            "choice": game.ours[i],
            "label": _label(reg, pos0, game.side, game.ours[i], loc_obj),
            "prob": _r(game.x[i]),
            "ev": _r(v[i]),
            "evLoss": _r(loss),
            "rank": rank,
            "grade": _grade_played_move(float(game.x[i]), loss),
            "isPlayed": game.ours[i] == game.played,
        })
    return {"turn": game.turn, "equilibriumWinRate": _r(float(v @ game.x)),
            "playedChoice": game.played, "choices": choices}


def _outcome_diffs(
    cand: dict[str, Any], base: dict[str, Any], side: int, loc: Localiser,
) -> list[dict[str, Any]]:
    """What differs between two outcomes of the same world and column: who faints, large HP
    gaps, and who moves first."""
    diffs: list[dict[str, Any]] = []
    c_sides = (cand.get("primary") or {}).get("sides") or []
    b_sides = (base.get("primary") or {}).get("sides") or []
    for s_idx, (c_rows, b_rows) in enumerate(zip(c_sides, b_sides, strict=False)):
        who = "ally" if s_idx == side else "opponent"
        b_by = {r.get("slot"): r for r in b_rows}
        for c in c_rows:
            b = b_by.get(c.get("slot"))
            if b is None or c.get("wasFainted"):
                continue
            sp = str(c.get("baseSpecies") or c.get("species") or "")
            sp_ja = loc.species(sp) or sp
            if bool(c.get("fainted")) != bool(b.get("fainted")):
                diffs.append({"kind": "faint_diff", "side": who, "species": sp, "speciesJa": sp_ja,
                              "candidate": "fainted" if c.get("fainted") else "survived",
                              "baseline": "fainted" if b.get("fainted") else "survived"})
                continue
            c_pct, b_pct = int(c.get("hpPct") or 0), int(b.get("hpPct") or 0)
            if abs(c_pct - b_pct) >= 20:
                diffs.append({"kind": "hp_diff", "side": who, "species": sp, "speciesJa": sp_ja,
                              "candidatePct": c_pct, "baselinePct": b_pct, "deltaPct": c_pct - b_pct})
    c_order = cand.get("actionOrder") or []
    b_order = base.get("actionOrder") or []
    if c_order:
        first = c_order[0]
        b_first = b_order[0] if b_order else None
        same = b_first is not None and all(
            b_first.get(k) == first.get(k) for k in ("side", "slot", "species"))
        if not same:
            sp = str(first.get("species") or "")
            diffs.append({"kind": "first_mover", "side": "ally" if first.get("side") == side else "opponent",
                          "species": sp, "speciesJa": loc.species(sp) or sp,
                          "moveName": first.get("moveName"), "speed": first.get("speed")})
    return diffs


def _turn_facts(
    reg: Regulation, game: CoachGame, k: int, cand_choice: str, base_choice: str, foe_choice: str,
    loc: Localiser, simulate: Simulator,
) -> dict[str, Any] | None:
    """Both hands' turn against one column in world ``k`` (its own position). An engine that
    is missing stops the request (`EngineUnavailable`); a refused or unreadable turn is None."""
    from .engine_client import EngineRefused

    pos_dict = game.worlds[k]["position"]
    try:
        cand = simulate(reg, pos_dict, cand_choice, foe_choice, loc=loc, own_side=game.side)
        base = cand if base_choice == cand_choice else simulate(
            reg, pos_dict, base_choice, foe_choice, loc=loc, own_side=game.side)
    except (ValueError, KeyError, TypeError, EngineRefused):
        return None
    return {"candidateOutcome": cand, "baselineOutcome": base,
            "keyDiffs": _outcome_diffs(cand, base, game.side, loc)}


def _feature_label(loc: Localiser, sp: str, kind: str, fid: str) -> str:
    name = {"item": loc.item, "ability": loc.ability, "move": loc.move}[kind](fid) or fid
    return f"{loc.species(sp) or sp}: {name}"


def explain_turn_coach(  # noqa: C901, PLR0912, PLR0913, PLR0915 - one report, in its order
    reg: Regulation,
    bundle: dict[str, Any],
    *,
    loc: Localiser | None = None,
    candidate_choice: str | None = None,
    baseline: str = "best",
    top_refutations: int = 3,
    top_upsides: int = 2,
    top_action_reads: int = 5,
    resolve_turns: bool = True,
    simulate: Simulator | None = None,
) -> dict[str, Any]:
    """Why hand B (``candidate_choice``) is worth what it is against baseline A, exactly.

    Raises ``ValueError`` for a bundle that does not decode, or a candidate or baseline
    that is not on the menu."""
    game = CoachGame.from_bundle(bundle)
    loc_obj = loc or localiser(reg, "ja")
    if simulate is None:
        from .studio_api import simulate_what_if as simulate
    you = 1 - game.side
    k_n, n = len(game.w), len(game.theirs)
    v_world = game.world_ev()
    v = game.w @ v_world
    value = float(v @ game.x)
    kind, pi_a, rep_a, i_a = _resolve_baseline(game, v, baseline)
    i_b = _pick_candidate(game, v, candidate_choice)
    dec = decompose(game, i_b, pi_a)
    pos0 = game.position(0)
    rank_of = {i: r for r, (i, _l) in enumerate(_choice_rows(game, v), start=1)}

    def our_label(i: int) -> str:
        return _label(reg, pos0, game.side, game.ours[i], loc_obj)

    from .match_store import _grade_played_move

    # Each column's tags and label in its own world (first world that plays it for the union).
    tags = [[action_tags(reg, game.position(k), you, game.foe_choice(k, j)) if game.avail[k, j] else []
             for j in range(n)] for k in range(k_n)]
    label_cache: dict[tuple[int, int], str] = {}

    def foe_label(k: int, j: int) -> str:
        if (k, j) not in label_cache:
            label_cache[(k, j)] = _label(reg, game.position(k), you, game.foe_choice(k, j), loc_obj)
        return label_cache[(k, j)]

    def first_world(j: int) -> int:
        return next((k for k in range(k_n) if game.avail[k, j]), 0)

    # -- overview
    ev_a = float(pi_a @ v)
    ev_b = float(v[i_b])
    base_label = our_label(rep_a)
    if kind == "equilibrium":
        base_label = f"均衡混合（代表: {base_label}）"
    cand_loss = max(0.0, value - ev_b)
    mass = game.w[:, None] * game.Y
    cats = {"foeSwitch": [0.0, 0.0], "foeProtect": [0.0, 0.0], "foeOther": [0.0, 0.0]}
    for k in range(k_n):
        for j in range(n):
            if not game.avail[k, j]:
                continue
            t = tags[k][j]
            key = "foeSwitch" if "switch" in t else ("foeProtect" if "protect" in t else "foeOther")
            cats[key][0] += float(mass[k, j])
            cats[key][1] += float(dec.contrib[k, j])
    overview = {
        "equilibriumWinRate": _r(value),
        "baseline": {
            "kind": kind,
            "choice": game.ours[i_a] if i_a is not None else None,
            "representativeChoice": game.ours[rep_a],
            "label": base_label,
            "ev": _r(ev_a),
            "prob": _r(game.x[i_a]) if i_a is not None else 1.0,
            "evLoss": _r(max(0.0, value - ev_a)),
        },
        "candidate": {
            "choice": game.ours[i_b],
            "label": our_label(i_b),
            "ev": _r(ev_b),
            "prob": _r(game.x[i_b]),
            "evLoss": _r(cand_loss),
            "rank": rank_of[i_b],
            "grade": _grade_played_move(float(game.x[i_b]), cand_loss),
            "isPlayed": game.ours[i_b] == game.played,
        },
        "evDelta": _r(dec.ev_delta, 6),
        "categoryBreakdown": {
            key: {"foeMass": _r(mv), "evContribution": _r(cv, 6)} for key, (mv, cv) in cats.items()
        },
    }

    worlds_out = [
        {
            "worldIndex": k,
            "label": game.worlds[k].get("label", ""),
            "weight": _r(game.w[k]),
            "tags": list(game.worlds[k].get("tags") or []),
            "sets": game.worlds[k].get("sets") or {},
            "baselineEv": _r(float(game.Y[k] @ np.where(game.avail[k], dec.p_a[k], 0.0))),
            "candidateEv": _r(float(game.Y[k] @ np.where(game.avail[k], dec.p_b[k], 0.0))),
            "evDelta": _r(dec.delta_world[k], 6),
            "weightedContribution": _r(game.w[k] * dec.delta_world[k], 6),
        }
        for k in range(k_n)
    ]

    # -- refutations and upsides
    def cell_row(k: int, j: int) -> dict[str, Any]:
        return {
            "worldIndex": k,
            "worldLabel": game.worlds[k].get("label", ""),
            "worldWeight": _r(game.w[k]),
            "foeChoice": game.foe_choice(k, j),
            "foeLabel": foe_label(k, j),
            "foeTags": tags[k][j],
            "foeProbInWorld": _r(game.Y[k, j]),
            "jointProb": _r(mass[k, j]),
            "offEquilibrium": bool(game.Y[k, j] <= 1e-4),
            "baselinePayoff": _r(dec.p_a[k, j]),
            "candidatePayoff": _r(dec.p_b[k, j]),
            "payoffDelta": _r(dec.delta_cell[k, j], 6),
            "evContribution": _r(dec.contrib[k, j], 6),
            "turnFacts": None,
        }

    cells = [(k, j) for k in range(k_n) for j in range(n) if game.avail[k, j]]
    neg = sorted((c for c in cells if dec.contrib[c] < -1e-6), key=lambda c: dec.contrib[c])
    pos_cells = sorted((c for c in cells if dec.contrib[c] > 1e-6), key=lambda c: -dec.contrib[c])
    picked_up = pos_cells[: max(0, top_upsides)]
    if len(picked_up) < top_upsides:
        off = sorted(
            (c for c in cells if game.Y[c] <= 1e-4 and game.w[c[0]] * dec.delta_cell[c] > 1e-4
             and c not in picked_up),
            key=lambda c: -game.w[c[0]] * dec.delta_cell[c],
        )
        picked_up += off[: top_upsides - len(picked_up)]
    refutations = [cell_row(k, j) for k, j in neg[: max(0, top_refutations)]]
    upsides = [cell_row(k, j) for k, j in picked_up]
    if resolve_turns:
        rep_choice = game.ours[rep_a]
        for row in (*refutations, *upsides):
            row["turnFacts"] = _turn_facts(
                reg, game, row["worldIndex"], game.ours[i_b], rep_choice, row["foeChoice"],
                loc_obj, simulate)

    # -- belief break-even
    dominated = bool(dec.ev_delta < -1e-6 and (k_n == 1 or all(dw <= 1e-9 for dw in dec.delta_world)))
    per_world = []
    per_feature = []
    if k_n >= 2:
        for k in range(k_n):
            got = subset_break_even(game, dec, [k])
            if got is None:
                continue
            per_world.append({
                "worldIndex": k,
                "worldLabel": game.worlds[k].get("label", ""),
                "currentWeight": _r(got["currentWeight"]),
                "worldEvDelta": _r(dec.delta_world[k], 6),
                "direction": got["direction"],
                "breakEvenWeight": _r(got["breakEvenWeight"]),
                "feasible": got["feasible"],
            })
        features: dict[tuple[str, str, str], list[int]] = {}
        for k, wd in enumerate(game.worlds):
            for sp, st in (wd.get("sets") or {}).items():
                found = [("item", st.get("item")), ("ability", st.get("ability"))]
                found += [("move", mv) for mv in st.get("moves") or []]
                for fkind, fid in found:
                    if fid:
                        features.setdefault((str(sp), fkind, str(fid)), []).append(k)
        for (sp, fkind, fid), members in features.items():
            members = sorted(set(members))
            if not 0 < len(members) < k_n:
                continue
            got = subset_break_even(game, dec, members)
            if got is None or not 0.01 < got["currentWeight"] < 0.99:
                continue
            per_feature.append({
                "species": sp,
                "featureKind": fkind,
                "featureId": fid,
                "featureLabel": _feature_label(loc_obj, sp, fkind, fid),
                "worldIndices": members,
                "currentWeight": _r(got["currentWeight"]),
                "direction": got["direction"],
                "breakEvenWeight": _r(got["breakEvenWeight"]),
                "feasible": got["feasible"],
            })
        def feature_order(f: dict[str, Any]) -> tuple[bool, float]:
            be = f["breakEvenWeight"]
            return (not f["feasible"], abs(f["currentWeight"] - (be if be is not None else 99)))

        per_feature.sort(key=feature_order)
        per_feature = per_feature[:6]

    # -- action-read break-even
    lines_raw = [got for j in range(n) if (got := column_break_even(game, dec, j)) is not None]
    lines_kept = [ln for ln in lines_raw if ln["payoffDeltaIfPlayed"] > 1e-4]
    lines_kept.sort(key=lambda ln: (not ln["feasible"],
                                    ln["breakEvenProb"] if ln["breakEvenProb"] is not None else 9.0,
                                    -ln["payoffDeltaIfPlayed"]))
    lines = []
    for ln in lines_kept[: max(0, top_action_reads)]:
        fw = first_world(ln["column"])
        lines.append({
            "worldIndex": fw,
            "foeChoice": game.foe_choice(fw, ln["column"]),
            "foeLabel": foe_label(fw, ln["column"]),
            "foeTags": tags[fw][ln["column"]],
            "currentProb": _r(ln["currentProb"]),
            "availableMass": _r(ln["availableMass"]),
            "payoffDeltaIfPlayed": _r(ln["payoffDeltaIfPlayed"], 6),
            "breakEvenProb": _r(ln["breakEvenProb"]),
            "feasible": ln["feasible"],
        })
    categories = []
    for cat, cat_label in CATEGORY_LABELS.items():
        cols = [j for j in range(n) if cat in tags[first_world(j)][j]]
        if not cols:
            continue
        in_cat = np.zeros((k_n, n), dtype=bool)
        for k in range(k_n):
            for j in cols:
                in_cat[k, j] = game.avail[k, j] and cat in tags[k][j]
        ycat = np.where(in_cat, game.Y, 0.0).sum(axis=1)
        cur = float(game.w @ ycat)
        best: tuple[float, bool] | None = None
        if dec.ev_delta >= -1e-6:
            best = (cur, True)
        else:
            for ln in lines_raw:
                j = ln["column"]
                if j not in cols or ln["payoffDeltaIfPlayed"] <= 1e-4 or not ln["feasible"]:
                    continue
                a = float(ln["alpha"])
                k_j = game.avail[:, j]
                prob = float(game.w[k_j] @ ((1.0 - a) * ycat[k_j] + a)) + float(game.w[~k_j] @ ycat[~k_j])
                if best is None or prob < best[0]:
                    best = (prob, True)
        categories.append({
            "category": cat,
            "label": cat_label,
            "currentProb": _r(cur),
            "breakEvenProb": _r(best[0]) if best is not None else None,
            "feasible": best is not None,
        })
    action_read = {"alreadyJustified": bool(dec.ev_delta >= -1e-6), "lines": lines,
                   "categories": categories}

    # -- the coach's lines
    cand_label = overview["candidate"]["label"]
    base_title = {"best": "最善手", "equilibrium": "均衡混合", "choice": "比較手"}[kind]
    coach: list[str] = []
    if dec.ev_delta >= -0.002:
        coach.append(f"候補手（{cand_label}）は{base_title}と同等の期待勝率"
                     f"（差 {dec.ev_delta * 100:+.1f}%pt）があり、有力な選択肢です。")
    else:
        coach.append(
            f"候補手（{cand_label}）は{base_title}（{base_label}）に比べ、期待勝率が "
            f"{-dec.ev_delta * 100:.1f}%pt 低くなります（{ev_b * 100:.1f}% vs {ev_a * 100:.1f}%）。")
        if refutations:
            ref0 = refutations[0]
            line = (f"最大の咎め筋は「{ref0['worldLabel']}」（事後確率 {ref0['worldWeight'] * 100:.0f}%）での"
                    f"相手「{ref0['foeLabel']}」（発生確率 {ref0['jointProb'] * 100:.1f}%、"
                    f"寄与 {ref0['evContribution'] * 100:.1f}%pt）です。")
            facts = ref0.get("turnFacts") or {}
            faint = next((d for d in facts.get("keyDiffs") or []
                          if d["kind"] == "faint_diff" and d["side"] == "ally"
                          and d["candidate"] == "fainted"), None)
            if faint is not None:
                line += f"この展開では{faint['speciesJa']}が倒されます。"
            coach.append(line)
        belief = next((f for f in per_feature if f["feasible"]), None)
        if belief is not None:
            belief_label = belief["featureLabel"]
        else:
            feas = [p for p in per_world if p["feasible"]]
            belief = min(feas, key=lambda p: abs(p["currentWeight"] - p["breakEvenWeight"]), default=None)
            belief_label = belief["worldLabel"] if belief is not None else ""
        if belief is not None:
            dir_ja = "以下" if belief["direction"] == "at_most" else "以上"
            coach.append(f"型信念では「{belief_label}」の確率が {belief['currentWeight'] * 100:.0f}% → "
                         f"{belief['breakEvenWeight'] * 100:.0f}% {dir_ja}であれば逆転します。")
        elif dominated:
            coach.append("想定されるすべての相手世界で期待勝率が下回るため、相手の型確率だけでは逆転しません。")
        ar0 = next((ln for ln in lines if ln["feasible"]), None)
        if ar0 is not None:
            coach.append(f"行動読みでは、相手が「{ar0['foeLabel']}」を {ar0['breakEvenProb'] * 100:.0f}% 以上"
                         f"（均衡想定 {ar0['currentProb'] * 100:.0f}%）選ぶと読める場合に正当化されます。")
        else:
            coach.append("相手の特定の単一行動を100%決め打ちしても期待勝率は逆転しません。")

    return {
        "turn": game.turn,
        "side": game.side,
        "overview": overview,
        "worlds": worlds_out,
        "refutations": refutations,
        "upsides": upsides,
        "beliefBreakEven": {"globallyDominated": dominated, "perWorld": per_world, "perFeature": per_feature},
        "actionReadBreakEven": action_read,
        "coachLinesJa": coach,
    }


__all__ = [
    "COACH_SCHEMA",
    "CoachGame",
    "CoachWorldInput",
    "Decomposition",
    "action_tags",
    "bundle_from_q_source",
    "bundle_from_world_game",
    "choices_table",
    "column_break_even",
    "cts_world_summaries",
    "decompose",
    "explain_turn_coach",
    "linear_break_even",
    "make_bundle",
    "normalize_choice",
    "subset_break_even",
    "union_columns",
]

"""Solving the 6->4 selection, which is a game and not a preprocessing step.

Both team sheets are open and both players choose four simultaneously, so selection is a
simultaneous-move zero-sum game with 90 actions per side -- C(6,2) lead pairs x C(4,2)
bench pairs, ordered because the first two start on the field. Its cells are win
probabilities from the resulting turn-1 position, which is exactly what the learned value
function produces. Nothing else here is new machinery: the LP is the same one the turn
solver uses.

Two things make it worth doing rather than approximating.

**The stakes are large and measured.** Over 13,395 self-play games the win rate ranged from
43.4% to 87.3% across our fifteen sets of four, and the two members left behind moved it by
23 points. Selection is not a detail on top of the turn analysis; it is a bigger lever than
anything inside a turn.

**Uncertainty has the same shape as everywhere else.** The sheet reveals the opponent's
species, ability, item, nature and moves, and hides the SP spread -- so the opponent knows
which spread they brought and we do not. (The sheet hides only the spread; which four
come out of the six is the decision being solved here, and after it the two that did not
lead stay hidden in play until they come in -- `pokeuraou.hidden`, IKA-123.) That is the
Bayesian game
:func:`~pokeuraou.equilibrium.solve_bayesian` already solves: one matrix per spread class,
the opponent free to select differently per class, us with one strategy. Averaging the
matrices first would answer a different question and overstate our value.

And one honest caveat, printed with the result: the value function is calibrated on the
distribution it was trained on, which is *uniform* selection. Solving for the equilibrium
selection moves play off that distribution, so the numbers here are the best available and
not the final word -- the fix is another generation of self-play drawn from this
equilibrium, which is the loop this module exists to start.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .equilibrium import BayesianEquilibrium
from .position import Position
from .priors import SampledSet
from .regulation import Regulation
from .selection_cache import BookEntry
from .teams import all_selections


def _sheet(s: SampledSet) -> dict[str, Any]:
    """A set as the port reads a sheet's (`hiddenbench::sheet_set`, `rustworker`'s)."""
    return {"species": s.species, "ability": s.ability, "item": s.item, "nature": s.nature,
            "sp": dict(s.sp), "moves": list(s.moves)}


@dataclass(frozen=True, slots=True)
class SpreadClass:
    """One assignment of spreads to the opponent's six, with its probability."""

    weight: float
    sets: tuple[SampledSet, ...]
    label: str


@dataclass(slots=True)
class SelectionAnalysis:
    """The solved selection game, with everything needed to read it."""

    reg: Regulation
    our_six: tuple[SampledSet, ...]
    their_six: tuple[SampledSet, ...]
    #: Ordered selections, leads first, as indices into each side's six.
    ours: tuple[tuple[int, ...], ...]
    theirs: tuple[tuple[int, ...], ...]
    #: One (len(ours), len(theirs)) matrix per spread class; cells are win probabilities.
    matrices: tuple[np.ndarray, ...]
    classes: tuple[SpreadClass, ...]
    equilibrium: BayesianEquilibrium
    positions_evaluated: int = 0
    seconds: float = 0.0
    #: max |V(x) + V(mirror x) - 1| over a sample, which must be ~0 for the matrix to be a
    #: zero-sum game at all. Reported rather than trusted.
    antisymmetry_error: float = 0.0
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def value(self) -> float:
        return float(self.equilibrium.value)

    def our_frequencies(self) -> list[tuple[tuple[int, ...], float, float]]:
        """(selection, adoption frequency, EV loss), most-played first."""
        eq = self.equilibrium
        order = np.argsort(-eq.row_strategy)
        return [
            (self.ours[i], float(eq.row_strategy[i]), float(eq.row_ev_loss[i]))
            for i in order
        ]

    def their_frequencies(self) -> list[tuple[tuple[int, ...], float]]:
        marginal = self.equilibrium.col_marginal
        if marginal is None:
            return []
        order = np.argsort(-marginal)
        return [(self.theirs[j], float(marginal[j])) for j in order]

    def label(self, side: int, selection: tuple[int, ...], namer: Any = None) -> str:  # noqa: ANN401
        """"lead1+lead2 / back1+back2" for one selection."""
        six = self.our_six if side == 0 else self.their_six

        def name(index: int) -> str:
            species_id = six[index].species
            if namer is not None:
                return namer(species_id)
            found = self.reg.species.get(species_id)
            return found.name if found else species_id

        leads = "+".join(name(i) for i in selection[:2])
        back = "+".join(name(i) for i in selection[2:])
        return f"{leads} / {back}"


def solve_selection(
    reg: Regulation,
    our_six: Sequence[SampledSet],
    classes: Sequence[SpreadClass],
    evaluate: Callable[[list[Position]], np.ndarray],
    *,
    pick: int | None = None,
) -> SelectionAnalysis:
    """Builds the 90x90 matrix per spread class and solves it.

    ``evaluate`` scores a batch of positions and returns side 0's win probability, which is
    the only thing this needs from the value function -- so a different one, or a
    hand-checked stub in a test, drops straight in.

    No turn is resolved. A cell is the value of the turn-1 position itself, because the
    value function already answers "who wins from here" and re-resolving a turn would be
    asking a strictly worse question at 90x90x256 the cost.

    IKA-463: the whole solve is the port's `selectionSolve` request (`rust/src/selection.rs`,
    the fill the Rust worker's selection store uses): per class every opening's branches --
    a draw in the leads' switch-ins (a Speed tie that decides the field) is every outcome at
    its weight, the cell their mean (IKA-352) -- scored on ``evaluate``'s inference server in
    one batch, the antisymmetry check, and the Bayesian game. ``evaluate`` is an inference
    server's leaf (`inference.RemoteValue`); any other is `beliefnode.UnservedLeaf`.
    """
    import base64
    import time

    from . import engine, engine_client, engine_lp, timing
    from .beliefnode import served_leaf
    from .encode import rules_of
    from .inference import request_failed

    if not classes:
        raise ValueError("no spread classes to solve over")
    size = pick or reg.meta.picked_team_size
    if size != reg.meta.picked_team_size:
        raise ValueError(f"the port solves a selection of {reg.meta.picked_team_size}, not {size}")
    selections = tuple(all_selections(reg.meta.team_size, size))
    started = time.perf_counter()
    owner = served_leaf(evaluate, "the selection game")
    weights = np.array([c.weight for c in classes], dtype=np.float64)
    server: dict[str, Any] = {
        "address": owner.address,
        "model": owner.model,
        "shm": owner._block.name,  # noqa: SLF001 - the leaf's own block, idle while the port asks
        "bytes": int(owner._block.size),  # noqa: SLF001
        "batch": int(owner.batch_size),
    }
    request: dict[str, Any] = {
        "kind": "selectionSolve",
        "ours": [_sheet(s) for s in our_six],
        "classes": [[_sheet(s) for s in c.sets] for c in classes],
        "server": server,
        "solve": [{"side": 0, "weights": engine_lp._b64(weights)}],  # noqa: SLF001
    }
    rules = rules_of(owner)
    if rules.mega_from_slots:
        request["encoding"] = rules.to_request()
    answer = engine.ask(reg, lambda node: node.selection_solve(request))
    engine_lp.COUNTS["crossings"] += 1
    engine_lp.COUNTS["lps"] += int(answer.get("lps", 0))
    if "fault" in answer:
        raise engine_lp.EngineFault("selectionSolve", str(answer["fault"]))
    if "serverError" in answer:
        raise request_failed({"error": answer["serverError"], "oom": answer.get("oom"),
                              "capGb": answer.get("capGb")}, "inference failed")
    if "served" not in answer:
        raise RuntimeError("the port did not answer `selectionSolve`; the binary predates it -- rebuild it")
    served = answer["served"]
    waited = float(served.get("waitUs", 0.0)) / 1e6
    engine_client.PORT_WAITED[0] -= waited
    owner.waited += waited
    owner.copied += float(served.get("copyUs", 0.0)) / 1e6
    owner.calls += int(served.get("requests", 0))
    owner.evaluated += int(served.get("rows", 0))
    timing.count("leaves", int(served.get("rows", 0)))
    timing.count("serve.requests", int(served.get("requests", 0)))
    n = len(selections)
    flat = np.frombuffer(base64.b64decode(answer["matrices"]), dtype="<f8")
    matrices = [flat[k * n * n:(k + 1) * n * n].reshape(n, n).astype(np.float64)
                for k in range(len(classes))]
    evaluated = int(answer["evaluated"])
    antisymmetry = float(answer["antisymmetry"])
    equilibrium = engine_lp.bayesian_answer(matrices, weights, answer["answers"][0])
    if isinstance(equilibrium, Exception):
        raise equilibrium

    return SelectionAnalysis(
        reg=reg,
        our_six=tuple(our_six),
        their_six=tuple(classes[0].sets),
        ours=selections,
        theirs=selections,
        matrices=tuple(matrices),
        classes=tuple(classes),
        equilibrium=equilibrium,
        positions_evaluated=evaluated,
        seconds=time.perf_counter() - started,
        antisymmetry_error=antisymmetry,
        notes=NOTES,
    )


#: Phase C-1: the K-sheet selection's defaults (`solve_selection_cts`): stage 2's rectangle side
#: (our rows, each sheet's columns), its M-SM read (`selection_deep`'s ``stage=sm`` settings), and
#: the most sheets a ranked selection reads (`rankedentry.FieldPrior.worlds`).
CTS_RECT = 8
CTS_SIMS = 256
CTS_WIDTH = 16
CTS_SM_BATCH = 64
CTS_SM_K0 = 6
CTS_VP_TEMP = 0.5
CTS_SHEETS = 4


@dataclass(frozen=True, slots=True)
class CtsRead:
    """What stage 2 of a K-sheet selection read (`solve_selection_cts`)."""

    stage: str
    cells: int
    planned: int
    branches: int
    sims: int
    cut: bool
    seconds: float
    stage1_seconds: float
    shifts: tuple[float, ...]
    #: Stage 1's (depth-1) answer: value, our strategy, each sheet's.
    stage1_value: float
    stage1_x: np.ndarray
    stage1_ys: tuple[np.ndarray, ...]
    #: Phase C-2, an adaptive stage 2 (a deadline's time left after the planned rectangle): the
    #: cells read in all (re-reads included), the rounds, the deepest level (``sims << level``),
    #: the final rectangle's side, and the cells kept at each level.
    reads: int = 0
    rounds: int = 0
    level: int = 0
    width: int = 0
    levels: tuple[int, ...] = ()
    adaptive: bool = False


def _bayesian(matrices: Sequence[np.ndarray], weights: np.ndarray, x: np.ndarray,
              ys: Sequence[np.ndarray], value: float) -> BayesianEquilibrium:
    """The equilibrium the port answered, with its losses read off the matrices."""
    w = weights / weights.sum()
    row_ev = sum(wk * (m @ y) for wk, m, y in zip(w, matrices, ys, strict=True))
    col_loss = []
    for m in matrices:
        per = x @ m
        col_loss.append(np.maximum(per - per.min(), 0.0))
    marginal = sum(wk * y for wk, y in zip(w, ys, strict=True))
    return BayesianEquilibrium(
        value=value, row_strategy=x, col_strategies=tuple(ys), col_marginal=np.asarray(marginal),
        row_ev=np.asarray(row_ev), row_ev_loss=np.maximum(value - np.asarray(row_ev), 0.0),
        col_ev_loss=tuple(col_loss), weights=w, duality_gap=0.0,
    )


def solve_selection_cts(  # noqa: PLR0913 - the sheets, the leaf and stage 2's settings
    reg: Regulation,
    our_six: Sequence[SampledSet],
    classes: Sequence[SpreadClass],
    evaluate: Callable[[list[Position]], np.ndarray],
    *,
    stage: str = "sm",
    rect: int = CTS_RECT,
    sims: int = CTS_SIMS,
    width: int = CTS_WIDTH,
    sm_batch: int = CTS_SM_BATCH,
    sm_k0: int = CTS_SM_K0,
    vp_temp: float = CTS_VP_TEMP,
    seed: int = 0,
    seconds: float | None = None,
    adaptive: bool | None = None,
    max_reads: int | None = None,
) -> tuple[SelectionAnalysis, CtsRead]:
    """Phase C-1: the selection game over K weighted opponent sheets (``classes``: CTS worlds of
    the opposing six, `rankedentry.FieldPrior.worlds`; one class is the open sheet), solved in
    one port request (`ctsSelectionSolve`, `rust/src/selsm.rs`): every sheet's depth-1 matrix
    and the Bayesian game, then with ``stage="sm"`` the ``rect`` x ``rect`` core of every sheet
    read by M-SM on the installed VPQ arm (``sims`` simulations a turn-1 position, as
    `selection_deep`'s ``stage=sm`` reads a cell), core first until ``seconds``, the unread
    cells shifted by the mean the read ones moved, and the game solved again. No worker process.
    ``stage="d1"`` is `solve_selection` over the same classes (no VPQ needed).

    Phase C-2: with ``seconds``, stage 2 spends the time its rectangle leaves (``adaptive``,
    None: the port's default, on with a deadline): the rectangle re-centred on the re-solved game,
    then its core read deeper (twice the simulations a level) and the rectangle widened in turn,
    no cell started that its level's cost says would pass the deadline. ``max_reads`` caps the
    cells read (re-reads included) for a run that must not depend on the clock."""
    import base64
    import time

    from . import engine, engine_deepen, engine_lp
    from .beliefnode import served_leaf
    from .chance import ChanceConfig
    from .encode import rules_of
    from .inference import request_failed

    if not classes:
        raise ValueError("no sheets to solve over")
    if stage not in ("sm", "d1"):
        raise ValueError(f"a K-sheet selection's stage is sm or d1, not {stage!r}")
    selections = tuple(all_selections(reg.meta.team_size, reg.meta.picked_team_size))
    started = time.perf_counter()
    owner = served_leaf(evaluate, "the K-sheet selection game")
    weights = np.array([c.weight for c in classes], dtype=np.float64)
    request: dict[str, Any] = {
        "kind": "ctsSelectionSolve",
        "ours": [_sheet(s) for s in our_six],
        "classes": [[_sheet(s) for s in c.sets] for c in classes],
        "weights": [float(w) for w in weights],
        "server": {
            "address": owner.address, "model": owner.model,
            "shm": owner._block.name,  # noqa: SLF001 - the leaf's own block, idle while the port asks
            "bytes": int(owner._block.size), "batch": int(owner.batch_size),  # noqa: SLF001
        },
        "rect": int(rect) if stage == "sm" else 0,
        "seed": int(seed),
    }
    rules = rules_of(owner)
    if rules.mega_from_slots:
        request["encoding"] = rules.to_request()
    if stage == "sm" and rect > 0:
        from . import vpq
        from .rustworker import static_node

        vp = vpq.installed()
        menus = {"widths": [int(width), int(width)], "properties": bool(vp.properties),
                 "megaFromSlots": bool(vp.encoder.rules.mega_from_slots)}
        request["node"] = static_node(menus, owner, owner.encoder, rules, ChanceConfig.matrix())
        sm = engine_deepen.sm_settings(batch=sm_batch, k0=sm_k0, prior="vp", vp_temp=vp_temp, info_set=False)
        sm["vpServer"] = vp.server_json()
        sm["vpProperties"] = bool(vp.properties)
        request["sm"] = sm
        request["sims"] = int(sims)
        if seconds is not None:
            request["deadlineMs"] = max(1.0, float(seconds) * 1000.0)
        if adaptive is not None:
            request["adaptive"] = bool(adaptive)
        if max_reads is not None:
            request["maxReads"] = int(max_reads)
    answer = engine.ask(reg, lambda port: port._exchange(request))  # noqa: SLF001
    engine_lp.COUNTS["crossings"] += 1
    if "fault" in answer:
        raise engine_lp.EngineFault("ctsSelectionSolve", str(answer["fault"]))
    if "serverError" in answer:
        raise request_failed({"error": answer["serverError"], "oom": answer.get("oom"),
                              "capGb": answer.get("capGb")}, "inference failed")
    n = len(selections)
    flat = np.frombuffer(base64.b64decode(answer["matrices"]), dtype="<f8")
    matrices = [flat[k * n * n:(k + 1) * n * n].reshape(n, n).astype(np.float64) for k in range(len(classes))]
    x = np.asarray(answer["x"], dtype=np.float64)
    ys = [np.asarray(y, dtype=np.float64) for y in answer["ys"]]
    equilibrium = _bayesian(matrices, weights, x, ys, float(answer["value"]))
    first = answer["stage1"]
    read = answer.get("read") or {}
    info = CtsRead(
        stage=str(answer.get("stage", stage)), cells=int(read.get("cells", 0)),
        planned=int(read.get("planned", 0)), branches=int(read.get("branches", 0)),
        sims=int(read.get("sims", 0)), cut=bool(read.get("cut", False)),
        seconds=float(answer.get("seconds", 0.0)), stage1_seconds=float(answer.get("stage1Seconds", 0.0)),
        shifts=tuple(float(s) for s in answer.get("shift", ())),
        stage1_value=float(first["value"]), stage1_x=np.asarray(first["x"], dtype=np.float64),
        stage1_ys=tuple(np.asarray(y, dtype=np.float64) for y in first["ys"]),
        reads=int(read.get("reads", read.get("cells", 0))), rounds=int(read.get("rounds", 0)),
        level=int(read.get("level", 0)), width=int(read.get("width", 0)),
        levels=tuple(int(v) for v in read.get("levels", ())), adaptive=bool(read.get("adaptive", False)),
    )
    return SelectionAnalysis(
        reg=reg, our_six=tuple(our_six), their_six=tuple(classes[0].sets), ours=selections,
        theirs=selections, matrices=tuple(matrices), classes=tuple(classes), equilibrium=equilibrium,
        positions_evaluated=int(answer.get("evaluated", 0)), seconds=time.perf_counter() - started,
        antisymmetry_error=float(answer.get("antisymmetry", 0.0)), notes=NOTES,
    ), info


#: What every solve's entry says of itself (`SelectionAnalysis.notes`); the Rust worker writes
#: the same into the entries it solves (`rustworker`).
NOTES = (
    "価値関数は一様選出のデータで校正されているので、均衡選出はその分布の外にある。"
    "この均衡から次世代の自己対戦を生成して再学習するのが正しい閉じ方。",
    "各セルの値は「対戦中は相手の4匹すべてが見えている」前提の価値関数から来ている。"
    "実際の対戦では相手の裏2匹は初期状態では不明なので、この均衡は"
    "*選出時点では*盲目だが*対戦中は*全知という、現実には無い側の想定を含む。"
    "裏の信念層を入れるまで残る系統誤差。",
)


def book_entry(
    analysis: SelectionAnalysis,
    *,
    key: str,
    player: str = "",
    place: int = 0,
    model: str = "",
) -> BookEntry:
    """The solved game in cache form, for :mod:`pokeuraou.selection_cache`.

    Nothing is recomputed: the row strategy, the per-class column strategies and both EV
    loss vectors are exactly what the LP returned. What the entry adds is the *key* -- the
    opponent's public sheet -- which is the reason a cached row is not 後出しジャンケン.
    """
    eq = analysis.equilibrium
    return BookEntry(
        key=key,
        player=player,
        place=place,
        selections=analysis.ours,
        our_strategy=np.asarray(eq.row_strategy, dtype=np.float64),
        our_ev_loss=np.asarray(eq.row_ev_loss, dtype=np.float64),
        class_weights=np.asarray(eq.weights, dtype=np.float64),
        class_sets=tuple(c.sets for c in analysis.classes),
        their_strategies=tuple(
            np.asarray(y, dtype=np.float64) for y in eq.col_strategies
        ),
        their_ev_loss=tuple(np.asarray(y, dtype=np.float64) for y in eq.col_ev_loss),
        value=analysis.value,
        duality_gap=float(eq.duality_gap),
        antisymmetry_error=analysis.antisymmetry_error,
        seconds=analysis.seconds,
        model=model,
        notes=analysis.notes,
    )


def cyclic_share(matrix: np.ndarray) -> tuple[float, float, float]:
    """Splits a symmetric game's matrix into transitive and cyclic parts.

    Only meaningful when both sides hold the same actions -- the mirror -- because the
    decomposition is of the skew-symmetric part of ``A - 0.5``:

        A - 0.5 = T + C,  T[i][j] = t[i] - t[j],  t = row means

    ``T`` is a ladder: every action has a strength and the stronger one wins. ``C`` is the
    remainder, and rock-paper-scissors is pure ``C``. Returns ``(|T|, |C|, cyclic share)``.

    A pure equilibrium is impossible when the cyclic share dominates, so this is the number
    that says whether a pure recommendation is credible. Note the direction of error: noise
    in the cells adds to ``C``, so a small cyclic share is an upper bound rather than
    something noise could have hidden.
    """
    a = np.asarray(matrix, dtype=np.float64)
    if a.shape[0] != a.shape[1]:
        raise ValueError("the decomposition needs a square, symmetric-game matrix")
    skew = a - 0.5
    strength = skew.mean(axis=1)
    transitive = strength[:, None] - strength[None, :]
    cyclic = skew - transitive
    t_norm = float(np.linalg.norm(transitive))
    c_norm = float(np.linalg.norm(cyclic))
    total = t_norm**2 + c_norm**2
    return t_norm, c_norm, (c_norm**2 / total if total > 0 else 0.0)


def render(analysis: SelectionAnalysis, namer: Any = None, top: int = 8) -> str:  # noqa: ANN401
    """The solved selection, in the shape a solver prints: frequencies, not a pick."""
    eq = analysis.equilibrium
    out: list[str] = []
    out.append(
        f"pokeuraou 選出検討  [{analysis.reg.meta.format_id}]  "
        f"{len(analysis.ours)}x{len(analysis.theirs)} × {len(analysis.classes)} 配分クラス"
    )
    out.append("")
    out.append("■ 均衡値")
    out.append(
        f"  自陣の勝率 {analysis.value * 100:.1f}%"
        f"（学習した価値関数の単位。これは勝率です）"
    )
    out.append(f"  双対ギャップ {eq.duality_gap:.2e}")
    out.append(
        f"  反対称性の検査 |V(x)+V(鏡像x)-1| = {analysis.antisymmetry_error:.2e}"
        "（ゼロサムゲームとして解ける前提）"
    )
    out.append(
        f"  {analysis.positions_evaluated:,} 局面を評価、{analysis.seconds:.1f} 秒"
    )
    out.append("")

    out.append("■ 自陣の選出（均衡混合戦略）")
    out.append(f"  {'頻度':>7}  {'EV損':>7}  先発 / 控え")
    # Always show the supported selections, then pad to `top` with the best of the rest --
    # a reader needs to see what was rejected and by how much, not only what was chosen.
    for shown, (selection, frequency, loss) in enumerate(analysis.our_frequencies()):
        if shown >= top:
            break
        out.append(
            f"  {frequency * 100:6.2f}%  {loss:7.4f}  "
            f"{analysis.label(0, selection, namer)}"
        )
    support = len(eq.row_support())
    out.append(
        f"  採用される選出は {support} 通り / {len(analysis.ours)} 通り"
        f"（EV損 0 が最適反応であることの意味）"
    )
    if support == 1:
        out.append(
            "  → 純戦略です。つまり「混ぜろ」ではなく「これが支配的」という主張。"
            "じゃんけん構造があるなら純戦略の均衡は存在しないので、下の巡回成分と併せて読む"
        )
    if len(analysis.ours) == len(analysis.theirs) and analysis.our_six == analysis.their_six:
        # Same six on both sides: the matrix is a symmetric game and decomposes.
        t_norm, c_norm, share = cyclic_share(analysis.matrices[0])
        out.append(
            f"  行列の形: 推移的 |T|={t_norm:.3f}, 巡回 |C|={c_norm:.3f} "
            f"→ 巡回の割合 {share * 100:.1f}%"
            "（じゃんけん=100%、はしご=0%）"
        )
        out.append(
            "  セルの推定誤差は巡回成分を*増やす*側に働くので、この値は上限。"
            "小さいことをノイズでは説明できない"
        )
    out.append("")

    theirs = analysis.their_frequencies()
    if theirs:
        out.append("■ 相手の選出（配分クラスで平均した観測頻度）")
        out.append(f"  {'頻度':>7}  先発 / 控え")
        for selection, frequency in theirs[:top]:
            if frequency <= 1e-6:
                break
            out.append(
                f"  {frequency * 100:6.2f}%  {analysis.label(1, selection, namer)}"
            )
        out.append("")

    worst = int(np.argmax(eq.row_ev_loss))
    out.append("■ 読み方")
    out.append(
        f"  最も損な選出は {analysis.label(0, analysis.ours[worst], namer)}"
        f"（EV損 {float(eq.row_ev_loss[worst]):.4f} = 勝率 "
        f"{float(eq.row_ev_loss[worst]) * 100:.1f} ポイント）"
    )
    for note in analysis.notes:
        out.append(f"  注: {note}")
    return "\n".join(out)


__all__ = [
    "SelectionAnalysis",
    "SpreadClass",
    "book_entry",
    "cyclic_share",
    "render",
    "solve_selection",
]

"""Recording games that were played for some other reason, without lying about them.

The head-to-head tools -- generation match, width match, cycle match, book check -- play
thousands of real games and keep only the win rate. Those games carry the same label
self-play does, the actual outcome, so throwing them away is throwing away training data
that has already been paid for: one afternoon's experiments came to about four thousand
games, seven tenths of a generation.

They are not interchangeable with self-play, and the difference has to travel with them.
A value function is always conditional on the policy that produced the trajectory, and in
these games the two sides are *deliberately* mismatched -- a different leaf, a different
candidate width, a fixed mirror selection, an equilibrium selection instead of a uniform
one. Self-play says "the value under equal play at this strength"; a width match says
"the value when side 0 searched 24 wide and side 1 searched 16". Mixing them without
saying so blurs the conditioning in a way nothing downstream could detect.

So every recorded game carries a `provenance` block naming the tool, the leaf and the
search width *per side*, and the seat label. A dataset builder can then include, exclude
or reweight them deliberately, and the effect of doing so is measurable the only way
anything here is measured: train with and without, and play the two against each other.

Whether it helps is not assumed. This module only makes the question askable.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from .regulation import repo_root

#: How every game before IKA-268 filled its leaf ranking (`search.parse_rank_fill`), and so
#: what a record without the field played. Fixed, unlike `search.DEFAULT_RANK_FILL`: a
#: record is read by what it did, not by today's rule. Here rather than in `search` so that
#: reading a record does not import the search.
LEGACY_RANK_FILL = "refs2"

def q_identity(q_models: object, rank_fill: str) -> str | None:
    """Which Q file one arm's leaf ranking read, from a game's `qModel` list.

    A queued match writes `qModel` as `[<the plain arm's Q>, "new=<the .new arm's Q>"]`
    (the second entry only when the match has a `.new` arm). The arm label `.new` says
    which arm of THAT match this was, not which Q -- IKA-400's `.new` read q-mc2 and
    IKA-402's plain arm read q-mc2 -- so the file is what names the agent. Returns the
    stem without `.pt`, or None when the record cannot say.
    """
    if not isinstance(q_models, list):
        return None
    want_new = rank_fill.endswith(".new")
    for entry in q_models:
        text = str(entry)
        if text.startswith("new="):
            if want_new:
                text = text[len("new="):]
            else:
                continue
        elif want_new:
            continue
        return text[: -len(".pt")] if text.endswith(".pt") else text
    return None


#: What every game before IKA-283 did with the completions its bench prior barely weighs
#: (`hidden.parse_bench_drop`): kept them all. Fixed for the same reason as the fill above.
LEGACY_BENCH_DROP = "none"

#: The best-first deepening label of a side that did not deepen: every game before IKA-33,
#: and every generated game (the labels were read by `deepen.parse_deepen` until IKA-464).
LEGACY_DEEPEN = "none"

#: Recorded games whose `provenance.kind` is this came from ordinary self-play, where both
#: sides are the same agent. Absent provenance means the same thing -- every game written
#: before this existed was self-play.
SELF_PLAY = "selfplay"


#: Computed once per process: it reads a few dozen files and never changes while running.
_ENGINE: dict[str, Any] | None = None


def engine_fingerprint() -> dict[str, Any]:
    """Which engine produced this game, so a later fix can be dated against the data.

    Generations 2, 3 and 4 were all generated with Hyper Beam costing nothing -- no
    recharge turn, 569 of them in one worker's 500 games -- and the records say nothing
    about it. There is no field to filter on, so the only way to know which pool predates
    the fix is to remember. At a few tens of thousands of games that is merely unpleasant;
    at the millions this is heading for, a defect found late means either discarding
    everything or trusting a memory.

    Two identifiers, because they fail differently. The commit is what a person wants --
    it names the fixes that were in -- and it is a lie the moment the tree is dirty, which
    is most of the time during a day's work. The source hash cannot lie: two games with
    the same hash came from the same code, whatever anyone remembers.

    The hash covers every Python source and every Rust source, which is deliberately more
    than "the rules". A docstring edit changes it and that is a false alarm; the opposite
    error is what cost three generations. Over-broad is recoverable by looking, and
    under-broad is not recoverable at all.

    The compiled node is hashed separately, because the Rust *source* is not what played
    the game -- the binary is, and the two come apart every time a Rust change is pulled
    and not yet rebuilt. In that window the source hash would name a fix the running code
    does not contain, which is the exact failure this function exists to prevent, dressed
    as a solution to it. A run with no binary records `null` rather than a hash, because
    "there was no Rust node" is a real and different fact from "the node was this one".
    """
    global _ENGINE
    if _ENGINE is not None:
        return _ENGINE
    root = repo_root()
    digest = hashlib.blake2b(digest_size=8)
    for pattern in ("src/pokeuraou/*.py", "rust/src/*.rs"):
        for path in sorted(root.glob(pattern)):
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    commit, dirty = "", False
    try:
        commit = subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=root, capture_output=True, text=True, timeout=10, check=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(  # noqa: S603
                ["git", "status", "--porcelain"],  # noqa: S607
                cwd=root, capture_output=True, text=True, timeout=10, check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.SubprocessError):
        pass
    _ENGINE = {
        "sources": digest.hexdigest(),
        "node": _node_digest(),
        "commit": commit,
        "dirty": dirty,
    }
    return _ENGINE


def _node_digest() -> str | None:
    """The compiled Rust node as it is on disk, or None when there is no binary."""
    from .engine_client import binary_path

    try:
        data = binary_path().read_bytes()
    except OSError:
        return None
    return hashlib.blake2b(data, digest_size=8).hexdigest()


def provenance(
    kind: str,
    *,
    seat: str,
    leaves: tuple[str, str],
    limits: tuple[int, int],
    depths: tuple[int, int] = (1, 1),
    rankings: tuple[str, str] = ("damage", "damage"),
    solvers: tuple[str, str] = ("full", "full"),
    books: tuple[str, str] = ("uniform", "uniform"),
    information: tuple[str, str],
    beliefs: tuple[str, str] = ("uniform", "uniform"),
    encodings: tuple[str, str] = ("new", "new"),
    rank_views: tuple[str, str] = ("heaviest", "heaviest"),
    rank_fills: tuple[str, str] = (LEGACY_RANK_FILL, LEGACY_RANK_FILL),
    bench_drops: tuple[str, str] = (LEGACY_BENCH_DROP, LEGACY_BENCH_DROP),
    deepens: tuple[str, str] = (LEGACY_DEEPEN, LEGACY_DEEPEN),
    note: str = "",
) -> dict[str, Any]:
    """What produced this game, per side, in the order the sides appear in the record.

    Everything that distinguishes the two agents is per side and structured, because a
    rating fitted across matches has to know *which agent* won a game, and an agent here is
    not a model -- it is a model together with the search that ran it. Width 48 beat width
    24 with the same model by +5.5, so a record that says only which model played says
    almost nothing.

    They are per side rather than per agent for the same reason they always were: a reader
    has a position with side 0 and side 1 in it. Translating "the new generation won this
    seat" into "side 1 held it" is exactly the step that gets done wrong.

    `depths` and `rankings` were once carried in the free-text `seat` label and in `note`
    respectively, which was three places for one kind of fact. A match whose two agents
    differed only in the candidate ranking recorded identical `leaves` and identical
    `limits`, and the only thing separating them was a substring of a human-readable
    string -- fine to read, impossible to fit a rating from.

    `beliefs` is what each side's search believed the opponent's hidden bench holds:
    ``"book"`` weighted by that side's own selection cache, ``"uniform"`` every pair the
    sheet allows at one weight. It means something only under a hidden bench, and every
    hidden match recorded before the field existed (IKA-122) played the uniform one.

    `information` has no default (IKA-123). It defaulted to ``("open", "open")``, so a
    caller that hid the bench and forgot to say so recorded an open game -- and the rating
    put it on the open scale. `"hidden-bench"` is what ships; `"open"` is the reference.
    """
    return {
        "kind": kind,
        "seat": seat,
        "leaves": list(leaves),
        "limits": list(limits),
        "depths": list(depths),
        "rankings": list(rankings),
        "solvers": list(solvers),
        "books": list(books),
        "information": list(information),
        "beliefs": list(beliefs),
        # Derived, never passed. It was a free-text summary with a default of "uniform",
        # and callers stopped passing it when `books` arrived per side -- so every match
        # played from a solved selection recorded `"selection": "uniform"` beside a
        # `books` field naming the two it actually drew from. Nothing reads it, which is
        # the only reason it cost nothing; a field that contradicts the game in the same
        # file is what the comment beside `books` exists to prevent.
        "selection": (
            "uniform"
            if set(books) == {"uniform"}
            else " vs ".join(books)
        ),
        # Which encoding rules each side's leaf was scored under (`EncodingRules.label`).
        # Written only when a side ran an undone fix, so every record from an ordinary run
        # stays byte for byte what it was (IKA-141).
        **({"encodings": list(encodings)} if set(encodings) != {"new"} else {}),
        # Which completion each side's menu ranking read under a hidden bench
        # (`selfplay.RANK_VIEWS`). Written only when a side played the pre-IKA-143 rule,
        # like `encodings`, so an ordinary record stays what it was.
        **({"rankViews": list(rank_views)} if set(rank_views) != {"heaviest"} else {}),
        # How each side's leaf ranking filled its cells (`search.parse_rank_fill`,
        # IKA-268). Written only when a side ranked otherwise than every game before it.
        **(
            {"rankFills": list(rank_fills)}
            if set(rank_fills) != {LEGACY_RANK_FILL}
            else {}
        ),
        # Which completions each side's belief dropped (`hidden.parse_bench_drop`,
        # IKA-283). Written only when a side dropped any rule's worth.
        **(
            {"benchDrops": list(bench_drops)}
            if set(bench_drops) != {LEGACY_BENCH_DROP}
            else {}
        ),
        # Each side's best-first deepening label (IKA-33). Written only when a side
        # deepened.
        **(
            {"deepens": list(deepens)}
            if set(deepens) != {LEGACY_DEEPEN}
            else {}
        ),
        **({"note": note} if note else {}),
    }


#: Leaf names that are the same bytes under another name. IKA-405's matches recorded the
#: 6-epoch gen-3 leaf as `value-mc3e6x2` (files `value-mc3e6-s0.pt`, `-s1.pt`); promoting it
#: renamed the files to `value-mc3.pt` and `value-mc3-s1.pt` (commit c0be672), and IKA-409's
#: matches record `value-mc3x2`. sha1 of both pairs agree (506faff7... for s0, 9fa83bbd...
#: for s1), so the two names are one leaf and one rating node. Without this the gen-4 rows
#: were a second group the fit could not connect to the rest.
LEAF_ALIASES = {
    "value-mc3e6": "value-mc3",
    "value-mc3e6x2": "value-mc3x2",
    # IKA-432: the gen-5 pair was boarded as value-mc5scrx2 (its files were value-mc5scr-s0/-s1,
    # trained from nothing) before the files were shipped as value-mc5 / value-mc5-s1.
    "value-mc5scr": "value-mc5",
    "value-mc5scrx2": "value-mc5x2",
    # IKA-451: the gen-7w pair was boarded as value-mc7wx2 (files value-mc7w / value-mc7w-s1)
    # before the same bytes were shipped as value-mc7 / value-mc7-s1.
    "value-mc7w": "value-mc7",
    "value-mc7wx2": "value-mc7x2",
}


def agent_name(source: dict[str, Any], side: int) -> str:
    """A stable name for the agent that played one side of a recorded game.

    The name is the whole configuration, because that is what was played: the leaf, the
    candidate width, the search depth, the ranking and how the node was solved. Two
    records naming the same agent must mean the same agent, or a rating pools games that
    were not comparable.

    The solver is in the name even though both settings solve the same game to the same
    value. They land on different vertices of a degenerate optimum, so they play different
    mixtures, and whether that costs anything is the question -- a name that could not
    tell them apart would answer it by assumption.

    Records written before a field existed are read at its default, which is what those
    runs actually used.
    """
    leaf = (source.get("leaves") or ["?", "?"])[side]
    # `value-all.pt` and `value-all` are the same leaf. Older matches recorded the file
    # name and newer ones its stem, and the difference split one model into two agents
    # that had never played each other -- so a match run specifically to join two halves
    # of the rating graph joined nothing, and the table went on reporting both halves as
    # unrelated. Normalised here rather than at each call site, because this function is
    # what a rating is keyed on.
    if leaf.endswith(".pt"):
        leaf = leaf[: -len(".pt")]
    leaf = LEAF_ALIASES.get(leaf, leaf)
    limit = (source.get("limits") or [0, 0])[side]
    depth = (source.get("depths") or [1, 1])[side]
    ranking = (source.get("rankings") or ["damage", "damage"])[side]
    solver = (source.get("solvers") or ["full", "full"])[side]
    book = (source.get("books") or ["uniform", "uniform"])[side]
    # An agent is its model together with ITS OWN book. What the opponent draws from is
    # the opponent's identity, not this side's.
    #
    # `generation_match` used to write `uniform-against-<their book>` here, reasoning that
    # an arm drawing uniformly against a book-drawing opponent faces a harder field than
    # one drawing against another uniform arm, so pooling the two would charge that
    # difficulty to the uniform arm as weakness. Bradley-Terry already removes it: the
    # opponent's difficulty *is* its rating, and the fit subtracts it. The split protected
    # against a bias the model does not have, and the price was total: an arm in a book
    # match can only ever be named after the book it faced, so every match played to
    # connect the book corpus to the anchored one created a new node instead of an edge.
    # Thirteen thousand games sat in a component with no zero in it and no way to get one.
    #
    # Same class of defect as the `.pt` normalisation above, and the same repair: fix it
    # where the rating is keyed, so the games already recorded are joined without replay.
    if book.startswith("uniform-against-"):
        book = "uniform"
    name = f"{leaf}/w{limit}"
    if depth != 1:
        name += f"/d{depth}"
    if ranking != "damage":
        name += f"/{ranking}"
    if solver != "full":
        name += f"/{solver}"
    # The selection rule, because drawing the four of six from a solved equilibrium is
    # worth +22.1 points against drawing them uniformly -- a bigger difference than any
    # two models on this scale. An agent that selects from a book is not the same agent.
    if book != "uniform":
        name += f"/book:{book}"
    # What the search was allowed to see. An agent solving the opponent's true four is
    # not a weaker or stronger version of one that solves over the six it could be -- it
    # is playing a different game, and the advice it produces moved in 90% of openings.
    # Every record written before this field existed was omniscient, which is what the
    # default says.
    #
    # So the OPEN game is the unmarked name and the one that ships carries the suffix --
    # backwards for what the project now plays (IKA-123), and kept that way on purpose:
    # a rating is keyed on these strings, and renaming the open agents would split every
    # recorded one from its own games, the way `.pt` and `uniform-against-` once did.
    # The write side stopped defaulting instead: `provenance` takes `information` with no
    # default, `play_game` wants `sheets` or `open_information=True`, and `ratings.py`
    # anchors on `hp-share/w24/hidden-bench`.
    information =(source.get("information") or ["open", "open"])[side]
    if information != "open":
        name += f"/{information}"
        # What it believed that bench holds. The uniform belief and the one weighted by
        # the agent's own book are two agents -- IKA-5 measured +12.9% srch-act between
        # them at turn 1 -- and until IKA-122 every hidden match played the uniform one
        # under the name generation's agent would get. Absent means uniform, because
        # that is what those records played; the name they already carry is kept.
        belief = (source.get("beliefs") or ["uniform", "uniform"])[side]
        if belief != "uniform":
            name += f"/belief:{belief}"
    # A leaf scored with a fix undone is another agent, for as long as such matches exist
    # (IKA-141). A record without the field ran its own tree's rules and keeps its old key
    # -- which for anything before 9/23 means revision 1, unnamed.
    encoding = (source.get("encodings") or ["new", "new"])[side]
    if encoding != "new":
        name += f"/enc:{encoding}"
    # The menu ranked from the first-enumerated completion instead of the heaviest
    # (IKA-143). Absent means the record's own tree's rule, as for `encodings`.
    rank_view = (source.get("rankViews") or ["heaviest", "heaviest"])[side]
    if rank_view != "heaviest":
        name += f"/rankview:{rank_view}"
    # The leaf ranking filled another way (IKA-268): another menu, so another agent. Only
    # a leaf ranking fills cells at all.
    rank_fill = (source.get("rankFills") or [LEGACY_RANK_FILL, LEGACY_RANK_FILL])[side]
    if rank_fill != LEGACY_RANK_FILL and ranking == "leaf":
        # Which Q that fill read is part of the agent: `.new` only means "this match's
        # candidate arm", so q-mc2 was `.new` in one match and the plain arm in the next
        # and one name held two Qs. `qModels` is the per-side Q file, which the rating
        # reader copies from the game's `qModel` (`q_identity`); a record that cannot say
        # reads `(q?)` and keeps its arm label.
        q_file = (source.get("qModels") or [None, None])[side]
        if q_file:
            name += f"/rankfill:{rank_fill.removesuffix('.new')}({q_file})"
        elif rank_fill.startswith("q-nocover"):
            name += f"/rankfill:{rank_fill}(q?)"
        else:
            name += f"/rankfill:{rank_fill}"
    # Its belief left out the completions its prior barely weighs (IKA-283): another
    # Bayesian game, so another agent. Only a hidden bench has completions.
    bench_drop = (source.get("benchDrops") or [LEGACY_BENCH_DROP, LEGACY_BENCH_DROP])[side]
    if bench_drop != LEGACY_BENCH_DROP and information != "open":
        name += f"/benchdrop:{bench_drop}"
    # It spent a budget of cells deepening its answers best first, read one way (IKA-33):
    # another search, so another agent -- in the open game and the hidden one alike.
    deepen = (source.get("deepens") or [LEGACY_DEEPEN, LEGACY_DEEPEN])[side]
    if deepen != LEGACY_DEEPEN:
        name += f"/deepen:{deepen}"
    return name


def write_game(
    handle: Any,  # noqa: ANN401 - any text file object
    record: Any,  # noqa: ANN401 - GameRecord, kept loose to avoid a circular import
    *,
    objective: str,
    search_limit: int | tuple[int, int],
    source: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    """One JSONL line, in the same shape self-play writes, plus its provenance.

    `extra` carries facts about the RUN rather than about the agents -- the game's index
    above all. A head-to-head plays index `i` in both seats from one seed, so the two are
    the same matchup with the arms swapped and the difference is paired; without the index
    written down, nothing downstream can find the pair, and every interval this project has
    reported on a queued match treated 2N paired games as 2N independent ones. Measured on
    `gen10-vs-gen9`: 61% of the 848 pairs scored exactly 0.5, and the honest interval is
    +-2.10 against the +-2.38 reported.
    """
    payload = record.to_json(objective=objective, search_limit=search_limit)
    payload["provenance"] = source
    if extra:
        payload.update(extra)
    handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    handle.flush()


def open_games(path: Path | None) -> Any:  # noqa: ANN401
    """The output file, or a sink that drops everything when no path was given."""
    if path is None:
        class _Sink:
            def write(self, _text: str) -> None: ...
            def flush(self) -> None: ...
            def close(self) -> None: ...
            def __enter__(self) -> Any: return self  # noqa: ANN401
            def __exit__(self, *_exc: object) -> None: ...

        return _Sink()
    path.parent.mkdir(parents=True, exist_ok=True)
    return path.open("a", encoding="utf-8")


__all__ = [
    "SELF_PLAY",
    "agent_name",
    "engine_fingerprint",
    "open_games",
    "q_identity",
    "provenance",
    "write_game",
]

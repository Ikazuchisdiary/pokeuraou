//! M-SM below the deepening's root (Milestone 1A): `smStart`, `smRun`, `smEnd`.
//!
//! The root is `deepen.rs`' own: the Bayesian game over the other side's completions, filled at
//! depth 1 by the root's `beliefNode` fill, the swap oracle (`outside`, `sall`), and the HiGHS
//! LP on the root's matrix that answers the move. Below it the tree is M-SM (`smnode.rs`)
//! instead of the best-first refinement: the root is an M-SM node of K types (its first-play
//! values the depth-1 prices, its rows the reading side's), each child a node of one
//! position. A cell's turn is `Read::turn_prep`'s (the `branches` likeliest kept with their
//! ties and every finished game, the mid-turn and post-faint replacements read on), a leaf is
//! the value server's, an expansion is the Q's ranking of both legal pools (`qmenus::rank_finish_with`:
//! the priors a softmax of the Q's scores, the first-play values the Q's matrix).
//!
//! **The vp prior** (Milestone 2A-1, `"prior": "vp"`): an expansion asks a served VPQ arm
//! (`vpServer`, op `vp_batch`) for each side's policy logit of every action of its legal pool,
//! all of a batch's expansions in a few requests, and ranks each pool by its logits (ties by
//! choice text): no pairwise matrix and no LP. The priors are a softmax of the kept logits over
//! `vpTemp`; the cells start at the node's own leaf value (no first-play matrix, nothing to
//! anchor). The Q road stays the default.
//!
//! **The overlap** (`"overlap"`, on by default): a batch's expansions are known once its descents
//! are made, so the vp prior's pools and arrays are made and its request sent then
//! (`Env::expand_early`, `qmenus::vp_send`); the card answers it while the batch's turns are
//! resolved, and the expansion reads the reply where it would have asked (`qmenus::vp_receive`).
//! The same requests, answered the same, installed in the same order: the same tree to the bit
//! (off: the request after the leaves, as before). Without information sets only (a set's later
//! members wait for its first member's menu). Each expanded node's leaf is held to the VPQ's own
//! V of it (`vpLeafChecked`, `vpLeafMaxDiff`, `vpLeafMeanDiff`): a value arm of the VPQ arm's
//! trunks differs by float noise (measured: 1.4e-6 at most), another net by more.
//!
//! ```text
//! { "kind": "smStart", ...deepenStart's keys...,
//!   "sm": { "batch": B, "k0": 6, "widenC": 1, "widenAlpha": 0.5, "rmIters": 2, "gammaC": 1,
//!           "gammaMax": 0.4, "gammaFloor": 0.02, "nMin": 2, "seed": s, "tau": 0.05,
//!           "attempts": 4, "avgPower": 2,
//!           "qWidth": 48, "qFirst": true, "anchorQ": true, "oracleEvery": 4, "maxDepth": 64,
//!           "maxNodes": 2000000, "backup": "nash" | "sample", "decidedNode": 1e-6,
//!           "prior": "q" | "vp", "vpServer": S?, "vpProperties": bool?, "vpTemp": 1,
//!           "infoSet": false, "isAlign": 4, "overlap": true } }
//! { "kind": "smRun", "id": n, "ms": t?, "cells": c?, "sims": s?, "steps": k?, "grow": [A0, A1]?,
//!   "walk": bool? }
//! { "kind": "smEnd", "id": n }
//! ```
//!
//! A snapshot is `deepenRun`'s (the root's prices are the resolved root cells' values, the
//! others their depth-1 values, and the LP's answer on them), its counts M-SM's: `cells` the
//! counted cells (leaves evaluated, turns resolved and the replacement nodes' cells), `refines`
//! and `expanded` the cells resolved, `fills` the leaf requests, `steps` the batches, `depth`
//! one more than the deepest descent; and `sm`: the simulations, evaluations, expansions,
//! nodes, the depths reached, the batches overlapped and the V check, and `phaseUs` by M-SM's
//! phases.
//!
//! **Information sets** (Milestone 3-A, `"infoSet": true`; off by default): below a root of
//! K > 1 completions the nodes whose positions are one public state share the reading side's
//! strategy (`smnode.rs`). The public state masks the other side's unseen bench: a completion's
//! hidden Pokemon are those of the other side's party indices where the completions differ
//! (`Hidden`), and one is unseen on a path until it shows itself there (`hiddenbench::
//! shows_itself`: on the field, fainted, hurt, statused, boosted, ...; seen once, seen for the
//! rest of the path: the node's mark). The reading side's actions are matched across members by
//! their choice text. With one completion the read is the one without it, to the bit.
//!
//! Milestone 3-B: the public state reads no party index of the other side (`Position::
//! public_hash`: its field by position, its seen bench a multiset, its unseen bench a count), so
//! the completions that hold a Pokemon at another index, or swapped one to another index on a
//! switch, stay one state. A post-faint replacement the reading side chooses among two options
//! or more (`reader_replaces`) is a node of the tree (`Menu::Replace`: each side's options, its
//! leaf and first-play values the scored phases), so the reading side's choice is one strategy
//! over the set and none of its probability enters the types' reach; the other replacements
//! stay folded into the turn (`Env::finish`). A set's later members are expanded with its first
//! member's reading-side menu (`Env::expand_in`: the Q's or the vp's ranking of the other side
//! only). A self-switch's mid-turn choice (`Read::resumed`) is still each type's own.
//!
//! **Threads** (Milestone 1C): with the port's cell pool (`par::Pool`, `--threads` /
//! `POKEURAOU_PORT_THREADS`) a batch's turns, its expansions' legal pools, arrays and Q games,
//! and its leaves' encodings are made on the pool's threads, each item from its own copy of its
//! position (`Position::detached`), and taken back in the order they were asked: a read is the
//! same tree to the bit at any thread count.

use super::*;
use crate::smnode::{self, Branches, Env, Expansion, Next, Params, Tree, Turn, TurnAsk};

/// A node's menus: the root's are the read's own (`Read::root`), a child's its two ranked lists,
/// a replacement node's (information sets, Milestone 3-B) each side's replacement options.
pub(super) enum Menu {
    Root,
    Child { rows: Vec<SideAct>, cols: Vec<SideAct> },
    Replace { rows: Vec<Vec<SlotAction>>, cols: Vec<Vec<SlotAction>> },
}

/// A replacement option's text for the information sets' keys: each slot's switch by species
/// (no party index), pass or move.
fn replace_text(option: &[SlotAction]) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for a in option {
        let _ = match a {
            SlotAction::Switch { slot, species, .. } => write!(out, "s{slot} {};", species.as_str()),
            SlotAction::Pass { slot } => write!(out, "p{slot};"),
            SlotAction::Move { slot, move_id, target, mega } => write!(out, "m{slot} {} {target:?} {mega};", move_id.as_str()),
        };
    }
    out
}

/// Information sets (Milestone 3-B): whether `pos` owes a replacement the reading side `own`
/// chooses among two options or more. Such a position is a node of the tree (`Menu::Replace`),
/// its reading side's choice one strategy over the set's types and none of its probability in
/// their reach; the replacements no reading-side choice is made in stay folded into the cell's
/// branches (`Env::finish`: the other side's choice is its type's own).
pub(super) fn reader_replaces(pos: &Position, own: usize) -> bool {
    if pos.ended {
        return false;
    }
    let needed = crate::resolve::commands::replacements_needed(pos);
    if !needed.iter().flatten().any(|o| *o) {
        return false;
    }
    crate::replacephase::options_of(pos, own, &needed[own]).len() >= 2
}

/// The phases outside the tree's own (`smnode::Clock`), in microseconds.
#[derive(Clone, Copy, Default)]
struct Phases {
    encode: f64,
    leaf_wait: f64,
    /// The post-faint replacement nodes' server wait (`Env::finish`).
    replace_wait: f64,
    q_wait: f64,
    solve: f64,
    oracle: f64,
    /// The batch's turns resolved (`resolve_turn`, on the pool's threads where there is one).
    resolve: f64,
    /// The cells' turns read on after `resolve_turn` (`turn_cut_after`: the mid-turn
    /// replacements, each a request), and the server's share of it.
    resume: f64,
    resume_wait: f64,
    /// Phase C-2: the requests the mid-turn replacements were scored in.
    resume_requests: u64,
    /// The expansions' legal pools and Q arrays, and their Q games solved and ranked.
    q_prep: f64,
    q_rank: f64,
}

/// How an expansion ranks a node's pools: the Q's matrix and its game (the default), or a served
/// VPQ arm's per-action policy logits (Milestone 2A-1).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Prior {
    Q,
    Vp,
}

/// The vp prior's settings: the VPQ arm's server, whether its arrays carry the port's features,
/// and the softmax's temperature on the logits.
pub(super) struct VpPrior {
    server: crate::served::Server,
    properties: bool,
    temp: f64,
}

/// Most positions, and most actions of both pools of all of them, in one `vp_batch` request
/// (the server's `infer_gpu::VP_ITEMS` / `VP_ACTS` bound them).
const VP_CHUNK: usize = 64;
const VP_MAX_ACTS: usize = crate::infer_gpu::VP_ACTS;

/// M-SM's state in a read.
pub(super) struct Sm {
    tree: Tree<Position, Menu>,
    leaf_server: crate::served::Server,
    q_server: crate::served::Server,
    /// The ranked pool's cap per side.
    q_width: usize,
    tau: f64,
    q_first: bool,
    oracle_every: u64,
    phases: Phases,
    /// The pool the batch's work is spread over (None: one thread).
    pool: Option<&'static crate::par::Pool>,
    /// Consecutive batches that did nothing.
    idle_run: u64,
    resolved_turns: u64,
    /// The vp prior's settings (None: the Q's).
    vp: Option<VpPrior>,
    /// Information sets: each completion's hidden Pokemon (None: off, or one completion), and
    /// the reveals met (`Env::reveal` calls that found a hidden Pokemon shown).
    hidden: Option<Hidden>,
    reveals: u64,
    /// Information sets: the replacement nodes expanded (`Menu::Replace`).
    replace_nodes: u64,
    /// Cached replacement node scores from `leaves()` for `expand_in()` so each replacement node
    /// is scored and counted once.
    replace_cache: std::collections::HashMap<u64, Vec<(Position, [Vec<Vec<SlotAction>>; 2], Vec<f32>)>>,
    /// Whether the last `sm_sync` root LP solve succeeded.
    solved: bool,
    /// The vp prior: each expanded node's leaf against the VPQ's own V of it (`VpCheck`).
    vp_check: VpCheck,
}

/// The vp prior's V of each expanded position held to the node's leaf (the value arm's): how
/// many, the largest and summed absolute differences. A value arm of the VPQ arm's own trunk
/// (`rnet::same_value_net`) differs by float noise at most; another net shows here.
#[derive(Clone, Copy, Default)]
pub(super) struct VpCheck {
    checked: u64,
    max: f64,
    sum: f64,
}

/// An expansion of the vp prior started before the batch's turns (`Env::expand_early`): the
/// positions' pools and arrays, and the request the server is answering.
struct EarlyVp {
    preps: Vec<crate::qmenus::RankPrep>,
    pending: crate::qmenus::VpPending,
    stats: crate::served::Stats,
}

/// Information sets: the other side (the completions' side) and each completion's hidden
/// Pokemon, by base species, in the party order of the indices where the completions differ.
pub(super) struct Hidden {
    opp: usize,
    species: Vec<Vec<crate::id::Id>>,
    /// Phase C-1, CTS public states (None: off, the read before it to the bit): the set fields
    /// the completions do not agree on, by base species (`position::HIDE_*` bits). A field is
    /// one mark bit of every type, after its hidden Pokemon's (`fields_at`).
    fields: Option<Vec<(crate::id::Id, u8)>>,
}

/// The `HIDE_*` bits, one at a time.
const HIDE_BITS: [u8; 5] = [
    crate::position::HIDE_ITEM,
    crate::position::HIDE_ABILITY,
    crate::position::HIDE_NATURE,
    crate::position::HIDE_SP,
    crate::position::HIDE_MOVES,
];

use crate::position::set_fields_differ;

impl Hidden {
    /// The completions' hidden Pokemon (None where there is one completion).
    fn of(comps: &[Position], side: usize) -> Option<Hidden> {
        if comps.len() < 2 {
            return None;
        }
        let opp = 1 - side;
        let first = &comps[0].sides[opp].pokemon;
        let at: Vec<usize> = (0..first.len())
            .filter(|&i| comps.iter().any(|c| c.sides[opp].pokemon.get(i).is_none_or(|m| **m != *first[i])))
            .take(64)
            .collect();
        let species = comps
            .iter()
            .map(|c| at.iter().filter_map(|&i| c.sides[opp].pokemon.get(i).map(|m| m.base_species)).collect())
            .collect();
        Some(Hidden { opp, species, fields: None })
    }

    /// Phase C-1, CTS worlds (completions that differ in a Pokemon's set: item, ability, nature,
    /// SP, moves): a Pokemon is hidden whole only where the completions put another species at
    /// its party index; where they hold one species with other sets, only the set fields they do
    /// not agree on are masked, each until the path shows it (`reveal`). None: one completion.
    fn of_cts(comps: &[Position], side: usize) -> Option<Hidden> {
        if comps.len() < 2 {
            return None;
        }
        let opp = 1 - side;
        let first = &comps[0].sides[opp].pokemon;
        let at: Vec<usize> = (0..first.len())
            .filter(|&i| comps.iter().any(|c| c.sides[opp].pokemon.get(i).is_none_or(|m| m.base_species != first[i].base_species)))
            .take(32)
            .collect();
        let species: Vec<Vec<crate::id::Id>> = comps
            .iter()
            .map(|c| at.iter().filter_map(|&i| c.sides[opp].pokemon.get(i).map(|m| m.base_species)).collect())
            .collect();
        // Each species' fields the completions do not agree on (over every pair that holds it).
        let mut fields: Vec<(crate::id::Id, u8)> = Vec::new();
        let mut seen: Vec<(crate::id::Id, &crate::position::Pokemon)> = Vec::new();
        for c in comps {
            for m in c.sides[opp].pokemon.iter() {
                match seen.iter().find(|(sp, _)| *sp == m.base_species) {
                    None => seen.push((m.base_species, m)),
                    Some((_, base)) => {
                        let d = set_fields_differ(base, m);
                        if d == 0 {
                            continue;
                        }
                        match fields.iter_mut().find(|(sp, _)| *sp == m.base_species) {
                            Some(f) => f.1 |= d,
                            None => fields.push((m.base_species, d)),
                        }
                    }
                }
            }
        }
        // The mark holds at most 64 bits: species first, then one a field.
        let mut room = 64usize.saturating_sub(species.iter().map(Vec::len).max().unwrap_or(0));
        let mut kept = Vec::new();
        for (sp, f) in fields {
            let bits = f.count_ones() as usize;
            if bits > room {
                break;
            }
            room -= bits;
            kept.push((sp, f));
        }
        Some(Hidden { opp, species, fields: Some(kept) })
    }

    /// The field bits after the hidden Pokemon's of completion k: (bit, species, `HIDE_*` bit).
    fn fields_at(&self, k: usize) -> Vec<(usize, crate::id::Id, u8)> {
        let mut out = Vec::new();
        let mut bit = self.species[k].len();
        for (sp, f) in self.fields.iter().flatten() {
            for h in HIDE_BITS {
                if f & h != 0 {
                    out.push((bit, *sp, h));
                    bit += 1;
                }
            }
        }
        out
    }

    /// The marks' bits completion k has (one per hidden Pokemon, then one per CTS field).
    fn full(&self, k: usize) -> u64 {
        let n = self.species[k].len() + self.fields.iter().flatten().map(|(_, f)| f.count_ones() as usize).sum::<usize>();
        if n >= 64 {
            !0
        } else {
            (1u64 << n) - 1
        }
    }

    /// Phase C-1: each party index's set fields still masked under `mark` (`HIDE_*` bits; all 0
    /// without CTS fields). Used moves always show (`Pokemon::public_view`).
    fn hide(&self, k: usize, mark: u64, s: &Position) -> Vec<u8> {
        let mons = &s.sides[self.opp].pokemon;
        let mut out = vec![0u8; mons.len()];
        if self.fields.is_none() {
            return out;
        }
        for (bit, sp, h) in self.fields_at(k) {
            if bit < 64 && mark & (1u64 << bit) != 0 {
                for (i, m) in mons.iter().enumerate() {
                    if m.base_species == sp {
                        out[i] |= h;
                    }
                }
            }
        }
        out
    }

    /// The sets' audit (the snapshot's `is*` beside `smnode::IsStats`): the sets one of whose
    /// members has seen a hidden Pokemon on its path and their members, the others' members,
    /// the sets of depth 1 and their members, and the sets whose members do not all show the
    /// other side's same Pokemon (by party index and species, `shows_itself`), which a public
    /// state never allows: a hidden Pokemon on the field kept masked would.
    fn audit(&self, tree: &Tree<Position, Menu>) -> Audit {
        // The shown Pokemon by field position (the bench's `usize::MAX`) and species, sorted: no
        // party index (a switch moves one to another index in one completion than another).
        let shown = |s: &Position| -> Vec<(usize, crate::id::Id)> {
            let side = &s.sides[self.opp];
            let mut out: Vec<(usize, crate::id::Id)> = side
                .pokemon
                .iter()
                .enumerate()
                .filter(|(_, m)| crate::hiddenbench::shows_itself(m))
                .map(|(i, m)| (side.active.iter().position(|a| *a == Some(i)).unwrap_or(usize::MAX), m.base_species))
                .collect();
            out.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.as_str().cmp(b.1.as_str())));
            out
        };
        let mut out = Audit::default();
        for set in &tree.sets {
            let nodes: Vec<&smnode::Node<Position, Menu>> = set.members.iter().map(|m| &tree.nodes[*m as usize]).collect();
            let n = nodes.len() as u64;
            if nodes.iter().any(|n| n.mark & self.full(n.ty as usize) != self.full(n.ty as usize)) {
                out.revealed_sets += 1;
                out.revealed_members += n;
            } else {
                out.hidden_sets += 1;
                out.hidden_members += n;
            }
            if nodes[0].depth == 1 {
                out.depth1_sets += 1;
                out.depth1_members += n;
            }
            let first = shown(&nodes[0].state);
            if nodes.iter().skip(1).any(|n| shown(&n.state) != first) {
                out.false_merges += 1;
            }
        }
        // The root's cells (i, j) two types or more resolved, and those where two of them share
        // a child's set (an action that reveals nothing reaches one public state).
        let root = tree.root();
        let (m, n, kn) = (root.width[0], root.width[1], root.w.len());
        for i in 0..m {
            for j in 0..n {
                let sets: Vec<Vec<u32>> = (0..kn)
                    .filter_map(|k| {
                        let c = root.cell(k, i, j);
                        (c.chance > 0 && c.chance != u32::MAX).then(|| {
                            tree.chances[(c.chance - 1) as usize]
                                .kids
                                .iter()
                                .filter_map(|(_, kid, _)| match kid {
                                    smnode::Kid::Node(id) => Some(tree.nodes[*id as usize].set),
                                    smnode::Kid::Done(_) => None,
                                })
                                .collect()
                        })
                    })
                    .collect();
                if sets.len() >= 2 {
                    out.root_pairs += 1;
                    let shared = sets.iter().enumerate().any(|(a, sa)| sets[a + 1..].iter().any(|sb| sa.iter().any(|x| sb.contains(x))));
                    out.root_pairs_shared += u64::from(shared);
                }
            }
        }
        out
    }

    /// The mark of a position `s` of completion k reached under `parent`: each of its hidden
    /// Pokemon (by species, wherever its party index) still unseen unless `s` shows it.
    fn reveal(&self, k: usize, parent: u64, s: &Position) -> u64 {
        let mut mark = parent & self.full(k);
        for (i, sp) in self.species[k].iter().enumerate() {
            if mark & (1u64 << i) == 0 {
                continue;
            }
            if s.sides[self.opp].pokemon.iter().any(|m| m.base_species == *sp && crate::hiddenbench::shows_itself(m)) {
                mark &= !(1u64 << i);
            }
        }
        if self.fields.is_some() {
            // Phase C-1: an item is seen once it is used up, lost or changed (from a known base
            // item), or Mega Evolves; an ability once it Mega Evolves. Nature and SP stay masked
            // (the HP shows as a percentage), as do the moves not used (the used ones show).
            use crate::position::{HIDE_ABILITY, HIDE_ITEM};
            for (bit, sp, h) in self.fields_at(k) {
                if bit >= 64 || mark & (1u64 << bit) == 0 {
                    continue;
                }
                let shown = s.sides[self.opp].pokemon.iter().any(|m| {
                    m.base_species == sp
                        && match h {
                            HIDE_ITEM => (m.base_item.is_some() && m.item != m.base_item) || m.is_mega,
                            HIDE_ABILITY => m.is_mega,
                            _ => false,
                        }
                });
                if shown {
                    mark &= !(1u64 << bit);
                }
            }
        }
        mark
    }

    /// Party index i's Pokemon is completion k's hidden one still unseen under `mark`.
    fn masked(&self, k: usize, mark: u64, s: &Position) -> Vec<bool> {
        let list = &self.species[k];
        s.sides[self.opp]
            .pokemon
            .iter()
            .map(|m| list.iter().enumerate().any(|(i, sp)| mark & (1u64 << i) != 0 && m.base_species == *sp))
            .collect()
    }
}

/// `Hidden::audit`'s counts.
#[derive(Default)]
struct Audit {
    revealed_sets: u64,
    revealed_members: u64,
    hidden_sets: u64,
    hidden_members: u64,
    depth1_sets: u64,
    depth1_members: u64,
    false_merges: u64,
    root_pairs: u64,
    root_pairs_shared: u64,
}

/// FNV-1a of a choice's text (`Env::action_keys`).
fn text_key(text: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// The first-play values `first[k][i][j]` this many actions per side keep at most.
const FIRST_CAP: usize = 48;

/// The transposition table's key of a position: its structural hash (every field, nothing
/// built; `==` settles a collision).
fn position_key(pos: &Position) -> u64 {
    pos.structural_hash()
}

/// Leaves a batch encodes on one thread below this many (a pool's map costs more than it saves).
const LEAF_PAR_MIN: usize = 32;

/// The tree's positions lent to the pool's threads for one map (`par::Pool::map_with`).
///
/// A `Position` holds `Rc`s and is not `Sync`. Reading one from several threads at once is
/// sound while nothing writes to it and no thread touches its reference counts: the tree is not
/// touched while a map runs (the asking thread is inside it), and an item only reads its
/// borrow to make a copy of its own (`Position::detached`), never cloning or dropping a part of
/// it. What an item hands back is built from that copy (`par::Handoff`'s rule).
struct Lent<T>(T);

// SAFETY: see the type's documentation.
unsafe impl<T> Sync for Lent<T> {}

impl<T> Lent<T> {
    /// The lent value. Closures call this rather than naming `.0`: a closure that names the
    /// field captures the field alone (not `Sync`), not the wrapper.
    fn get(&self) -> &T {
        &self.0
    }
}

/// The softmax of `scores / tau`.
fn softmax(scores: &[f64], tau: f64) -> Vec<f64> {
    if scores.is_empty() {
        return Vec::new();
    }
    let top = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let raw: Vec<f64> = scores.iter().map(|s| ((s - top) / tau.max(1e-9)).exp()).collect();
    let total: f64 = raw.iter().sum();
    raw.iter().map(|r| r / total).collect()
}

/// A cell whose kept branches owe replacements: finished with the batch's others (`finish`).
pub(super) struct Held {
    prep: Prep,
    branches: Vec<(f64, Position)>,
    depth: usize,
    /// The cell's own position (its children share what they did not change, `close`).
    parent: Position,
}

/// Phase C-2: a batch cell's turn between its cut and its pauses' scores (`Env::turns`).
enum Cut {
    /// A replacement node's cell (no turn: its phase is read in order).
    Replace(Prep),
    /// Stopped at its turn (`prep` says why).
    Stopped(Prep),
    /// Its branches, no pause.
    Ready(Prep, Vec<(f64, Position)>),
    /// Its branches and its mid-turn pauses built, waiting for their scores.
    Paused(Prep, Vec<(f64, Position)>, ResumeLevel),
}

fn owes(pos: &Position) -> bool {
    crate::resolve::commands::replacements_needed(pos).iter().flatten().any(|o| *o)
}

/// The tree's environment of real positions, on the read it hangs below.
struct Real<'a, 'r> {
    reg: &'a Reg,
    encoder: &'a crate::encode::Encoder<'r>,
    read: &'a mut Read,
    leaf_server: &'a crate::served::Server,
    q_server: &'a crate::served::Server,
    q_width: usize,
    tau: f64,
    q_first: bool,
    phases: &'a mut Phases,
    resolved: &'a mut u64,
    pool: Option<&'static crate::par::Pool>,
    vp: Option<&'a VpPrior>,
    hidden: Option<&'a Hidden>,
    reveals: &'a mut u64,
    replace_nodes: &'a mut u64,
    replace_cache: &'a mut std::collections::HashMap<u64, Vec<(Position, [Vec<Vec<SlotAction>>; 2], Vec<f32>)>>,
    /// The batch's expansion started before its turns (`Env::expand_early`), if any.
    early: Option<EarlyVp>,
    /// The VPQ's V of the positions the last `expand` ranked (None where it ranked none).
    vp_values: Vec<Option<f64>>,
    vp_check: &'a mut VpCheck,
}

impl Drop for Real<'_, '_> {
    /// A batch that stopped between `expand_early` and `expand` (a fault) reads its reply, so
    /// the connection is clean for the next request.
    fn drop(&mut self) {
        if let (Some(early), Some(vp)) = (self.early.take(), self.vp) {
            let mut stats = early.stats;
            let _ = crate::qmenus::vp_receive(&vp.server, &early.preps, early.pending, &mut stats);
        }
    }
}

impl Real<'_, '_> {
    /// The vp prior's pools and arrays of `states` (on the pool's threads).
    fn vp_preps(&mut self, states: &[&Position], vp: &VpPrior) -> Result<Vec<crate::qmenus::RankPrep>, smnode::Fault> {
        let clock = Instant::now();
        let (reg, rules, properties) = (self.reg, self.read.rules, vp.properties);
        let pool = self.pool.filter(|_| states.len() > 1);
        let preps: Vec<Result<crate::qmenus::RankPrep, String>> = match pool {
            None => states.iter().map(|s| crate::qmenus::rank_prep(reg, self.encoder, rules, s, properties)).collect(),
            Some(pool) => {
                let lent = Lent(states);
                pool.map_with(
                    states.len(),
                    || ThreadEncoder::of(reg),
                    |own, i| {
                        let copy = lent.get()[i].detached();
                        crate::qmenus::rank_prep(reg, own.get(), rules, &copy, properties)
                    },
                )
            }
        };
        let preps: Vec<crate::qmenus::RankPrep> =
            preps.into_iter().collect::<Result<_, _>>().map_err(|e| json!({ "invalid": e }))?;
        self.phases.q_prep += clock.elapsed().as_secs_f64() * 1e6;
        Ok(preps)
    }

    /// `Env::expand` by the vp prior: the pools and arrays (on the pool's threads), one
    /// `vp_batch` request per `VP_CHUNK` positions, each pool ranked by its logits.
    fn expand_vp(
        &mut self,
        states: &[&Position],
        vp: &VpPrior,
        forced: &[Option<Vec<String>>],
    ) -> Result<Vec<Option<Expansion<Menu>>>, smnode::Fault> {
        let own = self.hidden.map_or(0, |h| 1 - h.opp);
        let given = |i: usize| forced.get(i).and_then(|f| f.as_deref()).map(|t| (own, t));
        let width = self.q_width;
        let pool = self.pool.filter(|_| states.len() > 1);
        // The batch's expansion started before its turns is these states' (`Tree::batch` asks
        // for the same states in the same order); read it.
        let mut started = self.early.take();
        if started.as_ref().is_some_and(|e| !forced.is_empty() || e.preps.len() != states.len()) {
            // Not these states' (never, by `Tree::batch`): its reply read off and dropped, so
            // the connection is clean for the request below.
            let EarlyVp { preps, pending, mut stats } = started.take().expect("checked above");
            crate::qmenus::vp_receive(&vp.server, &preps, pending, &mut stats)?;
        }
        let (preps, outs, stats) = match started {
            Some(EarlyVp { preps, pending, mut stats }) => {
                let outs = crate::qmenus::vp_receive(&vp.server, &preps, pending, &mut stats)?;
                (preps, outs, stats)
            }
            None => {
                let preps = self.vp_preps(states, vp)?;
                let mut stats = crate::served::Stats::default();
                let outs = crate::qmenus::vp_ask(&vp.server, &preps, VP_CHUNK, VP_MAX_ACTS, &mut stats)?;
                (preps, outs, stats)
            }
        };
        self.vp_values = outs.iter().map(|o| o.as_ref().map(|o| o.v)).collect();
        crate::qmenus::MENUS.fetch_add(states.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let clock = Instant::now();
        let ranked: Vec<Option<crate::qmenus::Ranked>> = match pool {
            None => (0..preps.len()).map(|i| outs[i].as_ref().map(|o| crate::qmenus::vp_finish_with(&preps[i], o, width, given(i)))).collect(),
            Some(pool) => pool.map_with(
                preps.len(),
                || (),
                |_, i| outs[i].as_ref().map(|o| crate::qmenus::vp_finish_with(&preps[i], o, width, given(i))),
            ),
        };
        self.phases.q_rank += clock.elapsed().as_secs_f64() * 1e6;
        let wait = stats.wait_ns as f64 / 1e3;
        self.phases.q_wait += wait;
        self.read.wait_us += wait;
        self.read.q_requests += stats.requests;
        self.read.child_passes += 1;
        self.read.child_ranked += states.len() as u64;
        Ok(ranked
            .into_iter()
            .map(|r| {
                let r = r?;
                let [rows, cols] = r.menus;
                let n = [rows.len(), cols.len()];
                if n[0] == 0 || n[1] == 0 {
                    return None;
                }
                let prior = [softmax(&r.scores[0], vp.temp), softmax(&r.scores[1], vp.temp)];
                Some(Expansion { menu: Menu::Child { rows, cols }, n, prior, first_dims: [0, 0], first: Vec::new(), value: None })
            })
            .collect())
    }

    /// Information sets: `pos` is a replacement node of the tree (`reader_replaces`; the read
    /// reads on after replacements).
    fn replace_node(&self, pos: &Position) -> bool {
        self.read.replace && self.hidden.is_some_and(|h| reader_replaces(pos, 1 - h.opp))
    }

    /// Replacement nodes' jobs and matrices (side 0's), all scored in one request; None where
    /// the port refused one (a fault stops the read).
    fn score_replace(&mut self, states: &[&Position]) -> Result<Vec<Option<(ReplaceJob, Vec<f64>)>>, smnode::Fault> {
        let mut jobs: Vec<Option<ReplaceJob>> = Vec::with_capacity(states.len());
        for s in states {
            match self.read.replace_job(self.reg, self.encoder, s) {
                Ok(job) => jobs.push(Some(job)),
                Err(Replacing::Refused(_)) => jobs.push(None),
                Err(Replacing::Fault(fault)) => return Err(fault),
            }
        }
        let refs: Vec<&crate::replacenode::EncodedJob> = jobs.iter().flatten().map(|j| &j.job).collect();
        let values = if refs.is_empty() {
            Vec::new()
        } else {
            let mut stats = crate::served::Stats::default();
            let values = crate::replacenode::score_jobs(self.leaf_server, &self.encoder.widths, &refs, &mut stats)?;
            let wait = stats.wait_ns as f64 / 1e3;
            self.phases.replace_wait += wait;
            self.read.wait_us += wait;
            self.read.leaf_requests += stats.requests;
            values
        };
        drop(refs);
        let mut values = values.into_iter();
        let mut out = Vec::with_capacity(jobs.len());
        for job in jobs {
            let Some(job) = job else {
                out.push(None);
                continue;
            };
            let v = values.next().ok_or_else(|| json!({ "fault": "a replacement node was not scored" }))?;
            let (m, n) = (job.options[0].len(), job.options[1].len());
            let mut ended = 0u64;
            match crate::replacenode::job_matrix(&job.job, v, false, &mut ended, m, n) {
                Ok((cells, _)) => {
                    self.read.spent += (m * n) as u64;
                    out.push(Some((job, cells)));
                }
                Err(_) => out.push(None),
            }
        }
        Ok(out)
    }

    /// `Env::leaves` of positions that are not replacement nodes.
    fn leaves_plain(&mut self, states: &[&Position]) -> Result<Vec<f64>, smnode::Fault> {
        if states.is_empty() {
            return Ok(Vec::new());
        }
        let clock = Instant::now();
        let rules = self.read.child_rules;
        // The rows are the server's in the order asked, however they are cut into blocks.
        let (encoded, rows): (Vec<crate::encode::Encoded>, Vec<usize>) = match self.pool.filter(|_| states.len() >= LEAF_PAR_MIN) {
            None => (vec![self.encoder.encode_positions_with(states, rules)], vec![states.len()]),
            Some(pool) => {
                let parts = pool.threads().min(states.len());
                let size = states.len().div_ceil(parts);
                let cuts: Vec<(usize, usize)> =
                    (0..states.len()).step_by(size).map(|start| (start, (start + size).min(states.len()))).collect();
                let reg = self.reg;
                let lent = Lent(states);
                let blocks = pool.map_with(
                    cuts.len(),
                    || ThreadEncoder::of(reg),
                    |own, c| {
                        let (start, stop) = cuts[c];
                        let copies: Vec<Position> = lent.get()[start..stop].iter().map(|p| p.detached()).collect();
                        let refs: Vec<&Position> = copies.iter().collect();
                        own.get().encode_positions_with(&refs, rules)
                    },
                );
                (blocks, cuts.iter().map(|(a, b)| b - a).collect())
            }
        };
        self.phases.encode += clock.elapsed().as_secs_f64() * 1e6;
        let mut stats = crate::served::Stats::default();
        let blocks: Vec<&crate::encode::Encoded> = encoded.iter().collect();
        let batch = crate::served::begin(self.leaf_server, &self.encoder.widths, &blocks, &rows, &mut stats)
            .map_err(crate::beliefnode::server_failed)?;
        let values = crate::served::finish(self.leaf_server, batch, &mut stats).map_err(crate::beliefnode::server_failed)?;
        let wait = stats.wait_ns as f64 / 1e3;
        self.phases.leaf_wait += wait;
        self.read.wait_us += wait;
        self.read.leaf_requests += stats.requests;
        self.read.fills += 1;
        self.read.spent += states.len() as u64;
        Ok(values)
    }

    /// `Env::expand` by the Q's matrices, the reading side's menu given where `forced` names
    /// one (its choice texts; information sets).
    fn expand_q(&mut self, states: &[&Position], forced: &[Option<Vec<String>>]) -> Result<Vec<Option<Expansion<Menu>>>, smnode::Fault> {
        if let Some(vp) = self.vp {
            return self.expand_vp(states, vp, forced);
        }
        let own = self.hidden.map_or(0, |h| 1 - h.opp);
        let given = |i: usize| forced.get(i).and_then(|f| f.as_deref()).map(|t| (own, t));
        let clock = Instant::now();
        let (reg, rules, properties, width) = (self.reg, self.read.rules, self.read.properties, self.q_width);
        let pool = self.pool.filter(|_| states.len() > 1);
        let preps: Vec<Result<crate::qmenus::RankPrep, String>> = match pool {
            None => states.iter().map(|s| crate::qmenus::rank_prep(reg, self.encoder, rules, s, properties)).collect(),
            Some(pool) => {
                let lent = Lent(states);
                pool.map_with(
                    states.len(),
                    || ThreadEncoder::of(reg),
                    |own, i| {
                        let copy = lent.get()[i].detached();
                        crate::qmenus::rank_prep(reg, own.get(), rules, &copy, properties)
                    },
                )
            }
        };
        let preps: Vec<crate::qmenus::RankPrep> =
            preps.into_iter().collect::<Result<_, _>>().map_err(|e| json!({ "invalid": e }))?;
        self.phases.q_prep += clock.elapsed().as_secs_f64() * 1e6;
        let mut stats = crate::served::Stats::default();
        let matrices = crate::qmenus::rank_ask(self.q_server, &preps, Q_CHUNK, &mut stats)?;
        crate::qmenus::MENUS.fetch_add(states.len() as u64, std::sync::atomic::Ordering::Relaxed);
        let clock = Instant::now();
        let ranked: Vec<Option<crate::qmenus::Ranked>> = match pool {
            None => (0..preps.len())
                .map(|i| matrices[i].as_ref().map(|q| crate::qmenus::rank_finish_with(&preps[i], q, width, EPS, given(i))))
                .collect(),
            Some(pool) => pool.map_with(
                preps.len(),
                || (),
                |_, i| matrices[i].as_ref().map(|q| crate::qmenus::rank_finish_with(&preps[i], q, width, EPS, given(i))),
            ),
        };
        self.phases.q_rank += clock.elapsed().as_secs_f64() * 1e6;
        let wait = stats.wait_ns as f64 / 1e3;
        self.phases.q_wait += wait;
        self.read.wait_us += wait;
        self.read.q_requests += stats.requests;
        self.read.child_passes += 1;
        self.read.child_ranked += states.len() as u64;
        Ok(ranked
            .into_iter()
            .map(|r| {
                let r = r?;
                let [rows, cols] = r.menus;
                let n = [rows.len(), cols.len()];
                if n[0] == 0 || n[1] == 0 {
                    return None;
                }
                let prior = [softmax(&r.scores[0], self.tau), softmax(&r.scores[1], self.tau)];
                let (first_dims, first, value) = if self.q_first {
                    let dims = [n[0].min(FIRST_CAP), n[1].min(FIRST_CAP)];
                    let first = (0..dims[0]).flat_map(|i| (0..dims[1]).map(move |j| (i, j))).map(|(i, j)| r.q[i * n[1] + j] as f32).collect();
                    (dims, first, r.value)
                } else {
                    ([0, 0], Vec::new(), None)
                };
                Some(Expansion { menu: Menu::Child { rows, cols }, n, prior, first_dims, first, value })
            })
            .collect())
    }

    /// A cell's `Prep` closed: counted in the read, and its branches as the tree reads them.
    fn close(&mut self, prep: Prep, depth: usize, parent: &Position) -> Result<Branches<Position>, smnode::Fault> {
        *self.resolved += 1;
        let read = &mut *self.read;
        read.spent += 1 + prep.replace_cells;
        read.live_branches += prep.live;
        read.owed_branches += prep.owed;
        read.replaced_count += prep.replaced;
        read.resumed_count += prep.resumed;
        read.refines += 1;
        read.level_sum += depth as u64;
        read.notes.extend(prep.notes);
        let Some((branches, total)) = prep.branches else {
            read.refused_count += 1;
            return Ok(None);
        };
        read.expanded += 1;
        read.deepest = read.deepest.max(depth + 1);
        let mut out = Vec::with_capacity(branches.len());
        for (p, mut child) in branches {
            let w = p / total;
            if child.ended {
                let v = crate::objective::decided(&child).ok_or_else(|| json!({ "fault": "a finished branch has no result" }))?;
                out.push((w, Next::Done(v)));
            } else {
                // Phase C-2: the child holds only what its turn changed.
                child.share_from(parent);
                out.push((w, Next::State(child)));
            }
        }
        Ok(Some(out))
    }
}

impl Env for Real<'_, '_> {
    type State = Position;
    type Menu = Menu;
    type Pending = Box<Held>;

    fn key(&mut self, s: &Position) -> u64 {
        position_key(s)
    }

    fn same(&self, a: &Position, b: &Position) -> bool {
        a == b
    }

    fn reveal(&mut self, k: usize, parent: u64, s: &Position) -> u64 {
        let Some(h) = self.hidden else { return parent };
        let mark = h.reveal(k, parent, s);
        if mark != parent & h.full(k) {
            *self.reveals += 1;
        }
        mark
    }

    fn public_key(&mut self, k: usize, mark: u64, s: &Position) -> u64 {
        match self.hidden {
            None => position_key(s),
            Some(h) if h.fields.is_some() => s.public_view(h.opp, &h.hide(k, mark, s)).public_hash(h.opp, &h.masked(k, mark, s)),
            Some(h) => s.public_hash(h.opp, &h.masked(k, mark, s)),
        }
    }

    fn public_same(&self, a: (&Position, usize, u64), b: (&Position, usize, u64)) -> bool {
        match self.hidden {
            None => a.0 == b.0,
            Some(h) if h.fields.is_some() => {
                let va = a.0.public_view(h.opp, &h.hide(a.1, a.2, a.0));
                let vb = b.0.public_view(h.opp, &h.hide(b.1, b.2, b.0));
                va.public_same(&h.masked(a.1, a.2, a.0), &vb, &h.masked(b.1, b.2, b.0), h.opp)
            }
            Some(h) => a.0.public_same(&h.masked(a.1, a.2, a.0), b.0, &h.masked(b.1, b.2, b.0), h.opp),
        }
    }

    fn action_keys(&self, menu: &Menu, side: usize, n: usize) -> Vec<u64> {
        match menu {
            Menu::Root => (0..n as u64).collect(),
            Menu::Child { rows, cols } => {
                let list = if side == 0 { rows } else { cols };
                list.iter().take(n).map(|a| text_key(&choice(a))).collect()
            }
            Menu::Replace { rows, cols } => {
                let list = if side == 0 { rows } else { cols };
                list.iter().take(n).map(|o| text_key(&replace_text(o))).collect()
            }
        }
    }

    fn leaves(&mut self, states: &[&Position]) -> Result<Vec<f64>, smnode::Fault> {
        let owing: Vec<bool> = states.iter().map(|s| self.replace_node(s)).collect();
        if !owing.iter().any(|o| *o) {
            return self.leaves_plain(states);
        }
        // Information sets: a replacement node's leaf is its game's value on the scored phases
        // (one request); one the port refused is read by the server as any other.
        let nodes: Vec<&Position> = states.iter().zip(&owing).filter(|(_, o)| **o).map(|(s, _)| *s).collect();
        let scored = self.score_replace(&nodes)?;
        let mut solved: Vec<Option<f64>> = Vec::with_capacity(scored.len());
        for (pos, got) in nodes.iter().zip(scored) {
            let val = got.and_then(|(job, cells)| {
                let eq = solve_zero(&cells, job.options[0].len(), job.options[1].len())?;
                let cells_f32: Vec<f32> = cells.iter().map(|v| *v as f32).collect();
                self.replace_cache
                    .entry(pos.structural_hash())
                    .or_default()
                    .push((pos.detached(), job.options, cells_f32));
                Some(eq.value)
            });
            solved.push(val);
        }
        let mut solved = solved.into_iter();
        let mut values: Vec<Option<f64>> = owing.iter().map(|o| if *o { solved.next().flatten() } else { None }).collect();
        let plain: Vec<&Position> = states.iter().zip(&values).filter(|(_, v)| v.is_none()).map(|(s, _)| *s).collect();
        let mut read = self.leaves_plain(&plain)?.into_iter();
        for v in values.iter_mut() {
            if v.is_none() {
                *v = read.next();
            }
        }
        values.into_iter().map(|v| v.ok_or_else(|| json!({ "fault": "a leaf was not read" }))).collect()
    }

    fn expand(&mut self, states: &[&Position]) -> Result<Vec<Option<Expansion<Menu>>>, smnode::Fault> {
        self.expand_q(states, &[])
    }

    fn expand_early(&mut self, states: &[&Position]) -> Result<bool, smnode::Fault> {
        let Some(vp) = self.vp else { return Ok(false) };
        if self.early.is_some() || states.iter().any(|s| self.replace_node(s)) {
            return Ok(false);
        }
        let preps = self.vp_preps(states, vp)?;
        let mut stats = crate::served::Stats::default();
        let pending = crate::qmenus::vp_send(&vp.server, &preps, VP_CHUNK, VP_MAX_ACTS, &mut stats)?;
        self.early = Some(EarlyVp { preps, pending, stats });
        Ok(true)
    }

    /// Compare each expanded node's leaf value against the VPQ V recorded during expansion.
    /// With information sets on, `expand_in` can split replacement nodes so lengths differ;
    /// `vp_values` is always cleared so stale values never carry over (check stays 0 under IS).
    fn expanded_leaves(&mut self, leaves: &[f64]) {
        if self.vp_values.len() != leaves.len() {
            self.vp_values.clear();
            return;
        }
        for (v, leaf) in self.vp_values.iter().zip(leaves) {
            if let Some(v) = v.filter(|v| v.is_finite() && leaf.is_finite()) {
                let d = (v - leaf).abs();
                self.vp_check.checked += 1;
                self.vp_check.sum += d;
                self.vp_check.max = self.vp_check.max.max(d);
            }
        }
        self.vp_values.clear();
    }

    fn expand_in(&mut self, states: &[&Position], own: &[Option<&Menu>]) -> Result<Vec<Option<Expansion<Menu>>>, smnode::Fault> {
        let Some(h) = self.hidden else { return self.expand(states) };
        let side = 1 - h.opp;
        let owing: Vec<bool> = states.iter().map(|s| self.replace_node(s)).collect();
        let (mut plain, mut forced): (Vec<&Position>, Vec<Option<Vec<String>>>) = (Vec::new(), Vec::new());
        let mut replace_cached: Vec<Option<([Vec<Vec<SlotAction>>; 2], Vec<f32>)>> = Vec::new();
        let mut miss_nodes: Vec<&Position> = Vec::new();
        for (i, s) in states.iter().enumerate() {
            if owing[i] {
                let key = s.structural_hash();
                let hit = self.replace_cache.get_mut(&key).and_then(|bucket| {
                    let pos = bucket.iter().position(|(p, _, _)| p == *s)?;
                    let (_, opts, cells) = bucket.swap_remove(pos);
                    Some((opts, cells))
                });
                if self.replace_cache.get(&key).is_some_and(Vec::is_empty) {
                    self.replace_cache.remove(&key);
                }
                if hit.is_none() {
                    miss_nodes.push(*s);
                }
                replace_cached.push(hit);
                continue;
            }
            plain.push(*s);
            // A set's first expanded member's reading side, by choice text.
            forced.push(match own.get(i).copied().flatten() {
                Some(Menu::Child { rows, cols }) => Some((if side == 0 { rows } else { cols }).iter().map(choice).collect()),
                _ => None,
            });
        }
        let mut ranked = if plain.is_empty() { Vec::new() } else { self.expand_q(&plain, &forced)? }.into_iter();
        let mut replaced_miss = if miss_nodes.is_empty() { Vec::new() } else { self.score_replace(&miss_nodes)? }.into_iter();
        let mut replace_cached = replace_cached.into_iter();
        let mut out = Vec::with_capacity(states.len());
        for o in owing {
            if !o {
                out.push(ranked.next().flatten());
                continue;
            }
            let scored = match replace_cached.next().flatten() {
                Some(hit) => Some(hit),
                None => replaced_miss.next().flatten().map(|(job, cells)| {
                    (job.options, cells.iter().map(|v| *v as f32).collect())
                }),
            };
            // A replacement node: each side's options, uniform priors, the scored phases its
            // first-play values (nothing to anchor: its leaf is their game's value).
            out.push(scored.map(|([rows, cols], first)| {
                let n = [rows.len(), cols.len()];
                *self.replace_nodes += 1;
                Expansion {
                    menu: Menu::Replace { rows, cols },
                    n,
                    prior: [vec![1.0 / n[0] as f64; n[0]], vec![1.0 / n[1] as f64; n[1]]],
                    first_dims: n,
                    first,
                    value: None,
                }
            }));
        }
        Ok(out)
    }

    fn turns(&mut self, asks: &[TurnAsk<'_, Position, Menu>]) -> Result<Vec<Turn<Position, Box<Held>>>, smnode::Fault> {
        let clock = Instant::now();
        let (reg, budget) = (self.reg, self.read.budget);
        let targets: Vec<Target> = asks
            .iter()
            .map(|q| match q.menu {
                Menu::Root => Target::Root((q.k, q.a, q.b)),
                Menu::Child { .. } | Menu::Replace { .. } => Target::Node(0, (q.a, q.b)),
            })
            .collect();
        let results: Vec<Result<crate::resolve::TurnResult<'_>, String>> = {
            let read = &*self.read;
            // Each cell's position (a root cell's is its completion's) and its two actions; a
            // replacement node's cells are read below.
            let places: Vec<(&Position, [Vec<SlotAction>; 2])> = asks
                .iter()
                .filter_map(|q| match q.menu {
                    Menu::Root => {
                        let pair = read.root.pair_for(q.k, q.a, q.b);
                        Some((&read.root.comps[q.k], [slot_actions(&pair[0]), slot_actions(&pair[1])]))
                    }
                    Menu::Child { rows, cols } => Some((q.state, [slot_actions(&rows[q.a]), slot_actions(&cols[q.b])])),
                    Menu::Replace { .. } => None,
                })
                .collect();
            match self.pool.filter(|_| places.len() > 1) {
                None => places.iter().map(|(pos, actions)| resolve_turn(reg, pos, actions, budget)).collect(),
                Some(pool) => {
                    let lent = Lent(&places);
                    pool.map_with(places.len(), HashMap::<usize, Position>::new, |copies, i| {
                        let (pos, actions) = &lent.get()[i];
                        // A thread copies each position once a map (a node's cells share it).
                        let own = copies.entry(*pos as *const Position as usize).or_insert_with(|| pos.detached());
                        resolve_turn(reg, own, actions, budget)
                    })
                }
            }
        };
        self.phases.resolve += clock.elapsed().as_secs_f64() * 1e6;
        // Phase C-2: every cell's turn cut (`turn_cut_head`), the mid-turn pauses of all of them
        // built and scored together in rounds of packed requests (`score_resume`), then each cell
        // read on in order (`resume_read`, `turn_cut_tail`): `turn_cut_after`'s cells, a request
        // a round instead of one a pause.
        let (clock, waited, requested) = (Instant::now(), self.read.wait_us, self.read.leaf_requests);
        let mut results = results.into_iter();
        let mut ids = 0usize;
        let mut cuts: Vec<Cut> = Vec::with_capacity(asks.len());
        for (q, target) in asks.iter().zip(targets) {
            let prep = Prep {
                target,
                level: q.depth,
                branches: None,
                notes: Vec::new(),
                replace_cells: 0,
                live: 0,
                owed: 0,
                replaced: 0,
                resumed: 0,
                fault: None,
            };
            cuts.push(match q.menu {
                Menu::Replace { .. } => Cut::Replace(prep),
                Menu::Root | Menu::Child { .. } => {
                    let result = results.next().ok_or_else(|| json!({ "fault": "a turn was not resolved" }))?;
                    match self.read.turn_cut_head(result, prep) {
                        Err(prep) => Cut::Stopped(prep),
                        Ok((prep, branches, pauses)) if pauses.is_empty() => Cut::Ready(prep, branches),
                        Ok((prep, branches, pauses)) => Cut::Paused(prep, branches, resume_build(reg, &pauses, 0, &mut ids)),
                    }
                }
            });
        }
        let mut values: Vec<Option<Vec<f64>>> = vec![None; ids];
        if ids > 0 {
            let plans: Vec<&ResumeLevel> =
                cuts.iter().filter_map(|c| if let Cut::Paused(_, _, plan) = c { Some(plan) } else { None }).collect();
            self.read.score_resume(self.encoder, &plans, &mut values)?;
        }
        self.phases.resume += clock.elapsed().as_secs_f64() * 1e6;
        self.phases.resume_wait += self.read.wait_us - waited;
        self.phases.resume_requests += self.read.leaf_requests - requested;
        let mut out = Vec::with_capacity(asks.len());
        for (q, cut) in asks.iter().zip(cuts) {
            let depth = q.depth;
            // The cell's own position (a root cell's: its completion's), a cheap clone.
            let parent = match q.menu {
                Menu::Root => self.read.root.comps[q.k].clone(),
                Menu::Child { .. } | Menu::Replace { .. } => q.state.clone(),
            };
            let clock = Instant::now();
            let (mut prep, cut) = match cut {
                Cut::Replace(mut prep) => {
                    // A replacement node's cell: the pair's phase, each draw at its weight.
                    let Menu::Replace { rows, cols } = q.menu else {
                        return Err(json!({ "fault": "a replacement cell off a replacement node" }));
                    };
                    let got = self.read.phase_branches(self.reg, q.state, [rows[q.a].clone(), cols[q.b].clone()]);
                    prep.notes.append(&mut self.read.side_notes);
                    prep.replaced += 1;
                    let cut = match got {
                        Ok(list) if !list.is_empty() => Some(list),
                        Ok(_) => None,
                        Err(why) => {
                            prep.notes.push(format!("a deepened cell's replacement was refused: {why}"));
                            None
                        }
                    };
                    (prep, cut)
                }
                Cut::Stopped(prep) => (prep, None),
                Cut::Ready(prep, branches) => self.read.turn_cut_tail(prep, branches, None),
                Cut::Paused(mut prep, branches, plan) => {
                    let mut notes = Vec::new();
                    let got = resume_read(&plan, &values, &mut notes);
                    prep.notes.extend(notes);
                    self.read.turn_cut_tail(prep, branches, Some(got))
                }
            };
            if !matches!(q.menu, Menu::Replace { .. }) {
                self.phases.resume += clock.elapsed().as_secs_f64() * 1e6;
            }
            if let Some(fault) = prep.fault.take() {
                return Err(fault);
            }
            let Some(mut branches) = cut else {
                out.push(Turn::Ready(self.close(prep, depth, &parent)?));
                continue;
            };
            if !self.read.replace {
                out.push(Turn::Ready(self.close(Read::turn_close(prep, branches), depth, &parent)?));
                continue;
            }
            // A branch whose replacement the reading side chooses (information sets) is a node of
            // the tree; the others' replacements are folded in (`finish`).
            if branches.iter().any(|(_, b)| !b.ended && owes(b) && !self.replace_node(b)) {
                out.push(Turn::Pending(Box::new(Held { prep, branches, depth, parent })));
                continue;
            }
            // `turn_replace`'s order with nothing to replace: its stack's, sorted (ties reversed).
            branches.reverse();
            branches.sort_by(|a, b| b.0.total_cmp(&a.0));
            out.push(Turn::Ready(self.close(Read::turn_close(prep, branches), depth, &parent)?));
        }
        Ok(out)
    }

    /// The batch's cells whose branches owe replacements (`turn_replace`'s loop, batched): each
    /// round every owing branch's replacement node is encoded, all of them scored in one
    /// request (`replacenode::score_jobs`), solved and read to the positions their phases end
    /// in; a newcomer that faints on entering is replaced again in the next round (three times
    /// at most). A refused replacement refuses its cell; a fault stops the read.
    fn finish(&mut self, pending: Vec<Box<Held>>) -> Result<Vec<Branches<Position>>, smnode::Fault> {
        let n = pending.len();
        let mut preps: Vec<Prep> = Vec::with_capacity(n);
        let mut depths: Vec<usize> = Vec::with_capacity(n);
        let mut parents: Vec<Position> = Vec::with_capacity(n);
        let mut work: Vec<(usize, f64, Position, usize)> = Vec::new();
        for (c, held) in pending.into_iter().enumerate() {
            let Held { prep, branches, depth, parent } = *held;
            // `turn_replace`'s stack pops the kept branches last first.
            work.extend(branches.into_iter().rev().map(|(p, b)| (c, p, b, 0)));
            preps.push(prep);
            depths.push(depth);
            parents.push(parent);
        }
        let mut outs: Vec<Vec<(f64, Position)>> = (0..n).map(|_| Vec::new()).collect();
        let mut failed: Vec<Option<String>> = vec![None; n];
        while !work.is_empty() {
            let mut jobs: Vec<(usize, f64, Position, usize, ReplaceJob)> = Vec::new();
            for (c, p, b, d) in std::mem::take(&mut work) {
                if failed[c].is_some() {
                    continue;
                }
                if b.ended || d >= 3 || !owes(&b) || self.replace_node(&b) {
                    outs[c].push((p, b));
                    continue;
                }
                match self.read.replace_job(self.reg, self.encoder, &b) {
                    Ok(job) => jobs.push((c, p, b, d, job)),
                    Err(Replacing::Refused(why)) => failed[c] = Some(why),
                    Err(Replacing::Fault(fault)) => return Err(fault),
                }
            }
            jobs.retain(|j| failed[j.0].is_none());
            if jobs.is_empty() {
                break;
            }
            let mut stats = crate::served::Stats::default();
            let refs: Vec<&crate::replacenode::EncodedJob> = jobs.iter().map(|j| &j.4.job).collect();
            let values = crate::replacenode::score_jobs(self.leaf_server, &self.encoder.widths, &refs, &mut stats)?;
            drop(refs);
            let wait = stats.wait_ns as f64 / 1e3;
            self.phases.replace_wait += wait;
            self.read.wait_us += wait;
            self.read.leaf_requests += stats.requests;
            for ((c, p, b, d, job), values) in jobs.into_iter().zip(values) {
                if failed[c].is_some() {
                    continue;
                }
                let got = self.read.replace_finish(self.reg, &b, &job, values);
                preps[c].notes.append(&mut self.read.side_notes);
                match got {
                    Ok((list, cells)) => {
                        preps[c].replaced += 1;
                        preps[c].replace_cells += cells;
                        work.extend(list.into_iter().map(|(w, after)| (c, p * w, after, d + 1)));
                    }
                    Err(Replacing::Refused(why)) => failed[c] = Some(why),
                    Err(Replacing::Fault(fault)) => return Err(fault),
                }
            }
        }
        let mut answers = Vec::with_capacity(n);
        for (c, mut prep) in preps.into_iter().enumerate() {
            let prep = match failed[c].take() {
                Some(why) => {
                    prep.notes.push(format!("a deepened cell's replacement was refused: {why}"));
                    prep
                }
                None => {
                    let mut out = std::mem::take(&mut outs[c]);
                    out.sort_by(|a, b| b.0.total_cmp(&a.0));
                    Read::turn_close(prep, out)
                }
            };
            answers.push(self.close(prep, depths[c], &parents[c])?);
        }
        Ok(answers)
    }
}

/// The `sm` settings of `smStart`.
fn params_of(value: &Value) -> Result<(Params, usize, f64, bool, u64), String> {
    let d = Params::default();
    let count = |key: &str, default: usize| -> Result<usize, String> {
        match value.get(key).filter(|v| !v.is_null()) {
            None => Ok(default),
            Some(v) => v.as_u64().map(|n| n as usize).ok_or_else(|| format!("sm's {key} is not a count")),
        }
    };
    let number = |key: &str, default: f64| -> Result<f64, String> {
        match value.get(key).filter(|v| !v.is_null()) {
            None => Ok(default),
            Some(v) => v.as_f64().filter(|f| f.is_finite()).ok_or_else(|| format!("sm's {key} is not a number")),
        }
    };
    let backup = match value.get("backup").and_then(Value::as_str) {
        None | Some("nash") => smnode::Backup::Nash,
        Some("sample") => smnode::Backup::Sample,
        Some(other) => return Err(format!("sm's backup is nash or sample, not {other}")),
    };
    let params = Params {
        k0: count("k0", d.k0)?.max(1),
        widen_c: number("widenC", d.widen_c)?,
        widen_alpha: number("widenAlpha", d.widen_alpha)?,
        rm_iters: count("rmIters", d.rm_iters)?.max(1),
        avg_power: number("avgPower", d.avg_power)?,
        gamma_c: number("gammaC", d.gamma_c)?,
        gamma_max: number("gammaMax", d.gamma_max)?,
        gamma_floor: number("gammaFloor", d.gamma_floor)?,
        n_min: count("nMin", d.n_min as usize)? as u64,
        batch: count("batch", d.batch)?.max(1),
        attempts: count("attempts", d.attempts)?.max(1),
        seed: value.get("seed").and_then(Value::as_u64).unwrap_or(d.seed),
        backup,
        decided: number("decidedNode", d.decided)?,
        max_depth: count("maxDepth", d.max_depth)?,
        max_nodes: count("maxNodes", d.max_nodes)?.max(2),
        anchor: match value.get("anchorQ").filter(|v| !v.is_null()) {
            None => d.anchor,
            Some(v) => v.as_bool().ok_or("sm's anchorQ is not a flag")?,
        },
        info_set: match value.get("infoSet").filter(|v| !v.is_null()) {
            None => d.info_set,
            Some(v) => v.as_bool().ok_or("sm's infoSet is not a flag")?,
        },
        is_align: count("isAlign", d.is_align)?.max(1),
        overlap: match value.get("overlap").filter(|v| !v.is_null()) {
            None => d.overlap,
            Some(v) => v.as_bool().ok_or("sm's overlap is not a flag")?,
        },
    };
    if !(0.0..=1.0).contains(&params.gamma_max) || params.gamma_floor < 0.0 || params.gamma_floor > params.gamma_max {
        return Err("sm wants 0 <= gammaFloor <= gammaMax <= 1".into());
    }
    let q_width = count("qWidth", 48)?.max(1);
    let tau = number("tau", 0.05)?;
    if tau <= 0.0 {
        return Err("sm's tau is positive".into());
    }
    let q_first = value.get("qFirst").and_then(Value::as_bool).unwrap_or(true);
    let oracle_every = count("oracleEvery", 4)?.max(1) as u64;
    Ok((params, q_width, tau, q_first, oracle_every))
}

impl Read {
    /// The root's own-orientation values (`K x m x n`) of its prices (side 1's prices are side
    /// 0's values negated: its own value is 1 plus the price).
    fn root_own(&self) -> Vec<f32> {
        let side = self.root.side;
        self.root.prices.iter().flatten().map(|p| if side == 0 { *p as f32 } else { (1.0 + p) as f32 }).collect()
    }

    /// The root's prices of the cells M-SM resolved, its `deep` and refused cells as M-SM holds
    /// them, and the root's LP on them.
    fn sm_sync(&mut self, sm: &mut Sm) {
        let clock = Instant::now();
        let (read, refused) = sm.tree.root_cells();
        let n = self.root.n();
        let side = self.root.side;
        self.root.children.clear();
        self.root.refused.clear();
        for ((k, i, j), v) in read {
            self.root.prices[k][i * n + j] = if side == 0 { v } else { v - 1.0 };
            self.root.children.insert((k, i, j), Vec::new());
        }
        // A CTS root's cells off a world's menu are masked, not refused.
        let avail = self.root.avail.clone();
        self.root.refused.extend(refused.into_iter().filter(|&(k, _, j)| avail.as_ref().is_none_or(|a| a[k][j])));
        sm.solved = self.root.solve();
        sm.phases.solve += clock.elapsed().as_secs_f64() * 1e6;
    }

    /// The root's menus changed (from `own`/`other` as they were): M-SM's root follows, each
    /// kept action's cells kept.
    fn sm_remap(&mut self, sm: &mut Sm, own: &[SideAct], other: &[SideAct]) {
        let index = |list: &[SideAct]| -> HashMap<String, usize> { list.iter().enumerate().map(|(i, a)| (choice(a), i)).collect() };
        let (was_own, was_other) = (index(own), index(other));
        let rows: Vec<Option<usize>> = self.root.own.iter().map(|a| was_own.get(&choice(a)).copied()).collect();
        let cols: Vec<Option<usize>> = self.root.other.iter().map(|a| was_other.get(&choice(a)).copied()).collect();
        if rows.iter().enumerate().all(|(i, r)| *r == Some(i)) && cols.iter().enumerate().all(|(j, c)| *c == Some(j)) && rows.len() == own.len() && cols.len() == other.len() {
            return;
        }
        let first = self.root_own();
        sm.tree.remap_root(&rows, &cols, first);
    }

    /// `smRun`'s batches until the budget, the slice or the tree runs out, or the root is
    /// decided: why it stopped.
    fn sm_run(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        sm: &mut Sm,
        limits: (Option<u64>, Option<u64>, Option<f64>, Option<u64>),
    ) -> Result<&'static str, Value> {
        let (cells, sims, ms, steps) = limits;
        let started = Instant::now();
        let mut taken = 0u64;
        let why = loop {
            if self.exhausted {
                break "exhausted";
            }
            if cells.is_some_and(|c| self.spent >= c) || sims.is_some_and(|s| sm.tree.counts.sims >= s) {
                break "budget";
            }
            if ms.is_some_and(|t| started.elapsed().as_secs_f64() * 1e3 >= t) {
                break "slice";
            }
            if steps.is_some_and(|s| taken >= s) {
                break "steps";
            }
            if self.root_decided() {
                self.decided = true;
                self.exhausted = true;
                break "decided";
            }
            if self.oracle.is_some() && sm.tree.counts.batches % sm.oracle_every == 0 {
                let clock = Instant::now();
                self.sm_sync(sm);
                let (own, other) = (self.root.own.clone(), self.root.other.clone());
                self.probe(reg, encoder)?;
                let widened = self.widen(reg, encoder)?;
                if widened {
                    self.sm_remap(sm, &own, &other);
                }
                sm.phases.oracle += clock.elapsed().as_secs_f64() * 1e6;
            }
            taken += 1;
            self.steps += 1;
            let busy = {
                let mut env = Real {
                    reg,
                    encoder,
                    read: self,
                    leaf_server: &sm.leaf_server,
                    q_server: &sm.q_server,
                    q_width: sm.q_width,
                    tau: sm.tau,
                    q_first: sm.q_first,
                    phases: &mut sm.phases,
                    resolved: &mut sm.resolved_turns,
                    pool: sm.pool,
                    vp: sm.vp.as_ref(),
                    hidden: sm.hidden.as_ref(),
                    reveals: &mut sm.reveals,
                    replace_nodes: &mut sm.replace_nodes,
                    replace_cache: &mut sm.replace_cache,
                    early: None,
                    vp_values: Vec::new(),
                    vp_check: &mut sm.vp_check,
                };
                sm.tree.batch(&mut env)?
            };
            if busy {
                sm.idle_run = 0;
            } else {
                sm.idle_run += 1;
                if sm.idle_run >= 32 {
                    self.exhausted = true;
                }
            }
        };
        self.sm_sync(sm);
        if self.root_decided() && !self.decided {
            // Read on the next slice: the stop is checked before a batch.
        }
        self.elapsed += started.elapsed();
        Ok(why)
    }

    /// `snapshot` with M-SM's counts.
    fn sm_snapshot(&mut self, sm: &Sm, walk: bool) -> Value {
        let mut out = self.snapshot(walk);
        let t = &sm.tree;
        let c = &t.counts;
        out["search"] = json!("sm");
        out["batch"] = json!(t.params.batch);
        out["nodes"] = json!(t.nodes.len());
        out["depth"] = json!(1 + c.max_depth);
        let clock = &t.clock;
        let p = &sm.phases;
        out["phaseUs"] = json!({
            "select": clock.select,
            "turns": clock.turns,
            "encode": p.encode,
            "leafWait": p.leaf_wait,
            "replaceWait": p.replace_wait,
            "leaves": clock.leaves,
            "qPrior": clock.expand,
            "qWait": p.q_wait,
            "backup": clock.backup,
            "solve": p.solve,
            "oracle": p.oracle,
            "resolve": p.resolve,
            "resume": p.resume,
            "resumeWait": p.resume_wait,
            "qPrep": p.q_prep,
            "qRank": p.q_rank,
        });
        let root = t.root();
        out["sm"] = json!({
            "sims": c.sims,
            "batches": c.batches,
            "leafEvals": c.leaf_evals,
            "expansions": c.expansions,
            "cellsMade": c.cells_made,
            "refusedCells": c.refused_cells,
            "ttHits": c.tt_hits,
            "maxDepth": c.max_depth,
            "medianDepth": c.median_depth(),
            "meanDepth": if c.sims > 0 { c.depth_sum as f64 / c.sims as f64 } else { 0.0 },
            "depthHist": c.depth_hist,
            "idleBatches": c.idle_batches,
            "still": c.still,
            "leafRequests": c.leaf_requests,
            "resumeRequests": sm.phases.resume_requests,
            "expandRequests": c.expand_requests,
            "overlap": t.params.overlap,
            "overlapped": c.overlapped,
            "vpLeafChecked": sm.vp_check.checked,
            "vpLeafMaxDiff": sm.vp_check.max,
            "vpLeafMeanDiff": if sm.vp_check.checked > 0 { sm.vp_check.sum / sm.vp_check.checked as f64 } else { 0.0 },
            "turns": sm.resolved_turns,
            "nodes": t.nodes.len(),
            "batch": t.params.batch,
            "k0": t.params.k0,
            "rmIters": t.params.rm_iters,
            "seed": t.params.seed,
            "threads": sm.pool.map_or(1, |p| p.threads()),
            "prior": if sm.vp.is_some() { "vp" } else { "q" },
            "vpTemp": sm.vp.as_ref().map(|v| v.temp),
            "anchorQ": t.params.anchor,
            "anchored": c.anchored,
            "anchorMean": if c.anchored > 0 { c.anchor_sum / c.anchored as f64 } else { 0.0 },
            "anchorAbsMean": if c.anchored > 0 { c.anchor_abs / c.anchored as f64 } else { 0.0 },
            "anchorValues": c.anchor_values,
            "anchorClamped": c.anchor_clamped,
            "waits": c.waits,
            "rootValue": root.avg_value(),
            "rootX": root.avg_x(),
        });
        let is = t.is_stats();
        let sm_out = &mut out["sm"];
        sm_out["infoSet"] = json!(t.params.info_set);
        sm_out["isOn"] = json!(t.is_on);
        sm_out["isSets"] = json!(is.sets);
        sm_out["isMembers"] = json!(is.members);
        sm_out["isSharedNodes"] = json!(is.shared);
        sm_out["isMultiTypeVisits"] = json!(is.shared_visits);
        sm_out["isSharedExpanded"] = json!(is.shared_expanded);
        sm_out["isAlign"] = json!(t.params.is_align);
        sm_out["isMinorityVisits"] = json!(is.minority_visits);
        let share = |m: u64, n: u64| if n > 0 { m as f64 / n as f64 } else { 0.0 };
        sm_out["isDepth1MinorityShare"] = json!(share(is.depth1_minority, is.depth1_visits));
        sm_out["isDepth2MinorityShare"] = json!(share(is.depth2_minority, is.depth2_visits));
        sm_out["isUnmappedCells"] = json!(c.is_unmapped);
        sm_out["isReplaceNodes"] = json!(sm.replace_nodes);
        sm_out["isAvgTypesPerNode"] = json!(if is.sets > 0 { is.members as f64 / is.sets as f64 } else { 0.0 });
        sm_out["isReveals"] = json!(sm.reveals);
        let a = sm.hidden.as_ref().filter(|_| t.is_on).map(|h| h.audit(t)).unwrap_or_default();
        let per = |m: u64, n: u64| if n > 0 { m as f64 / n as f64 } else { 0.0 };
        sm_out["isRevealedSets"] = json!(a.revealed_sets);
        sm_out["isRevealedTypesPerNode"] = json!(per(a.revealed_members, a.revealed_sets));
        sm_out["isHiddenTypesPerNode"] = json!(per(a.hidden_members, a.hidden_sets));
        sm_out["isDepth1Sets"] = json!(a.depth1_sets);
        sm_out["isDepth1TypesPerNode"] = json!(per(a.depth1_members, a.depth1_sets));
        sm_out["isFalseMerges"] = json!(a.false_merges);
        sm_out["isRootCellsMultiType"] = json!(a.root_pairs);
        sm_out["isRootCellsShared"] = json!(a.root_pairs_shared);
        out
    }
}

/// The vp prior's settings of `smStart`'s `sm` (None for the Q's prior, the default).
fn vp_of(value: &Value) -> Result<Option<VpPrior>, String> {
    let prior = match value.get("prior").filter(|v| !v.is_null()) {
        None => Prior::Q,
        Some(v) => match v.as_str() {
            Some("q") => Prior::Q,
            Some("vp") => Prior::Vp,
            _ => return Err(format!("sm's prior is \"q\" or \"vp\", not {v}")),
        },
    };
    if prior == Prior::Q {
        return Ok(None);
    }
    let server = crate::served::Server::from_json(value.get("vpServer").unwrap_or(&Value::Null))
        .map_err(|e| format!("sm's vp prior needs a vpServer: {e}"))?;
    let temp = match value.get("vpTemp").filter(|v| !v.is_null()) {
        None => 1.0,
        Some(v) => v.as_f64().filter(|t| t.is_finite() && *t > 0.0).ok_or("sm's vpTemp is a positive number")?,
    };
    let properties = value.get("vpProperties").and_then(Value::as_bool).unwrap_or(true);
    Ok(Some(VpPrior { server, properties, temp }))
}

/// `smStart`: `deepenStart`'s root, with M-SM below it.
pub(super) fn attach(read: &mut Read, value: &Value) -> Result<(), Value> {
    let fault = |e: String| json!({ "fault": e });
    let settings = value.get("sm").cloned().unwrap_or(json!({}));
    let (params, q_width, tau, q_first, oracle_every) = params_of(&settings).map_err(fault)?;
    let vp = vp_of(&settings).map_err(fault)?;
    let leaf_server = crate::served::Server::from_json(&read.child_base["server"]).map_err(fault)?;
    // The vp prior asks no Q (Milestone 2B-1's self-play has none): without a `qServer` the
    // field holds the vp arm's server, which only the Q prior would ask.
    let q_server = match (&vp, read.q_server.is_null()) {
        (Some(_), true) => crate::served::Server::from_json(settings.get("vpServer").unwrap_or(&Value::Null)).map_err(fault)?,
        _ => crate::served::Server::from_json(&read.q_server).map_err(fault)?,
    };
    let (m, n, kn) = (read.root.m(), read.root.n(), read.root.comps.len());
    let exp = Expansion {
        menu: Menu::Root,
        n: [m, n],
        prior: [vec![1.0 / m as f64; m], vec![1.0 / n as f64; n]],
        first_dims: [m, n],
        first: read.root_own(),
        value: None,
    };
    debug_assert_eq!(exp.first.len(), kn * m * n);
    let state = read.root.comps[0].clone();
    // Phase C-1: a CTS root (`theirsByWorld`), or `"cts": true`, masks the completions' unseen
    // set fields one by one; otherwise their unseen bench, as before.
    let cts = read.root.avail.is_some() || settings.get("cts").and_then(Value::as_bool).unwrap_or(false);
    let hidden = match (params.info_set, cts) {
        (false, _) => None,
        (true, false) => Hidden::of(&read.root.comps, read.root.side),
        (true, true) => Hidden::of_cts(&read.root.comps, read.root.side),
    };
    let mut tree = Tree::new(params, state, 0, f64::NAN, exp, read.root.w.clone(), read.root.side == 1);
    if let Some(avail) = &read.root.avail {
        // Phase C-1: each world's type plays only its own menu's columns.
        tree.mask_root_columns(avail.clone());
    }
    read.sm = Some(Box::new(Sm {
        tree,
        leaf_server,
        q_server,
        q_width,
        tau,
        q_first,
        oracle_every,
        phases: Phases::default(),
        pool: crate::par::Pool::global(),
        idle_run: 0,
        resolved_turns: 0,
        vp,
        hidden,
        reveals: 0,
        replace_nodes: 0,
        replace_cache: std::collections::HashMap::new(),
        solved: false,
        vp_check: VpCheck::default(),
    }));
    Ok(())
}

/// `smStart`.
pub fn sm_start(reg: &Reg, encoder: &crate::encode::Encoder, value: &Value) -> Value {
    start_with(reg, encoder, value, true).unwrap_or_else(|failed| failed)
}

/// `smRun`.
pub fn sm_run(reg: &Reg, encoder: &crate::encode::Encoder, value: &Value) -> Value {
    let Some(id) = value["id"].as_u64() else {
        return json!({ "fault": "smRun without an id" });
    };
    let Some(mut read) = READS.with(|reads| reads.borrow_mut().remove(&id)) else {
        return json!({ "fault": format!("no deepening is held under {id} (the port restarted?)") });
    };
    let Some(mut sm) = read.sm.take() else {
        READS.with(|reads| reads.borrow_mut().insert(id, read));
        return json!({ "fault": "smRun on a read started without M-SM (deepenStart): run it with deepenRun" });
    };
    let grown = match value.get("grow").and_then(Value::as_array).filter(|g| g.len() == 2) {
        None => Ok(0),
        Some(lists) => match (read_codes(&lists[0], "grow[0]"), read_codes(&lists[1], "grow[1]")) {
            (Ok(a), Ok(b)) => {
                let (own, other) = (read.root.own.clone(), read.root.other.clone());
                read.sm_sync(&mut sm);
                let got = read.grow(reg, encoder, [a, b]);
                if matches!(got, Ok(g) if g > 0) {
                    read.sm_remap(&mut sm, &own, &other);
                }
                got
            }
            (Err(e), _) | (_, Err(e)) => Err(json!({ "fault": e })),
        },
    };
    let limits = (value["cells"].as_u64(), value["sims"].as_u64(), value["ms"].as_f64(), value["steps"].as_u64());
    let got = match grown {
        Ok(_) => read.sm_run(reg, encoder, &mut sm, limits),
        Err(failed) => Err(failed),
    };
    let answer = match got {
        Ok(why) => {
            let mut answer = read.sm_snapshot(&sm, value["walk"].as_bool().unwrap_or(true));
            answer["id"] = json!(id);
            answer["stopped"] = json!(why);
            answer
        }
        Err(failed) => failed,
    };
    read.sm = Some(sm);
    READS.with(|reads| reads.borrow_mut().insert(id, read));
    answer
}

/// Milestone 2B-1: an M-SM read's root as self-play takes it (`playgame.rs`), read in this
/// process with no request in between (`sm_decide`). All of it is in the reading side's own
/// orientation: the rows are its menu (`own`), the prices side 0's win probability for side 0
/// and side 1's own win probability less 1 for side 1 (`Read::root_own`), and `value` the root
/// game's in those prices.
pub(crate) struct SmRoot {
    pub(crate) side: usize,
    pub(crate) own: Vec<SideAct>,
    pub(crate) other: Vec<SideAct>,
    pub(crate) x: Vec<f64>,
    pub(crate) ys: Vec<Vec<f64>>,
    pub(crate) value: f64,
    /// Each own action's loss against the root's equilibrium (`root_regrets`), and each
    /// completion's column losses.
    pub(crate) row_regret: Vec<f64>,
    pub(crate) col_regret: Vec<Vec<f64>>,
    /// The read's counts (`sims`, `batches`, why it stopped, ...).
    pub(crate) stats: Value,
    pub(crate) notes: Vec<String>,
}

impl SmRoot {
    /// The reading side's own win probability at the root.
    pub(crate) fn own_value(&self) -> f64 {
        if self.side == 0 {
            self.value
        } else {
            1.0 + self.value
        }
    }
}

/// The losses of a Bayesian root's equilibrium (`x`, `ys`, `value`) on its prices (`prices[k]`
/// an m x n matrix row-major in the reading side's orientation, completion k at weight `w[k]`):
/// the row player's `max(value - sum_k w_k (P_k y_k)_i, 0)`, and each completion's column player's
/// `max((x P_k)_j - x P_k y_k, 0)` (it minimises; with one completion `x P y` is the value). Both
/// are 0 on the support of an exact equilibrium and an action's expected loss off it. The prices'
/// orientation is the reading side's whichever side reads, so side 1's losses come out in its own
/// win probability (its prices are that less 1, a constant).
pub(crate) fn root_regrets(
    prices: &[Vec<f64>],
    m: usize,
    n: usize,
    w: &[f64],
    x: &[f64],
    ys: &[Vec<f64>],
    value: f64,
) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut row_ev = vec![0.0f64; m];
    for (k, p) in prices.iter().enumerate() {
        for (i, r) in row_ev.iter_mut().enumerate() {
            *r += w[k] * (0..n).map(|j| p[i * n + j] * ys[k][j]).sum::<f64>();
        }
    }
    let row = row_ev.iter().map(|r| (value - r).max(0.0)).collect();
    let col = prices
        .iter()
        .zip(ys)
        .map(|(p, y)| {
            let ev: Vec<f64> = (0..n).map(|j| (0..m).map(|i| x[i] * p[i * n + j]).sum()).collect();
            let played: f64 = ev.iter().zip(y).map(|(e, q)| e * q).sum();
            ev.iter().map(|e| (e - played).max(0.0)).collect()
        })
        .collect();
    (row, col)
}

/// Milestone 2B-1: `smStart`'s read on `start` (its request) run for `sims` simulations and
/// ended in this process, nothing held after it: the root's equilibrium and its losses. The
/// simulations are counted as `smRun`'s `sims` counts them (a batch begun below the budget runs
/// to its end); a decided or exhausted root stops sooner.
pub(crate) fn sm_decide(reg: &Reg, encoder: &crate::encode::Encoder, start: &Value, sims: u64) -> Result<SmRoot, Value> {
    let mut read = make_read(reg, encoder, start, true)?;
    let mut sm = read.sm.take().ok_or_else(|| json!({ "fault": "an M-SM read without its tree" }))?;
    let got = read.sm_run(reg, encoder, &mut sm, (None, Some(sims), None, None));
    crate::held::drop_kept(&[read.root_id]);
    let stopped = got?;
    let root = &read.root;
    let (m, n) = (root.m(), root.n());
    if !sm.solved || root.eq.x.len() != m || root.eq.ys.len() != root.prices.len() {
        return Err(json!({ "fault": "the M-SM root has no equilibrium" }));
    }
    if !root.eq.value.is_finite()
        || !root.eq.x.iter().all(|v| v.is_finite())
        || !root.eq.ys.iter().flatten().all(|v| v.is_finite())
        || !root.prices.iter().flatten().all(|v| v.is_finite())
    {
        return Err(json!({ "fault": "non-finite M-SM root equilibrium or prices" }));
    }
    let (row_regret, col_regret) = root_regrets(&root.prices, m, n, &root.w, &root.eq.x, &root.eq.ys, root.eq.value);
    if !row_regret.iter().all(|v| v.is_finite()) || !col_regret.iter().flatten().all(|v| v.is_finite()) {
        return Err(json!({ "fault": "non-finite M-SM root regrets" }));
    }
    let c = &sm.tree.counts;
    let stats = json!({
        "side": root.side,
        "sims": c.sims,
        "batches": c.batches,
        "stopped": stopped,
        "types": root.prices.len(),
        "nodes": sm.tree.nodes.len(),
        "maxDepth": c.max_depth,
        "leafEvals": c.leaf_evals,
        "expansions": c.expansions,
        "isOn": sm.tree.is_on,
    });
    Ok(SmRoot {
        side: root.side,
        own: root.own.clone(),
        other: root.other.clone(),
        x: root.eq.x.clone(),
        ys: root.eq.ys.clone(),
        value: root.eq.value,
        row_regret,
        col_regret,
        stats,
        notes: read.notes.iter().cloned().collect(),
    })
}

/// The first snapshot of a read `smStart` began.
pub(super) fn first_snapshot(read: &mut Read) -> Value {
    let sm = read.sm.take().expect("an M-SM read");
    let out = read.sm_snapshot(&sm, true);
    read.sm = Some(sm);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A Pokemon of party index `slot` (on the field at `active`), at full HP and nothing on
    /// it: a bench Pokemon shows nothing of itself.
    fn mon(slot: usize, species: &str, active: Option<usize>) -> Value {
        json!({
            "slot": slot, "species": species, "types": ["water"], "ability": "intimidate",
            "item": "sitrusberry", "nature": "Adamant", "hp": 150, "maxhp": 150, "level": 50,
            "moves": [{ "id": "protect", "pp": 16, "maxpp": 16 }], "status": null, "activeIndex": active,
        })
    }

    /// A position of side 0's party `ours` and side 1's `theirs` (field positions 0 and 1 hold
    /// party indices 0 and 1).
    fn two_sides(ours: Vec<Value>, theirs: Vec<Value>) -> Position {
        let side = |id: &str, pokemon: Vec<Value>| {
            json!({ "id": id, "active": [0, 1], "pokemon": pokemon, "sideConditions": [],
                    "slotConditions": [[], []], "megaUsed": false, "megaCapableSlots": [] })
        };
        Position::from_json(&json!({ "format": "f", "turn": 3, "sides": [side("p1", ours), side("p2", theirs)], "field": {} }))
    }

    fn mon_mut(p: &mut Position, side: usize, i: usize) -> &mut crate::position::Pokemon {
        std::rc::Rc::make_mut(&mut p.sides[side].pokemon[i])
    }

    /// `do_switch`'s party swap: party index `from` to field position 0.
    fn switch_in(p: &mut Position, side: usize, from: usize) {
        p.sides[side].pokemon.swap(0, from);
        let came = mon_mut(p, side, 0);
        came.slot = 0;
        came.active_index = Some(0);
        let left = mon_mut(p, side, from);
        left.slot = from;
        left.active_index = None;
    }

    /// Milestone 3-B: two completions that hold the shared hidden Pokemon `k` at party index 2
    /// and 3 (and another hidden one beside it) are one public state through `Hidden`'s marks
    /// and masks: at first, after `k` switches in (its mark cleared in both, the Pokemon it
    /// replaced benched at another index in each), and after a field Pokemon faints. The
    /// controls: their structural keys differ, and a public difference still parts them.
    #[test]
    fn a_hidden_pokemon_at_another_party_index_is_one_public_state() {
        let ours = || vec![mon(0, "a", Some(0)), mon(1, "b", Some(1)), mon(2, "c", None)];
        let theirs = |bench: [&str; 2]| vec![mon(0, "x", Some(0)), mon(1, "y", Some(1)), mon(2, bench[0], None), mon(3, bench[1], None)];
        let (mut a, mut b) = (two_sides(ours(), theirs(["k", "u"])), two_sides(ours(), theirs(["v", "k"])));
        let h = Hidden::of(&[a.clone(), b.clone()], 0).expect("two completions");
        assert_eq!(h.species[0].iter().map(|s| s.as_str()).collect::<Vec<_>>(), ["k", "u"]);
        assert_eq!(h.species[1].iter().map(|s| s.as_str()).collect::<Vec<_>>(), ["v", "k"]);
        let one = |a: &Position, ma: u64, b: &Position, mb: u64| {
            let (xa, xb) = (h.masked(0, ma, a), h.masked(1, mb, b));
            a.public_hash(1, &xa) == b.public_hash(1, &xb) && a.public_same(&xa, b, &xb, 1)
        };
        let (ma, mb) = (h.reveal(0, !0, &a), h.reveal(1, !0, &b));
        assert_eq!((ma, mb), (0b11, 0b11));
        assert_ne!(a.structural_hash(), b.structural_hash());
        assert!(one(&a, ma, &b, mb));
        switch_in(&mut a, 1, 2);
        switch_in(&mut b, 1, 3);
        let (ma, mb) = (h.reveal(0, ma, &a), h.reveal(1, mb, &b));
        // `k` is seen in both (its bit cleared wherever it sits in the list); `u` and `v` are not.
        assert_eq!((ma, mb), (0b10, 0b01));
        assert!(one(&a, ma, &b, mb));
        for p in [&mut a, &mut b] {
            let y = mon_mut(p, 1, 1);
            y.hp = 0;
            y.fainted = true;
        }
        let (ma, mb) = (h.reveal(0, ma, &a), h.reveal(1, mb, &b));
        assert!(one(&a, ma, &b, mb));
        // The controls: the benched `x` (index 2 in one, 3 in the other) hurt in one is public.
        let mut c = b.clone();
        mon_mut(&mut c, 1, 3).hp -= 1;
        assert!(!one(&a, ma, &c, mb));
        assert_ne!(a.structural_hash(), b.structural_hash());
    }

    /// Milestone 3-B: a post-faint replacement is a node of the tree (`reader_replaces`) when the
    /// reading side chooses among two options or more, and folded into the turn otherwise: one
    /// benched Pokemon left, nothing to replace, only the other side replacing, a finished game.
    #[test]
    fn a_replacement_is_a_node_when_the_reading_side_chooses() {
        let fainted = |mut p: Position, side: usize| {
            let m = mon_mut(&mut p, side, 0);
            m.hp = 0;
            m.fainted = true;
            p
        };
        let full = || vec![mon(0, "a", Some(0)), mon(1, "b", Some(1)), mon(2, "c", None), mon(3, "d", None)];
        let short = || vec![mon(0, "a", Some(0)), mon(1, "b", Some(1)), mon(2, "c", None)];
        let two = fainted(two_sides(full(), full()), 0);
        assert!(reader_replaces(&two, 0), "two benched Pokemon: a choice");
        assert!(!reader_replaces(&two, 1), "the other side owes nothing: its one option is to pass");
        assert!(!reader_replaces(&fainted(two_sides(short(), full()), 0), 0), "one benched Pokemon: no choice");
        assert!(!reader_replaces(&two_sides(full(), full()), 0), "nothing to replace");
        assert!(!reader_replaces(&fainted(two_sides(full(), full()), 1), 0), "only the other side replaces");
        let mut ended = two.clone();
        ended.ended = true;
        assert!(!reader_replaces(&ended, 0));
        // The keys of a replacement option name the species, not the party index.
        let options = crate::replacephase::options_of(&two, 0, &crate::resolve::commands::replacements_needed(&two)[0]);
        let texts: Vec<String> = options.iter().map(|o| replace_text(o)).collect();
        assert!(texts.iter().any(|t| t.contains(" c;")) && texts.iter().any(|t| t.contains(" d;")), "{texts:?}");
    }

    /// `root_regrets`' row losses written out once more, term by term: `max(v - sum_k w_k M_k y_k, 0)`.
    fn row_loss_by_hand(prices: &[Vec<f64>], m: usize, n: usize, w: &[f64], ys: &[Vec<f64>], value: f64) -> Vec<f64> {
        (0..m)
            .map(|i| {
                let mut ev = 0.0;
                for k in 0..prices.len() {
                    for j in 0..n {
                        ev += w[k] * prices[k][i * n + j] * ys[k][j];
                    }
                }
                (value - ev).max(0.0)
            })
            .collect()
    }

    /// A 4 x 3 game of side 0's win probabilities: a cyclic 3 x 3 core (one fully mixed
    /// equilibrium) and a dominated fourth row.
    fn cyclic() -> Vec<f64> {
        vec![0.5, 0.3, 0.8, 0.75, 0.5, 0.2, 0.25, 0.7, 0.5, 0.3, 0.3, 0.3]
    }

    /// Milestone 2B-1: with one completion the reading side's losses are `max(v - M y, 0)` and
    /// the other side's `max(x M - v, 0)`, to 1e-9; both 0 on the support and the dominated row's
    /// positive. Read from side 1 (its prices side 0's negated, transposed: `Read::root_fill`),
    /// the game's value is side 0's negated and side 1's own losses are the column losses side
    /// 0's read gave.
    #[test]
    fn root_regrets_of_one_completion_from_either_side() {
        let (m, n) = (4, 3);
        let a = cyclic();
        let eq = solve_bayes(&[a.clone()], m, n, &[1.0]).expect("solved");
        let (row, col) = root_regrets(&[a.clone()], m, n, &[1.0], &eq.x, &eq.ys, eq.value);
        let by_hand = row_loss_by_hand(&[a.clone()], m, n, &[1.0], &eq.ys, eq.value);
        for i in 0..m {
            assert!((row[i] - by_hand[i]).abs() < 1e-9, "{row:?} {by_hand:?}");
        }
        for j in 0..n {
            let xm: f64 = (0..m).map(|i| eq.x[i] * a[i * n + j]).sum();
            assert!((col[0][j] - (xm - eq.value).max(0.0)).abs() < 1e-9, "{col:?}");
        }
        assert!(row.iter().chain(&col[0]).all(|r| *r >= 0.0));
        for i in 0..m {
            if eq.x[i] > 1e-6 {
                assert!(row[i] < 1e-7, "a support row's loss {row:?} {:?}", eq.x);
            }
        }
        assert!(eq.x[3] < 1e-9 && row[3] > 0.05, "the dominated row: {row:?} {:?}", eq.x);
        // Side 1 reads the same game: its rows are side 0's columns.
        let flipped: Vec<f64> = (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(|(i, j)| -a[i * n + j]).collect();
        let eq1 = solve_bayes(&[flipped.clone()], n, m, &[1.0]).expect("solved");
        assert!((eq1.value + eq.value).abs() < 1e-7, "{} {}", eq1.value, eq.value);
        let (row1, col1) = root_regrets(&[flipped.clone()], n, m, &[1.0], &eq1.x, &eq1.ys, eq1.value);
        let by_hand1 = row_loss_by_hand(&[flipped], n, m, &[1.0], &eq1.ys, eq1.value);
        for j in 0..n {
            assert!((row1[j] - by_hand1[j]).abs() < 1e-9);
            assert!((row1[j] - col[0][j]).abs() < 1e-7, "side 1's own {row1:?} against side 0's columns {col:?}");
        }
        for i in 0..m {
            assert!((col1[0][i] - row[i]).abs() < 1e-7, "{col1:?} {row:?}");
        }
    }

    /// Milestone 2B-1: a Bayesian root of two completions: the reading side's losses are
    /// `max(v - sum_k w_k M_k y_k, 0)` to 1e-9, 0 on its support, and each completion's column
    /// losses 0 on that completion's support. Side 1's prices are its own win probability less 1:
    /// its losses are those of its own win probabilities, the value shifted by the same 1.
    #[test]
    fn root_regrets_of_a_bayesian_root_from_either_side() {
        let (m, n) = (3, 2);
        let w = [0.3, 0.7];
        let prices = vec![vec![0.9, 0.2, 0.4, 0.6, 0.1, 0.45], vec![0.3, 0.7, 0.65, 0.35, 0.5, 0.52]];
        let eq = solve_bayes(&prices, m, n, &w).expect("solved");
        let (row, col) = root_regrets(&prices, m, n, &w, &eq.x, &eq.ys, eq.value);
        let by_hand = row_loss_by_hand(&prices, m, n, &w, &eq.ys, eq.value);
        for i in 0..m {
            assert!((row[i] - by_hand[i]).abs() < 1e-9);
            if eq.x[i] > 1e-6 {
                assert!(row[i] < 1e-7, "{row:?} {:?}", eq.x);
            }
        }
        for (k, c) in col.iter().enumerate() {
            for j in 0..n {
                assert!(c[j] >= 0.0);
                if eq.ys[k][j] > 1e-6 {
                    assert!(c[j] < 1e-7, "completion {k}: {c:?} {:?}", eq.ys[k]);
                }
            }
        }
        // Side 1 reading: own win probabilities `u`, prices `u - 1`.
        let own: Vec<Vec<f64>> = prices.iter().map(|p| p.iter().map(|v| 1.0 - v).collect()).collect();
        let shifted: Vec<Vec<f64>> = own.iter().map(|p| p.iter().map(|v| v - 1.0).collect()).collect();
        let eq1 = solve_bayes(&shifted, m, n, &w).expect("solved");
        let (row1, col1) = root_regrets(&shifted, m, n, &w, &eq1.x, &eq1.ys, eq1.value);
        let (row_own, col_own) = root_regrets(&own, m, n, &w, &eq1.x, &eq1.ys, eq1.value + 1.0);
        let by_hand1 = row_loss_by_hand(&shifted, m, n, &w, &eq1.ys, eq1.value);
        for i in 0..m {
            assert!((row1[i] - by_hand1[i]).abs() < 1e-9);
            assert!((row1[i] - row_own[i]).abs() < 1e-12, "{row1:?} {row_own:?}");
        }
        for k in 0..2 {
            for j in 0..n {
                assert!((col1[k][j] - col_own[k][j]).abs() < 1e-12);
            }
        }
        assert!(eq1.value < 0.0 && eq1.value > -1.0, "side 1's prices are its win probability less 1");
    }

    /// Milestone 1A's key: the `Debug` text hashed as it is written (for the timing below).
    struct DebugHash(u64);

    impl std::fmt::Write for DebugHash {
        fn write_str(&mut self, s: &str) -> std::fmt::Result {
            let mut h = self.0;
            let mut chunks = s.as_bytes().chunks_exact(8);
            for c in &mut chunks {
                let w = u64::from_le_bytes(c.try_into().expect("8 bytes"));
                h = (h.rotate_left(5) ^ w).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
            }
            for &b in chunks.remainder() {
                h = (h.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
            }
            self.0 = h;
            Ok(())
        }
    }

    /// The transposition key's cost on recorded positions, Milestone 1A's `Debug` text against
    /// the structural hash, and a copy for a batch thread (`detached`) against the wire's round
    /// trip. `SM_KEY_BENCH=<positions.jsonl> cargo test --release key_cost -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn key_cost() {
        use std::fmt::Write as _;
        let Ok(path) = std::env::var("SM_KEY_BENCH") else { return };
        let text = std::fs::read_to_string(path).unwrap();
        let positions: Vec<Position> = text
            .lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str::<Value>(l).ok())
            .filter(|e| e["turn"].as_i64().unwrap_or(0) >= 2)
            .take(2000)
            .map(|e| Position::from_json(&e["position"]))
            .collect();
        let n = positions.len();
        let reps = 20;
        let time = |f: &dyn Fn(&Position) -> u64| {
            let clock = Instant::now();
            let mut acc = 0u64;
            for _ in 0..reps {
                for p in &positions {
                    acc = acc.wrapping_add(f(p));
                }
            }
            std::hint::black_box(acc);
            clock.elapsed().as_secs_f64() * 1e9 / (reps * n) as f64
        };
        let debug = time(&|p| {
            let mut w = DebugHash(0xcbf2_9ce4_8422_2325);
            let _ = write!(w, "{p:?}");
            w.0
        });
        let structural = time(&|p| p.structural_hash());
        let detached = time(&|p| p.detached().turn as u64);
        let wire = time(&|p| Position::from_json(&p.to_json()).turn as u64);
        eprintln!("{n} positions: debug key {debug:.0} ns, structural key {structural:.0} ns ({:.1}x), detached copy {detached:.0} ns, wire round trip {wire:.0} ns", debug / structural);
    }

    fn md() -> Reg {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../configs/regulations/gen9championsvgc2026regmd.json");
        Reg::load(path).expect("the committed M-D regulation dump")
    }

    /// Phase C-1: a CTS world of Reg M-D: our Garchomp and Incineroar against Tatsugiri holding
    /// `item` and Rillaboom, everyone at full HP (each max HP from its own set).
    fn cts_world(reg: &Reg, item: &str) -> Position {
        let mon = |slot: usize, species: &str, ability: &str, item: &str, nature: &str, sp: [i64; 6], moves: &[&str]| {
            let spec = &reg.species[species];
            let max = reg.stats_from_sp(spec, nature, &sp).unwrap()[0];
            json!({
                "slot": slot, "species": species, "ability": ability, "item": item, "nature": nature,
                "sp": {"hp": sp[0], "atk": sp[1], "def": sp[2], "spa": sp[3], "spd": sp[4], "spe": sp[5]},
                "moves": moves.iter().map(|m| json!({"id": m, "pp": 8, "maxpp": 8})).collect::<Vec<_>>(),
                "hp": max, "maxhp": max, "level": 50, "activeIndex": slot,
            })
        };
        let side = |id: &str, pokemon: Vec<Value>| json!({ "id": id, "active": [0, 1], "pokemon": pokemon });
        Position::from_json(&json!({
            "format": reg.format_id.as_str(), "turn": 2, "field": {},
            "sides": [
                side("p1", vec![
                    mon(0, "garchomp", "roughskin", "lifeorb", "Jolly", [2, 32, 0, 0, 0, 32], &["dragonclaw"]),
                    mon(1, "incineroar", "intimidate", "sitrusberry", "Careful", [32, 0, 2, 0, 32, 0], &["fakeout"]),
                ]),
                side("p2", vec![
                    mon(0, "tatsugiri", "commander", item, "Timid", [2, 0, 0, 32, 0, 32], &["dracometeor"]),
                    mon(1, "rillaboom", "grassysurge", "miracleseed", "Adamant", [32, 32, 0, 0, 2, 0], &["woodhammer"]),
                ]),
            ],
        }))
    }

    /// The probability each of side 1's Pokemon has fainted after the turn of side 0's Dragon Claw
    /// on `target` (1: Tatsugiri, 2: Rillaboom) and Fake Out on Rillaboom.
    fn fainted_after(reg: &Reg, pos: &Position, target: i64) -> [f64; 2] {
        let mv = |slot: usize, id: &str, target: i64| SlotAction::Move { slot, move_id: crate::id::Id::new(id), target: Some(target), mega: false };
        let actions = [vec![mv(0, "dragonclaw", target), mv(1, "fakeout", 2)], vec![mv(0, "dracometeor", 1), mv(1, "woodhammer", 1)]];
        let got = resolve_turn(reg, pos, &actions, Budget::from_json(&json!({}))).expect("the turn resolves");
        assert!(got.suspended.is_empty());
        let mut out = [0.0; 2];
        for b in &got.branches {
            for (i, o) in out.iter_mut().enumerate() {
                if b.position.sides[1].pokemon[i].fainted {
                    *o += b.probability;
                }
            }
        }
        out
    }

    /// Phase C-1: two CTS worlds with the same species and everything else alike but the active
    /// Tatsugiri's item (Focus Sash or Life Orb) are two positions: their keys differ (no child
    /// is shared), the root node's guard refuses to read one off the other's fill, and each
    /// world's turn resolves on its own item -- Dragon Claw knocks the Life Orb Tatsugiri out and
    /// the Focus Sash one survives -- so the two worlds' payoffs and best rows differ, and the
    /// Bayesian root over them hedges as neither world alone does.
    #[test]
    fn cts_worlds_that_differ_in_an_active_item_resolve_apart() {
        use crate::position::{set_fields_differ, HIDE_ITEM};
        let reg = md();
        let (sash, orb) = (cts_world(&reg, "focussash"), cts_world(&reg, "lifeorb"));
        assert_eq!(set_fields_differ(&sash.sides[1].pokemon[0], &orb.sides[1].pokemon[0]), HIDE_ITEM);
        assert_eq!(sash.sides[0], orb.sides[0]);
        assert_ne!(position_key(&sash), position_key(&orb));
        let (on_sash, on_orb) = (fainted_after(&reg, &sash, 1), fainted_after(&reg, &orb, 1));
        eprintln!("Dragon Claw on Tatsugiri: fainted {on_sash:?} (sash) vs {on_orb:?} (life orb)");
        assert!(on_sash[0] < 0.01, "Focus Sash holds at full HP: {on_sash:?}");
        assert!(on_orb[0] > 0.9, "Life Orb Tatsugiri falls to Dragon Claw: {on_orb:?}");
        // Prices: side 0's expected knock-outs, rows Dragon Claw on Tatsugiri or on Rillaboom; world
        // k's columns its own menu (the Focus Sash world has a second column the other lacks).
        let price = |pos: &Position| {
            let (t, r) = (fainted_after(&reg, pos, 1), fainted_after(&reg, pos, 2));
            [t[0] + t[1], r[0] + r[1]]
        };
        let (ps, po) = (price(&sash), price(&orb));
        eprintln!("rows (KOs): sash {ps:?}, life orb {po:?}");
        assert!(ps[1] > ps[0], "in the Focus Sash world Rillaboom is the better target: {ps:?}");
        assert!(po[0] > po[1], "in the Life Orb world Tatsugiri is: {po:?}");
        let codes = |list: Value| read_codes(&list, "t").unwrap();
        let worlds = vec![
            codes(json!([[["m", 0, 0, "dracometeor", 1, false], ["m", 1, 0, "woodhammer", 1, false]], [["p", 0], ["p", 1]]])),
            codes(json!([[["m", 0, 0, "dracometeor", 1, false], ["m", 1, 0, "woodhammer", 1, false]]])),
        ];
        let (union, avail, cols) = union_menus(&worlds);
        assert_eq!((union.len(), avail.clone(), cols.clone()), (2, vec![vec![true, true], vec![true, false]], vec![vec![0, 1], vec![0]]));
        // Column 1 (the Sash world's own) is no better for side 1 there; off the Life Orb world's
        // menu it holds side 0's best, 1, which the masked LP never lets that world play.
        let prices = vec![vec![ps[0], ps[0] + 0.1, ps[1], ps[1] + 0.1], vec![po[0], 1.0, po[1], 1.0]];
        let solve = |w: &[f64]| solve_bayes_masked(&prices, 2, 2, w, &avail).expect("solved");
        let (alone_sash, alone_orb, both) = (solve(&[1.0, 0.0]), solve(&[0.0, 1.0]), solve(&[0.5, 0.5]));
        assert!(alone_sash.x[1] > 0.99 && alone_orb.x[0] > 0.99, "{:?} {:?}", alone_sash.x, alone_orb.x);
        assert_eq!(both.ys[1][1], 0.0, "the Life Orb world never plays the Sash world's column");
        assert!((both.value - (0.5 * ps[0] + 0.5 * po[0]).max(0.5 * ps[1] + 0.5 * po[1])).abs() < 1e-6, "{}", both.value);
        // The root node's guard: a world is not read off another's fill (the control: a
        // completion that differs only in a hidden slot is).
        assert!(crate::beliefplan::differs_outside(&sash, &orb, 1, &[]).is_some());
        assert!(crate::beliefplan::differs_outside(&sash, &orb, 1, &[0]).is_none());
    }

    /// Phase C-1: CTS public states. Two worlds that differ only in Tatsugiri's unseen item are
    /// one public state under `Hidden::of_cts` (its item masked), and two once it is seen (used
    /// up). The control: `Hidden::of`, the bench masking, keeps them apart from the first.
    #[test]
    fn cts_public_states_mask_an_unseen_item_until_it_shows() {
        use crate::position::HIDE_ITEM;
        let reg = md();
        let (sash, orb) = (cts_world(&reg, "focussash"), cts_world(&reg, "lifeorb"));
        let comps = [sash.clone(), orb.clone()];
        let h = Hidden::of_cts(&comps, 0).expect("two worlds");
        assert!(h.species.iter().all(Vec::is_empty), "no Pokemon is hidden whole");
        assert_eq!(h.fields.as_deref().unwrap().iter().map(|(s, f)| (s.as_str().to_string(), *f)).collect::<Vec<_>>(), vec![("tatsugiri".to_string(), HIDE_ITEM)]);
        let key = |k: usize, mark: u64, s: &Position| s.public_view(h.opp, &h.hide(k, mark, s)).public_hash(h.opp, &h.masked(k, mark, s));
        let same = |a: (&Position, usize, u64), b: (&Position, usize, u64)| {
            let va = a.0.public_view(h.opp, &h.hide(a.1, a.2, a.0));
            let vb = b.0.public_view(h.opp, &h.hide(b.1, b.2, b.0));
            va.public_same(&h.masked(a.1, a.2, a.0), &vb, &h.masked(b.1, b.2, b.0), h.opp)
        };
        let (ma, mb) = (h.reveal(0, !0, &sash), h.reveal(1, !0, &orb));
        assert_eq!((ma, mb), (1, 1));
        assert_eq!(key(0, ma, &sash), key(1, mb, &orb));
        assert!(same((&sash, 0, ma), (&orb, 1, mb)));
        // The Focus Sash used up: seen, so the states part.
        let mut used = sash.clone();
        {
            let t = mon_mut(&mut used, 1, 0);
            t.base_item = Some(crate::id::Id::new("focussash"));
            t.item = None;
            t.hp = 1;
        }
        let mu = h.reveal(0, ma, &used);
        assert_eq!(mu, 0);
        let mut hurt = orb.clone();
        mon_mut(&mut hurt, 1, 0).hp = 1;
        assert_ne!(key(0, mu, &used), key(1, mb, &hurt));
        assert!(!same((&used, 0, mu), (&hurt, 1, mb)));
        // The control: the bench masking sees two different Pokemon on the field.
        let old = Hidden::of(&comps, 0).expect("two");
        let (oa, ob) = (old.reveal(0, !0, &sash), old.reveal(1, !0, &orb));
        assert_ne!(sash.public_hash(1, &old.masked(0, oa, &sash)), orb.public_hash(1, &old.masked(1, ob, &orb)));
    }

    /// Phase C-1: two worlds whose sets put other moves in move slot 1 offer two columns, not
    /// one: the union keys an action by its move, not its move slot (whose choice text,
    /// `move 1 1`, the two share). One move in two slots is one column.
    #[test]
    fn a_cts_union_keys_moves_by_id_not_by_move_slot() {
        let codes = |list: Value| read_codes(&list, "t").unwrap();
        let scarf = codes(json!([[["m", 0, 1, "earthpower", 1, false], ["p", 1]], [["m", 0, 2, "protect", null, false], ["p", 1]]]));
        let stone = codes(json!([[["m", 0, 1, "magmastorm", 1, false], ["p", 1]], [["m", 0, 4, "protect", null, false], ["p", 1]]]));
        assert_eq!(choice(&scarf[0][..].to_vec()), choice(&stone[0][..].to_vec()), "the choice texts collide");
        let (union, avail, cols) = union_menus(&[scarf, stone]);
        assert_eq!(union.len(), 3, "Earth Power, Protect, Magma Storm");
        assert_eq!(cols, vec![vec![0, 1], vec![2, 1]]);
        assert_eq!(avail, vec![vec![true, true, false], vec![false, true, true]]);
    }
}

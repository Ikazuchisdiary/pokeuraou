//! IKA-458 stage 3.6b: a game's turns played in one request.
//!
//! `selfplay.play_game`'s loop, for the shape generation plays (a hidden bench, one leaf for both
//! sides, the Q's menus, depth 1, the LP's strategy): each step the loop took -- what each side
//! has shown and the positions its unseen slots could hold (`hiddenStep`), the replacement phase
//! if one is owed (`replacementPhase`), else the move node (`moveNode`: both menus and the node
//! over them), the two draws, and the turn played on to its end (`advanceTurn`, a drawn pause
//! carried on node by node; since IKA-469 the turn is drawn chance point by chance point along one
//! path, `advance::advance_sampled`) -- is made here, one after another, from one generator whose state
//! the caller handed over. The pieces are the ones the stages below this made; what the loop
//! adds is that a step's answer feeds the next step in this process: the completions `hiddenStep`
//! made are the ones the move node and the replacement phase read (one decision's completions are
//! made once), and the menus' and the node's inputs are typed (`MenusArgs`, `menus_core`) where
//! they were a request Python wrote and the port read.
//!
//! ```text
//! { "kind": "playGame", "position": P, "rng": {state, inc, hasUint32, uinteger},
//!   "context": { servers, leaf, hidden: { game, seen, leads } },   // as `advanceTurn`'s `selfSwitch`
//!   "node": { widths, properties, megaFromSlots, qServer,  // `rootMenus`'
//!             budget, server, netScoresEnds, patch, encoding? },   // `beliefNode`'s
//!   "exactBudget": B, "steps": n }
//! ```
//!
//! What comes back is the steps taken, each as the facts the caller records (its `Decision`'s
//! fields, the notes, the server's work), the position and the generator's state after them, and
//! why it stopped: the game ended, the steps ran out, the turn had no outcome (`unresolved`), or a
//! step is one the port does not do the way Python does (`handoff`, with the reason). A handoff
//! is made before the step draws anything or records anything, so the caller plays that step
//! itself from the same state, its generator exactly where the steps before left it.
//!
//! `"keyed": { "seed": S, "game": G }` (a board's `--keyed-rng`) replaces the one generator with
//! streams named by what they draw (`KeyedRng`): turn `t`'s policy draw of side `s` from
//! `default_rng([S, G, 2, t, s])`, its chance draws (the turn and any self-switch chain in it)
//! from `[S, G, 3, t]`; the `k`-th replacement phase met at turn `t` from `[S, G, 4, t, k, s]`
//! and `[S, G, 5, t, k]`. Each draw is still uniform and independent of everything drawn before
//! it, so one game is distributed as before; what changes is that two games of one board pair
//! whose earlier turns drew differently still draw turn `t` from the same streams (common random
//! numbers). The generator handed over is then neither read nor moved.

use crate::advance::{advance_sampled, choice, Draws, Keyed, Pcg64};
use crate::encode::Encoder;
use crate::hiddenbench::{step_of, Item};
use crate::legal;
use crate::lp::{b64_encode, f64s, sum_f64};
use crate::position::Position;
use crate::qmenus::{menus_core, move_node_over, MenusArgs};
use crate::reg::Reg;
use crate::resolve::commands::replacements_needed;
use crate::resolve::{Budget, SlotAction};
use crate::selfswitch::Context;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// Phase S1: selection cells read by M-SM (`selectionSm`), with this module's node pieces.
#[path = "selsm.rs"]
mod selsm;
pub use selsm::{cts_selection_solve, selection_sm};

/// The move nodes this process played in a game's loop, the positive control of the stage.
pub static MOVES: AtomicU64 = AtomicU64::new(0);

pub fn play_game(reg: &Reg, encoder: &Encoder, value: &Value) -> Value {
    match run(reg, encoder, value) {
        Ok(answer) | Err(answer) => answer,
    }
}

/// The streams of `--keyed-rng` (the module's doc): a step's draws named by the board's seed, the
/// game, what is drawn and when, never by how many draws came before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct KeyedRng {
    pub(crate) seed: u64,
    pub(crate) game: u64,
}

impl KeyedRng {
    const MOVE_POLICY: u64 = 2;
    const MOVE_CHANCE: u64 = 3;
    const PHASE_POLICY: u64 = 4;
    const PHASE_CHANCE: u64 = 5;
    /// Milestone 2B-1: M-SM self-play's playout-cap draw of a turn and its reads' tree seeds.
    const SM_PCAP: u64 = 6;
    const SM_SEED: u64 = 7;

    fn from_json(value: &Value) -> Result<Option<KeyedRng>, String> {
        match value.get("keyed").filter(|k| !k.is_null()) {
            None => Ok(None),
            Some(k) => Ok(Some(KeyedRng {
                seed: k["seed"].as_u64().ok_or("`keyed` without a seed")?,
                game: k["game"].as_u64().ok_or("`keyed` without a game")?,
            })),
        }
    }

    fn stream(&self, parts: &[u64]) -> Pcg64 {
        let mut entropy = vec![self.seed, self.game];
        entropy.extend_from_slice(parts);
        Pcg64::seeded(&entropy)
    }

    /// The move node of turn `turn`: each side's policy draw, and the turn's chance.
    pub(crate) fn move_draws(&self, turn: u64) -> Keyed {
        Keyed {
            policy: [self.stream(&[Self::MOVE_POLICY, turn, 0]), self.stream(&[Self::MOVE_POLICY, turn, 1])],
            chance: self.stream(&[Self::MOVE_CHANCE, turn]),
        }
    }

    /// The `k`-th replacement phase met at turn `turn` (0 the first).
    pub(crate) fn phase_draws(&self, turn: u64, k: u64) -> Keyed {
        Keyed {
            policy: [
                self.stream(&[Self::PHASE_POLICY, turn, k, 0]),
                self.stream(&[Self::PHASE_POLICY, turn, k, 1]),
            ],
            chance: self.stream(&[Self::PHASE_CHANCE, turn, k]),
        }
    }

    /// Milestone 2B-1: turn `turn`'s playout-cap draw, uniform on [0, 1) (`[S, G, 6, t]`): the
    /// turn is a full search when it falls below `pFull`. Its own stream, so no other draw moves.
    pub(crate) fn pcap_draw(&self, turn: u64) -> f64 {
        self.stream(&[Self::SM_PCAP, turn]).next_double()
    }

    /// Milestone 2B-1: the seed of side `side`'s M-SM tree at turn `turn` (`[S, G, 7, t, s]`).
    pub(crate) fn sm_seed(&self, turn: u64, side: u64) -> u64 {
        self.stream(&[Self::SM_SEED, turn, side]).next_u64()
    }
}

/// Milestone 2B-1: M-SM self-play (`node.sm`): each move node is an M-SM read per side
/// (`deepen::sm_decide`), the side's root equilibrium the strategy it plays, its budget the
/// playout cap's (KataGo's playout cap randomization): a turn is a full search (`fullSims`
/// simulations) with probability `pFull`, else a fast one (`fastSims`), drawn once a turn for
/// both sides from the keyed stream `[S, G, 6, t]`. A full search's turn records each side's
/// root menu, strategy, losses and value (`policyTarget`) when `recordPolicy` is on.
///
/// ```text
/// "sm": { "enabled": true, "fullSims": 512, "fastSims": 64, "pFull": 0.25, "recordPolicy": true,
///         "key": { "seed": S, "game": G },        // the streams' key (a board's `keyed` wins)
///         "endgamePFull": 1.0, "endgameMaxAlive": 4,  // optional (below)
///         ...smStart's `sm` keys: "prior": "vp", "vpServer", "vpProperties", "vpTemp", "batch",
///            "infoSet", "isAlign", "anchorQ", ... }
/// ```
///
/// The root's menus are the node's own two (`menus_core` by the Q, or by the vp prior's logits,
/// `qmenus::vp_menus`), read over the other side's completions as `belief_solve` reads them.
/// Where neither side has a bench left unseen (both completions the node itself) one read of
/// side 0 answers both sides (`shared`). A turn where each side has one action is not searched:
/// the depth-1 node answers it, and it is a fast turn.
///
/// With `endgamePFull` a turn with `endgameMaxAlive` (default 4) or fewer unfainted Pokemon over
/// both sides (`alive_total`) is full with that probability instead of `pFull`, by the same draw
/// of the same stream. Absent or null, the cap is `pFull`'s at every turn.
pub(crate) struct SmPlay {
    full_sims: u64,
    fast_sims: u64,
    p_full: f64,
    /// `pFull` of an endgame turn (None: every turn is `p_full`'s), and the most Pokemon alive
    /// over both sides that make a turn one.
    endgame_p_full: Option<f64>,
    endgame_max_alive: usize,
    record_policy: bool,
    key: KeyedRng,
    /// The vp prior's server and whether its arrays carry the port's features (None: the Q's).
    vp: Option<(crate::served::Server, bool)>,
    /// `smStart`'s `sm` (every key not the playout cap's), the tree's seed set per read.
    settings: Value,
}

impl SmPlay {
    /// The node's `sm`, or None where it is absent, null or `enabled: false`.
    fn of(node: &Value, keyed: Option<KeyedRng>) -> Result<Option<SmPlay>, String> {
        let Some(sm) = node.get("sm").filter(|s| !s.is_null()) else { return Ok(None) };
        if !sm.is_object() {
            return Err("sm is an object".into());
        }
        if sm.get("enabled").and_then(Value::as_bool) == Some(false) {
            return Ok(None);
        }
        let count = |key: &str, default: u64| -> Result<u64, String> {
            match sm.get(key).filter(|v| !v.is_null()) {
                None => Ok(default),
                Some(v) => v.as_u64().filter(|n| *n >= 1).ok_or_else(|| format!("sm's {key} is a positive count")),
            }
        };
        let chance = |key: &str| -> Result<Option<f64>, String> {
            match sm.get(key).filter(|v| !v.is_null()) {
                None => Ok(None),
                Some(v) => v.as_f64().filter(|p| (0.0..=1.0).contains(p)).map(Some).ok_or_else(|| format!("sm's {key} is in [0, 1]")),
            }
        };
        let p_full = chance("pFull")?.unwrap_or(0.25);
        let key = match (keyed, sm.get("key").filter(|k| !k.is_null())) {
            (Some(k), _) => k,
            (None, Some(k)) => KeyedRng {
                seed: k["seed"].as_u64().ok_or("sm's key without a seed")?,
                game: k["game"].as_u64().ok_or("sm's key without a game")?,
            },
            (None, None) => return Err("sm without a key (its playout cap's streams)".into()),
        };
        let vp = match sm.get("prior").and_then(Value::as_str) {
            Some("vp") => Some((
                crate::served::Server::from_json(sm.get("vpServer").unwrap_or(&Value::Null))
                    .map_err(|e| format!("sm's vp prior needs a vpServer: {e}"))?,
                sm.get("vpProperties").and_then(Value::as_bool).unwrap_or(true),
            )),
            _ => None,
        };
        let mut settings = sm.clone();
        if let Some(map) = settings.as_object_mut() {
            for k in ["enabled", "fullSims", "fastSims", "pFull", "endgamePFull", "endgameMaxAlive", "recordPolicy", "key"] {
                map.remove(k);
            }
        }
        Ok(Some(SmPlay {
            full_sims: count("fullSims", 512)?,
            fast_sims: count("fastSims", 64)?,
            p_full,
            endgame_p_full: chance("endgamePFull")?,
            endgame_max_alive: count("endgameMaxAlive", 4)? as usize,
            record_policy: sm.get("recordPolicy").and_then(Value::as_bool).unwrap_or(true),
            key,
            vp,
            settings,
        }))
    }

    /// The chance that a turn with `alive` Pokemon alive over both sides is a full search.
    fn p_full_at(&self, alive: usize) -> f64 {
        match self.endgame_p_full {
            Some(p) if alive <= self.endgame_max_alive => p,
            _ => self.p_full,
        }
    }

    /// Whether turn `turn`, with `alive` Pokemon alive over both sides, is a full search.
    fn full(&self, turn: u64, alive: usize) -> bool {
        self.key.pcap_draw(turn) < self.p_full_at(alive)
    }
}

/// The unfainted Pokemon of both sides, active and benched (each side holds the ones brought:
/// 4 in doubles, so 8 at the start).
fn alive_total(pos: &Position) -> usize {
    pos.sides.iter().map(|side| side.pokemon.iter().filter(|mon| !mon.fainted).count()).sum()
}

/// What an M-SM decision adds to its step (`Decided::sm`).
struct SmDone {
    full: bool,
    /// `policyTarget` (a full turn with `recordPolicy`).
    target: Option<Value>,
    /// The event's `sm`: the reads' counts.
    stats: Value,
}

/// A position's turn as a stream's key (a turn is never negative).
fn turn_key(pos: &Position) -> u64 {
    pos.turn.max(0) as u64
}

/// Why a step is left to the caller, and the answer that says so.
struct Handoff(String);

impl Handoff {
    fn of(why: impl Into<String>) -> Handoff {
        Handoff(why.into())
    }
}

fn red_card(pos: &Position, side: usize) -> bool {
    (0..pos.sides[side].active.len()).any(|slot| {
        pos.sides[side]
            .active_pokemon(slot)
            .is_some_and(|mon| !mon.fainted && mon.item.as_ref().is_some_and(|item| item.as_str() == "redcard"))
    })
}

/// The first of the heaviest completions (`selfplay.ranking_view`'s `max`).
fn heaviest(items: &[Item]) -> usize {
    let mut best = 0;
    for (k, item) in items.iter().enumerate().skip(1) {
        if item.weight > items[best].weight {
            best = k;
        }
    }
    best
}

/// How many completions the step made (`hidden.completions`' count).
fn completions(step: &crate::hiddenbench::Step) -> usize {
    step.sides.iter().flatten().filter_map(|side| side.as_ref().ok()).map(Vec::len).sum()
}

fn choices(menu: &[legal::SideAct]) -> Vec<String> {
    menu.iter().map(legal::choice).collect()
}

/// What one move node needs of a step: the completions as typed items, who each side ranks from,
/// and the request `beliefNode` reads over them.
struct Node {
    views: [Position; 2],
    same: bool,
    used: [Option<(usize, Vec<String>)>; 2],
    asked: Value,
}

/// Which jobs and games a node request holds, and how its positions are written.
#[derive(Clone, Copy)]
struct Shape {
    /// Whose completions are jobs (`spreads[side]` completes side `side`'s own bench).
    jobs: [bool; 2],
    /// Whose Bayesian game the port solves.
    solve: [bool; 2],
    /// Positions as JSON text (for another executable, which holds none of this process's).
    plain: bool,
}

/// One node for both sides (one leaf, one menu): every completion, both games, held positions.
const JOINT: Shape = Shape { jobs: [true, true], solve: [true, true], plain: false };

fn node_of(base: &Value, pos: &Position, spreads: [&Vec<Item>; 2]) -> Node {
    node_shaped(base, pos, spreads, JOINT)
}

/// `node_of` for one side's own node (`belief_solve` with two leaves or two menus).
fn node_shaped(base: &Value, pos: &Position, spreads: [&Vec<Item>; 2], shape: Shape) -> Node {
    let place = |p: &Position| -> Value {
        if shape.plain {
            p.to_json()
        } else {
            json!({ "held": crate::held::keep(p) })
        }
    };
    let root_place = place(pos);
    let mut asked = base.clone();
    asked["position"] = root_place.clone();
    let mut jobs = Vec::new();
    let mut hidden: [Vec<usize>; 2] = [Vec::new(), Vec::new()];
    for side in 0..2 {
        if !shape.jobs[side] {
            continue;
        }
        let items = spreads[side];
        let slots: Vec<usize> = match items.first() {
            Some(first) if !first.exact => first.slots.clone(),
            _ => Vec::new(),
        };
        for item in items {
            let at = jobs.len();
            asked[format!("p{at}")] = if item.exact {
                root_place.clone()
            } else {
                place(item.position.as_ref().expect("a completion's position"))
            };
            let pk: Value = if item.exact || item.pk.is_empty() {
                json!(pos.sides[side]
                    .pokemon
                    .iter()
                    .map(|m| json!([crate::reg::to_id(m.species.as_str()), crate::reg::to_id(m.base_species.as_str()), m.slot]))
                    .collect::<Vec<_>>())
            } else {
                json!(item.pk)
            };
            jobs.push(json!({
                "side": side,
                "slots": slots,
                "exact": item.exact,
                "root": item.exact,
                "pk": pk,
            }));
        }
        hidden[side] = slots;
    }
    asked["hidden"] = json!([hidden[0], hidden[1]]);
    asked["carded"] = json!([red_card(pos, 0), red_card(pos, 1)]);
    asked["jobs"] = Value::Array(jobs);
    let mut solve = Vec::new();
    for side in 0..2 {
        let items = spreads[1 - side];
        if shape.solve[side] && !items.is_empty() {
            let weights: Vec<u8> = items.iter().flat_map(|i| i.weight.to_le_bytes()).collect();
            solve.push(json!({ "side": side, "weights": b64_encode(&weights) }));
        }
    }
    asked["solve"] = Value::Array(solve);

    // `ranking_view`: the heaviest completion of the other side's bench is where a side ranks from.
    let mut views: Vec<Position> = Vec::new();
    let mut used: [Option<(usize, Vec<String>)>; 2] = [None, None];
    let mut roots = [false; 2];
    for side in 0..2 {
        let items = spreads[1 - side];
        if items.is_empty() {
            views.push(pos.clone());
            roots[side] = true;
            continue;
        }
        let at = heaviest(items);
        used[side] = Some((at, if items[at].exact { Vec::new() } else { items[at].species.clone() }));
        roots[side] = items[at].exact;
        views.push(if items[at].exact { pos.clone() } else { items[at].position.clone().expect("a completion's position") });
    }
    let same = roots[0] && roots[1];
    let second = views.pop().expect("two views");
    let first = views.pop().expect("two views");
    Node { views: [first, second], same, used, asked }
}

/// A side's strategy and the game's value, from `beliefNode`'s answer for the side.
fn solved_side(answer: &Value, side: usize) -> Result<(Vec<f64>, f64), String> {
    let one = answer["answers"]
        .as_array()
        .and_then(|list| list.iter().find(|a| a["side"].as_u64() == Some(side as u64)))
        .ok_or("the node's answer has no game for a side")?;
    if one.get("x").is_none() {
        return Err(format!("a side's game was not solved: {one}"));
    }
    let x = f64s(&one["x"])?;
    let row = one["valueRow"].as_f64().ok_or("no value")?;
    let col = one["valueCol"].as_f64().ok_or("no value")?;
    Ok((x, 0.5 * (row + col)))
}

fn run(reg: &Reg, encoder: &Encoder, value: &Value) -> Result<Value, Value> {
    let fault = |e: String| json!({ "fault": e });
    let mut rng = Pcg64::from_json(&value["rng"]).ok_or_else(|| fault("playGame without a PCG64 state".into()))?;
    let keyed = KeyedRng::from_json(value).map_err(fault)?;
    // (turn, replacement phases met at it so far): the `k` of a phase's keyed streams.
    let mut phases: (u64, u64) = (u64::MAX, 0);
    let mut context = Context::from_json(&value["context"]).map_err(fault)?;
    let hidden = context.hidden.as_ref().ok_or_else(|| fault("playGame without a hidden bench".into()))?;
    // IKA-458 stage 3.7 (boards): `nodes` is each side's own node -- its leaf, its Q, its executable
    // -- where the two arms of a board differ; `node` is the one both sides share.
    let mut bases: [Value; 2] = match value.get("nodes").and_then(Value::as_array) {
        Some(list) if list.len() == 2 => [list[0].clone(), list[1].clone()],
        Some(_) => return Err(fault("playGame: `nodes` is not two nodes".into())),
        None => [value["node"].clone(), value["node"].clone()],
    };
    // Milestone 2B-1: M-SM self-play's settings, read off the node and kept out of its requests
    // (a node without `sm` is the node it was).
    let sm = SmPlay::of(&bases[0], keyed).map_err(fault)?;
    if bases[0].get("sm") != bases[1].get("sm") {
        return Err(fault("playGame: the two nodes' sm differ".into()));
    }
    for base in bases.iter_mut() {
        if let Some(map) = base.as_object_mut() {
            map.remove("sm");
        }
    }
    let joint = bases[0] == bases[1] && bases[0].get("binary").is_none_or(Value::is_null);
    if sm.is_some() && !joint {
        return Err(fault("playGame: M-SM self-play plays one node for both sides".into()));
    }
    let sides = [SideNode::of(&bases[0])?, SideNode::of(&bases[1])?];
    let args = MenusArgs::from_json(&bases[0])?;
    let exact = Budget::from_json(&value["exactBudget"]);
    let steps = value["steps"].as_u64().ok_or_else(|| fault("playGame without steps".into()))? as usize;
    let mut pos = crate::held::position(&value["position"]);
    if &*pos.format != reg.format_id.as_str() {
        return Err(fault("position is for another regulation".into()));
    }
    let game = hidden.game;
    #[cfg(feature = "count-resolves")]
    crate::dupcount::set_game(game);
    let leads = hidden.leads.clone();
    let mut seen: [Vec<String>; 2] = hidden.seen.clone();
    // Phase 2-B: the AIVAT terms of the game's move decisions, when asked (`aivat.rs`).
    let aivat = crate::aivat::Config::from_json(value).map_err(fault)?;
    if aivat.is_some() && sm.is_some() {
        return Err(fault("playGame does not combine aivat and sm".into()));
    }
    let mut ledger = crate::aivat::Ledger::default();

    let mut events: Vec<Value> = Vec::new();
    let mut stop = "steps".to_string();
    let mut why = String::new();
    let mut taken = 0usize;
    let mut turns: Option<i64> = None;
    for _ in 0..steps {
        if pos.ended {
            stop = "ended".into();
            break;
        }
        crate::held::forget_kept();
        let deciding = match &sm {
            Some(sm) => Deciding::Sm(&args, &bases[0], sm),
            None if joint => Deciding::Joint(&args, &bases[0]),
            None => Deciding::Sides(&sides),
        };
        let draws = match keyed {
            None => StepDraws::One(&mut rng),
            Some(k) => {
                let turn = turn_key(&pos);
                if phases.0 != turn {
                    phases = (turn, 0);
                }
                StepDraws::Keyed(k, &mut phases.1)
            }
        };
        match one_step(reg, encoder, &mut context, deciding, &exact, game, &leads, &mut pos, &mut seen, draws, aivat.as_ref(), &mut ledger) {
            Ok(Done::Event(event, advanced)) => {
                if advanced {
                    turns = Some(pos.turn);
                }
                events.push(event);
                taken += 1;
            }
            Ok(Done::Unresolved(event)) => {
                events.push(event);
                taken += 1;
                stop = "unresolved".into();
                break;
            }
            Err(Handoff(reason)) if reason.starts_with(FATAL) => {
                crate::held::forget_kept();
                if let Some(config) = &aivat {
                    // The reference's connection must not keep an unread answer for the next game.
                    let _ = crate::aivat::settle(config, &mut ledger);
                }
                return Err(fault(reason[FATAL.len()..].to_string()));
            }
            Err(Handoff(reason)) => {
                stop = "handoff".into();
                why = reason;
                break;
            }
        }
    }
    crate::held::forget_kept();
    if let Some(config) = &aivat {
        // The last decision's chance term, its values read now.
        let began = Instant::now();
        crate::aivat::settle(config, &mut ledger).map_err(|why| fault(format!("aivat: {why}")))?;
        ledger.seconds += began.elapsed().as_secs_f64();
    }
    let mut answer = json!({
        "kind": "playGame",
        "events": events,
        "steps": taken,
        "stop": stop,
        "why": why,
        "turns": turns,
        "position": pos.to_json(),
        "seen": seen,
        "rng": rng.to_json_full(),
    });
    if let Some(config) = &aivat {
        answer["aivat"] = ledger.to_json(config.rule, config.samples);
    }
    Ok(answer)
}

/// Where one step draws from: the game's one generator (moved on only when the step is taken),
/// or the keyed streams with the count of replacement phases already met at this turn.
enum StepDraws<'r> {
    One(&'r mut Pcg64),
    Keyed(KeyedRng, &'r mut u64),
}

enum Done {
    /// The step's event; whether it was a move that advanced the turn.
    Event(Value, bool),
    /// A move whose turn had no outcome to go on from (the game ends there).
    Unresolved(Value),
}

/// A replacement phase's `Decision` as the record writes it, from `phase_core`'s answer.
fn replacement_decision(pos: &Position, step: &crate::hiddenbench::Step, answer: &Value) -> Result<Value, String> {
    let side_of = |key: &str, side: usize| -> Result<&Value, String> {
        answer.get(key).and_then(|v| v.get(side)).ok_or_else(|| format!("the answer has no {key}[{side}]"))
    };
    let chosen = |side: usize| -> Result<usize, String> {
        side_of("chosen", side)?.as_u64().map(|i| i as usize).ok_or_else(|| "chosen is not an index".to_string())
    };
    let picked = |side: usize| -> Result<Value, String> {
        side_of("options", side)?.get(chosen(side)?).cloned().ok_or_else(|| "chosen is past the options".to_string())
    };
    Ok(json!({
        "turn": pos.turn,
        "kind": "replacement",
        "position": pos.to_json(),
        "ownActions": side_of("options", 0)?,
        "ownPolicy": side_of("policy", 0)?,
        "foeActions": side_of("options", 1)?,
        "foePolicy": side_of("policy", 1)?,
        "searchValue": answer.get("value").ok_or("the answer has no value")?,
        "ownChosen": picked(0)?,
        "foeChosen": picked(1)?,
        "shownIdentities": step.seen,
        "foeSearchValue": answer.get("foeValue").ok_or("the answer has no foeValue")?,
    }))
}

#[cfg(feature = "profile")]
pub static STEP_NS: [std::sync::atomic::AtomicU64; 9] = [const { std::sync::atomic::AtomicU64::new(0) }; 9];

#[cfg(feature = "profile")]
fn lap(slot: usize, since: &mut Lapped) {
    STEP_NS[slot].fetch_add(since.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
    *since = Instant::now();
}

#[cfg(feature = "profile")]
type Lapped = Instant;
#[cfg(not(feature = "profile"))]
type Lapped = ();

#[cfg(feature = "profile")]
fn lap_start() -> Lapped {
    Instant::now()
}

#[cfg(not(feature = "profile"))]
fn lap_start() -> Lapped {}

#[cfg(not(feature = "profile"))]
fn lap(_slot: usize, _since: &mut Lapped) {}

#[allow(clippy::too_many_arguments)]
fn one_step(
    reg: &Reg,
    encoder: &Encoder,
    context: &mut Context,
    deciding: Deciding,
    exact: &Budget,
    game: u64,
    leads: &[Option<Vec<String>>; 2],
    pos: &mut Position,
    seen: &mut [Vec<String>; 2],
    draws: StepDraws,
    aivat: Option<&crate::aivat::Config>,
    ledger: &mut crate::aivat::Ledger,
) -> Result<Done, Handoff> {
    #[cfg(feature = "count-resolves")]
    crate::dupcount::next_decision();
    let mut lapped = lap_start();
    let step = step_of(reg, game, pos, seen, leads, None).ok_or_else(|| Handoff::of(format!("no game {game} is defined")))?;
    lap(0, &mut lapped);
    // What a mid-turn node (a self-switch, a replacement) reads as seen is this step's.
    if let Some(h) = context.hidden.as_mut() {
        h.seen = [step.seen[0].clone(), step.seen[1].clone()];
    }
    let owed = replacements_needed(pos);
    if owed.iter().flatten().any(|o| *o) {
        let phased = match &draws {
            StepDraws::One(rng) => {
                let mut trial = (**rng).clone();
                crate::replacephase::phase_core(reg, encoder, context, pos, &mut trial, &step).map(|got| (got, Some(trial)))
            }
            StepDraws::Keyed(keyed, met) => {
                let mut streams = keyed.phase_draws(turn_key(pos), **met);
                crate::replacephase::phase_core(reg, encoder, context, pos, &mut streams, &step).map(|got| (got, None))
            }
        };
        let ((answer, after), trial) = phased.map_err(|failed| Handoff::of(format!("replacement: {failed}")))?;
        let decision = replacement_decision(pos, &step, &answer)
            .map_err(|why| Handoff::of(format!("replacement record: {why}")))?;
        let event = json!({
            "kind": "replacement",
            "stepNotes": step.notes,
            "completions": completions(&step),
            "answer": answer,
            "decision": decision,
        });
        match draws {
            StepDraws::One(rng) => *rng = trial.expect("the one generator's trial"),
            StepDraws::Keyed(_, met) => *met += 1,
        }
        *seen = [step.seen[0].clone(), step.seen[1].clone()];
        *pos = after;
        lap(1, &mut lapped);
        return Ok(Done::Event(event, false));
    }

    let mut lists: Vec<&Vec<Item>> = Vec::new();
    for side in 0..2 {
        match step.sides.get(side).and_then(|s| s.as_ref()) {
            Some(Ok(items)) => lists.push(items),
            Some(Err(why)) => return Err(Handoff::of(format!("hidden bench: {why}"))),
            None => return Err(Handoff::of("the completions of a side are missing")),
        }
    }
    let started = Instant::now();
    let Decided { kept, own_strategy, own_value, foe_strategy, foe_value, mut answer, foe_answer, notes, used, side_seconds, q_shape, sm } =
        match deciding {
            Deciding::Joint(args, base) => decide_joint(reg, encoder, args, base, pos, [lists[0], lists[1]], aivat.is_some())?,
            Deciding::Sides(sides) => decide_sides(reg, encoder, sides, pos, [lists[0], lists[1]], aivat.is_some())?,
            Deciding::Sm(args, base, play) => decide_sm(reg, encoder, args, base, play, pos, [lists[0], lists[1]])?,
        };
    let seconds = started.elapsed().as_secs_f64();
    lap(2, &mut lapped);
    if kept[0].is_empty() || kept[1].is_empty() {
        return Err(Handoff::of("a menu is empty"));
    }
    if own_strategy.len() != kept[0].len() || foe_strategy.len() != kept[1].len() {
        return Err(Handoff::of("a strategy is not as long as its menu"));
    }

    // `_sample_index` of side 0's strategy, then side 1's; a draw numpy would not make is Python's.
    if sum_f64(&own_strategy) <= 0.0 || sum_f64(&foe_strategy) <= 0.0 {
        return Err(Handoff::of("a strategy with no mass"));
    }
    let (mut one, mut streams) = match &draws {
        StepDraws::One(rng) => (Some((**rng).clone()), None),
        StepDraws::Keyed(keyed, _) => (None, Some(keyed.move_draws(turn_key(pos)))),
    };
    let trial: &mut dyn Draws = match (&mut one, &mut streams) {
        (Some(rng), _) => rng,
        (None, Some(keyed)) => keyed,
        (None, None) => unreachable!("one source of draws"),
    };
    let own_at = choice(&own_strategy, trial.policy(0)).map_err(Handoff::of)?;
    #[allow(unused_mut)]
    let mut foe_at = choice(&foe_strategy, trial.policy(1)).map_err(Handoff::of)?;
    if cfg!(feature = "ika458-play-control") {
        foe_at = (foe_at + 1) % kept[1].len();
    }
    let chosen: [Vec<SlotAction>; 2] = [
        kept[0][own_at].iter().map(legal::Act::slot_action).collect(),
        kept[1][foe_at].iter().map(legal::Act::slot_action).collect(),
    ];
    #[cfg(feature = "count-resolves")]
    crate::dupcount::end_fills();
    // IKA-469: the turn is drawn chance by chance along one path, and only that path is
    // resolved (`resolve::sample_turn`). Before, every branch was built and one drawn.
    lap(3, &mut lapped);
    let advanced = advance_sampled(reg, encoder, pos, &chosen, *exact, Some(context), trial.chance())
        .map_err(|failed| Handoff::of(format!("advance: {failed}")))?;
    lap(4, &mut lapped);
    MOVES.fetch_add(1, Ordering::Relaxed);
    let ours = choices(&kept[0]);
    let theirs = choices(&kept[1]);
    if let Some(config) = aivat {
        // Phase 2-B: the decision's AIVAT terms, read before `keep` takes the node's answer. Its
        // own generator and its own leaf block: nothing the game draws or scores is touched.
        let began = Instant::now();
        let term = if cfg!(feature = "ika458-play-control") {
            // The drawn index is not the mixture's draw: not a term the mixture prices.
            crate::aivat::ActionTerm::zero("forced")
        } else {
            let mats = side_matrices(&answer, foe_answer.as_ref(), q_shape.as_ref(), [lists[0], lists[1]]);
            crate::aivat::action_term(&ours, &own_strategy, &theirs, &foe_strategy, (own_at, foe_at), &mats)
        };
        ledger.add_action(&term);
        match (&advanced.chain, &advanced.position) {
            (None, None) => ledger.count("empty"),
            (chain, landed) => {
                let landed = if chain.is_some() { None } else { landed.as_ref() };
                crate::aivat::chance_term(reg, encoder, config, pos, &chosen, *exact, landed, ledger)
                    .map_err(|why| Handoff(format!("{FATAL}aivat: {why}")))?;
            }
        }
        ledger.seconds += began.elapsed().as_secs_f64();
    }

    // What the caller records of the node; the matrices and the games' texts stay here.
    let keep = |answer: &mut Value| -> Value {
        let mut kept_answer = serde_json::Map::new();
        for key in ["fills", "served", "patched", "rootMenus", "shared", "redone", "mega", "lps"] {
            if let Some(part) = answer.get_mut(key) {
                kept_answer.insert(key.to_string(), part.take());
            }
        }
        Value::Object(kept_answer)
    };
    let kept_answer = keep(&mut answer);
    let rank_views: Vec<Value> = used.iter().map(|u| u.as_ref().map_or(Value::Null, |(at, species)| json!([at, species]))).collect();
    // The `Decision` as the record writes it (`GameRecord.to_json`), made here and only written by Python.
    let mut decision = json!({
        "turn": pos.turn,
        "kind": "move",
        "position": pos.to_json(),
        "ownActions": ours,
        "ownPolicy": own_strategy,
        "foeActions": theirs,
        "foePolicy": foe_strategy,
        "searchValue": own_value,
        "ownChosen": ours[own_at],
        "foeChosen": theirs[foe_at],
        "shownIdentities": step.seen,
        "foeSearchValue": -foe_value,
    });
    if rank_views.iter().any(|v| !v.is_null()) {
        decision["rankViews"] = Value::Array(rank_views);
    }
    // Milestone 2B-1: only under M-SM self-play, so a record without it is written as before.
    if let Some(done) = &sm {
        decision["fullSearch"] = json!(done.full);
        if let Some(target) = &done.target {
            decision["policyTarget"] = target.clone();
        }
    }
    let hidden = json!([hidden_slots(lists[0]), hidden_slots(lists[1])]);
    let mut event = json!({
        "kind": "move",
        "stepNotes": step.notes,
        "completions": completions(&step),
        "hiddenSlots": hidden,
        "decision": decision,
        "answer": kept_answer,
        "nodeNotes": notes,
        "advanceNotes": advanced.unmodelled,
        "index": advanced.index,
        "seconds": seconds,
    });
    if let Some(mut other) = foe_answer {
        // Two nodes (a board's two arms): side 1's own, and what each side spent on its search.
        event["foeAnswer"] = keep(&mut other);
        event["sideSeconds"] = json!(side_seconds);
    }
    if let Some(chain) = &advanced.chain {
        event["chain"] = chain.to_json();
    }
    if let Some(done) = sm {
        event["sm"] = done.stats;
    }
    if let (StepDraws::One(rng), Some(moved)) = (draws, one) {
        *rng = moved;
    }
    *seen = [step.seen[0].clone(), step.seen[1].clone()];
    lap(5, &mut lapped);
    match advanced.position {
        None => Ok(Done::Unresolved(event)),
        Some(landed) => {
            *pos = landed;
            Ok(Done::Event(event, true))
        }
    }
}

/// With AIVAT: each side's own search matrix (side 0's win probability over its node's menus),
/// the belief average over the completions of the other side's bench its game was solved over
/// (`solve_asks`: side s's game reads the jobs of side 1 - s, weighted as `solve` weighs them).
/// A side whose node answered no matrices (another executable's) gives none.
fn side_matrices(
    answer: &Value,
    foe_answer: Option<&Value>,
    shape: Option<&[([Vec<String>; 2], [bool; 2]); 2]>,
    lists: [&Vec<Item>; 2],
) -> Vec<crate::aivat::QMat> {
    let Some(shape) = shape else { return Vec::new() };
    (0..2)
        .filter_map(|s| {
            let source = if s == 1 { foe_answer.unwrap_or(answer) } else { answer };
            side_q(source, &shape[s].0, shape[s].1, s, lists)
        })
        .collect()
}

fn side_q(answer: &Value, menus: &[Vec<String>; 2], jobs: [bool; 2], side: usize, lists: [&Vec<Item>; 2]) -> Option<crate::aivat::QMat> {
    let flat = f64s(answer.get("matrices")?).ok()?;
    let cells = menus[0].len() * menus[1].len();
    let count = [0, 1].map(|k| if jobs[k] { lists[k].len() } else { 0 });
    if cells == 0 || flat.len() != (count[0] + count[1]) * cells {
        return None;
    }
    let other = 1 - side;
    let first = if other == 0 { 0 } else { count[0] };
    let items = lists[other];
    let total: f64 = items.iter().map(|i| i.weight).sum();
    if count[other] == 0 || !(total > 0.0) {
        return None;
    }
    let mut values = vec![0.0f64; cells];
    for (k, item) in items.iter().enumerate() {
        let block = &flat[(first + k) * cells..(first + k + 1) * cells];
        for (v, x) in values.iter_mut().zip(block) {
            *v += item.weight * x;
        }
    }
    for v in &mut values {
        *v /= total;
    }
    Some(crate::aivat::QMat { rows: menus[0].clone(), cols: menus[1].clone(), values })
}

/// The slots of a side's bench that are hidden (`node_of`'s `hidden`), from its completions.
fn hidden_slots(items: &[Item]) -> Vec<usize> {
    match items.first() {
        Some(first) if !first.exact => first.slots.clone(),
        _ => Vec::new(),
    }
}

/// The prefix of a `Handoff` that is no state of the game but a failure: `playGame` answers a fault.
const FATAL: &str = "\u{0}fatal ";

/// One side's node: the menus' and the node's static request, and the executable it is read
/// through when that is not this one (`--rust-binary`, IKA-413).
pub(crate) struct SideNode {
    args: MenusArgs,
    base: Value,
    /// (the executable, the regulation file it loads).
    binary: Option<(String, String)>,
}

impl SideNode {
    fn of(base: &Value) -> Result<SideNode, Value> {
        let fault = |e: &str| json!({ "fault": e });
        let binary = match base.get("binary").filter(|b| !b.is_null()) {
            None => None,
            Some(b) => Some((
                b.as_str().ok_or_else(|| fault("a node's `binary` is not a path"))?.to_string(),
                base["regulation"]
                    .as_str()
                    .ok_or_else(|| fault("a node read through another executable names no regulation"))?
                    .to_string(),
            )),
        };
        let mut clean = base.clone();
        if let Some(map) = clean.as_object_mut() {
            map.remove("binary");
            map.remove("regulation");
        }
        Ok(SideNode { args: MenusArgs::from_json(&clean)?, base: clean, binary })
    }

    /// What decides the menus (`rootMenus`' static request): two sides that agree build one pair.
    fn menus_key(&self) -> Value {
        json!([
            self.base["widths"], self.base["properties"], self.base["megaFromSlots"], self.base["eps"],
            self.base["qServer"]["address"], self.base["qServer"]["model"], self.binary.is_some()
        ])
    }

    /// The leaf a node is scored with: two sides that agree share one node (`belief_solve`'s `same`).
    fn leaf_key(&self) -> Value {
        json!([
            self.base["server"]["address"], self.base["server"]["model"], self.base["netScoresEnds"],
            self.base["encoding"], self.base["budget"]
        ])
    }
}

/// How a move node is decided: one node for both sides, or each side its own.
enum Deciding<'a> {
    Joint(&'a MenusArgs, &'a Value),
    Sides(&'a [SideNode; 2]),
    /// Milestone 2B-1: one node for both sides, each side an M-SM read.
    Sm(&'a MenusArgs, &'a Value, &'a SmPlay),
}

/// A move node's menus, both strategies and values, and what the caller records of the node.
struct Decided {
    kept: [Vec<legal::SideAct>; 2],
    own_strategy: Vec<f64>,
    own_value: f64,
    foe_strategy: Vec<f64>,
    foe_value: f64,
    answer: Value,
    foe_answer: Option<Value>,
    notes: Value,
    used: [Option<(usize, Vec<String>)>; 2],
    side_seconds: [f64; 2],
    /// With AIVAT: each side's node's two menus (the rows and columns of its matrices) and the
    /// sides whose completions were its jobs. None without AIVAT.
    q_shape: Option<[([Vec<String>; 2], [bool; 2]); 2]>,
    /// Milestone 2B-1: what an M-SM decision adds (None off M-SM self-play).
    sm: Option<SmDone>,
}

fn checked(answer: &Value, mega_from_slots: bool) -> Result<(), Handoff> {
    if crate::protocol::refused_cells_of(answer).is_some() {
        return Err(Handoff::of("node: refused"));
    }
    if let Some((class, _)) = crate::protocol::error_of(answer) {
        return Err(Handoff::of(format!("node: {class}")));
    }
    if mega_from_slots && answer["mega"] != json!(true) {
        return Err(Handoff::of("node: the binary encoded with another can_mega rule"));
    }
    Ok(())
}

fn decide_joint(
    reg: &Reg,
    encoder: &Encoder,
    args: &MenusArgs,
    base: &Value,
    pos: &Position,
    lists: [&Vec<Item>; 2],
    want_q: bool,
) -> Result<Decided, Handoff> {
    let mut lapped = lap_start();
    let node = node_of(base, pos, lists);
    lap(6, &mut lapped);
    let got = menus_core(reg, encoder, args, pos, [&node.views[0], &node.views[1]], node.same)
        .map_err(|failed| Handoff::of(format!("menus: {failed}")))?;
    lap(7, &mut lapped);
    let kept = got.1.clone();
    let answer = move_node_over(reg, encoder, got, node.asked);
    lap(8, &mut lapped);
    checked(&answer, args.rules.mega_from_slots)?;
    let (own_strategy, own_value) = solved_side(&answer, 0).map_err(Handoff::of)?;
    let (foe_strategy, foe_value) = solved_side(&answer, 1).map_err(Handoff::of)?;
    let notes = answer["unmodelled"].clone();
    let q_shape = want_q.then(|| {
        let menus = [choices(&kept[0]), choices(&kept[1])];
        [(menus.clone(), JOINT.jobs), (menus, JOINT.jobs)]
    });
    Ok(Decided {
        kept,
        own_strategy,
        own_value,
        foe_strategy,
        foe_value,
        answer,
        foe_answer: None,
        notes,
        used: node.used,
        side_seconds: [0.0, 0.0],
        q_shape,
        sm: None,
    })
}

/// IKA-458 stage 3.7: `play_game`'s node where the two agents differ (`same_menu` false). Each side
/// builds its menus (one pair when the two would build the same: one Q, one pair of widths, this
/// executable) and solves its own game over them with its own leaf: over the other side's
/// completions alone when the leaves differ (`belief_solve`'s `spreads={1 - side: ...}`), over the
/// node of both when they are one leaf. A side read through another executable asks that process
/// for its menus and its node in one `moveNode`, the positions written out.
fn decide_sides(
    reg: &Reg,
    encoder: &Encoder,
    sides: &[SideNode; 2],
    pos: &Position,
    lists: [&Vec<Item>; 2],
    want_q: bool,
) -> Result<Decided, Handoff> {
    let same_leaf = sides[0].leaf_key() == sides[1].leaf_key();
    let mut first_menus: Option<(Value, [Vec<legal::SideAct>; 2])> = None;
    let mut solved: Vec<(Vec<legal::SideAct>, Vec<f64>, f64, Value)> = Vec::new();
    let mut used = [None, None];
    let mut notes: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let mut side_seconds = [0.0f64; 2];
    let mut q_shape: Vec<([Vec<String>; 2], [bool; 2])> = Vec::new();
    for s in 0..2 {
        let started = Instant::now();
        let side = &sides[s];
        let mut jobs = [true, true];
        if !same_leaf {
            jobs[s] = false;
        }
        let mut solve = [false, false];
        solve[s] = true;
        let node = node_shaped(&side.base, pos, lists, Shape { jobs, solve, plain: side.binary.is_some() });
        if s == 0 {
            used = node.used.clone();
        }
        let (mine, answer) = match &side.binary {
            Some((exe, regulation)) => {
                let mut asked = node.asked;
                asked["kind"] = json!("moveNode");
                asked["v0"] = node.views[0].to_json();
                asked["v1"] = node.views[1].to_json();
                asked["same"] = json!(node.same);
                let answer = crate::candidate_exe::ask(exe, regulation, &asked)
                    .map_err(|why| Handoff(format!("{FATAL}the executable {exe}: {why}")))?;
                // The envelope of a v3 binary, or the legacy keys of an older one. A refusal is
                // the node's to hand off, as `checked` hands off this binary's own; any other
                // error is the executable's fault.
                if crate::protocol::refused_cells_of(&answer).is_some() {
                    return Err(Handoff::of("node: refused"));
                }
                match crate::protocol::error_of(&answer) {
                    Some(("refused", _)) => return Err(Handoff::of("node: refused")),
                    Some((class, msg)) => {
                        return Err(Handoff(format!("{FATAL}the executable {exe}: {class}: {msg}")));
                    }
                    None => {}
                }
                let read = |k: usize| -> Option<Vec<legal::SideAct>> {
                    answer["rootMenus"]["menus"][k]
                        .as_array()?
                        .iter()
                        .map(|a| a.as_array()?.iter().map(legal::Act::from_json).collect::<Option<Vec<_>>>())
                        .collect()
                };
                match (read(0), read(1)) {
                    (Some(a), Some(b)) => ([a, b], answer),
                    _ => return Err(Handoff(format!("{FATAL}the executable {exe} answered no menus"))),
                }
            }
            None => {
                let reused = match &first_menus {
                    Some(got) if s == 1 && sides[1].menus_key() == sides[0].menus_key() => Some(got.clone()),
                    _ => None,
                };
                let got = match reused {
                    Some(got) => got,
                    None => menus_core(reg, encoder, &side.args, pos, [&node.views[0], &node.views[1]], node.same)
                        .map_err(|failed| Handoff::of(format!("menus: {failed}")))?,
                };
                if s == 0 {
                    first_menus = Some(got.clone());
                }
                let mine = got.1.clone();
                (mine, move_node_over(reg, encoder, got, node.asked))
            }
        };
        checked(&answer, side.args.rules.mega_from_slots)?;
        let (strategy, value) = solved_side(&answer, s).map_err(Handoff::of)?;
        for note in answer["unmodelled"].as_array().into_iter().flatten() {
            if let Some(text) = note.as_str() {
                notes.insert(text.to_string());
            }
        }
        side_seconds[s] = started.elapsed().as_secs_f64();
        if want_q {
            q_shape.push(([choices(&mine[0]), choices(&mine[1])], jobs));
        }
        let [ours, theirs] = mine;
        solved.push((if s == 0 { ours } else { theirs }, strategy, value, answer));
    }
    let (theirs, foe_strategy, foe_value, foe_answer) = solved.pop().expect("two sides");
    let (ours, own_strategy, own_value, answer) = solved.pop().expect("two sides");
    Ok(Decided {
        kept: [ours, theirs],
        own_strategy,
        own_value,
        foe_strategy,
        foe_value,
        answer,
        foe_answer: Some(foe_answer),
        notes: json!(notes),
        used,
        side_seconds,
        q_shape: q_shape.try_into().ok(),
        sm: None,
    })
}

/// A menu as `deepenStart` reads one (`Act` codes).
fn codes_of(list: &[legal::SideAct]) -> Value {
    Value::Array(list.iter().map(|a| Value::Array(a.iter().map(legal::Act::to_json).collect())).collect())
}

/// One side's `policyTarget` entry: its root menu (choice texts), strategy, losses and value.
fn target_of(menu: &[legal::SideAct], strategy: &[f64], regret: &[f64], value: f64) -> Value {
    json!({ "choices": choices(menu), "strategy": strategy, "regret": regret, "value": value })
}

/// Milestone 2B-1: `play_game`'s node under M-SM self-play (`SmPlay`). The node's two menus are
/// built as the depth-1 node builds them (by the vp prior's logits where it is the prior), then
/// each side reads its own Bayesian root over the other side's completions with M-SM for the
/// turn's playout cap (`deepen::sm_decide`, in this process); where both completions are the
/// node itself one read of side 0 answers both (side 1's strategy its reply, its value the
/// game's turned over). The strategies played are the roots' equilibria. A turn where each side
/// has one action is the depth-1 node's (no read, a fast turn).
#[allow(clippy::too_many_arguments)]
fn decide_sm(
    reg: &Reg,
    encoder: &Encoder,
    args: &MenusArgs,
    base: &Value,
    play: &SmPlay,
    pos: &Position,
    lists: [&Vec<Item>; 2],
) -> Result<Decided, Handoff> {
    let node = node_of(base, pos, lists);
    let views = [&node.views[0], &node.views[1]];
    let got = match &play.vp {
        Some((server, properties)) => {
            crate::qmenus::vp_menus(reg, encoder, args.rules, *properties, server, pos, views, node.same, args.widths)
        }
        None => menus_core(reg, encoder, args, pos, views, node.same),
    }
    .map_err(|failed| Handoff::of(format!("menus: {failed}")))?;
    let kept = got.1.clone();
    if kept[0].is_empty() || kept[1].is_empty() {
        return Err(Handoff::of("a menu is empty"));
    }
    let turn = turn_key(pos);
    if kept[0].len() == 1 && kept[1].len() == 1 {
        // Nothing to choose: the depth-1 node's values, no read.
        let answer = move_node_over(reg, encoder, got, node.asked);
        checked(&answer, args.rules.mega_from_slots)?;
        let (own_strategy, own_value) = solved_side(&answer, 0).map_err(Handoff::of)?;
        let (foe_strategy, foe_value) = solved_side(&answer, 1).map_err(Handoff::of)?;
        let notes = answer["unmodelled"].clone();
        return Ok(Decided {
            kept,
            own_strategy,
            own_value,
            foe_strategy,
            foe_value,
            answer,
            foe_answer: None,
            notes,
            used: node.used,
            side_seconds: [0.0, 0.0],
            q_shape: None,
            sm: Some(SmDone { full: false, target: None, stats: json!({ "full": false, "trivial": true }) }),
        });
    }
    let full = play.full(turn, alive_total(pos));
    let sims = if full { play.full_sims } else { play.fast_sims };
    let readers: &[usize] = if node.same { &[0] } else { &[0, 1] };
    let mut roots = Vec::with_capacity(readers.len());
    let mut notes: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
    let started = Instant::now();
    for &s in readers {
        let mut start = node.asked.clone();
        start["kind"] = json!("smStart");
        start["side"] = json!(s);
        start["menus"] = json!([codes_of(&kept[0]), codes_of(&kept[1])]);
        start["weights"] = json!(lists[1 - s].iter().map(|i| i.weight).collect::<Vec<_>>());
        start["outside"] = Value::Null;
        let mut settings = play.settings.clone();
        settings["seed"] = json!(play.key.sm_seed(turn, s as u64));
        start["sm"] = settings;
        let root = crate::deepen::sm_decide(reg, encoder, &start, sims).map_err(|failed| Handoff::of(format!("sm: {failed}")))?;
        let same_menu = |a: &[legal::SideAct], b: &[legal::SideAct]| choices(a) == choices(b);
        if !same_menu(&root.own, &kept[s]) || !same_menu(&root.other, &kept[1 - s]) {
            return Err(Handoff::of("sm: the read's root menus are not the node's"));
        }
        notes.extend(root.notes.iter().cloned());
        roots.push(root);
    }
    let seconds = started.elapsed().as_secs_f64();
    let own = &roots[0];
    let shared = roots.len() == 1;
    let own_strategy = own.x.clone();
    let own_value = own.value;
    let (foe_strategy, foe_value, foe_target) = if shared {
        // One open read: side 1 plays its reply; its value is side 0's turned over (side 1's
        // price is side 0's win probability negated), its losses the read's column losses.
        (own.ys[0].clone(), -own.value, target_of(&kept[1], &own.ys[0], &own.col_regret[0], 1.0 - own.value))
    } else {
        let foe = &roots[1];
        (foe.x.clone(), foe.value, target_of(&kept[1], &foe.x, &foe.row_regret, foe.own_value()))
    };
    let target = (full && play.record_policy).then(|| {
        json!({
            "side0": target_of(&kept[0], &own.x, &own.row_regret, own.own_value()),
            "side1": foe_target,
            "shared": shared,
        })
    });
    let stats = json!({
        "full": full,
        "shared": shared,
        "simsAsked": sims,
        "seconds": seconds,
        "reads": roots.iter().map(|r| r.stats.clone()).collect::<Vec<_>>(),
    });
    Ok(Decided {
        kept,
        own_strategy,
        own_value,
        foe_strategy,
        foe_value,
        answer: json!({}),
        foe_answer: None,
        notes: json!(notes),
        used: node.used,
        side_seconds: [0.0, 0.0],
        q_shape: None,
        sm: Some(SmDone { full, target, stats }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// numpy 2.x: `default_rng(key)`'s first two `random()`s for each key the streams use.
    #[test]
    fn keyed_streams_are_numpy_s_default_rng_of_their_key() {
        let keyed = KeyedRng { seed: 4581, game: 7 };
        let two = |rng: &mut Pcg64| [rng.next_double(), rng.next_double()];
        let mut moved = keyed.move_draws(3);
        assert_eq!(two(&mut moved.policy[0]), [0.5533695901333773, 0.37175984856853417]);
        assert_eq!(two(&mut moved.policy[1]), [0.7898453384773773, 0.6314386652672469]);
        assert_eq!(two(&mut moved.chance), [0.2874240662886842, 0.25353454682828036]);
        let mut phased = keyed.phase_draws(3, 1);
        assert_eq!(two(&mut phased.policy[0]), [0.16440321159336446, 0.7058759457669712]);
        assert_eq!(two(&mut phased.chance), [0.949631798632332, 0.3702299513787455]);
    }

    /// The point of the keys: turn t's streams are the same however many draws came before,
    /// and every (what, when) names a stream of its own.
    #[test]
    fn a_turn_s_streams_do_not_depend_on_earlier_draws_and_never_repeat() {
        let keyed = KeyedRng { seed: 77, game: 12 };
        let first = |rng: &Pcg64| rng.clone().next_double();
        let mut drawn = Vec::new();
        for turn in 0..30 {
            let mut early = keyed.move_draws(turn);
            for _ in 0..(turn * 7) {
                early.chance.next_double();
            }
            let again = keyed.move_draws(turn);
            assert_eq!(first(&again.chance), first(&keyed.move_draws(turn).chance));
            drawn.extend([first(&again.policy[0]), first(&again.policy[1]), first(&again.chance)]);
            for k in 0..3 {
                let phase = keyed.phase_draws(turn, k);
                drawn.extend([first(&phase.policy[0]), first(&phase.policy[1]), first(&phase.chance)]);
            }
        }
        let mut sorted = drawn.clone();
        sorted.sort_by(f64::total_cmp);
        sorted.dedup();
        assert_eq!(sorted.len(), drawn.len(), "two keys gave one stream");
        // The control: another game's streams are other streams.
        let other = KeyedRng { seed: 77, game: 13 };
        assert_ne!(first(&other.move_draws(5).chance), first(&keyed.move_draws(5).chance));
    }

    /// Milestone 2B-1: the playout cap's draw of a turn is its own stream: the same key and turn
    /// draw the same, every turn's draw and tree seeds are other numbers than the move and
    /// phase streams', and the full turns' share is `pFull` (2,000 turns at 0.25: 4.5 standard
    /// deviations is 0.0436). The control: another game draws another sequence.
    #[test]
    fn the_playout_cap_draws_its_own_stream_at_p_full() {
        let keyed = KeyedRng { seed: 4581, game: 7 };
        let play = |key: KeyedRng| SmPlay::of(&json!({ "sm": { "pFull": 0.25, "key": { "seed": key.seed, "game": key.game } } }), None).unwrap().unwrap();
        let sm = play(keyed);
        let first = |rng: &Pcg64| rng.clone().next_double();
        let mut others = Vec::new();
        for turn in 0..40 {
            assert_eq!(keyed.pcap_draw(turn), keyed.pcap_draw(turn));
            assert_eq!(keyed.sm_seed(turn, 0), keyed.sm_seed(turn, 0));
            assert_ne!(keyed.sm_seed(turn, 0), keyed.sm_seed(turn, 1));
            let moved = keyed.move_draws(turn);
            others.extend([first(&moved.policy[0]), first(&moved.policy[1]), first(&moved.chance)]);
            let phase = keyed.phase_draws(turn, 0);
            others.extend([first(&phase.policy[0]), first(&phase.chance)]);
        }
        for turn in 0..40 {
            assert!(!others.contains(&keyed.pcap_draw(turn)), "the playout cap reused a stream");
        }
        let fulls: Vec<bool> = (0..2000).map(|t| sm.full(t, 8)).collect();
        let share = fulls.iter().filter(|f| **f).count() as f64 / fulls.len() as f64;
        assert!((share - 0.25).abs() < 0.0436, "{share}");
        assert_eq!(fulls, (0..2000).map(|t| play(keyed).full(t, 8)).collect::<Vec<_>>());
        let other = play(KeyedRng { seed: 4581, game: 8 });
        assert_ne!(fulls, (0..2000).map(|t| other.full(t, 8)).collect::<Vec<_>>());
        // pFull 0 and 1 are never and always.
        let never = SmPlay::of(&json!({ "sm": { "pFull": 0.0, "key": { "seed": 1, "game": 2 } } }), None).unwrap().unwrap();
        let always = SmPlay::of(&json!({ "sm": { "pFull": 1.0, "key": { "seed": 1, "game": 2 } } }), None).unwrap().unwrap();
        assert!((0..200).all(|t| !never.full(t, 8) && always.full(t, 8)));
    }

    /// A position whose sides brought four, the first `fainted[s]` of side `s` fainted.
    fn board(fainted: [usize; 2]) -> Position {
        let side = |id: &str, down: usize| {
            let mons: Vec<Value> = (0..4)
                .map(|k| json!({ "species": "pikachu", "slot": k, "hp": if k < down { 0 } else { 100 }, "maxhp": 100,
                                 "fainted": k < down, "activeIndex": if k < 2 { json!(k) } else { Value::Null } }))
                .collect();
            json!({ "id": id, "pokemon": mons, "active": [0, 1] })
        };
        Position::from_json(&json!({ "turn": 3, "sides": [side("p1", fainted[0]), side("p2", fainted[1])] }))
    }

    /// The unfainted Pokemon of both sides, benched ones included.
    #[test]
    fn alive_total_counts_the_unfainted_of_both_sides() {
        for (fainted, alive) in [([0, 0], 8), ([1, 0], 7), ([2, 2], 4), ([1, 3], 4), ([3, 3], 2), ([4, 3], 1)] {
            assert_eq!(alive_total(&board(fainted)), alive, "{fainted:?}");
        }
    }

    /// Without `endgamePFull` (absent or null, whatever `endgameMaxAlive`) every turn is capped
    /// at `pFull` by the draw it had; with it, only the turns at or under `endgameMaxAlive`
    /// (default 4) move. Neither key reaches `smStart`'s settings.
    #[test]
    fn the_endgame_p_full_replaces_p_full_only_in_an_endgame() {
        let key = json!({ "seed": 4581, "game": 7 });
        let play = |mut sm: Value| {
            sm["key"] = key.clone();
            SmPlay::of(&json!({ "sm": sm }), None).unwrap().unwrap()
        };
        let keyed = KeyedRng { seed: 4581, game: 7 };
        let drawn = |p: f64| (0..300).map(|t| keyed.pcap_draw(t) < p).collect::<Vec<_>>();
        let fulls = |sm: &SmPlay, alive: usize| (0..300).map(|t| sm.full(t, alive)).collect::<Vec<_>>();
        // Fields omitted, or null: as before them.
        for plain in [
            play(json!({ "pFull": 0.25 })),
            play(json!({ "pFull": 0.25, "endgamePFull": null, "endgameMaxAlive": null })),
            play(json!({ "pFull": 0.25, "endgameMaxAlive": 8 })),
        ] {
            assert_eq!(plain.endgame_p_full, None);
            assert_eq!(plain.settings, json!({}));
            for alive in 1..=8 {
                assert_eq!(plain.p_full_at(alive), 0.25);
                assert_eq!(fulls(&plain, alive), drawn(0.25), "{alive} alive");
            }
        }
        let boosted = play(json!({ "pFull": 0.25, "endgamePFull": 1.0 }));
        assert_eq!((boosted.endgame_p_full, boosted.endgame_max_alive), (Some(1.0), 4));
        assert_eq!(boosted.settings, json!({}));
        for alive in 1..=4 {
            assert!(fulls(&boosted, alive).iter().all(|f| *f), "{alive} alive");
        }
        for alive in 5..=8 {
            assert_eq!(fulls(&boosted, alive), drawn(0.25), "{alive} alive");
        }
        assert_ne!(drawn(0.25), drawn(1.0));
        let two = play(json!({ "pFull": 0.25, "endgamePFull": 0.75, "endgameMaxAlive": 2 }));
        assert_eq!((two.p_full_at(2), two.p_full_at(3)), (0.75, 0.25));
        assert_eq!(two.settings, json!({}));
        let refused = |mut sm: Value| {
            sm["key"] = key.clone();
            SmPlay::of(&json!({ "sm": sm }), None).is_err()
        };
        assert!(refused(json!({ "endgamePFull": 1.5 })));
        assert!(refused(json!({ "endgamePFull": -0.1 })));
        assert!(refused(json!({ "endgamePFull": 1.0, "endgameMaxAlive": 0 })));
    }

    /// Milestone 2B-1: `sm` is read only where it is given and enabled; its playout cap's keys
    /// stay out of `smStart`'s settings; a board's `keyed` is the key; a bad value is refused.
    #[test]
    fn sm_is_read_only_when_given_and_enabled() {
        assert!(SmPlay::of(&json!({}), None).unwrap().is_none());
        assert!(SmPlay::of(&json!({ "sm": null }), None).unwrap().is_none());
        assert!(SmPlay::of(&json!({ "sm": { "enabled": false } }), None).unwrap().is_none());
        let sm = SmPlay::of(
            &json!({ "sm": { "enabled": true, "fullSims": 8, "fastSims": 4, "pFull": 0.5, "recordPolicy": false,
                             "key": { "seed": 3, "game": 9 }, "batch": 4, "infoSet": true, "vpTemp": 0.5 } }),
            None,
        )
        .unwrap()
        .unwrap();
        assert_eq!((sm.full_sims, sm.fast_sims, sm.p_full, sm.record_policy), (8, 4, 0.5, false));
        assert_eq!(sm.key, KeyedRng { seed: 3, game: 9 });
        assert_eq!(sm.settings, json!({ "batch": 4, "infoSet": true, "vpTemp": 0.5 }));
        assert!(sm.vp.is_none());
        let defaults = SmPlay::of(&json!({ "sm": { "key": { "seed": 3, "game": 9 } } }), None).unwrap().unwrap();
        assert_eq!((defaults.full_sims, defaults.fast_sims, defaults.p_full, defaults.record_policy), (512, 64, 0.25, true));
        let board = KeyedRng { seed: 11, game: 12 };
        assert_eq!(SmPlay::of(&json!({ "sm": { "key": { "seed": 3, "game": 9 } } }), Some(board)).unwrap().unwrap().key, board);
        assert!(SmPlay::of(&json!({ "sm": {} }), None).is_err(), "no key");
        assert!(SmPlay::of(&json!({ "sm": { "pFull": 1.5, "key": { "seed": 3, "game": 9 } } }), None).is_err());
        assert!(SmPlay::of(&json!({ "sm": { "fullSims": 0, "key": { "seed": 3, "game": 9 } } }), None).is_err());
        assert!(SmPlay::of(&json!({ "sm": { "prior": "vp", "key": { "seed": 3, "game": 9 } } }), None).is_err(), "vp without its server");
        let vp = SmPlay::of(
            &json!({ "sm": { "prior": "vp", "key": { "seed": 3, "game": 9 },
                             "vpServer": { "address": "h:1", "model": "vpq", "shm": "b", "bytes": 64 } } }),
            None,
        )
        .unwrap()
        .unwrap();
        assert!(vp.vp.as_ref().is_some_and(|(server, properties)| server.model == "vpq" && *properties));
    }

    #[test]
    fn keyed_is_read_only_when_given() {
        assert_eq!(KeyedRng::from_json(&json!({})).unwrap(), None);
        assert_eq!(KeyedRng::from_json(&json!({ "keyed": null })).unwrap(), None);
        assert_eq!(
            KeyedRng::from_json(&json!({ "keyed": { "seed": 5, "game": 9 } })).unwrap(),
            Some(KeyedRng { seed: 5, game: 9 })
        );
        assert!(KeyedRng::from_json(&json!({ "keyed": { "seed": 5 } })).is_err());
    }
}

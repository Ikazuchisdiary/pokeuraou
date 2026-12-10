//! The tree's environment of real positions (`Real`, `smnode::Env`): the nodes' menus, the
//! keys of states and actions, the leaves, the expansions, the turns and their replacements.

use super::*;

/// A node's menus: the root's are the read's own (`Read::root`), a child's its two ranked lists,
/// a replacement node's (information sets, Milestone 3-B) each side's replacement options.
pub(super) enum Menu {
    Root,
    Child { rows: Vec<SideAct>, cols: Vec<SideAct> },
    Replace { rows: Vec<Vec<SlotAction>>, cols: Vec<Vec<SlotAction>> },
}

/// A replacement option's text for the information sets' keys: each slot's switch by species
/// (no party index), pass or move.
pub(super) fn replace_text(option: &[SlotAction]) -> String {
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
pub(super) fn position_key(pos: &Position) -> u64 {
    pos.structural_hash()
}

/// Leaves a batch encodes on one thread below this many (a pool's map costs more than it saves:
/// a map wakes the pool's threads in 10 to 25 us, a leaf encodes in 1.5 to 5 us).
const LEAF_PAR_MIN: usize = 16;

/// Expansions a batch ranks on one thread below this many (a ranking is microseconds; at 3.5 a
/// map the pool's threads gained nothing at 8 threads and lost half at 16).
const RANK_PAR_MIN: usize = 8;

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
pub(super) struct Real<'a, 'r> {
    pub(super) reg: &'a Reg,
    pub(super) encoder: &'a crate::encode::Encoder<'r>,
    pub(super) read: &'a mut Read,
    pub(super) leaf_server: &'a crate::served::Server,
    pub(super) q_server: &'a crate::served::Server,
    pub(super) q_width: usize,
    pub(super) tau: f64,
    pub(super) q_first: bool,
    pub(super) phases: &'a mut Phases,
    pub(super) resolved: &'a mut u64,
    pub(super) pool: Option<&'static crate::par::Pool>,
    pub(super) vp: Option<&'a VpPrior>,
    pub(super) hidden: Option<&'a Hidden>,
    pub(super) reveals: &'a mut u64,
    pub(super) replace_nodes: &'a mut u64,
    pub(super) replace_cache: &'a mut std::collections::HashMap<u64, Vec<(Position, [Vec<Vec<SlotAction>>; 2], Vec<f32>)>>,
    /// The batch's expansion started before its turns (`Env::expand_early`), if any.
    pub(super) early: Option<EarlyVp>,
    /// The VPQ's V of the positions the last `expand` ranked (None where it ranked none).
    pub(super) vp_values: Vec<Option<f64>>,
    pub(super) vp_check: &'a mut VpCheck,
    /// Pipelining (`sm.pipe` 2): the batch's leaves in flight on the second connection.
    pub(super) pipe_leaf: &'a mut Option<LeafFlight>,
    /// Pipelining: the batch's mid-turn pauses (`Env::turns_begin`) or replacements
    /// (`Env::finish_begin`) with the server, read within the same step.
    pub(super) turning: Option<Box<Turning>>,
    pub(super) finishing: Option<Box<Finishing>>,
}

/// Pipelining: a batch's leaves asked on the second connection (`served::begin_pipe`), their
/// answer unread.
pub(super) struct LeafFlight {
    batch: crate::served::PipeBatch,
    stats: crate::served::Stats,
}

impl Drop for Real<'_, '_> {
    /// A batch that stopped between `expand_early` and `expand` (a fault) reads its reply, so
    /// the connection is clean for the next request. A mid-turn or replacement request left
    /// with the server (`Env::turns_begin`, `Env::finish_begin`) whose answer will not be read
    /// has its connection closed instead, so no later request reads that answer.
    fn drop(&mut self) {
        if let (Some(early), Some(vp)) = (self.early.take(), self.vp) {
            let mut stats = early.stats;
            let _ = crate::qmenus::vp_receive(&vp.server, &early.preps, early.pending, &mut stats);
        }
        if let Some(t) = self.turning.take() {
            crate::served::abandon(&t.flight.server);
        }
        if self.finishing.take().is_some_and(|f| f.flying.is_some()) {
            crate::served::abandon(self.leaf_server);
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
            None => crate::qmenus::rank_preps(reg, self.encoder, rules, states, properties),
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
        let ranked: Vec<Option<crate::qmenus::Ranked>> = match pool.filter(|_| preps.len() >= RANK_PAR_MIN) {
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
        let (encoded, rows) = self.encode_leaves(states);
        let mut stats = crate::served::Stats::default();
        let blocks: Vec<&crate::encode::Encoded> = encoded.iter().collect();
        let batch = crate::served::begin(self.leaf_server, &self.encoder.widths, &blocks, &rows, &mut stats)
            .map_err(crate::beliefnode::server_failed)?;
        let values = crate::served::finish(self.leaf_server, batch, &mut stats).map_err(crate::beliefnode::server_failed)?;
        self.leaves_counted(&stats, states.len());
        Ok(values)
    }

    /// A leaf request's wait and counts taken in.
    fn leaves_counted(&mut self, stats: &crate::served::Stats, n: usize) {
        let wait = stats.wait_ns as f64 / 1e3;
        self.phases.leaf_wait += wait;
        self.read.wait_us += wait;
        self.read.leaf_requests += stats.requests;
        self.read.fills += 1;
        self.read.spent += n as u64;
    }

    /// The leaves' encodings (on the pool's threads from `LEAF_PAR_MIN` positions) and each
    /// block's rows.
    fn encode_leaves(&mut self, states: &[&Position]) -> (Vec<crate::encode::Encoded>, Vec<usize>) {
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
        (encoded, rows)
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
            None => crate::qmenus::rank_preps(reg, self.encoder, rules, states, properties),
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
        let ranked: Vec<Option<crate::qmenus::Ranked>> = match pool.filter(|_| preps.len() >= RANK_PAR_MIN) {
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

    /// Lanes: a lane's child shares what its turn did not change with the cell's own position
    /// (a root cell's: its completion's), as `close` shares it.
    fn adopt(&mut self, child: &mut Position, parent: &Position, root_type: Option<usize>) {
        match root_type.and_then(|k| self.read.root.comps.get(k)) {
            Some(comp) => child.share_from(comp),
            None => child.share_from(parent),
        }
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

    /// Pipelining: the leaves sent on the second connection and left with the server; asked and
    /// answered at once on the first where a replacement node is among them (information sets:
    /// its leaf is scored in requests of its own), or the rows do not fit one pipelined request.
    fn leaves_send(&mut self, states: &[&Position]) -> Result<Option<Vec<f64>>, smnode::Fault> {
        if states.is_empty() || self.pipe_leaf.is_some() || states.iter().any(|s| self.replace_node(s)) {
            return self.leaves(states).map(Some);
        }
        let (encoded, rows) = self.encode_leaves(states);
        let mut stats = crate::served::Stats::default();
        let blocks: Vec<&crate::encode::Encoded> = encoded.iter().collect();
        let sent = crate::served::begin_pipe(self.leaf_server, &self.encoder.widths, &blocks, &rows, &mut stats)
            .map_err(crate::beliefnode::server_failed)?;
        match sent {
            Some(batch) => {
                // Counted as sent (`spent` reads the budget before the answer is in).
                self.read.spent += states.len() as u64;
                *self.pipe_leaf = Some(LeafFlight { batch, stats });
                Ok(None)
            }
            None => {
                let batch = crate::served::begin(self.leaf_server, &self.encoder.widths, &blocks, &rows, &mut stats)
                    .map_err(crate::beliefnode::server_failed)?;
                let values = crate::served::finish(self.leaf_server, batch, &mut stats).map_err(crate::beliefnode::server_failed)?;
                self.leaves_counted(&stats, states.len());
                Ok(Some(values))
            }
        }
    }

    fn leaves_receive(&mut self) -> Result<Vec<f64>, smnode::Fault> {
        let LeafFlight { batch, mut stats } = self.pipe_leaf.take().ok_or_else(|| json!({ "fault": "no leaves are in flight" }))?;
        let values = crate::served::finish_pipe(self.leaf_server, batch, &mut stats).map_err(crate::beliefnode::server_failed)?;
        self.leaves_counted(&stats, 0);
        Ok(values)
    }

    /// The server runs a request on the graph captured for its row count's bucket
    /// (`infer_gpu::bucket_of`), and a row's answer is the same on the same graph: a part
    /// answers as the whole where both fall in one bucket and the whole is one request (a leaf
    /// a row; a replacement node's leaf is scored in requests of its own, so never).
    fn leaves_alike(&self, part: &[&Position], whole: usize) -> bool {
        use crate::infer_gpu::{bucket_of, MAX_ROWS};
        !part.is_empty()
            && part.len() <= whole
            && whole <= MAX_ROWS.min(self.leaf_server.batch)
            && bucket_of(part.len()) == bucket_of(whole)
            && !part.iter().any(|s| self.replace_node(s))
    }

    fn leaves_joined(&mut self, extra: u64, dropped: usize) {
        // Each part was one request (`leaves_alike`): the read counts the batch's one.
        self.read.leaf_requests = self.read.leaf_requests.saturating_sub(extra);
        self.read.fills = self.read.fills.saturating_sub(extra);
        self.read.spent = self.read.spent.saturating_sub(dropped as u64);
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
        match self.turns_begin(asks, false)? {
            Some(turns) => Ok(turns),
            None => self.turns_end(),
        }
    }

    /// Pipelining: `turns` with its mid-turn pauses' first request left with the server
    /// (`turns_end` reads it) when `defer` and there is one. Without information sets only: a
    /// replacement node's cell is read in order here.
    fn turns_begin(
        &mut self,
        asks: &[TurnAsk<'_, Position, Menu>],
        defer: bool,
    ) -> Result<Option<Vec<Turn<Position, Box<Held>>>>, smnode::Fault> {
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
        drop(results);
        // What each cell's tail reads of its ask: its depth, its own position (a root cell's: its
        // completion's, a cheap clone) and a replacement node's cell's pair.
        let frames: Vec<Frame> = asks
            .iter()
            .map(|q| Frame {
                depth: q.depth,
                parent: match q.menu {
                    Menu::Root => self.read.root.comps[q.k].clone(),
                    Menu::Child { .. } | Menu::Replace { .. } => q.state.clone(),
                },
                pair: match q.menu {
                    Menu::Replace { rows, cols } => Some([rows[q.a].clone(), cols[q.b].clone()]),
                    Menu::Root | Menu::Child { .. } => None,
                },
            })
            .collect();
        let mut values: Vec<Option<Vec<f64>>> = vec![None; ids];
        if ids > 0 {
            let plans: Vec<&ResumeLevel> =
                cuts.iter().filter_map(|c| if let Cut::Paused(_, _, plan) = c { Some(plan) } else { None }).collect();
            if defer && self.hidden.is_none() {
                if let Some(flight) = self.read.resume_round_begin(self.encoder, &plans, &values)? {
                    drop(plans);
                    self.phases.resume += clock.elapsed().as_secs_f64() * 1e6;
                    self.turning = Some(Box::new(Turning { cuts, frames, values, flight }));
                    return Ok(None);
                }
            } else {
                self.read.score_resume(self.encoder, &plans, &mut values)?;
            }
        }
        self.phases.resume += clock.elapsed().as_secs_f64() * 1e6;
        self.phases.resume_wait += self.read.wait_us - waited;
        self.phases.resume_requests += self.read.leaf_requests - requested;
        self.turns_tail(cuts, frames, values).map(Some)
    }

    fn turns_end(&mut self) -> Result<Vec<Turn<Position, Box<Held>>>, smnode::Fault> {
        let Turning { cuts, frames, mut values, flight } =
            *self.turning.take().ok_or_else(|| json!({ "fault": "no turns are in flight" }))?;
        let (clock, waited, requested) = (Instant::now(), self.read.wait_us, self.read.leaf_requests);
        self.read.resume_round_end(self.encoder, flight, &mut values)?;
        {
            let plans: Vec<&ResumeLevel> =
                cuts.iter().filter_map(|c| if let Cut::Paused(_, _, plan) = c { Some(plan) } else { None }).collect();
            self.read.score_resume(self.encoder, &plans, &mut values)?;
        }
        self.phases.resume += clock.elapsed().as_secs_f64() * 1e6;
        self.phases.resume_wait += self.read.wait_us - waited;
        self.phases.resume_requests += self.read.leaf_requests - requested;
        self.turns_tail(cuts, frames, values)
    }

    /// The batch's cells whose branches owe replacements (`turn_replace`'s loop, batched): each
    /// round every owing branch's replacement node is encoded, all of them scored in one
    /// request (`replacenode::score_jobs`), solved and read to the positions their phases end
    /// in; a newcomer that faints on entering is replaced again in the next round (three times
    /// at most). A refused replacement refuses its cell; a fault stops the read.
    fn finish(&mut self, pending: Vec<Box<Held>>) -> Result<Vec<Branches<Position>>, smnode::Fault> {
        let mut f = self.finish_open(pending);
        self.finish_rounds(&mut f)?;
        self.finish_close(f)
    }

    /// Pipelining: `finish` with its first round's request left with the server (`finish_end`
    /// reads it) when `defer` and there is one (without information sets: their leaves and
    /// expansions ask the first connection too).
    fn finish_begin(&mut self, pending: Vec<Box<Held>>, defer: bool) -> Result<Option<Vec<Branches<Position>>>, smnode::Fault> {
        let mut f = self.finish_open(pending);
        if defer && self.hidden.is_none() {
            if let Some(jobs) = self.finish_jobs(&mut f)? {
                let mut stats = crate::served::Stats::default();
                let refs: Vec<&crate::replacenode::EncodedJob> = jobs.iter().map(|j| &j.4.job).collect();
                let flight = crate::replacenode::score_jobs_begin(self.leaf_server, &self.encoder.widths, &refs, &mut stats)?;
                drop(refs);
                f.flying = Some((jobs, flight, stats));
                self.finishing = Some(Box::new(f));
                return Ok(None);
            }
        }
        self.finish_rounds(&mut f)?;
        self.finish_close(f).map(Some)
    }

    fn finish_end(&mut self) -> Result<Vec<Branches<Position>>, smnode::Fault> {
        let mut f = *self.finishing.take().ok_or_else(|| json!({ "fault": "no replacements are in flight" }))?;
        if let Some((jobs, flight, mut stats)) = f.flying.take() {
            let refs: Vec<&crate::replacenode::EncodedJob> = jobs.iter().map(|j| &j.4.job).collect();
            let values = crate::replacenode::score_jobs_end(self.leaf_server, &self.encoder.widths, &refs, flight, &mut stats)?;
            drop(refs);
            self.replace_counted(&stats);
            self.finish_apply(&mut f, jobs, values)?;
        }
        self.finish_rounds(&mut f)?;
        self.finish_close(f)
    }
}

/// A cell's ask as its turn's tail reads it (`Real::turns_tail`).
pub(super) struct Frame {
    depth: usize,
    /// The cell's own position (a root cell's: its completion's).
    parent: Position,
    /// A replacement node's cell: the pair of replacements it plays.
    pair: Option<[Vec<SlotAction>; 2]>,
}

/// Pipelining: a batch's turns whose mid-turn pauses' first request is with the server
/// (`Env::turns_begin`).
pub(super) struct Turning {
    cuts: Vec<Cut>,
    frames: Vec<Frame>,
    values: Vec<Option<Vec<f64>>>,
    flight: ResumeFlight,
}

/// A replacement round's job: its cell, its branch's weight and position, its depth of
/// replacements, and the node encoded.
type Job = (usize, f64, Position, usize, ReplaceJob);

/// `Env::finish`'s work between its rounds; under pipelining (`Env::finish_begin`), the first
/// round's request with the server.
pub(super) struct Finishing {
    preps: Vec<Prep>,
    depths: Vec<usize>,
    parents: Vec<Position>,
    work: Vec<(usize, f64, Position, usize)>,
    outs: Vec<Vec<(f64, Position)>>,
    failed: Vec<Option<String>>,
    flying: Option<(Vec<Job>, crate::replacenode::JobsFlight, crate::served::Stats)>,
}

impl Real<'_, '_> {
    /// Each cell read on after its pauses' scores (`resume_read`, `turn_cut_tail`), in order.
    fn turns_tail(
        &mut self,
        cuts: Vec<Cut>,
        frames: Vec<Frame>,
        values: Vec<Option<Vec<f64>>>,
    ) -> Result<Vec<Turn<Position, Box<Held>>>, smnode::Fault> {
        let mut out = Vec::with_capacity(cuts.len());
        for (frame, cut) in frames.into_iter().zip(cuts) {
            let Frame { depth, parent, pair } = frame;
            let clock = Instant::now();
            let replace = matches!(cut, Cut::Replace(_));
            let (mut prep, cut) = match cut {
                Cut::Replace(mut prep) => {
                    // A replacement node's cell: the pair's phase, each draw at its weight.
                    let Some(pair) = pair else {
                        return Err(json!({ "fault": "a replacement cell off a replacement node" }));
                    };
                    let got = self.read.phase_branches(self.reg, &parent, pair);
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
            if !replace {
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

    /// `finish`'s work: each cell's kept branches, last first (`turn_replace`'s stack pops them so).
    fn finish_open(&mut self, pending: Vec<Box<Held>>) -> Finishing {
        let n = pending.len();
        let mut preps: Vec<Prep> = Vec::with_capacity(n);
        let mut depths: Vec<usize> = Vec::with_capacity(n);
        let mut parents: Vec<Position> = Vec::with_capacity(n);
        let mut work: Vec<(usize, f64, Position, usize)> = Vec::new();
        for (c, held) in pending.into_iter().enumerate() {
            let Held { prep, branches, depth, parent } = *held;
            work.extend(branches.into_iter().rev().map(|(p, b)| (c, p, b, 0)));
            preps.push(prep);
            depths.push(depth);
            parents.push(parent);
        }
        Finishing {
            preps,
            depths,
            parents,
            work,
            outs: (0..n).map(|_| Vec::new()).collect(),
            failed: vec![None; n],
            flying: None,
        }
    }

    /// The next round's replacement nodes encoded (the branches that owe none kept); None: no
    /// round is left.
    fn finish_jobs(&mut self, f: &mut Finishing) -> Result<Option<Vec<Job>>, smnode::Fault> {
        if f.work.is_empty() {
            return Ok(None);
        }
        let mut jobs: Vec<Job> = Vec::new();
        for (c, p, b, d) in std::mem::take(&mut f.work) {
            if f.failed[c].is_some() {
                continue;
            }
            if b.ended || d >= 3 || !owes(&b) || self.replace_node(&b) {
                f.outs[c].push((p, b));
                continue;
            }
            match self.read.replace_job(self.reg, self.encoder, &b) {
                Ok(job) => jobs.push((c, p, b, d, job)),
                Err(Replacing::Refused(why)) => f.failed[c] = Some(why),
                Err(Replacing::Fault(fault)) => return Err(fault),
            }
        }
        jobs.retain(|j| f.failed[j.0].is_none());
        Ok((!jobs.is_empty()).then_some(jobs))
    }

    /// The rounds left, each scored in one request (`replacenode::score_jobs`) and read on.
    fn finish_rounds(&mut self, f: &mut Finishing) -> Result<(), smnode::Fault> {
        while let Some(jobs) = self.finish_jobs(f)? {
            let mut stats = crate::served::Stats::default();
            let refs: Vec<&crate::replacenode::EncodedJob> = jobs.iter().map(|j| &j.4.job).collect();
            let values = crate::replacenode::score_jobs(self.leaf_server, &self.encoder.widths, &refs, &mut stats)?;
            drop(refs);
            self.replace_counted(&stats);
            self.finish_apply(f, jobs, values)?;
        }
        Ok(())
    }

    /// A replacement round's requests counted.
    fn replace_counted(&mut self, stats: &crate::served::Stats) {
        let wait = stats.wait_ns as f64 / 1e3;
        self.phases.replace_wait += wait;
        self.read.wait_us += wait;
        self.read.leaf_requests += stats.requests;
    }

    /// A round's scored nodes solved and read to the positions their phases end in (the next
    /// round's work).
    fn finish_apply(&mut self, f: &mut Finishing, jobs: Vec<Job>, values: Vec<Vec<f64>>) -> Result<(), smnode::Fault> {
        for ((c, p, b, d, job), values) in jobs.into_iter().zip(values) {
            if f.failed[c].is_some() {
                continue;
            }
            let got = self.read.replace_finish(self.reg, &b, &job, values);
            f.preps[c].notes.append(&mut self.read.side_notes);
            match got {
                Ok((list, cells)) => {
                    f.preps[c].replaced += 1;
                    f.preps[c].replace_cells += cells;
                    f.work.extend(list.into_iter().map(|(w, after)| (c, p * w, after, d + 1)));
                }
                Err(Replacing::Refused(why)) => f.failed[c] = Some(why),
                Err(Replacing::Fault(fault)) => return Err(fault),
            }
        }
        Ok(())
    }

    /// Each cell closed: its replaced branches (sorted by weight), or refused.
    fn finish_close(&mut self, f: Finishing) -> Result<Vec<Branches<Position>>, smnode::Fault> {
        let Finishing { preps, depths, parents, mut outs, mut failed, .. } = f;
        let mut answers = Vec::with_capacity(preps.len());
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

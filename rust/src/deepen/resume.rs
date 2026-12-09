//! A picked cell's turn: its cut, its branches' replacements after a faint (IKA-476) and its
//! mid-turn replacements read on (IKA-477), up to the `Prep` a step adopts.

use super::*;

/// IKA-476: why a branch's replacement node gave no branches: the port refused it (the cell is
/// refused, as a refused turn is), or the server failed (a fault: the read stops).
pub(super) enum Replacing {
    Refused(String),
    Fault(Value),
}

/// A replacement node's job (`Read::replace_job`): each side's options and every pair's phase
/// encoded, waiting for the server's values.
pub(super) struct ReplaceJob {
    pub(super) options: [Vec<Vec<crate::resolve::SlotAction>>; 2],
    pub(super) job: crate::replacenode::EncodedJob,
}

/// Phase C-2: a turn's mid-turn replacements, resumed but not scored yet (`resume_build`): its
/// pauses in the order `Read::resumed` meets them, the first refusal met ending the list.
pub(super) struct ResumeLevel {
    pauses: Vec<ResumePause>,
    /// Refused before any pause (more than four deep).
    refused: Option<String>,
}

enum ResumePause {
    /// The pause offered no option, or the port refused to resume it.
    Refused(String),
    /// Each option's own branches and the pauses inside it; `id` indexes the values its live
    /// positions are scored to. An option whose inner pauses were refused is the last built.
    Built { id: usize, probability: f64, chooser: usize, options: Vec<ResumeOption> },
}

struct ResumeOption {
    notes: Vec<String>,
    branches: Vec<(f64, Position)>,
    inner: Option<ResumeLevel>,
}

/// A pause whose live positions a round scores.
struct ResumeNeed {
    id: usize,
    rows: usize,
    encoded: crate::encode::Encoded,
}

/// A collecting walk's requests and how it encodes them.
struct ResumeCollect<'e, 'r> {
    needs: Vec<ResumeNeed>,
    encoder: &'e crate::encode::Encoder<'r>,
    rules: crate::encode::EncodeRules,
}

enum Walked {
    /// A pause it reached has no values yet.
    Waiting,
    Done(Result<(Vec<(f64, Position)>, u64), String>),
}

/// Phase C-2: `pauses` resumed (`Read::resumed`'s traversal without the server): each pause's
/// options, a pause inside an option built first, until the first refusal. Pause ids are taken
/// from `ids`.
pub(super) fn resume_build(reg: &Reg, pauses: &[crate::resolve::Suspended<'_>], depth: usize, ids: &mut usize) -> ResumeLevel {
    let mut level = ResumeLevel { pauses: Vec::new(), refused: None };
    if depth >= 4 {
        level.refused = Some("more than four mid-turn replacements in one turn".into());
        return level;
    }
    for pause in pauses {
        let shared = crate::resolve::sharing_budget(pause, pauses.len());
        let (chooser, options) = match crate::resolve::commands::alternatives_wanted(reg, shared.as_ref().unwrap_or(pause), None) {
            Ok(Some(got)) => got,
            Ok(None) => {
                level.pauses.push(ResumePause::Refused("a suspended turn offered no replacement".into()));
                return level;
            }
            Err(why) => {
                level.pauses.push(ResumePause::Refused(why));
                return level;
            }
        };
        let mut built = Vec::with_capacity(options.len());
        let mut stopped = false;
        for (_, result) in &options {
            let inner = (!result.suspended.is_empty()).then(|| resume_build(reg, &result.suspended, depth + 1, ids));
            stopped = inner.as_ref().is_some_and(ResumeLevel::stops);
            built.push(ResumeOption {
                notes: result.unmodelled.iter().cloned().collect(),
                branches: result.branches.iter().map(|b| (b.probability, b.position.clone())).collect(),
                inner,
            });
            if stopped {
                break;
            }
        }
        let id = *ids;
        *ids += 1;
        level.pauses.push(ResumePause::Built { id, probability: pause.probability, chooser, options: built });
        if stopped {
            return level;
        }
    }
    level
}

impl ResumeLevel {
    /// Whether a refusal ended it (nothing after it was built).
    fn stops(&self) -> bool {
        if self.refused.is_some() {
            return true;
        }
        match self.pauses.last() {
            Some(ResumePause::Refused(_)) => true,
            Some(ResumePause::Built { options, .. }) => {
                options.last().and_then(|o| o.inner.as_ref()).is_some_and(ResumeLevel::stops)
            }
            None => false,
        }
    }
}

/// Phase C-2: `level` read on `values`, in `Read::resumed`'s order (its notes into `notes`,
/// when given). With `collect`, a settled pause without values is encoded into its requests and
/// the walk goes on to every other pause it can reach (a refusal past a waiting pause waits:
/// the read in order may refuse before it).
fn resume_walk(
    level: &ResumeLevel,
    values: &[Option<Vec<f64>>],
    mut notes: Option<&mut Vec<String>>,
    mut collect: Option<&mut ResumeCollect<'_, '_>>,
) -> Walked {
    let mut waiting = false;
    let stop = |waiting: bool, why: String| if waiting { Walked::Waiting } else { Walked::Done(Err(why)) };
    let mut out = Vec::new();
    let mut scored = 0u64;
    for pause in &level.pauses {
        let (id, probability, chooser, options) = match pause {
            ResumePause::Refused(why) => return stop(waiting, why.clone()),
            ResumePause::Built { id, probability, chooser, options } => (*id, *probability, *chooser, options),
        };
        // Each option's branches, a pause inside it read on first.
        let mut opened: Vec<Vec<(f64, Position)>> = Vec::with_capacity(options.len());
        let mut settled = true;
        for option in options {
            if let Some(n) = notes.as_deref_mut() {
                n.extend(option.notes.iter().cloned());
            }
            let mut list = option.branches.clone();
            if let Some(inner) = &option.inner {
                match resume_walk(inner, values, notes.as_deref_mut(), collect.as_deref_mut()) {
                    Walked::Waiting => settled = false,
                    Walked::Done(Err(why)) => return stop(waiting || !settled, why),
                    Walked::Done(Ok((more, cells))) => {
                        scored += cells;
                        list.extend(more);
                    }
                }
            }
            opened.push(list);
        }
        if !settled {
            waiting = true;
            continue;
        }
        let live: Vec<&Position> = opened.iter().flatten().filter(|b| !b.1.ended).map(|b| &b.1).collect();
        let got: &[f64] = if live.is_empty() {
            &[]
        } else {
            match &values[id] {
                Some(v) => {
                    scored += live.len() as u64;
                    v
                }
                None => {
                    if let Some(c) = collect.as_deref_mut() {
                        let encoded = c.encoder.encode_positions_with(&live, c.rules);
                        c.needs.push(ResumeNeed { id, rows: live.len(), encoded });
                    }
                    waiting = true;
                    continue;
                }
            }
        };
        let mut next = got.iter().copied();
        let mut best: Option<(f64, usize)> = None;
        for (k, list) in opened.iter().enumerate() {
            let total: f64 = list.iter().map(|b| b.0).sum();
            if list.is_empty() || total <= 0.0 {
                // An option's positions are scored in order: skip its values too.
                for _ in list.iter().filter(|b| !b.1.ended) {
                    next.next();
                }
                continue;
            }
            let mut expected = 0.0;
            for (p, position) in list {
                let v = if position.ended {
                    match crate::objective::decided(position) {
                        Some(v) => v,
                        None => return stop(waiting, "a finished branch has no result".into()),
                    }
                } else {
                    match next.next() {
                        Some(v) => v,
                        None => return stop(waiting, "a resumed branch was not scored".into()),
                    }
                };
                expected += p * v;
            }
            let value = expected / total;
            let mine = if chooser == 0 { value } else { -value };
            if best.is_none_or(|(b, _)| mine > b) {
                best = Some((mine, k));
            }
        }
        let Some((_, k)) = best else {
            return stop(waiting, "no option of a mid-turn replacement has a branch".into());
        };
        let list = &opened[k];
        let total: f64 = list.iter().map(|b| b.0).sum();
        out.extend(list.iter().map(|(p, position)| (probability * p / total, position.clone())));
    }
    if waiting {
        return Walked::Waiting;
    }
    match &level.refused {
        Some(why) => Walked::Done(Err(why.clone())),
        None => Walked::Done(Ok((out, scored))),
    }
}

/// Phase C-2: `level` read in order on its scored `values` (every pause it reaches has them),
/// its notes into `notes`: `Read::resumed`'s answer.
pub(super) fn resume_read(
    level: &ResumeLevel,
    values: &[Option<Vec<f64>>],
    notes: &mut Vec<String>,
) -> Result<(Vec<(f64, Position)>, u64), Replacing> {
    match resume_walk(level, values, Some(notes), None) {
        Walked::Done(Ok(got)) => Ok(got),
        Walked::Done(Err(why)) => Err(Replacing::Refused(why)),
        Walked::Waiting => Err(Replacing::Fault(json!({ "fault": "a mid-turn replacement was read before it was scored" }))),
    }
}

impl Read {
    /// A picked cell's turn (`deepen._expand`'s first half): its branches, the likeliest
    /// `branches` of them, or None where the cell is refused before its children.
    pub(super) fn prepare(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, target: Target) -> Prep {
        let (pos, pair, level) = match target {
            Target::Root((k, i, j)) => (self.root.comps[k].clone(), self.root.pair(i, j), 0),
            Target::Node(at, (i, j)) => {
                let node = &self.nodes[at];
                (node.pos.clone(), [node.rows[i].clone(), node.cols[j].clone()], node.level)
            }
        };
        let prep = Prep {
            target,
            level,
            branches: None,
            notes: Vec::new(),
            replace_cells: 0,
            live: 0,
            owed: 0,
            replaced: 0,
            resumed: 0,
            fault: None,
        };
        self.turn_prep(reg, encoder, &pos, &pair, prep)
    }

    /// `prepare`'s turn at `pos` on `pair` (side 0's action, side 1's), into `prep`: the
    /// branches kept, the mid-turn and post-faint replacements read on (IKA-476, IKA-477). M-SM's
    /// cells (`sm/`) resolve their turns here too.
    fn turn_prep(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        pos: &Position,
        pair: &[SideAct; 2],
        prep: Prep,
    ) -> Prep {
        match self.turn_cut(reg, encoder, pos, pair, prep) {
            (prep, None) => prep,
            (prep, Some(branches)) => self.turn_replace(reg, encoder, prep, branches),
        }
    }

    /// `turn_prep`'s first half: the turn resolved, a mid-turn replacement read on, and the
    /// likeliest branches kept; None where the cell stops here (`prep` says why).
    fn turn_cut(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        pos: &Position,
        pair: &[SideAct; 2],
        prep: Prep,
    ) -> (Prep, Option<Vec<(f64, Position)>>) {
        let actions = [slot_actions(&pair[0]), slot_actions(&pair[1])];
        let result = resolve_turn(reg, pos, &actions, self.budget);
        self.turn_cut_after(reg, encoder, result, prep)
    }

    /// `turn_cut` on its turn already resolved. M-SM (`sm/`) runs its two halves itself
    /// (`turn_cut_head`, `turn_cut_tail`), scoring a whole batch's pauses together between them.
    fn turn_cut_after(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        result: Result<crate::resolve::TurnResult<'_>, String>,
        prep: Prep,
    ) -> (Prep, Option<Vec<(f64, Position)>>) {
        match self.turn_cut_head(result, prep) {
            Err(prep) => (prep, None),
            Ok((mut prep, branches, suspended)) => {
                let got = if suspended.is_empty() {
                    None
                } else {
                    let got = self.resumed(reg, encoder, &suspended, 0);
                    prep.notes.append(&mut self.side_notes);
                    Some(got)
                };
                self.turn_cut_tail(prep, branches, got)
            }
        }
    }

    /// `turn_cut_after`'s first half: the turn's own branches and its mid-turn pauses, or the
    /// cell stopped here (`prep` says why).
    #[allow(clippy::type_complexity)]
    pub(super) fn turn_cut_head<'t>(
        &self,
        result: Result<crate::resolve::TurnResult<'t>, String>,
        mut prep: Prep,
    ) -> Result<(Prep, Vec<(f64, Position)>, Vec<crate::resolve::Suspended<'t>>), Prep> {
        let result = match result {
            Ok(result) => result,
            Err(reason) => {
                prep.notes.push(format!("the port refused a deepened cell's turn: {reason}"));
                return Err(prep);
            }
        };
        prep.notes.extend(result.unmodelled.iter().cloned());
        if result.branches.is_empty() && result.suspended.is_empty() {
            return Err(prep);
        }
        // IKA-477: a turn that pauses for a mid-turn replacement (a self-switching move, an Eject
        // Button) is read on as a game is: the side that owes it sends in the option whose rest of
        // the turn the leaf values best for it, as the depth-1 fill folds it (`Best`). Before,
        // such a cell was refused and kept its depth-1 value.
        if !result.suspended.is_empty() && !self.replace {
            return Err(prep);
        }
        let branches: Vec<(f64, Position)> = result.branches.into_iter().map(|b| (b.probability, b.position)).collect();
        Ok((prep, branches, result.suspended))
    }

    /// `turn_cut_after`'s second half: the pauses' branches (`resumed`'s answer, None where the
    /// turn did not pause) added, and the likeliest branches kept.
    pub(super) fn turn_cut_tail(
        &mut self,
        mut prep: Prep,
        mut branches: Vec<(f64, Position)>,
        resumed: Option<Result<(Vec<(f64, Position)>, u64), Replacing>>,
    ) -> (Prep, Option<Vec<(f64, Position)>>) {
        if let Some(got) = resumed {
            match got {
                Ok((list, cells)) => {
                    prep.resumed += 1;
                    prep.replace_cells += cells;
                    branches.extend(list);
                }
                Err(Replacing::Refused(why)) => {
                    prep.notes.push(format!("a deepened cell's mid-turn replacement was refused: {why}"));
                    return (prep, None);
                }
                Err(Replacing::Fault(fault)) => {
                    prep.fault = Some(fault);
                    return (prep, None);
                }
            }
        }
        branches.sort_by(|a, b| b.0.total_cmp(&a.0));
        if branches.len() > self.branches {
            // IKA-477: the likeliest `branches`, and every branch tied with the last of them (a
            // speed tie's two sides weigh the same; keeping one by the resolver's order breaks
            // the mirror), and every finished game (it needs no child, and dropping it moves the
            // cell's value). With `replace` off, the likeliest `branches` alone, as before.
            let last = branches[self.branches - 1].0;
            let tied = |p: f64| (p - last).abs() <= 1e-12 * p.abs().max(last.abs());
            let mut k = 0usize;
            let wide = self.replace;
            branches.retain(|(p, b)| {
                k += 1;
                k <= self.branches || (wide && (tied(*p) || b.ended))
            });
            prep.notes.push(format!("depth-2 kept the {} likeliest branches of a refined cell", self.branches));
        }
        (prep, Some(branches))
    }

    /// `turn_prep`'s second half: the kept branches that owe a replacement read after it
    /// (with `replace`), and the cell's branches closed (`turn_close`).
    fn turn_replace(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        mut prep: Prep,
        mut branches: Vec<(f64, Position)>,
    ) -> Prep {
        // IKA-476: a branch that owes a replacement (a faint at the end of the turn) is read after
        // the replacement, as a game is played: the replacement node solved on the leaf, each
        // pair of replacements a branch at the product of the two strategies' weights. Before,
        // the child played its next turn with the fainted slot empty, and so did every node
        // below it.
        // IKA-477: no second cut after the replacements: a kept branch keeps its whole
        // probability, however its replacement node splits it (a cut there dropped the split
        // faint branches against the unsplit ones). A replacement whose newcomer faints on
        // entering is replaced again, as the game does at its next step (three times at most).
        if self.replace {
            let mut out: Vec<(f64, Position)> = Vec::with_capacity(branches.len());
            let mut work: Vec<(f64, Position, usize)> = branches.into_iter().map(|(p, b)| (p, b, 0)).collect();
            while let Some((p, b, depth)) = work.pop() {
                if b.ended || depth >= 3 || !crate::resolve::commands::replacements_needed(&b).iter().flatten().any(|o| *o) {
                    out.push((p, b));
                    continue;
                }
                let got = self.replaced(reg, encoder, &b);
                prep.notes.append(&mut self.side_notes);
                match got {
                    Ok((list, cells)) => {
                        prep.replaced += 1;
                        prep.replace_cells += cells;
                        work.extend(list.into_iter().map(|(w, after)| (p * w, after, depth + 1)));
                    }
                    Err(Replacing::Refused(why)) => {
                        prep.notes.push(format!("a deepened cell's replacement was refused: {why}"));
                        return prep;
                    }
                    Err(Replacing::Fault(fault)) => {
                        prep.fault = Some(fault);
                        return prep;
                    }
                }
            }
            out.sort_by(|a, b| b.0.total_cmp(&a.0));
            branches = out;
        }
        Self::turn_close(prep, branches)
    }

    /// A cell's branches as its `Prep` keeps them: their total, and the live ones and those
    /// still owing a replacement counted.
    pub(super) fn turn_close(mut prep: Prep, branches: Vec<(f64, Position)>) -> Prep {
        let total: f64 = branches.iter().map(|b| b.0).sum();
        if total <= 0.0 {
            return prep;
        }
        for (_, b) in &branches {
            if b.ended {
                continue;
            }
            prep.live += 1;
            if crate::resolve::commands::replacements_needed(b).iter().flatten().any(|o| *o) {
                prep.owed += 1;
            }
        }
        prep.branches = Some((branches, total));
        prep
    }

    /// IKA-476: the replacement node of `pos` (an open position that owes a replacement) on the
    /// leaf: each side's options (`replacephase::options_of`), every pair's phase scored on the
    /// children's server, the zero-sum game solved, and each pair the equilibrium plays as the
    /// position its phase ends in (a draw the phase opens read at its likeliest), at its weight;
    /// and the node's cells (the caller counts them when it adopts the cell). The port refusing
    /// a phase is a refusal; the server failing is a fault.
    fn replaced(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        pos: &Position,
    ) -> Result<(Vec<(f64, Position)>, u64), Replacing> {
        let server = crate::served::Server::from_json(&self.child_base["server"])
            .map_err(|e| Replacing::Fault(json!({ "fault": e })))?;
        let job = self.replace_job(reg, encoder, pos)?;
        let mut stats = crate::served::Stats::default();
        let values = crate::replacenode::score_jobs(&server, &encoder.widths, &[&job.job], &mut stats)
            .map_err(Replacing::Fault)?
            .pop()
            .ok_or_else(|| Replacing::Fault(json!({ "fault": "the replacement node was not scored" })))?;
        self.wait_us += stats.wait_ns as f64 / 1e3;
        self.leaf_requests += stats.requests;
        self.replace_finish(reg, pos, &job, values)
    }

    /// `replaced`'s first half: each side's options and every pair's phase encoded (M-SM
    /// scores a batch's jobs in one request, `sm/`).
    pub(super) fn replace_job(&mut self, reg: &Reg, encoder: &crate::encode::Encoder, pos: &Position) -> Result<ReplaceJob, Replacing> {
        let needed = crate::resolve::commands::replacements_needed(pos);
        let options = [crate::replacephase::options_of(pos, 0, &needed[0]), crate::replacephase::options_of(pos, 1, &needed[1])];
        let pairs: Vec<[Vec<crate::resolve::SlotAction>; 2]> =
            options[0].iter().flat_map(|a| options[1].iter().map(move |b| [a.clone(), b.clone()])).collect();
        let job = crate::replacenode::encode_job(reg, encoder, pos, &pairs, self.rules)
            .map_err(|v| Replacing::Refused(v.to_string()))?;
        Ok(ReplaceJob { options, job })
    }

    /// `replaced`'s second half on the job's scored `values`: the game solved and each pair it
    /// plays read to the positions its phase ends in, at its weight; and the node's cells.
    pub(super) fn replace_finish(
        &mut self,
        reg: &Reg,
        pos: &Position,
        job: &ReplaceJob,
        values: Vec<f64>,
    ) -> Result<(Vec<(f64, Position)>, u64), Replacing> {
        let refused = Replacing::Refused;
        let options = &job.options;
        let (m, n) = (options[0].len(), options[1].len());
        let mut ended = 0u64;
        let (cells, _) = crate::replacenode::job_matrix(&job.job, values, false, &mut ended, m, n)
            .map_err(|v| refused(v.to_string()))?;
        let eq = solve_zero(&cells, m, n).ok_or_else(|| refused("the replacement node's game was not solved".into()))?;
        let mut out = Vec::new();
        for (a, xa) in eq.x.iter().enumerate() {
            for (b, yb) in eq.ys[0].iter().enumerate() {
                let w = xa * yb;
                if w <= SUPPORT {
                    continue;
                }
                let chosen = [options[0][a].clone(), options[1][b].clone()];
                for (weight, after) in self.phase_branches(reg, pos, chosen).map_err(refused)? {
                    out.push((w * weight, after));
                }
            }
        }
        if out.is_empty() {
            return Err(refused("the replacement node's game has no support".into()));
        }
        Ok((out, (m * n) as u64))
    }

    /// One pair of replacements (`chosen`, each side's) played on `pos`: the positions its phase
    /// ends in, at their weights. IKA-477: every draw the phase opens, at its weight
    /// (`commands::lead_branches`' breadth-first replay), not its likeliest alone. The port
    /// refusing the phase, or a draw of no weight, is an error.
    pub(super) fn phase_branches(
        &mut self,
        reg: &Reg,
        pos: &Position,
        chosen: [Vec<SlotAction>; 2],
    ) -> Result<Vec<(f64, Position)>, String> {
        let mut out = Vec::new();
        let mut pending: std::collections::VecDeque<(Vec<usize>, f64)> = std::collections::VecDeque::new();
        pending.push_back((Vec::new(), 1.0));
        while let Some((presets, weight)) = pending.pop_front() {
            let mut at = 0usize;
            let mut opened: Option<Vec<f64>> = None;
            let (after, notes) = crate::resolve::commands::replacement_phase_drawn(reg, pos, chosen.clone(), |weights| {
                if at < presets.len() {
                    at += 1;
                    return Ok(presets[at - 1]);
                }
                if opened.is_none() {
                    opened = Some(weights.to_vec());
                }
                Ok(0)
            })?;
            self.side_notes.extend(notes);
            match opened {
                None => out.push((weight, after)),
                Some(weights) => {
                    let total: f64 = weights.iter().sum();
                    if total <= 0.0 || presets.len() >= 8 {
                        return Err("a replacement phase's draw has no weight".into());
                    }
                    for (i, x) in weights.iter().enumerate() {
                        if *x > 0.0 {
                            let mut next = presets.clone();
                            next.push(i);
                            pending.push_back((next, weight * x / total));
                        }
                    }
                }
            }
        }
        Ok(out)
    }

    /// IKA-477: the branches of a turn's mid-turn replacements (`pauses`): for each pause, every
    /// option of the side that owes it resumed (`commands::alternatives_wanted`, the pauses
    /// sharing the turn's budget as the fill's fold does), each option's positions scored on the
    /// children's server (a finished game at its result), and the option whose expected value is
    /// best for that side kept, its branches at the pause's probability times theirs; and the
    /// positions scored (the caller counts them when it adopts the cell). A pause inside an
    /// option is read on the same way first, four deep at most (as `commands::flatten` folds it).
    ///
    /// Phase C-2: the pauses are built first (`resume_build`), scored in rounds (`score_resume`:
    /// each round every pause whose options are settled, packed by graph bucket) and read in the
    /// order they were met (`resume_walk`): the same values, notes and refusals as one request a
    /// pause.
    fn resumed(
        &mut self,
        reg: &Reg,
        encoder: &crate::encode::Encoder,
        pauses: &[crate::resolve::Suspended<'_>],
        depth: usize,
    ) -> Result<(Vec<(f64, Position)>, u64), Replacing> {
        let mut ids = 0usize;
        let plan = resume_build(reg, pauses, depth, &mut ids);
        let mut values: Vec<Option<Vec<f64>>> = vec![None; ids];
        self.score_resume(encoder, &[&plan], &mut values).map_err(Replacing::Fault)?;
        let mut notes = Vec::new();
        let got = resume_read(&plan, &values, &mut notes);
        self.side_notes.extend(notes);
        got
    }

    /// Phase C-2: the pauses of `plans` scored on the children's server, round by round until
    /// every pause a walk reaches has its values (`values`, by pause id). A round's pauses are
    /// sent together, consecutive ones in one request while they and their sum share a graph
    /// bucket (`replacenode::packs`; `POKEURAOU_REPLACEMENT_PACK=0`: one request a pause). A
    /// row's value depends only on its inputs within a bucket's graph, so each pause gets the
    /// values its own request gave. A server failure is a fault.
    pub(super) fn score_resume(
        &mut self,
        encoder: &crate::encode::Encoder,
        plans: &[&ResumeLevel],
        values: &mut [Option<Vec<f64>>],
    ) -> Result<(), Value> {
        while let Some(flight) = self.resume_round_begin(encoder, plans, values)? {
            self.resume_round_end(encoder, flight, values)?;
        }
        Ok(())
    }

    /// One round of `score_resume`: the pauses whose options are settled collected and their
    /// first request sent, its answer left with the server (`resume_round_end` reads it). None:
    /// every pause a walk reaches has its values. Nothing else may use the first connection to
    /// the children's server until the answer is read (`ResumeFlight::server`'s
    /// `served::abandon` closes it otherwise).
    pub(super) fn resume_round_begin(
        &mut self,
        encoder: &crate::encode::Encoder,
        plans: &[&ResumeLevel],
        values: &[Option<Vec<f64>>],
    ) -> Result<Option<ResumeFlight>, Value> {
        let mut collect = ResumeCollect { needs: Vec::new(), encoder, rules: self.rules };
        let mut waiting = false;
        for plan in plans {
            if matches!(resume_walk(plan, values, None, Some(&mut collect)), Walked::Waiting) {
                waiting = true;
            }
        }
        let needs = collect.needs;
        if needs.is_empty() {
            if waiting {
                return Err(json!({ "fault": "a mid-turn replacement waits on no request" }));
            }
            return Ok(None);
        }
        let server = crate::served::Server::from_json(&self.child_base["server"]).map_err(|e| json!({ "fault": e }))?;
        let rows: Vec<usize> = needs.iter().map(|n| n.rows).collect();
        let groups = if crate::replacenode::packing().map_err(|e| json!({ "fault": e }))? {
            crate::replacenode::packs(&rows)
        } else {
            (0..rows.len()).map(|j| j..j + 1).collect()
        };
        let mut stats = crate::served::Stats::default();
        let first = {
            let group = groups[0].clone();
            let blocks: Vec<&crate::encode::Encoded> = needs[group.clone()].iter().map(|n| &n.encoded).collect();
            crate::served::begin(&server, &encoder.widths, &blocks, &rows[group], &mut stats).map_err(crate::beliefnode::server_failed)?
        };
        Ok(Some(ResumeFlight { server, needs, groups, first: Some(first), stats }))
    }

    /// The round `resume_round_begin` sent: its first answer read, its other groups asked one
    /// after another, each pause's values put in `values`.
    pub(super) fn resume_round_end(
        &mut self,
        encoder: &crate::encode::Encoder,
        flight: ResumeFlight,
        values: &mut [Option<Vec<f64>>],
    ) -> Result<(), Value> {
        let ResumeFlight { server, needs, groups, mut first, mut stats } = flight;
        for group in groups {
            let batch = match first.take() {
                Some(batch) => batch,
                None => {
                    let blocks: Vec<&crate::encode::Encoded> = needs[group.clone()].iter().map(|n| &n.encoded).collect();
                    let counts: Vec<usize> = needs[group.clone()].iter().map(|n| n.rows).collect();
                    crate::served::begin(&server, &encoder.widths, &blocks, &counts, &mut stats)
                        .map_err(crate::beliefnode::server_failed)?
                }
            };
            let got = crate::served::finish(&server, batch, &mut stats).map_err(crate::beliefnode::server_failed)?;
            let mut at = 0usize;
            for need in &needs[group] {
                values[need.id] = Some(got[at..at + need.rows].to_vec());
                at += need.rows;
            }
        }
        self.wait_us += stats.wait_ns as f64 / 1e3;
        self.leaf_requests += stats.requests;
        Ok(())
    }
}

/// A round of mid-turn pauses sent (`Read::resume_round_begin`), its first request's answer
/// left with the server.
pub(super) struct ResumeFlight {
    /// The children's server the round asks (its first connection carries the request).
    pub(super) server: crate::served::Server,
    needs: Vec<ResumeNeed>,
    groups: Vec<std::ops::Range<usize>>,
    first: Option<crate::served::Batch>,
    stats: crate::served::Stats,
}

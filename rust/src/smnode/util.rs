//! The tree's counts, its seeded generator and its clock.

/// What the tree did (the snapshot's counts).
#[derive(Clone, Default, Debug)]
pub struct Counts {
    pub sims: u64,
    pub batches: u64,
    pub leaf_evals: u64,
    /// RM+ updates of a node of several types run on a crew (`Exp::rm_plus_crew`).
    pub crew_rm: u64,
    pub expansions: u64,
    pub cells_made: u64,
    pub refused_cells: u64,
    pub tt_hits: u64,
    pub depth_sum: u64,
    pub max_depth: usize,
    /// Descents by the depth they stopped at.
    pub depth_hist: Vec<u64>,
    /// Batches that evaluated, expanded and made nothing.
    pub idle_batches: u64,
    /// Descents that stopped with nothing to evaluate (included in `sims`).
    pub still: u64,
    pub leaf_requests: u64,
    pub expand_requests: u64,
    /// `Params::leaf_split`: batches whose leaves were asked in two requests, and those whose
    /// early request was dropped for one of the whole (`leaf_requests` counts one a batch).
    pub leaf_splits: u64,
    pub leaf_resends: u64,
    /// Expansions anchored (`Params::anchor`), their shifts' sum and absolute sum, the
    /// first-play values they moved, and those the clamp held short of the shift (a value
    /// already at 0 or 1 included).
    pub anchored: u64,
    pub anchor_sum: f64,
    pub anchor_abs: f64,
    pub anchor_values: u64,
    pub anchor_clamped: u64,
    /// Cells selected again in the batch resolving them (they wait for the next one).
    pub waits: u64,
    /// Information sets: the set's reading-side actions a member's menu lacks, over the members
    /// expanded (each a refused column or row of the member).
    pub is_unmapped: u64,
    /// Batches whose expansions were started before their turns (`Params::overlap`).
    pub overlapped: u64,
    /// Pipelining: descents that stopped on a node the batch in flight is evaluating or
    /// expanding (included in `still`; 0 with one batch at a time).
    pub pipe_waits: u64,
    /// `Params::skip_done`: chance choices that passed over a finished, decided or dead child
    /// for a live one.
    pub skips: u64,
    /// Adaptive `skip_done`: chance choices at a finished child the gate kept plain (the live
    /// children's weight under `Params::skip_min_live`, or the descents' still rate under
    /// `Params::skip_min_still` outside an endgame).
    pub skip_gated: u64,
    /// In-flight damping (`Params::vloss`): draws whose weights were damped by a descent in flight.
    pub damped: u64,
    /// Lanes (`lanes.rs`): batches sent to a lane, batches landed with nothing to send, and the
    /// microseconds the tree's thread waited for the lanes' answers.
    pub lane_batches: u64,
    pub lane_empty: u64,
    pub lane_wait_us: f64,
}

impl Counts {
    pub fn median_depth(&self) -> usize {
        let total: u64 = self.depth_hist.iter().sum();
        if total == 0 {
            return 0;
        }
        let mut seen = 0;
        for (d, n) in self.depth_hist.iter().enumerate() {
            seen += n;
            if 2 * seen >= total {
                return d;
            }
        }
        0
    }
}

/// splitmix64: a seeded generator, the same on every machine.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// The phases a batch spends its time in (microseconds; `Env` adds its own).
#[derive(Clone, Copy, Default, Debug)]
pub struct Clock {
    /// Descents, turns excluded.
    pub select: f64,
    /// `Env::turns`, `Env::finish` and making the cells.
    pub turns: f64,
    /// `Env::leaves`.
    pub leaves: f64,
    /// `Env::expand`.
    pub expand: f64,
    /// Backups and RM+.
    pub backup: f64,
    /// The part of `backup` that was RM+ at nodes of several types (the root).
    pub backup_types: f64,
}

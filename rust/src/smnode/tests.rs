use super::tree::{exploitability, End, Path, Step, NONE, PENDING};
use super::*;

/// A synthetic game: states are nodes of an explicit tree. Node `s` has `m x n` cells; a
/// cell is a list of branches (weight, Done(v) or another state). Leaves are exact where
/// `leaf_exact`, else a fixed value. First-play values and priors are given.
#[derive(Clone)]
struct Game {
    nodes: Vec<GNode>,
}

#[derive(Clone)]
struct GNode {
    m: usize,
    n: usize,
    cells: Vec<Vec<(f64, Option<usize>, f64)>>,
    /// Type k's cells where the node is a Bayesian game (empty: `cells` for every type).
    by_type: Vec<Vec<Vec<(f64, Option<usize>, f64)>>>,
    leaf: f64,
    prior: [Vec<f64>; 2],
    first: Option<Vec<f32>>,
}

struct GEnv<'a> {
    game: &'a Game,
    leaves: u64,
}

impl Env for GEnv<'_> {
    type State = usize;
    type Menu = ();
    type Pending = ();
    fn key(&mut self, s: &usize) -> u64 {
        *s as u64
    }
    fn same(&self, a: &usize, b: &usize) -> bool {
        a == b
    }
    fn leaves(&mut self, states: &[&usize]) -> Result<Vec<f64>, Fault> {
        self.leaves += states.len() as u64;
        Ok(states.iter().map(|s| self.game.nodes[**s].leaf).collect())
    }
    fn expand(&mut self, states: &[&usize]) -> Result<Vec<Option<Expansion<()>>>, Fault> {
        Ok(states.iter().map(|s| Some(expansion(&self.game.nodes[**s]))).collect())
    }
    fn turns(&mut self, asks: &[TurnAsk<'_, usize, ()>]) -> Result<Vec<Turn<usize, ()>>, Fault> {
        Ok(asks
            .iter()
            .map(|q| {
                let g = &self.game.nodes[*q.state];
                let cells = if g.by_type.is_empty() { &g.cells } else { &g.by_type[q.k] };
                Turn::Ready(Some(
                    cells[q.a * g.n + q.b]
                        .iter()
                        .map(|(w, to, v)| (*w, match to { Some(t) => Next::State(*t), None => Next::Done(*v) }))
                        .collect(),
                ))
            })
            .collect())
    }
    fn finish(&mut self, pending: Vec<()>) -> Result<Vec<Branches<usize>>, Fault> {
        assert!(pending.is_empty());
        Ok(Vec::new())
    }
}

fn expansion(g: &GNode) -> Expansion<()> {
    let (first_dims, first) = match &g.first {
        Some(f) => ([g.m, g.n], f.clone()),
        None => ([0, 0], Vec::new()),
    };
    // The first-play game's value, as the real environment gives the Q's (`smmcts.rs`).
    let value = g.first.as_ref().map(|f| {
        let p: Vec<f64> = f.iter().map(|v| *v as f64).collect();
        lp_value(&p, g.m, g.n).0
    });
    Expansion { menu: (), n: [g.m, g.n], prior: g.prior.clone(), first_dims, first, value }
}

fn uniform(m: usize) -> Vec<f64> {
    vec![1.0 / m as f64; m]
}

/// A one-node game on matrix `p` (every cell a finished game).
fn matrix_game(p: &[f64], m: usize, n: usize, prior: [Vec<f64>; 2], first: Option<Vec<f32>>) -> Game {
    Game {
        nodes: vec![GNode {
            m,
            n,
            cells: p.iter().map(|v| vec![(1.0, None, *v)]).collect(),
            by_type: Vec::new(),
            leaf: 0.5,
            prior,
            first,
        }],
    }
}

/// Runs a tree on `game` from node 0 for `sims` descents; the root expanded at once from
/// its own expansion (root widths are full, so this widens its own way: the root is given
/// k0-wide widths by `widen_root`).
fn run(game: &Game, params: Params, sims: usize) -> Tree<usize, ()> {
    run_with(game, params, sims, vec![1.0], false)
}

/// `run` on a root of `w.len()` types, its rows side 1's where `flip`. The root is not
/// anchored (the real root's first-play values are its depth-1 prices).
fn run_with(game: &Game, params: Params, sims: usize, w: Vec<f64>, flip: bool) -> Tree<usize, ()> {
    let g = &game.nodes[0];
    let mut env = GEnv { game, leaves: 0 };
    let root_exp = || {
        let mut exp = expansion(g);
        exp.value = None;
        if exp.first.is_empty() {
            exp.first_dims = [0, 0];
        } else if w.len() > 1 {
            exp.first = exp.first.repeat(w.len());
        }
        exp
    };
    let mut tree = Tree::new(params.clone(), 0usize, 0, g.leaf, root_exp(), w.clone(), flip);
    // The synthetic root widens as any node does.
    {
        let e = tree.nodes[0].exp.as_mut().unwrap();
        e.widens = true;
        let width = [params.k0.min(g.m), params.k0.min(g.n)];
        if width != e.width {
            // Rebuild at the k0 widths.
            tree.nodes[0].exp = None;
            tree.install(0, root_exp(), w.clone(), flip, width, true);
        }
    }
    tree.table.insert(0, vec![0]);
    let batches = sims.div_ceil(params.batch.max(1));
    for _ in 0..batches {
        tree.batch(&mut env).unwrap();
    }
    tree
}

fn root_eq(tree: &Tree<usize, ()>) -> (Vec<f64>, Vec<f64>) {
    let e = tree.root();
    let mut x = e.avg_x();
    let mut y = e.avg_y(0);
    x.resize(e.n[0], 0.0);
    y.resize(e.n[1], 0.0);
    (x, y)
}

fn lp_value(p: &[f64], m: usize, n: usize) -> (f64, Vec<f64>, Vec<f64>) {
    let s = crate::lp::solve(p, m, n, 1e-9).unwrap();
    (s.value(), s.x.clone(), s.ys[0].clone())
}

fn tv(a: &[f64], b: &[f64]) -> f64 {
    0.5 * a.iter().zip(b).map(|(x, y)| (x - y).abs()).sum::<f64>()
}

fn random_matrix(rng: &mut Rng, m: usize, n: usize) -> Vec<f64> {
    (0..m * n).map(|_| rng.unit()).collect()
}

#[test]
fn random_zero_sum_matrices_converge() {
    let mut rng = Rng::new(7);
    let mut worst: f64 = 0.0;
    for (m, n) in [(3, 3), (4, 6), (8, 8), (12, 10), (16, 16)] {
        for adversarial in [false, true] {
            let p = random_matrix(&mut rng, m, n);
            let (_, xs, ys) = lp_value(&p, m, n);
            // The adversarial prior puts its mass on the actions the equilibrium plays least.
            let prior = |s: &[f64]| -> Vec<f64> {
                if adversarial {
                    let raw: Vec<f64> = s.iter().map(|v| (1.0 - v).powi(4) + 1e-3).collect();
                    let t: f64 = raw.iter().sum();
                    raw.iter().map(|v| v / t).collect()
                } else {
                    uniform(s.len())
                }
            };
            let game = matrix_game(&p, m, n, [prior(&xs), prior(&ys)], None);
            let params = Params { batch: 16, ..Params::default() };
            // Each cell a few hundred visits: an off-support pair is revealed only when both
            // sides explore at once, and a late reveal moves the average (`diag_sixteen`).
            let sims = (600 * m * n).max(20_000);
            let tree = run(&game, params, sims);
            let (x, y) = root_eq(&tree);
            let gap = exploitability(&p, m, n, &x, &y);
            eprintln!("{m}x{n} adversarial={adversarial}: exploitability {gap:.5}");
            worst = worst.max(gap);
            assert!(gap < 0.005, "{m}x{n} adversarial={adversarial}: {gap}");
        }
    }
    eprintln!("worst exploitability {worst:.5}");
}

/// Rock-paper-scissors in [0, 1] (unique NE uniform), and a Protect / target doubles toy
/// (unique fully mixed NE), with a first-play matrix that lies about one action of each side
/// (it looks lost): exploration must find it.
fn mixed_games() -> Vec<(&'static str, Vec<f64>, usize, usize)> {
    let rps = vec![0.5, 0.0, 1.0, 1.0, 0.5, 0.0, 0.0, 1.0, 0.5];
    // Rows: attack A, attack B, protect-and-setup. Columns: protect A, protect B, attack.
    let toy = vec![0.2, 0.9, 0.6, 0.85, 0.25, 0.55, 0.7, 0.65, 0.1];
    vec![("rps", rps, 3, 3), ("protect", toy, 3, 3)]
}

fn mixed_run(p: &[f64], m: usize, n: usize, params: Params) -> f64 {
    // The lie: row 1's cells look like 0 (lost) and column 2's like 1 (lost for the columns).
    let first: Vec<f32> = (0..m * n)
        .map(|c| if c / n == 1 { 0.0 } else if c % n == 2 { 1.0 } else { p[c] as f32 })
        .collect();
    let game = matrix_game(p, m, n, [uniform(m), uniform(n)], Some(first));
    let tree = run(&game, params, 20_000);
    let (x, y) = root_eq(&tree);
    let (_, xs, ys) = lp_value(p, m, n);
    tv(&x, &xs).max(tv(&y, &ys))
}

#[test]
fn a_mixed_equilibrium_stays_mixed() {
    for (name, p, m, n) in mixed_games() {
        let d = mixed_run(&p, m, n, Params::default());
        eprintln!("{name}: TV to the NE {d:.5}");
        assert!(d < 0.02, "{name}: {d}");
    }
}

/// Positive control: with no exploration (g = 0), the lying first-play values are never
/// visited and the average strategy misses the equilibrium.
#[test]
fn without_exploration_the_mixed_test_fails() {
    for (name, p, m, n) in mixed_games() {
        let params = Params { gamma_c: 0.0, gamma_floor: 0.0, gamma_max: 0.0, ..Params::default() };
        let d = mixed_run(&p, m, n, params);
        eprintln!("{name} with g = 0: TV to the NE {d:.5}");
        assert!(d >= 0.02, "{name}: {d}: the control did not fail");
    }
}

/// A depth-2 game: the root's cells lead (with chance) to child matrix games whose values,
/// by backward induction, make the root's game. Each child is a 6 x 2 game: rows 0 and 1 a
/// matching-pennies core around a centre (its value), rows 2 to 5 traps worth 0 that the
/// equilibrium never plays and exploration keeps visiting, so a sample average of the
/// child's played cells sits below its value.
fn depth2() -> (Game, Vec<f64>) {
    let mut rng = Rng::new(11);
    let (m, n) = (3usize, 3usize);
    let mut nodes =
        vec![GNode { m, n, cells: Vec::new(), by_type: Vec::new(), leaf: 0.5, prior: [uniform(m), uniform(n)], first: None }];
    let mut child_values = Vec::new();
    let children = 4;
    for c in 0..children {
        let centre = 0.35 + 0.4 * rng.unit();
        let s = 0.15;
        let mut p = vec![centre + s, centre - s, centre - s, centre + s];
        p.extend(std::iter::repeat_n(0.0, 8));
        let (v, _, _) = lp_value(&p, 6, 2);
        child_values.push(v);
        nodes.push(GNode {
            m: 6,
            n: 2,
            cells: p.iter().map(|v| vec![(1.0, None, *v)]).collect(),
            by_type: Vec::new(),
            leaf: 0.5 + 0.1 * (c as f64 - 1.5),
            prior: [uniform(6), uniform(2)],
            first: None,
        });
    }
    // Root cells: a chance over two children, or a finished game.
    let mut root_matrix = Vec::new();
    for a in 0..m {
        for b in 0..n {
            let c1 = 1 + (a + b) % children;
            let c2 = 1 + (a * 2 + b + 1) % children;
            let w = 0.3 + 0.1 * a as f64;
            let branches = vec![(w, Some(c1), 0.0), (1.0 - w, Some(c2), 0.0)];
            root_matrix.push(w * child_values[c1 - 1] + (1.0 - w) * child_values[c2 - 1]);
            nodes[0].cells.push(branches);
        }
    }
    (Game { nodes }, root_matrix)
}

fn depth2_error(params: Params) -> (f64, f64) {
    let (game, root_matrix) = depth2();
    let tree = run(&game, params, 30_000);
    let (x, y) = root_eq(&tree);
    let (v, _, _) = lp_value(&root_matrix, 3, 3);
    let got = tree.root().avg_value();
    let gap = exploitability(&root_matrix, 3, 3, &x, &y);
    ((got - v).abs(), gap)
}

/// The depth-2 test's tolerance on the root's value error and exploitability.
const DEPTH2_TOL: f64 = 0.002;

#[test]
fn a_depth_two_game_reads_its_backward_induction_value() {
    let (err, gap) = depth2_error(Params::default());
    eprintln!("depth-2: value error {err:.5}, exploitability {gap:.5}");
    assert!(err < DEPTH2_TOL && gap < DEPTH2_TOL, "{err} {gap}");
}

/// Positive control: the sample-average backup reads the children's exploring play, not
/// their equilibrium, and misses the root's value.
#[test]
fn a_sample_average_backup_fails_the_depth_two_game() {
    let params = Params { backup: Backup::Sample, ..Params::default() };
    let (err, gap) = depth2_error(params);
    eprintln!("depth-2, sample backup: value error {err:.5}, exploitability {gap:.5}");
    // It fails the depth-2 test, and by a margin (not by a last bit).
    assert!(err.max(gap) >= 2.0 * DEPTH2_TOL, "the control did not fail: {err} {gap}");
}

/// A mirror: a symmetric game (p[j][i] = 1 - p[i][j]) is worth 0.5 and both sides play the
/// same strategy, through two levels of shared children.
#[test]
fn a_mirror_game_is_worth_a_half_and_plays_alike() {
    let mut rng = Rng::new(3);
    let m = 5;
    let mut p = vec![0.5; m * m];
    for i in 0..m {
        for j in (i + 1)..m {
            let v = rng.unit();
            p[i * m + j] = v;
            p[j * m + i] = 1.0 - v;
        }
    }
    let game = matrix_game(&p, m, m, [uniform(m), uniform(m)], None);
    let tree = run(&game, Params::default(), 30_000);
    let (x, y) = root_eq(&tree);
    let v = tree.root().avg_value();
    eprintln!("mirror: value {v:.5}, TV(x, y) {:.5}", tv(&x, &y));
    assert!((v - 0.5).abs() < 0.005, "{v}");
    assert!(tv(&x, &y) < 0.02, "{x:?} {y:?}");
}

#[test]
fn a_seed_reads_the_same_tree_twice() {
    let (game, _) = depth2();
    let a = run(&game, Params { seed: 9, ..Params::default() }, 3000);
    let b = run(&game, Params { seed: 9, ..Params::default() }, 3000);
    let c = run(&game, Params { seed: 10, ..Params::default() }, 3000);
    let bits = |t: &Tree<usize, ()>| -> Vec<u64> { t.root().avg_x().iter().map(|v| v.to_bits()).collect() };
    assert_eq!(bits(&a), bits(&b));
    assert_eq!(a.counts.sims, b.counts.sims);
    assert_ne!(bits(&a), bits(&c), "another seed should move the bits");
}

#[test]
#[ignore]
fn diag_sixteen() {
    let mut rng = Rng::new(7);
    let mut last = None;
    for (m, n) in [(3, 3), (4, 6), (8, 8), (12, 10), (16, 16)] {
        for adversarial in [false, true] {
            let p = random_matrix(&mut rng, m, n);
            last = Some((p, m, n, adversarial));
        }
    }
    let (p, m, n, _) = last.unwrap();
    let (_, xs, ys) = lp_value(&p, m, n);
    let prior = |s: &[f64]| -> Vec<f64> {
        let raw: Vec<f64> = s.iter().map(|v| (1.0 - v).powi(4) + 1e-3).collect();
        let t: f64 = raw.iter().sum();
        raw.iter().map(|v| v / t).collect()
    };
    eprintln!("xs {xs:?}
ys {ys:?}");
    for sims in [10_000, 40_000, 160_000] {
        let game = matrix_game(&p, m, n, [prior(&xs), prior(&ys)], None);
        let tree = run(&game, Params::default(), sims);
        let (x, y) = root_eq(&tree);
        let e = tree.root();
        let unvisited = e.cells.iter().filter(|c| c.n == 0).count();
        eprintln!("{sims}: gap {:.5} unvisited {unvisited} width {:?} t {}", exploitability(&p, m, n, &x, &y), e.width, e.t);
        let cur = exploitability(&p, m, n, &e.x, &e.y[0]);
        eprintln!("   current-strategy gap {cur:.5}");
    }
}

#[test]
fn widening_starts_at_k0_and_grows_with_visits() {
    let mut rng = Rng::new(5);
    let p = random_matrix(&mut rng, 20, 20);
    let game = matrix_game(&p, 20, 20, [uniform(20), uniform(20)], None);
    let t = run(&game, Params { k0: 4, attempts: 1, ..Params::default() }, 16);
    assert!(t.root().width[0] <= 4 + 5, "{:?}", t.root().width);
    let t = run(&game, Params { k0: 4, ..Params::default() }, 400);
    assert_eq!(t.root().width, [20, 20]);
}


/// The depth-2 game with its root's rows and columns swapped (the root's rows side 1's
/// actions; the children, side 0's, unchanged).
fn transposed(game: &Game) -> Game {
    let mut out = game.clone();
    let g = &game.nodes[0];
    let (m, n) = (g.m, g.n);
    let root = &mut out.nodes[0];
    root.m = n;
    root.n = m;
    root.cells = (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(|(i, j)| g.cells[i * n + j].clone()).collect();
    root.prior = [g.prior[1].clone(), g.prior[0].clone()];
    out
}

/// A flipped root (side 1's rows, `flip`) on the transposed depth-2 game reads side 1's
/// game: its value `1 - v` of the plain read's `v`, its strategies the plain read's swapped.
/// The control: the same game read unflipped is another game, at least 0.02 away.
#[test]
fn a_flipped_root_reads_the_transposed_game_turned_over() {
    let (game, root_matrix) = depth2();
    let (v, xs, ys) = lp_value(&root_matrix, 3, 3);
    let plain = run(&game, Params::default(), 30_000);
    let flipped = run_with(&transposed(&game), Params::default(), 30_000, vec![1.0], true);
    // Side 1's own matrix: rows its actions, values 1 - side 0's.
    let own: Vec<f64> = (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| 1.0 - root_matrix[j * 3 + i]).collect();
    let (vp, (x, y)) = (plain.root().avg_value(), root_eq(&plain));
    let (vf, (xf, yf)) = (flipped.root().avg_value(), root_eq(&flipped));
    let gap = exploitability(&own, 3, 3, &xf, &yf);
    eprintln!("flip: plain {vp:.5}, flipped {vf:.5} (1 - v = {:.5}), gap {gap:.5}, TV {:.4} {:.4}", 1.0 - v, tv(&xf, &y), tv(&yf, &x));
    assert!((vp - v).abs() < DEPTH2_TOL, "{vp} {v}");
    assert!((vf - (1.0 - v)).abs() < DEPTH2_TOL, "{vf} {}", 1.0 - v);
    assert!((flipped.nodes[ROOT as usize].value - vp).abs() < 2.0 * DEPTH2_TOL);
    assert!(gap < DEPTH2_TOL, "{gap}");
    assert!(tv(&xf, &y) < 0.02 && tv(&yf, &x) < 0.02, "{xf:?} {y:?} {yf:?} {x:?}");
    assert!(tv(&xf, &ys) < 0.02 && tv(&yf, &xs) < 0.02);
    let transposed: Vec<f64> = (0..3).flat_map(|i| (0..3).map(move |j| (i, j))).map(|(i, j)| root_matrix[j * 3 + i]).collect();
    let (wrong, _, _) = lp_value(&transposed, 3, 3);
    assert!((wrong - (1.0 - v)).abs() >= 0.02, "the control cannot tell a missing flip: {wrong} {}", 1.0 - v);
}

/// `Backup::Sample`'s sample of a descent that stopped on a resolved cell of a flipped root
/// is the cell's chance value, side 0's: `1 - v` of the cell's own value, not turned over
/// twice (Milestone 1A's review).
#[test]
fn a_flipped_roots_sample_is_side_zeros() {
    let (game, _) = depth2();
    let tree = run_with(&transposed(&game), Params { backup: Backup::Nash, ..Params::default() }, 2_000, vec![1.0], true);
    let e = tree.root();
    let mut seen = 0;
    for a in 0..e.width[0] {
        for b in 0..e.width[1] {
            let c = e.cell(0, a, b);
            if c.chance == 0 || c.chance == PENDING {
                continue;
            }
            let path = Path { steps: vec![Step { node: ROOT, k: 0, a: a as u32, b: b as u32, branch: NONE }], end: End::Made };
            let got = tree.end_value(&path);
            let side0 = tree.chance_value(c.chance);
            assert!((got - side0).abs() < 1e-12, "{got} {side0}");
            // The cell's own value was its chance's at its last backup (the children have
            // moved since): side 1's, near `1 - got`. A second flip would put the sample
            // near `c.v`, 2|c.v - 0.5| away, and `seen` counts the cells where that shows.
            let cv = e.val(0, a, b);
            assert!((got - (1.0 - cv)).abs() < 0.02, "{got} {cv}");
            seen += usize::from((cv - 0.5).abs() > 0.03);
        }
    }
    assert!(seen >= 3, "too few cells away from a half to see a flip: {seen}");
}

/// A root of K = 3 types (a Bayesian game: the column player knows its type) reads the
/// game `lp::solve_bayesian` solves: its value, its row strategy and each type's reply.
#[test]
fn a_bayesian_root_reads_the_bayesian_games_value() {
    let mut rng = Rng::new(21);
    let (kn, m, n) = (3usize, 4usize, 4usize);
    let mats: Vec<Vec<f64>> = (0..kn).map(|_| random_matrix(&mut rng, m, n)).collect();
    let w = vec![0.5, 0.3, 0.2];
    let game = Game {
        nodes: vec![GNode {
            m,
            n,
            cells: Vec::new(),
            by_type: mats.iter().map(|p| p.iter().map(|v| vec![(1.0, None, *v)]).collect()).collect(),
            leaf: 0.5,
            prior: [uniform(m), uniform(n)],
            first: None,
        }],
    };
    let tree = run_with(&game, Params::default(), 40_000, w.clone(), false);
    let listed: Vec<(Vec<f64>, usize, usize)> = mats.iter().map(|p| (p.clone(), m, n)).collect();
    let solved = crate::lp::solve_bayesian(&listed, &w, 1e-9).unwrap();
    let e = tree.root();
    let v = e.avg_value();
    let x = e.avg_x();
    let ys: Vec<Vec<f64>> = (0..kn).map(|k| e.avg_y(k)).collect();
    // The Bayesian game's exploitability: the best row against the replies less the rows'
    // value against each type's best reply.
    let best_row = (0..m)
        .map(|i| (0..kn).map(|k| w[k] * (0..n).map(|j| mats[k][i * n + j] * ys[k][j]).sum::<f64>()).sum::<f64>())
        .fold(f64::NEG_INFINITY, f64::max);
    let best_cols: f64 = (0..kn)
        .map(|k| w[k] * (0..n).map(|j| (0..m).map(|i| x[i] * mats[k][i * n + j]).sum::<f64>()).fold(f64::INFINITY, f64::min))
        .sum();
    let gap = best_row - best_cols;
    let tv_y = (0..kn).map(|k| tv(&ys[k], &solved.ys[k])).fold(0.0, f64::max);
    eprintln!("bayesian: value {v:.5} lp {:.5}, gap {gap:.5}, TV x {:.4}, TV y {tv_y:.4}", solved.value(), tv(&x, &solved.x));
    assert!((v - solved.value()).abs() < 0.003, "{v} {}", solved.value());
    assert!(gap < 0.005, "{gap}");
    assert!(tv(&x, &solved.x) < 0.05, "{x:?} {:?}", solved.x);
    assert!(tv_y < 0.05, "{ys:?} {:?}", solved.ys);
    // Every type was read, each about its weight's share.
    let share: Vec<f64> = e.types.iter().map(|t| *t as f64 / e.types.iter().sum::<u64>() as f64).collect();
    assert!(share.iter().zip(&w).all(|(s, w)| (s - w).abs() < 0.02), "{share:?}");
}

/// The anchor is antisymmetric: the mirror's first-play values (`1 - F'`), leaf and value
/// anchor to the mirror of the anchored values; and it moves the game's value to the leaf
/// where nothing is clamped.
#[test]
fn anchoring_is_antisymmetric() {
    let mut rng = Rng::new(17);
    let (m, n) = (5usize, 4usize);
    for leaf in [0.2, 0.5, 0.83] {
        let q: Vec<f32> = (0..m * n).map(|_| (0.3 + 0.4 * rng.unit()) as f32).collect();
        let p: Vec<f64> = q.iter().map(|v| *v as f64).collect();
        let (v, _, _) = lp_value(&p, m, n);
        let mut f = q.clone();
        let shift = anchored(&mut f, leaf, v);
        let qm: Vec<f32> = (0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(|(i, j)| 1.0 - q[i * n + j]).collect();
        let pm: Vec<f64> = qm.iter().map(|v| *v as f64).collect();
        let (vm, _, _) = lp_value(&pm, n, m);
        assert!((vm - (1.0 - v)).abs() < 1e-6, "{vm} {v}");
        let mut fm = qm.clone();
        let shift_m = anchored(&mut fm, 1.0 - leaf, vm);
        assert!((shift + shift_m).abs() < 1e-6);
        for i in 0..m {
            for j in 0..n {
                assert!((fm[j * m + i] - (1.0 - f[i * n + j])).abs() < 1e-5, "{leaf} {i} {j}");
            }
        }
        let fp: Vec<f64> = f.iter().map(|v| *v as f64).collect();
        if f.iter().all(|v| *v > 0.0 && *v < 1.0) {
            assert!((lp_value(&fp, m, n).0 - leaf).abs() < 1e-5);
        }
    }
}

/// A mirror game (the root symmetric, its cells' children in mirrored pairs whose Q-like
/// first-play values sit away from their leaves) with anchoring on: the anchors moved the
/// children's first-play values, and the root is still worth a half with both sides alike.
#[test]
fn an_anchored_mirror_game_is_worth_a_half_and_plays_alike() {
    let mut rng = Rng::new(29);
    let m = 4usize;
    let cm = 3usize;
    let mut nodes = vec![GNode {
        m,
        n: m,
        cells: Vec::new(),
        by_type: Vec::new(),
        leaf: 0.5,
        prior: [uniform(m), uniform(m)],
        first: None,
    }];
    // A child of matrix p (finished games), leaf `leaf`, first-play values `first`.
    let child = |p: Vec<f64>, first: Vec<f32>, leaf: f64| GNode {
        m: cm,
        n: cm,
        cells: p.iter().map(|v| vec![(1.0, None, *v)]).collect(),
        by_type: Vec::new(),
        leaf,
        prior: [uniform(cm), uniform(cm)],
        first: Some(first),
    };
    let mirror = |p: &[f64]| -> Vec<f64> { (0..cm).flat_map(|i| (0..cm).map(move |j| (i, j))).map(|(i, j)| 1.0 - p[j * cm + i]).collect() };
    let mirror32 = |p: &[f32]| -> Vec<f32> { (0..cm).flat_map(|i| (0..cm).map(move |j| (i, j))).map(|(i, j)| 1.0 - p[j * cm + i]).collect() };
    // The diagonal's child: symmetric, its first-play values symmetric and biased low.
    let mut sym = vec![0.5; cm * cm];
    let mut sym_first = vec![0.5f32; cm * cm];
    for i in 0..cm {
        for j in (i + 1)..cm {
            let v = rng.unit();
            sym[i * cm + j] = v;
            sym[j * cm + i] = 1.0 - v;
            let f = (v * 0.6 + 0.1) as f32;
            sym_first[i * cm + j] = f;
            sym_first[j * cm + i] = 1.0 - f;
        }
    }
    nodes.push(child(sym, sym_first, 0.5));
    let mut root_cells = vec![Vec::new(); m * m];
    for i in 0..m {
        root_cells[i * m + i] = vec![(1.0, Some(1usize), 0.0)];
        for j in (i + 1)..m {
            let p: Vec<f64> = (0..cm * cm).map(|_| rng.unit()).collect();
            // Q-like: the matrix's shape, a level 0.15 off (clamped), and a leaf off the game.
            let first: Vec<f32> = p.iter().map(|v| (v * 0.7 + 0.25).clamp(0.0, 1.0) as f32).collect();
            let leaf = 0.2 + 0.6 * rng.unit();
            let a = nodes.len();
            nodes.push(child(p.clone(), first.clone(), leaf));
            nodes.push(child(mirror(&p), mirror32(&first), 1.0 - leaf));
            // Cell (i, j) leads to a, cell (j, i) to its mirror (with a finished game beside).
            let w = 0.4 + 0.2 * rng.unit();
            let done = rng.unit();
            root_cells[i * m + j] = vec![(w, Some(a), 0.0), (1.0 - w, None, done)];
            root_cells[j * m + i] = vec![(w, Some(a + 1), 0.0), (1.0 - w, None, 1.0 - done)];
        }
    }
    nodes[0].cells = root_cells;
    let game = Game { nodes };
    for anchor in [true, false] {
        let tree = run(&game, Params { anchor, ..Params::default() }, 40_000);
        let (x, y) = root_eq(&tree);
        let v = tree.root().avg_value();
        let c = &tree.counts;
        eprintln!(
            "anchored mirror (anchor {anchor}): value {v:.5}, TV(x, y) {:.5}, anchored {} mean |shift| {:.4}",
            tv(&x, &y),
            c.anchored,
            c.anchor_abs / c.anchored.max(1) as f64
        );
        assert!((v - 0.5).abs() < 0.005, "{v}");
        assert!(tv(&x, &y) < 0.02, "{x:?} {y:?}");
        if anchor {
            assert!(c.anchored >= 13 && c.anchor_abs / c.anchored as f64 > 0.05, "{c:?}");
            // Every child expanded: the mirrored pairs' shifts cancel.
            if c.anchored == 13 {
                assert!(c.anchor_sum.abs() < 1e-4, "{c:?}");
            }
        } else {
            assert_eq!(c.anchored, 0);
        }
    }
}

#[test]
fn shared_children_are_one_node() {
    let (game, _) = depth2();
    let t = run(&game, Params::default(), 2000);
    // The root and its four children, however many cells lead to each.
    assert_eq!(t.nodes.len(), 5);
    assert!(t.counts.tt_hits > 0);
}

// -----------------------------------------------------------------------------------------
// Information sets (Milestone 3-A)
// -----------------------------------------------------------------------------------------

/// A one-sided hidden-type game: a state is (public node, type). Node `s` of type `k` has
/// `dims[k]` actions per side and cells `[k][a * n + b]` (the turn's (a, b): the root's rows
/// the reading side's, below it side 0's), each a list of (weight, next node or None, a
/// finished game's value, side 0's). Below the root, type 1 lists the reading side's actions
/// in the reverse order (its menu index i is action `n - 1 - i`): the sets must match them by
/// key, not by index.
struct IsNode {
    dims: Vec<[usize; 2]>,
    cells: Vec<Vec<Vec<(f64, Option<usize>, f64)>>>,
    leaf: f64,
}

struct IsEnv<'a> {
    nodes: &'a [IsNode],
    own: usize,
}

impl IsEnv<'_> {
    /// Menu index `i` of the reading side at node `s` of type `k`: its action.
    fn action(&self, s: usize, k: usize, i: usize) -> usize {
        let n = self.nodes[s].dims[k][self.own];
        if s != 0 && k == 1 {
            n - 1 - i
        } else {
            i
        }
    }
}

impl Env for IsEnv<'_> {
    type State = (usize, usize);
    /// The node and the type the menu was made for.
    type Menu = (usize, usize);
    type Pending = ();
    fn key(&mut self, s: &(usize, usize)) -> u64 {
        (s.0 * 1024 + s.1) as u64
    }
    fn same(&self, a: &(usize, usize), b: &(usize, usize)) -> bool {
        a == b
    }
    fn leaves(&mut self, states: &[&(usize, usize)]) -> Result<Vec<f64>, Fault> {
        Ok(states.iter().map(|s| self.nodes[s.0].leaf).collect())
    }
    fn expand(&mut self, states: &[&(usize, usize)]) -> Result<Vec<Option<Expansion<(usize, usize)>>>, Fault> {
        Ok(states
            .iter()
            .map(|s| {
                let [m, n] = self.nodes[s.0].dims[s.1];
                Some(Expansion { menu: **s, n: [m, n], prior: [uniform(m), uniform(n)], first_dims: [0, 0], first: Vec::new(), value: None })
            })
            .collect())
    }
    fn turns(&mut self, asks: &[TurnAsk<'_, (usize, usize), (usize, usize)>]) -> Result<Vec<Turn<(usize, usize), ()>>, Fault> {
        Ok(asks
            .iter()
            .map(|q| {
                let s = q.state.0;
                let k = if s == 0 { q.k } else { q.state.1 };
                let (mut a, mut b) = (q.a, q.b);
                if s != 0 {
                    if self.own == 0 {
                        a = self.action(s, k, a);
                    } else {
                        b = self.action(s, k, b);
                    }
                }
                let n = self.nodes[s].dims[k][1];
                Turn::Ready(Some(
                    self.nodes[s].cells[k][a * n + b]
                        .iter()
                        .map(|(w, to, v)| (*w, match to { Some(t) => Next::State((*t, k)), None => Next::Done(*v) }))
                        .collect(),
                ))
            })
            .collect())
    }
    fn finish(&mut self, pending: Vec<()>) -> Result<Vec<Branches<(usize, usize)>>, Fault> {
        assert!(pending.is_empty());
        Ok(Vec::new())
    }
    fn public_key(&mut self, _k: usize, _mark: u64, s: &(usize, usize)) -> u64 {
        s.0 as u64
    }
    fn public_same(&self, a: (&(usize, usize), usize, u64), b: (&(usize, usize), usize, u64)) -> bool {
        a.0 .0 == b.0 .0
    }
    fn action_keys(&self, menu: &(usize, usize), side: usize, n: usize) -> Vec<u64> {
        if side == self.own {
            (0..n).map(|i| self.action(menu.0, menu.1, i) as u64).collect()
        } else {
            (0..n as u64).collect()
        }
    }
}

fn is_run(nodes: &[IsNode], params: Params, sims: usize, w: Vec<f64>, flip: bool) -> Tree<(usize, usize), (usize, usize)> {
    let mut env = IsEnv { nodes, own: flip as usize };
    let [m, n] = nodes[0].dims[0];
    let exp = Expansion { menu: (0, 0), n: [m, n], prior: [uniform(m), uniform(n)], first_dims: [0, 0], first: Vec::new(), value: None };
    let mut tree = Tree::new(params.clone(), (0usize, 0usize), u64::MAX, nodes[0].leaf, exp, w, flip);
    for _ in 0..sims.div_ceil(params.batch.max(1)) {
        tree.batch(&mut env).unwrap();
    }
    tree
}

/// A finished game worth `v` to the reading side, side 0's.
fn done(v: f64, flip: bool) -> Vec<(f64, Option<usize>, f64)> {
    vec![(1.0, None, if flip { 1.0 - v } else { v })]
}

/// A node below the root whose reading side picks among `pay[k]` (its value to the reading
/// side of each of its actions, type k) and whose other side has `opp[k]` actions alike.
fn guess_node(pay: &[Vec<f64>], opp: &[usize], flip: bool) -> IsNode {
    let mut dims = Vec::new();
    let mut cells = Vec::new();
    for (k, row) in pay.iter().enumerate() {
        let (g, o) = (row.len(), opp[k]);
        let d = if flip { [o, g] } else { [g, o] };
        let mut c = vec![Vec::new(); g * o];
        for (i, v) in row.iter().enumerate() {
            for j in 0..o {
                let (a, b) = if flip { (j, i) } else { (i, j) };
                c[a * d[1] + b] = done(*v, flip);
            }
        }
        dims.push(d);
        cells.push(c);
    }
    IsNode { dims, cells, leaf: 0.5 }
}

/// Safe or gamble: the root's reading side takes Safe (worth `SAFE` whatever the type) or
/// Gamble, then must guess the other side's type, hidden from it (1 right, 0 wrong). The
/// Bayesian game is worth SAFE (Gamble is worth a half); a read that sees the type at ply 2
/// (PIMC) reads Gamble as 1. Type 1's other side has two (alike) actions at ply 2 and its
/// reading side's menu in reverse order.
const SAFE: f64 = 0.55;

fn safe_or_gamble(flip: bool) -> Vec<IsNode> {
    let root_cells = |_k: usize| vec![done(SAFE, flip), vec![(1.0, Some(1), 0.0)]];
    let root = IsNode { dims: vec![[2, 1]; 2], cells: vec![root_cells(0), root_cells(1)], leaf: 0.5 };
    let guess = guess_node(&[vec![1.0, 0.0], vec![0.0, 1.0]], &[1, 2], flip);
    vec![root, guess]
}

fn is_params(info_set: bool) -> Params {
    Params { info_set, ..Params::default() }
}

/// Test A: with information sets the read converges to the Bayesian game's value (Safe,
/// 0.55) and plays Safe, on either seat; both types share the ply-2 node, the other side's
/// two menus side by side. Test B (the positive control): the same game read without them
/// (PIMC) peeks at the type at ply 2, reads Gamble as 1 and plays it.
#[test]
fn information_sets_read_safe_or_gamble_and_pimc_is_fooled() {
    for flip in [false, true] {
        let game = safe_or_gamble(flip);
        let is = is_run(&game, is_params(true), 6000, vec![0.5, 0.5], flip);
        let v = is.root().avg_value();
        let x = is.root().avg_x();
        let st = is.is_stats();
        eprintln!("safe/gamble flip={flip}: IS value {v:.5} (exact {SAFE}), Safe {:.4}, sets {} members {} shared {}", x[0], st.sets, st.members, st.shared);
        assert!(is.is_on);
        assert!((v - SAFE).abs() < 0.01, "flip={flip}: {v}");
        assert!(x[0] > 0.95, "flip={flip}: {x:?}");
        assert_eq!((st.sets, st.members, st.shared, st.shared_expanded), (1, 2, 1, 1), "{st:?}");
        // The set's posterior is the prior's half and half.
        let post = is.sets[0].posterior();
        assert!((post[0] - 0.5).abs() < 1e-9, "{post:?}");
        let pimc = is_run(&game, is_params(false), 6000, vec![0.5, 0.5], flip);
        let vp = pimc.root().avg_value();
        let xp = pimc.root().avg_x();
        eprintln!("safe/gamble flip={flip}: PIMC value {vp:.5}, Gamble {:.4}", xp[1]);
        assert!(!pimc.is_on && pimc.sets.is_empty());
        assert!((vp - SAFE).abs() > 0.30, "flip={flip}: the control was not fooled: {vp}");
        assert!(xp[1] > 0.95, "flip={flip}: {xp:?}");
    }
}

/// The signaling game's ply-2 payoffs to the reading side: `PAY[k][o][g]`, type k, the other
/// side's root action o (L, R), the reading side's guess g.
const PAY: [[[f64; 2]; 2]; 2] = [[[0.9, 0.3], [1.0, 0.4]], [[0.2, 0.7], [0.1, 0.6]]];

/// A signaling game: at the root the other side (it knows its type) plays L or R; at ply 2 the
/// reading side sees which and guesses. Type 1 always plays R; type 0 mixes (5/6 on R in
/// equilibrium), so after R the posterior on type 0 is 5/11, not the prior's half, and the
/// reading side guesses type 0 with probability 5/6 after R.
fn signaling(flip: bool) -> Vec<IsNode> {
    let root_cells = |_k: usize| vec![vec![(1.0, Some(1), 0.0)], vec![(1.0, Some(2), 0.0)]];
    let root = IsNode { dims: vec![[1, 2]; 2], cells: vec![root_cells(0), root_cells(1)], leaf: 0.5 };
    let after = |o: usize| guess_node(&[PAY[0][o].to_vec(), PAY[1][o].to_vec()], &[1, 1], flip);
    vec![root, after(0), after(1)]
}

/// The signaling game's value by its normal form (`lp::solve_bayesian`): the reading side's
/// pure strategies are a guess after L and one after R; type k's are L and R.
fn signaling_lp() -> f64 {
    let mats: Vec<(Vec<f64>, usize, usize)> = (0..2)
        .map(|k| {
            let mut p = Vec::new();
            for gl in 0..2 {
                for gr in 0..2 {
                    p.push(PAY[k][0][gl]);
                    p.push(PAY[k][1][gr]);
                }
            }
            (p, 4, 2)
        })
        .collect();
    crate::lp::solve_bayesian(&mats, &[0.5, 0.5], 1e-9).unwrap().value()
}

/// The posterior moves with the other side's play: using CFR current-iteration counterfactual
/// reach, the read matches the normal form's value (0.5417) within 0.003, the reading side's
/// equilibrium guess after R (5/6 on type 0) within 0.03, and the Bayes posterior after R
/// (5/11 on type 0) within 0.03 on either seat. The control: PIMC reads 0.75.
#[test]
fn information_sets_follow_a_signaling_games_posterior() {
    let exact = signaling_lp();
    assert!((exact - (0.5 * 0.9 + 0.5 * (0.1 * 5.0 / 6.0 + 0.6 / 6.0))).abs() < 1e-6, "{exact}");
    for flip in [false, true] {
        let game = signaling(flip);
        let mut is = is_run(&game, is_params(true), 40_000, vec![0.5, 0.5], flip);
        let v = is.root().avg_value();
        // The set after R: the node (2, k)'s, its reach read at the root's last strategies.
        let after_r = is.nodes.iter().find(|n| n.state.0 == 2).map(|n| n.set).unwrap();
        is.refresh_reach(after_r);
        let set = &is.sets[after_r as usize];
        let post: Vec<f64> = {
            let p = set.posterior();
            // In type order (the members joined in the order the descents met them).
            let mut by_type = vec![0.0; 2];
            for (i, m) in set.members.iter().enumerate() {
                by_type[is.nodes[*m as usize].ty as usize] = p[i];
            }
            by_type
        };
        let g0 = set.avg_x();
        let root = is.root();
        let avg_reach: Vec<f64> = (0..2).map(|k| root.w[k] * root.avg_y(k)[1].max(REACH_FLOOR)).collect();
        let bayes = avg_reach[0] / (avg_reach[0] + avg_reach[1]);
        eprintln!(
            "signaling flip={flip}: IS value {v:.5} (exact {exact:.5}), bayes p(type 0 | R) {bayes:.4} (5/11 = {:.4}), cur post {:.4}, guess after R {g0:?} (5/6 = {:.4})",
            5.0 / 11.0,
            post[0],
            5.0 / 6.0
        );
        assert!((v - exact).abs() < 0.003, "flip={flip}: {v} {exact}");
        assert!((g0[0] - 5.0 / 6.0).abs() < 0.03, "flip={flip}: guess after R {g0:?}");
        assert!((bayes - 5.0 / 11.0).abs() < 0.03, "flip={flip}: bayes {bayes:.4}");
        let pimc = is_run(&game, is_params(false), 40_000, vec![0.5, 0.5], flip);
        let vp = pimc.root().avg_value();
        eprintln!("signaling flip={flip}: PIMC value {vp:.5}");
        assert!((vp - 0.75).abs() < 0.01 && (vp - exact).abs() > 0.15, "flip={flip}: {vp}");
    }
}

/// The root's menus change under a read (`remap_root`: the swap oracle): a kept cell's
/// chance hangs at its new place, so its children's reach is read from the right action, and
/// a dropped cell's carries none. The read goes on after both.
#[test]
fn a_remapped_root_keeps_its_childrens_reach() {
    let game = signaling(false);
    let mut env = IsEnv { nodes: &game, own: 0 };
    let [m, n] = game[0].dims[0];
    let exp = Expansion { menu: (0, 0), n: [m, n], prior: [uniform(m), uniform(n)], first_dims: [0, 0], first: Vec::new(), value: None };
    let mut tree = Tree::new(is_params(true), (0usize, 0usize), u64::MAX, 0.5, exp, vec![0.5, 0.5], false);
    for _ in 0..200 {
        tree.batch(&mut env).unwrap();
    }
    let set_of = |t: &Tree<(usize, usize), (usize, usize)>, s: usize| t.nodes.iter().find(|n| n.state.0 == s).map(|n| n.set).unwrap();
    let (after_l, after_r) = (set_of(&tree, 1), set_of(&tree, 2));
    let reach = |t: &mut Tree<(usize, usize), (usize, usize)>, sid: u32| {
        t.refresh_reach(sid);
        let set = &t.sets[sid as usize];
        let mut by_type = vec![0.0; 2];
        for (i, m) in set.members.iter().enumerate() {
            by_type[t.nodes[*m as usize].ty as usize] = set.reach[i];
        }
        by_type
    };
    // Each type's reach of the set after column `col`: its weight times its (floored) current
    // probability of the column (the branch's weight is 1).
    let expect = |t: &Tree<(usize, usize), (usize, usize)>, col: usize| -> Vec<f64> {
        (0..2).map(|k| t.root().w[k] * t.root().y[k][col].max(REACH_FLOOR)).collect()
    };
    assert_eq!(reach(&mut tree, after_l), expect(&tree, 0));
    assert_eq!(reach(&mut tree, after_r), expect(&tree, 1));
    // Swap the columns (L and R): the cells and their chances move with them, so L's set is
    // now read from column 1. The control: column 0's probability is another number.
    tree.remap_root(&[Some(0)], &[Some(1), Some(0)], vec![0.5; 4]);
    for _ in 0..20 {
        tree.batch(&mut env).unwrap();
    }
    assert_eq!(reach(&mut tree, after_l), expect(&tree, 1));
    assert_eq!(reach(&mut tree, after_r), expect(&tree, 0));
    assert_ne!(expect(&tree, 0), expect(&tree, 1));
    // Drop L (column 1 now; R, column 0, kept): the set after L is reached by nothing.
    tree.remap_root(&[Some(0)], &[Some(0)], vec![0.5; 2]);
    assert_eq!(reach(&mut tree, after_l), vec![0.0, 0.0]);
    assert_eq!(reach(&mut tree, after_r), expect(&tree, 0));
    for _ in 0..50 {
        tree.batch(&mut env).unwrap();
    }
    assert!(tree.root().avg_value().is_finite());
}

/// Milestone 3-B: a replacement the reading side chooses (two options) after a turn, then a
/// guess of the other side's type. Read as a node of the tree, the reading side's choice is one
/// strategy over both types (one set, both types its members) and none of its probability
/// enters the reach: after either option the posterior is the prior's half and half, and the
/// value a half (the choice tells nothing). The control folds each type's full-information
/// choice into the turn's branches, as the replacement nodes did before (type k "replaces"
/// with option k): the guess's sets then hold one type each and the read reads 1.
#[test]
fn a_replacement_the_reading_side_chooses_is_one_strategy_and_no_reach() {
    for flip in [false, true] {
        let d = |own: usize, other: usize| if flip { [other, own] } else { [own, other] };
        // Node 1: the replacement (the reading side's two options, the other side's one).
        let choose: Vec<Vec<(f64, Option<usize>, f64)>> = (0..2).map(|r| vec![(1.0, Some(2 + r), 0.0)]).collect();
        let replace = IsNode { dims: vec![d(2, 1); 2], cells: vec![choose.clone(), choose], leaf: 0.5 };
        let guess = || guess_node(&[vec![1.0, 0.0], vec![0.0, 1.0]], &[1, 1], flip);
        let node_root = IsNode { dims: vec![[1, 1]; 2], cells: vec![vec![vec![(1.0, Some(1), 0.0)]]; 2], leaf: 0.5 };
        let game = vec![node_root, replace, guess(), guess()];
        let tree = is_run(&game, is_params(true), 6000, vec![0.5, 0.5], flip);
        let v = tree.root().avg_value();
        let set_of = |s: usize| tree.nodes.iter().find(|n| n.state.0 == s).map(|n| n.set).unwrap();
        let rs = &tree.sets[set_of(1) as usize];
        assert_eq!(rs.members.len(), 2, "flip={flip}: the replacement is one set over both types");
        for after in [2, 3] {
            let set = &tree.sets[set_of(after) as usize];
            let post = set.posterior();
            eprintln!("replacement flip={flip}: after option {}: members {} posterior {post:?}", after - 2, set.members.len());
            assert_eq!(set.members.len(), 2, "flip={flip}");
            assert!(post.iter().all(|p| (p - 0.5).abs() < 1e-9), "flip={flip}: {post:?}");
        }
        eprintln!("replacement flip={flip}: IS value {v:.5}, the replacement's strategy {:?}", rs.avg_x());
        assert!((v - 0.5).abs() < 0.01, "flip={flip}: {v}");
        // The control: each type's choice folded into the turn (type k to option k).
        let mut folded = game.iter().map(|n| IsNode { dims: n.dims.clone(), cells: n.cells.clone(), leaf: n.leaf }).collect::<Vec<_>>();
        folded[0].cells = (0..2).map(|k| vec![vec![(1.0, Some(2 + k), 0.0)]]).collect();
        let control = is_run(&folded, is_params(true), 6000, vec![0.5, 0.5], flip);
        let vc = control.root().avg_value();
        let cs = &control.sets[control.nodes.iter().find(|n| n.state.0 == 2).map(|n| n.set).unwrap() as usize];
        eprintln!("replacement flip={flip}: folded control value {vc:.5}, members after option 0 {}", cs.members.len());
        assert!((vc - 1.0).abs() < 0.01 && cs.members.len() == 1, "flip={flip}: the control was not fooled: {vc}");
    }
}

/// Milestone 3-B's unified menu: an environment whose reading-side menus are each type's own
/// top two of three actions (type 0's 0 and 1, type 1's 2 and 1) leaves a set's later member
/// without one of the set's actions (a refused cell, `is_unmapped`); given the set's first
/// member's menu (`Env::expand_in`), it has every one. The control is the same read with the
/// given menu ignored.
#[test]
fn a_sets_later_member_takes_its_first_members_menu() {
    struct MenuEnv {
        honour: bool,
    }
    impl Env for MenuEnv {
        type State = (usize, usize);
        /// The node, and the reading side's actions in menu order.
        type Menu = (usize, Vec<usize>);
        type Pending = ();
        fn key(&mut self, s: &(usize, usize)) -> u64 {
            (s.0 * 1024 + s.1) as u64
        }
        fn same(&self, a: &(usize, usize), b: &(usize, usize)) -> bool {
            a == b
        }
        fn leaves(&mut self, states: &[&(usize, usize)]) -> Result<Vec<f64>, Fault> {
            Ok(states.iter().map(|_| 0.5).collect())
        }
        fn expand(&mut self, states: &[&(usize, usize)]) -> Result<Vec<Option<Expansion<(usize, Vec<usize>)>>>, Fault> {
            self.expand_in(states, &vec![None; states.len()])
        }
        fn expand_in(
            &mut self,
            states: &[&(usize, usize)],
            own: &[Option<&(usize, Vec<usize>)>],
        ) -> Result<Vec<Option<Expansion<(usize, Vec<usize>)>>>, Fault> {
            Ok(states
                .iter()
                .zip(own)
                .map(|(s, given)| {
                    let list = match given {
                        Some((_, l)) if self.honour => l.clone(),
                        _ if s.0 == 0 => vec![0],
                        _ => if s.1 == 0 { vec![0, 1] } else { vec![2, 1] },
                    };
                    let n = [list.len(), 1];
                    Some(Expansion { menu: (s.0, list), n, prior: [uniform(n[0]), uniform(1)], first_dims: [0, 0], first: Vec::new(), value: None })
                })
                .collect())
        }
        fn turns(&mut self, asks: &[TurnAsk<'_, (usize, usize), (usize, Vec<usize>)>]) -> Result<Vec<Turn<(usize, usize), ()>>, Fault> {
            Ok(asks
                .iter()
                .map(|q| {
                    let (s, k) = (q.state.0, if q.state.0 == 0 { q.k } else { q.state.1 });
                    if s == 0 {
                        Turn::Ready(Some(vec![(1.0, Next::State((1, k)))]))
                    } else {
                        let action = q.menu.1[q.a];
                        Turn::Ready(Some(vec![(1.0, Next::Done(if action == 2 * k { 1.0 } else { 0.3 }))]))
                    }
                })
                .collect())
        }
        fn finish(&mut self, pending: Vec<()>) -> Result<Vec<Branches<(usize, usize)>>, Fault> {
            assert!(pending.is_empty());
            Ok(Vec::new())
        }
        fn public_key(&mut self, _k: usize, _mark: u64, s: &(usize, usize)) -> u64 {
            s.0 as u64
        }
        fn public_same(&self, a: (&(usize, usize), usize, u64), b: (&(usize, usize), usize, u64)) -> bool {
            a.0 .0 == b.0 .0
        }
        fn action_keys(&self, menu: &(usize, Vec<usize>), side: usize, n: usize) -> Vec<u64> {
            if side == 0 {
                menu.1.iter().take(n).map(|a| *a as u64).collect()
            } else {
                (0..n as u64).collect()
            }
        }
    }
    let read = |honour: bool| {
        let mut env = MenuEnv { honour };
        let exp = Expansion { menu: (0, vec![0]), n: [1, 1], prior: [uniform(1), uniform(1)], first_dims: [0, 0], first: Vec::new(), value: None };
        // One descent a batch: a set's first member is expanded before its second.
        let params = Params { batch: 1, attempts: 1, ..is_params(true) };
        let mut tree = Tree::new(params, (0usize, 0usize), u64::MAX, 0.5, exp, vec![0.5, 0.5], false);
        for _ in 0..400 {
            tree.batch(&mut env).unwrap();
        }
        tree
    };
    let given = read(true);
    let control = read(false);
    let members = |t: &Tree<(usize, usize), (usize, Vec<usize>)>| {
        let set = t.nodes.iter().find(|n| n.state.0 == 1).map(|n| n.set).unwrap();
        t.sets[set as usize].members.iter().filter(|m| t.nodes[**m as usize].exp.is_some()).count()
    };
    eprintln!("unified menu: unmapped {} (control {}), expanded members {} / {}", given.counts.is_unmapped, control.counts.is_unmapped, members(&given), members(&control));
    assert_eq!((members(&given), members(&control)), (2, 2));
    assert_eq!(given.counts.is_unmapped, 0);
    assert!(control.counts.is_unmapped >= 1, "the control lacked nothing");
    assert_eq!(given.counts.refused_cells, 0);
}

/// Milestone 3-B's aligned root: one public cell drawn for several types. The other side
/// picks one of six columns, each leading every type to one public node; with `is_align` 4
/// the sets' minority types (all but each set's most visited) are visited more than twice as
/// often as drawn one type at a time (the control, `is_align` 1), and the read still reads
/// the game's value.
#[test]
fn an_aligned_root_resolves_one_cell_for_several_types() {
    let cols = 6usize;
    let root_cells: Vec<Vec<(f64, Option<usize>, f64)>> = (0..cols).map(|j| vec![(1.0, Some(1 + j), 0.0)]).collect();
    let mut game = vec![IsNode { dims: vec![[1, cols]; 3], cells: vec![root_cells; 3], leaf: 0.5 }];
    for j in 0..cols {
        // A guess of the type, worth a little more after the later columns.
        let bonus = 0.02 * j as f64;
        let pay: Vec<Vec<f64>> = (0..3).map(|k| (0..3).map(|g| if g == k { 0.6 + bonus } else { 0.1 }).collect()).collect();
        game.push(guess_node(&pay, &[1, 1, 1], false));
    }
    let shared = |align: usize| {
        let tree = is_run(&game, Params { is_align: align, ..is_params(true) }, 96, vec![0.5, 0.3, 0.2], false);
        let root = tree.root();
        let multi = (0..cols).filter(|&j| (0..3).filter(|&k| root.cell(k, 0, j).chance > 0).count() >= 2).count();
        let st = tree.is_stats();
        (multi, st.shared_expanded, st.minority_visits)
    };
    let (on, off) = (shared(4), shared(1));
    eprintln!("aligned root: columns two types resolved, sets two members expanded, minority visits: align 4 {on:?}, align 1 {off:?}");
    assert!(on.0 >= off.0 && on.2 > off.2, "{on:?} {off:?}");
    let tree = is_run(&game, is_params(true), 20_000, vec![0.5, 0.3, 0.2], false);
    // Every type takes column 0 (the others are worth more to the reading side), which tells
    // nothing: the reading side guesses type 0, 0.5 * 0.6 + 0.5 * 0.1.
    let v = tree.root().avg_value();
    eprintln!("aligned root: value {v:.5} (exact 0.35)");
    assert!((v - 0.35).abs() < 0.015, "{v}");
}

/// With one type (an open position) the information-set read is the read without it, to the
/// bit: no set is made.
#[test]
fn one_type_reads_the_same_tree_with_information_sets_on() {
    let (game, _) = depth2();
    for flip in [false, true] {
        let g = if flip { transposed(&game) } else { game.clone() };
        let off = run_with(&g, is_params(false), 5000, vec![1.0], flip);
        let on = run_with(&g, is_params(true), 5000, vec![1.0], flip);
        assert!(!on.is_on && on.sets.is_empty());
        let bits = |t: &Tree<usize, ()>| -> Vec<u64> {
            let e = t.root();
            let mut out: Vec<u64> = e.avg_x().iter().chain(e.avg_y(0).iter()).map(|v| v.to_bits()).collect();
            out.push(e.avg_value().to_bits());
            out.extend(t.nodes.iter().map(|n| n.value.to_bits()));
            out
        };
        assert_eq!(bits(&off), bits(&on), "flip={flip}");
        assert_eq!((off.counts.sims, off.counts.cells_made, off.nodes.len()), (on.counts.sims, on.counts.cells_made, on.nodes.len()));
    }
}

/// Phase C-1: a Bayesian root whose types have menus of their own (`mask_root_columns`) reads
/// the ragged game's value: each type's strategy on its own columns only, the LP's value and
/// replies. The cells off a type's menu hold the column player's best (0); the control, the
/// same tree unmasked, reads them and is fooled.
#[test]
fn a_bayesian_root_of_per_type_menus_reads_its_ragged_game() {
    let mut rng = Rng::new(33);
    let (kn, m, n) = (2usize, 3usize, 4usize);
    let avail = vec![vec![true, true, true, false], vec![false, true, true, true]];
    let mut mats: Vec<Vec<f64>> = (0..kn).map(|_| random_matrix(&mut rng, m, n)).map(|p| p.iter().map(|v| 0.3 + 0.7 * v).collect()).collect();
    for (k, p) in mats.iter_mut().enumerate() {
        for i in 0..m {
            for j in 0..n {
                if !avail[k][j] {
                    p[i * n + j] = 0.0;
                }
            }
        }
    }
    let w = vec![0.6, 0.4];
    let game = Game {
        nodes: vec![GNode {
            m,
            n,
            cells: Vec::new(),
            by_type: mats.iter().map(|p| p.iter().map(|v| vec![(1.0, None, *v)]).collect()).collect(),
            leaf: 0.5,
            prior: [uniform(m), uniform(n)],
            first: None,
        }],
    };
    let read = |masked: bool| {
        let params = Params { k0: n, ..Params::default() };
        let mut exp = expansion(&game.nodes[0]);
        exp.value = None;
        let mut tree = Tree::new(params.clone(), 0usize, 0, 0.5, exp, w.clone(), false);
        tree.table.insert(0, vec![0]);
        if masked {
            tree.mask_root_columns(avail.clone());
        }
        let mut env = GEnv { game: &game, leaves: 0 };
        for _ in 0..40_000usize.div_ceil(params.batch) {
            tree.batch(&mut env).unwrap();
        }
        tree
    };
    let ragged: Vec<(Vec<f64>, usize, usize)> = (0..kn)
        .map(|k| {
            let cols: Vec<usize> = (0..n).filter(|&j| avail[k][j]).collect();
            let p = &mats[k];
            ((0..m).flat_map(|i| cols.iter().map(move |&j| p[i * n + j])).collect(), m, cols.len())
        })
        .collect();
    let solved = crate::lp::solve_bayesian(&ragged, &w, 1e-9).unwrap();
    let tree = read(true);
    let e = tree.root();
    let ys: Vec<Vec<f64>> = (0..kn).map(|k| e.avg_y(k)).collect();
    for k in 0..kn {
        for j in 0..n {
            if !avail[k][j] {
                assert_eq!(ys[k][j], 0.0, "type {k} plays column {j} off its menu");
            }
        }
    }
    let v = e.avg_value();
    eprintln!("ragged: value {v:.5} lp {:.5}, TV x {:.4}", solved.value(), tv(&e.avg_x(), &solved.x));
    assert!((v - solved.value()).abs() < 0.004, "{v} {}", solved.value());
    assert!(tv(&e.avg_x(), &solved.x) < 0.06, "{:?} {:?}", e.avg_x(), solved.x);
    // No masked cell was ever resolved.
    for k in 0..kn {
        for i in 0..m {
            for j in 0..n {
                if !avail[k][j] {
                    assert_eq!(e.cell(k, i, j).chance, 0);
                }
            }
        }
    }
    // The control: unmasked, the replies take the 0 cells and the value falls below the LP's.
    let open = read(false);
    assert!(open.root().avg_value() < solved.value() - 0.05, "{} {}", open.root().avg_value(), solved.value());
}

// -----------------------------------------------------------------------------------------
// One batch at a time, to the bit
// -----------------------------------------------------------------------------------------

/// FNV-1a over a tree's nodes (values, leaves, visits, cells, strategies), its root's average
/// strategies and its counts.
fn digest<S, M>(t: &Tree<S, M>) -> u64 {
    fn eat(h: &mut u64, v: u64) {
        for b in v.to_le_bytes() {
            *h ^= b as u64;
            *h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for n in &t.nodes {
        eat(&mut h, n.value.to_bits());
        eat(&mut h, n.leaf.to_bits());
        eat(&mut h, n.visits);
        if let Some(e) = &n.exp {
            for v in &e.vals {
                eat(&mut h, v.to_bits());
            }
            for c in &e.cells {
                eat(&mut h, c.n as u64);
                eat(&mut h, c.chance as u64);
            }
            for v in e.x.iter().chain(e.y.iter().flatten()) {
                eat(&mut h, v.to_bits());
            }
        }
    }
    let e = t.root();
    for v in e.avg_x() {
        eat(&mut h, v.to_bits());
    }
    for k in 0..e.w.len() {
        for v in e.avg_y(k) {
            eat(&mut h, v.to_bits());
        }
    }
    let c = &t.counts;
    for v in [c.sims, c.batches, c.leaf_evals, c.expansions, c.cells_made, c.still, c.waits, t.nodes.len() as u64] {
        eat(&mut h, v);
    }
    h
}

/// The trees `one_batch_at_a_time_reads_the_tree_it_read_before_pipelining` reads: the depth-2
/// game at two seeds and batch sizes, its Bayesian root flipped, and the information sets' two
/// games on either seat.
fn golden_digests() -> Vec<u64> {
    let (game, _) = depth2();
    let mut out = vec![
        digest(&run(&game, Params { seed: 9, ..Params::default() }, 3000)),
        digest(&run(&game, Params { seed: 4, batch: 64, ..Params::default() }, 6000)),
        digest(&run_with(&game, Params::default(), 3000, vec![0.3, 0.7], true)),
    ];
    for flip in [false, true] {
        out.push(digest(&is_run(&safe_or_gamble(flip), is_params(true), 3000, vec![0.5, 0.5], flip)));
        out.push(digest(&is_run(&signaling(flip), is_params(true), 3000, vec![0.5, 0.5], flip)));
    }
    out
}

/// One batch at a time (`Tree::batch`, `pipe: 1`) reads the tree it read before the batch was
/// cut into the pieces pipelining shares, to the bit: the digests were read off the code before
/// the change (commit 222eb3b1).
#[test]
fn one_batch_at_a_time_reads_the_tree_it_read_before_pipelining() {
    let got = golden_digests();
    eprintln!("digests: {:#018x?}", got);
    assert_eq!(got, GOLDEN);
}

/// `golden_digests` read off commit 222eb3b1 (before pipelining).
const GOLDEN: [u64; 7] = [
    0x134cca65bee62df8,
    0x071124b94a0e1597,
    0xeb78426ea828d253,
    0xc2a79195ae501183,
    0x8418e1352c700073,
    0x773d21c20c745ef2,
    0x653c12578c9e7554,
];

// -----------------------------------------------------------------------------------------
// Pipelining (`pipe.rs`)
// -----------------------------------------------------------------------------------------

/// An environment whose leaves stay in flight until read (`Env::leaves_send` returns None and
/// `leaves_receive` answers), one request at a time, as the real one's second connection; and
/// whose expansions check that no leaf they expand is still unread.
struct Flying<E> {
    inner: E,
    /// The leaves sent and not read yet.
    held: Option<Vec<f64>>,
    sent: u64,
}

impl<E: Env> Env for Flying<E> {
    type State = E::State;
    type Menu = E::Menu;
    type Pending = E::Pending;
    fn key(&mut self, s: &E::State) -> u64 {
        self.inner.key(s)
    }
    fn same(&self, a: &E::State, b: &E::State) -> bool {
        self.inner.same(a, b)
    }
    fn leaves(&mut self, states: &[&E::State]) -> Result<Vec<f64>, Fault> {
        self.inner.leaves(states)
    }
    fn expand(&mut self, states: &[&E::State]) -> Result<Vec<Option<Expansion<E::Menu>>>, Fault> {
        self.inner.expand(states)
    }
    fn turns(&mut self, asks: &[TurnAsk<'_, E::State, E::Menu>]) -> Result<Vec<Turn<E::State, E::Pending>>, Fault> {
        self.inner.turns(asks)
    }
    fn finish(&mut self, pending: Vec<E::Pending>) -> Result<Vec<Branches<E::State>>, Fault> {
        self.inner.finish(pending)
    }
    fn reveal(&mut self, k: usize, parent: u64, s: &E::State) -> u64 {
        self.inner.reveal(k, parent, s)
    }
    fn public_key(&mut self, k: usize, mark: u64, s: &E::State) -> u64 {
        self.inner.public_key(k, mark, s)
    }
    fn public_same(&self, a: (&E::State, usize, u64), b: (&E::State, usize, u64)) -> bool {
        self.inner.public_same(a, b)
    }
    fn action_keys(&self, menu: &E::Menu, side: usize, n: usize) -> Vec<u64> {
        self.inner.action_keys(menu, side, n)
    }
    fn expand_in(&mut self, states: &[&E::State], own: &[Option<&E::Menu>]) -> Result<Vec<Option<Expansion<E::Menu>>>, Fault> {
        self.inner.expand_in(states, own)
    }
    fn leaves_send(&mut self, states: &[&E::State]) -> Result<Option<Vec<f64>>, Fault> {
        assert!(self.held.is_none(), "a second leaf request while one is in flight");
        self.held = Some(self.inner.leaves(states)?);
        self.sent += 1;
        Ok(None)
    }
    fn leaves_receive(&mut self) -> Result<Vec<f64>, Fault> {
        Ok(self.held.take().expect("a leaf request in flight"))
    }
}

/// The synthetic root `run_with` reads from (its k0-wide widths, its table).
fn new_root(game: &Game, params: &Params, w: Vec<f64>, flip: bool) -> Tree<usize, ()> {
    let g = &game.nodes[0];
    let root_exp = || {
        let mut exp = expansion(g);
        exp.value = None;
        if exp.first.is_empty() {
            exp.first_dims = [0, 0];
        } else if w.len() > 1 {
            exp.first = exp.first.repeat(w.len());
        }
        exp
    };
    let mut tree = Tree::new(params.clone(), 0usize, 0, g.leaf, root_exp(), w.clone(), flip);
    {
        let e = tree.nodes[0].exp.as_mut().unwrap();
        e.widens = true;
        let width = [params.k0.min(g.m), params.k0.min(g.n)];
        if width != e.width {
            tree.nodes[0].exp = None;
            tree.install(0, root_exp(), w.clone(), flip, width, true);
        }
    }
    tree.table.insert(0, vec![0]);
    tree
}

/// Pipelined steps until `sims` simulations are landed or in flight (`sm_run_pipe`'s budget),
/// then the last batch landed; each step's batch's simulations.
fn pipe_until<S, M, E: Env<State = S, Menu = M>>(tree: &mut Tree<S, M>, env: &mut E, sims: u64) -> Vec<u64> {
    let mut flight: Option<Flight> = None;
    let mut steps = Vec::new();
    while tree.counts.sims + flight.as_ref().map_or(0, Flight::sims) < sims {
        let (next, busy) = tree.pipe_step(env, flight.take()).unwrap();
        assert_eq!(busy.is_some(), !steps.is_empty(), "a landing on every step but the first");
        steps.push(next.sims());
        flight = Some(next);
    }
    if let Some(f) = flight {
        tree.pipe_drain(env, f).unwrap();
    }
    steps
}

fn run_pipe(game: &Game, params: Params, sims: usize) -> Tree<usize, ()> {
    run_pipe_with(game, params, sims, vec![1.0], false)
}

fn run_pipe_with(game: &Game, params: Params, sims: usize, w: Vec<f64>, flip: bool) -> Tree<usize, ()> {
    let mut env = Flying { inner: GEnv { game, leaves: 0 }, held: None, sent: 0 };
    let mut tree = new_root(game, &params, w, flip);
    pipe_until(&mut tree, &mut env, sims as u64);
    assert!(env.held.is_none(), "a leaf request left unread");
    tree
}

fn is_run_pipe(nodes: &[IsNode], params: Params, sims: usize, w: Vec<f64>, flip: bool) -> Tree<(usize, usize), (usize, usize)> {
    let mut env = Flying { inner: IsEnv { nodes, own: flip as usize }, held: None, sent: 0 };
    let [m, n] = nodes[0].dims[0];
    let exp = Expansion { menu: (0, 0), n: [m, n], prior: [uniform(m), uniform(n)], first_dims: [0, 0], first: Vec::new(), value: None };
    let mut tree = Tree::new(params, (0usize, 0usize), u64::MAX, nodes[0].leaf, exp, w, flip);
    pipe_until(&mut tree, &mut env, sims as u64);
    assert!(env.held.is_none(), "a leaf request left unread");
    tree
}

/// What a landed tree must hold: no node marked queued or in flight, no cell pending, and at
/// every expanded node its selections (the virtual visits, counted at selection) equal its
/// cells' backups and its visits less its leaf's, each side's action counts summing to them.
fn landed_clean<S, M>(tree: &Tree<S, M>) -> Result<(), String> {
    for (id, node) in tree.nodes.iter().enumerate() {
        if node.queued || node.flying {
            return Err(format!("node {id}: queued {} flying {}", node.queued, node.flying));
        }
        let Some(e) = &node.exp else { continue };
        if e.cells.iter().any(|c| c.chance == PENDING) {
            return Err(format!("node {id}: a pending cell"));
        }
        let backed: u64 = e.cells.iter().map(|c| c.n as u64).sum();
        if node.sel != backed || node.visits != backed + 1 {
            return Err(format!("node {id}: {} selections, {backed} cell backups, {} visits", node.sel, node.visits));
        }
        for side in 0..2 {
            let acts: u64 = e.act[side].iter().map(|n| *n as u64).sum();
            if acts != node.sel {
                return Err(format!("node {id}: side {side}'s actions counted {acts}, selections {}", node.sel));
            }
        }
    }
    Ok(())
}

/// The pipelined read lands every batch it sends: no mark, pending cell or selection outlives
/// it, on the depth-2 game, its Bayesian root flipped, a mirror matrix game and both
/// information-set games. The positive control: one step without its landing leaves the marks
/// and the selections ahead of the backups, and the check says so.
#[test]
fn a_pipelined_read_leaves_nothing_in_flight() {
    let (game, _) = depth2();
    for batch in [1usize, 16, 64] {
        let t = run_pipe(&game, Params { batch, ..Params::default() }, 4000);
        landed_clean(&t).unwrap_or_else(|e| panic!("batch {batch}: {e}"));
        assert!(t.counts.pipe_waits > 0 || batch == 1, "batch {batch}: no descent met the batch in flight");
    }
    let t = run_pipe_with(&game, Params::default(), 3000, vec![0.3, 0.7], true);
    landed_clean(&t).unwrap();
    for flip in [false, true] {
        let t = is_run_pipe(&safe_or_gamble(flip), is_params(true), 3000, vec![0.5, 0.5], flip);
        landed_clean(&t).unwrap();
        let t = is_run_pipe(&signaling(flip), is_params(true), 3000, vec![0.5, 0.5], flip);
        landed_clean(&t).unwrap();
    }
    // The control: a batch left in flight.
    let mut env = Flying { inner: GEnv { game: &game, leaves: 0 }, held: None, sent: 0 };
    let mut tree = new_root(&game, &Params::default(), vec![1.0], false);
    let (flight, _) = tree.pipe_step(&mut env, None).unwrap();
    let marked = tree.nodes.iter().filter(|n| n.flying).count();
    assert!(marked > 0, "the first batch asked nothing");
    let err = landed_clean(&tree).expect_err("the check passed a tree with a batch in flight");
    eprintln!("in flight: {marked} nodes marked; the check: {err}");
    tree.pipe_drain(&mut env, flight).unwrap();
    landed_clean(&tree).unwrap();
}

/// A seed reads the same pipelined tree twice, another seed another one.
#[test]
fn a_pipelined_seed_reads_the_same_tree_twice() {
    let (game, _) = depth2();
    let a = run_pipe(&game, Params { seed: 9, ..Params::default() }, 3000);
    let b = run_pipe(&game, Params { seed: 9, ..Params::default() }, 3000);
    let c = run_pipe(&game, Params { seed: 10, ..Params::default() }, 3000);
    assert_eq!(digest(&a), digest(&b));
    assert_ne!(digest(&a), digest(&c), "another seed should move the bits");
    // And it is another read than one batch at a time (a batch selects before the last lands).
    let one = run(&game, Params { seed: 9, ..Params::default() }, 3000);
    assert_ne!(digest(&a), digest(&one), "the pipelined read is the unpipelined one: nothing overlapped");
    for flip in [false, true] {
        let x = is_run_pipe(&signaling(flip), is_params(true), 2000, vec![0.5, 0.5], flip);
        let y = is_run_pipe(&signaling(flip), is_params(true), 2000, vec![0.5, 0.5], flip);
        assert_eq!(digest(&x), digest(&y), "flip={flip}");
    }
}

/// A pipelined read still reads the depth-2 game's backward-induction value, the mirror game's
/// half, and the information sets' Safe (where PIMC is fooled).
#[test]
fn a_pipelined_read_converges_as_one_batch_at_a_time_does() {
    let (game, root_matrix) = depth2();
    let tree = run_pipe(&game, Params::default(), 30_000);
    let (x, y) = root_eq(&tree);
    let (v, _, _) = lp_value(&root_matrix, 3, 3);
    let (err, gap) = ((tree.root().avg_value() - v).abs(), exploitability(&root_matrix, 3, 3, &x, &y));
    eprintln!("depth-2, pipelined: value error {err:.5}, exploitability {gap:.5}, waits {}", tree.counts.pipe_waits);
    assert!(err < DEPTH2_TOL && gap < DEPTH2_TOL, "{err} {gap}");
    let mut rng = Rng::new(3);
    let m = 5;
    let mut p = vec![0.5; m * m];
    for i in 0..m {
        for j in (i + 1)..m {
            let v = rng.unit();
            p[i * m + j] = v;
            p[j * m + i] = 1.0 - v;
        }
    }
    let mirror = matrix_game(&p, m, m, [uniform(m), uniform(m)], None);
    let tree = run_pipe(&mirror, Params::default(), 30_000);
    let (x, y) = root_eq(&tree);
    let v = tree.root().avg_value();
    assert!((v - 0.5).abs() < 0.005 && tv(&x, &y) < 0.02, "{v} {x:?} {y:?}");
    for flip in [false, true] {
        let is = is_run_pipe(&safe_or_gamble(flip), is_params(true), 6000, vec![0.5, 0.5], flip);
        let (v, x) = (is.root().avg_value(), is.root().avg_x());
        assert!((v - SAFE).abs() < 0.01 && x[0] > 0.95, "flip={flip}: {v} {x:?}");
    }
}

/// Small budgets (1, 16, 20, 32 simulations): the pipelined run stops once the landed and the
/// in-flight simulations reach the budget, so it takes the steps one batch at a time takes
/// batches (the same rule, `sm_run`'s), and lands everything.
#[test]
fn a_pipelined_budget_stops_where_one_batch_at_a_time_would() {
    let (game, _) = depth2();
    for budget in [1u64, 16, 20, 32, 100] {
        let params = Params { seed: 5, ..Params::default() };
        let mut env = Flying { inner: GEnv { game: &game, leaves: 0 }, held: None, sent: 0 };
        let mut tree = new_root(&game, &params, vec![1.0], false);
        let each = pipe_until(&mut tree, &mut env, budget);
        let steps = each.len() as u64;
        landed_clean(&tree).unwrap();
        // One batch at a time: batches until the budget is reached.
        let mut one = new_root(&game, &params, vec![1.0], false);
        let mut genv = GEnv { game: &game, leaves: 0 };
        let mut batches = 0;
        while one.counts.sims < budget {
            one.batch(&mut genv).unwrap();
            batches += 1;
        }
        eprintln!("budget {budget}: pipelined {} sims in {steps} steps, one at a time {} in {batches}", tree.counts.sims, one.counts.sims);
        assert!(tree.counts.sims >= budget, "budget {budget}: {} sims", tree.counts.sims);
        assert_eq!(tree.counts.batches, steps);
        // The first batch selects on the same tree either way.
        if budget <= 16 {
            assert_eq!((steps, tree.counts.sims), (batches, one.counts.sims), "budget {budget}");
            assert_eq!(digest(&tree), digest(&one), "budget {budget}: one batch, the same read");
        }
        // No step past the one that reached the budget: the steps before the last fell short.
        assert_eq!(tree.counts.sims, each.iter().sum::<u64>());
        assert!(tree.counts.sims - each.last().copied().unwrap_or(0) < budget, "budget {budget}: {each:?}");
    }
}

/// A root of one action a side whose only cell is a finished game, and one whose cell leads to a
/// finished child: the pipelined read idles there and lands clean.
#[test]
fn a_pipelined_read_of_a_single_cell_root_lands_clean() {
    let finished = matrix_game(&[0.7], 1, 1, [uniform(1), uniform(1)], None);
    let t = run_pipe(&finished, Params::default(), 200);
    landed_clean(&t).unwrap();
    assert!((t.root().avg_value() - 0.7).abs() < 1e-9, "{}", t.root().avg_value());
    assert_eq!(t.counts.leaf_evals, 0);
    let chain = Game {
        nodes: vec![
            GNode { m: 1, n: 1, cells: vec![vec![(1.0, Some(1), 0.0)]], by_type: Vec::new(), leaf: 0.5, prior: [uniform(1), uniform(1)], first: None },
            GNode { m: 1, n: 1, cells: vec![vec![(1.0, None, 0.25)]], by_type: Vec::new(), leaf: 0.4, prior: [uniform(1), uniform(1)], first: None },
        ],
    };
    let t = run_pipe(&chain, Params::default(), 400);
    landed_clean(&t).unwrap();
    assert!((t.root().avg_value() - 0.25).abs() < 1e-9, "{}", t.root().avg_value());
    assert_eq!(t.counts.leaf_evals, 1);
    assert!(t.counts.pipe_waits > 0, "no descent waited on the child in flight");
}

// -----------------------------------------------------------------------------------------
// One batch at a time with its leaves in flight (`Params::leaf_overlap`, `leaf_split`)
// -----------------------------------------------------------------------------------------

/// `GEnv` whose turns with `a + b` odd are pending (`Env::finish` answers them), whose leaves
/// stay in flight until read, and whose leaf answers move with their request's size as a
/// server's graphs do: `leaf + 1e-9 * bucket(rows)` (4-row buckets). `alike` says a part is
/// answered as in its whole by the buckets; `trusting` says so of every part (no guard).
struct Deferring<'a> {
    inner: GEnv<'a>,
    held: Option<Vec<f64>>,
    trusting: bool,
    /// Requests asked, and the extra and dropped ones the tree told of.
    requests: u64,
    joined: (u64, usize),
}

fn bucket4(rows: usize) -> usize {
    (rows.max(1) - 1) / 4
}

impl Deferring<'_> {
    fn answer(&mut self, states: &[&usize]) -> Result<Vec<f64>, Fault> {
        self.requests += 1;
        let shift = 1e-9 * bucket4(states.len()) as f64;
        Ok(self.inner.leaves(states)?.into_iter().map(|v| v + shift).collect())
    }
}

impl Env for Deferring<'_> {
    type State = usize;
    type Menu = ();
    type Pending = Branches<usize>;
    fn key(&mut self, s: &usize) -> u64 {
        self.inner.key(s)
    }
    fn same(&self, a: &usize, b: &usize) -> bool {
        a == b
    }
    fn leaves(&mut self, states: &[&usize]) -> Result<Vec<f64>, Fault> {
        self.answer(states)
    }
    fn expand(&mut self, states: &[&usize]) -> Result<Vec<Option<Expansion<()>>>, Fault> {
        self.inner.expand(states)
    }
    fn turns(&mut self, asks: &[TurnAsk<'_, usize, ()>]) -> Result<Vec<Turn<usize, Branches<usize>>>, Fault> {
        let ready = self.inner.turns(asks)?;
        Ok(asks
            .iter()
            .zip(ready)
            .map(|(q, t)| match t {
                Turn::Ready(b) if (q.a + q.b) % 2 == 1 => Turn::Pending(b),
                other => match other {
                    Turn::Ready(b) => Turn::Ready(b),
                    Turn::Pending(()) => unreachable!(),
                },
            })
            .collect())
    }
    fn finish(&mut self, pending: Vec<Branches<usize>>) -> Result<Vec<Branches<usize>>, Fault> {
        Ok(pending)
    }
    fn leaves_send(&mut self, states: &[&usize]) -> Result<Option<Vec<f64>>, Fault> {
        assert!(self.held.is_none(), "a second leaf request while one is in flight");
        self.held = Some(self.answer(states)?);
        Ok(None)
    }
    fn leaves_receive(&mut self) -> Result<Vec<f64>, Fault> {
        Ok(self.held.take().expect("a leaf request in flight"))
    }
    fn leaves_alike(&self, part: &[&usize], whole: usize) -> bool {
        self.trusting || bucket4(part.len()) == bucket4(whole)
    }
    fn leaves_joined(&mut self, extra: u64, dropped: usize) {
        self.joined.0 += extra;
        self.joined.1 += dropped;
    }
}

/// A game three moves deep whose every cell leads to a node of its own (16 + 256 of them, then
/// finished 3x3 games), so a read keeps finding new leaves for many batches.
fn wide_game(seed: u64) -> Game {
    let mut rng = Rng::new(seed);
    let mut nodes = Vec::new();
    let node = |nodes: &mut Vec<GNode>, rng: &mut Rng, m: usize, n: usize| {
        nodes.push(GNode { m, n, cells: Vec::new(), by_type: Vec::new(), leaf: 0.3 + 0.4 * rng.unit(), prior: [uniform(m), uniform(n)], first: None });
        nodes.len() - 1
    };
    let root = node(&mut nodes, &mut rng, 4, 4);
    for _ in 0..16 {
        let mid = node(&mut nodes, &mut rng, 4, 4);
        nodes[root].cells.push(vec![(1.0, Some(mid), 0.0)]);
        for _ in 0..16 {
            let low = node(&mut nodes, &mut rng, 3, 3);
            nodes[mid].cells.push(vec![(0.6, Some(low), 0.0), (0.4, None, rng.unit())]);
            for _ in 0..9 {
                let v = rng.unit();
                nodes[low].cells.push(vec![(1.0, None, v)]);
            }
        }
    }
    Game { nodes }
}

fn run_deferring(game: &Game, params: Params, sims: usize, trusting: bool) -> (Tree<usize, ()>, Deferring<'_>) {
    let mut env = Deferring { inner: GEnv { game, leaves: 0 }, held: None, trusting, requests: 0, joined: (0, 0) };
    let mut tree = new_root(game, &params, vec![1.0], false);
    for _ in 0..sims.div_ceil(params.batch.max(1)) {
        tree.batch(&mut env).unwrap();
    }
    assert!(env.held.is_none(), "a leaf request left unread");
    (tree, env)
}

/// The leaves sent early and read last (`leaf_overlap`) and those of the ready cells sent before
/// the pending turns are finished (`leaf_split`) read the tree one request a batch reads, to the
/// bit, where the server answers a row by its request's size: a part is sent alone only where
/// it falls in its whole's bucket, else its answer is dropped and the whole asked again. The
/// positive control: without the guard the split reads another tree.
#[test]
fn a_split_batch_reads_the_tree_of_one_request() {
    let game = wide_game(3);
    for (seed, batch) in [(9u64, 16usize), (4, 64), (5, 7)] {
        let base = Params { seed, batch, ..Params::default() };
        let (one, one_env) = run_deferring(&game, Params { leaf_overlap: false, ..base.clone() }, 4000, false);
        let (flown, _) = run_deferring(&game, base.clone(), 4000, false);
        let (split, env) = run_deferring(&game, Params { leaf_split: true, ..base.clone() }, 4000, false);
        assert!(one.counts.batches > 0 && one_env.requests == one.counts.leaf_requests, "seed {seed}");
        assert_eq!(digest(&flown), digest(&one), "seed {seed}: in flight, the same read");
        assert_eq!(digest(&split), digest(&one), "seed {seed}: split, the same read");
        let c = &split.counts;
        assert!(c.leaf_splits > 0 && c.leaf_resends > 0, "seed {seed}: splits {} resends {}", c.leaf_splits, c.leaf_resends);
        assert_eq!(c.leaf_requests, one.counts.leaf_requests, "seed {seed}: a batch counts one request");
        assert_eq!(env.requests, c.leaf_requests + env.joined.0, "seed {seed}: the extra requests told");
        assert!(env.joined.1 > 0, "seed {seed}: a dropped part told");
        let (trusted, _) = run_deferring(&game, Params { leaf_split: true, ..base }, 4000, true);
        assert_ne!(digest(&trusted), digest(&one), "seed {seed}: unguarded, the split moves the read");
    }
}

/// One batch at a time with the leaves in flight (`Flying`'s second connection) reads the
/// golden trees: the depth-2 game at two seeds and batch sizes and its Bayesian root flipped.
#[test]
fn leaves_in_flight_read_the_golden_trees() {
    let (game, _) = depth2();
    let runs = [
        (Params { seed: 9, ..Params::default() }, 3000usize, vec![1.0], false),
        (Params { seed: 4, batch: 64, ..Params::default() }, 6000, vec![1.0], false),
        (Params::default(), 3000, vec![0.3, 0.7], true),
    ];
    for (i, (params, sims, w, flip)) in runs.into_iter().enumerate() {
        for split in [false, true] {
            let params = Params { leaf_split: split, ..params.clone() };
            let mut env = Flying { inner: GEnv { game: &game, leaves: 0 }, held: None, sent: 0 };
            let mut tree = new_root(&game, &params, w.clone(), flip);
            for _ in 0..sims.div_ceil(params.batch.max(1)) {
                tree.batch(&mut env).unwrap();
            }
            assert!(env.held.is_none() && env.sent > 0, "run {i}: no leaf flew");
            assert_eq!(digest(&tree), GOLDEN[i], "run {i} split {split}");
        }
    }
}

/// A root of `kn` types over `m` x `n` with random first-play values and weights, `avail`'s
/// columns per type where given (a CTS root).
fn typed_root(seed: u64, kn: usize, m: usize, n: usize, masked: bool) -> Tree<usize, ()> {
    let mut rng = Rng::new(seed);
    let first: Vec<f32> = (0..kn * m * n).map(|_| rng.unit() as f32).collect();
    let exp = Expansion { menu: (), n: [m, n], prior: [uniform(m), uniform(n)], first_dims: [m, n], first, value: None };
    let raw: Vec<f64> = (0..kn).map(|_| 0.1 + rng.unit()).collect();
    let total: f64 = raw.iter().sum();
    let w: Vec<f64> = raw.iter().map(|v| v / total).collect();
    let mut tree = Tree::new(Params::default(), 0usize, 0, 0.5, exp, w, seed % 2 == 1);
    if masked {
        let avail: Vec<Vec<bool>> = (0..kn).map(|k| (0..n).map(|b| (b + k) % 3 != 0 || b == k % n).collect()).collect();
        tree.mask_root_columns(avail);
    }
    tree
}

/// `rm_plus_crew` on a pool of `threads`: the root's RM+ with its types spread over a crew.
fn crew_rm(e: &mut super::exp::Exp<()>, iters: usize, power: f64, threads: usize) {
    let pool = crate::par::Pool::leaked(threads);
    let crew = crate::par::Crew::new(pool.threads());
    let cell = std::sync::Mutex::new(e);
    pool.team(&|member| {
        if member == 0 {
            let _stop = super::tree::StopCrew(&crew);
            cell.lock().unwrap().rm_plus_crew(iters, power, &crew);
        } else {
            crew.serve(member);
        }
    });
}

fn rm_state(e: &super::exp::Exp<()>) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    for v in [&e.x, &e.r0, &e.s0] {
        out.extend(v.iter().map(|f| f.to_bits()));
    }
    for k in 0..e.kn() {
        for v in [&e.y[k], &e.r1[k], &e.s1[k]] {
            out.extend(v.iter().map(|f| f.to_bits()));
        }
    }
    out.push(e.t.to_bits());
    out
}

/// A root of several types: RM+ with its types' work on a crew (`rm_plus_crew`) is `rm_plus`
/// to the bit at one, four and eight threads, round after round of changed values, CTS column
/// masks included, and at fewer types than threads.
#[test]
fn rm_plus_on_a_crew_is_rm_plus_to_the_bit() {
    for (seed, kn, m, n, masked) in [(1, 24, 17, 13, true), (2, 6, 9, 11, false), (3, 3, 21, 20, true), (4, 12, 5, 4, false)] {
        for threads in [1, 4, 8] {
            let mut a = typed_root(seed, kn, m, n, masked);
            let mut b = typed_root(seed, kn, m, n, masked);
            let mut rng = Rng::new(seed + 100);
            for round in 0..6 {
                let fresh: Vec<f64> = (0..kn * m * n).map(|_| rng.unit()).collect();
                let (ea, eb) = (a.nodes[0].exp.as_mut().unwrap(), b.nodes[0].exp.as_mut().unwrap());
                ea.vals.copy_from_slice(&fresh);
                eb.vals.copy_from_slice(&fresh);
                let iters = 1 + round % 3;
                let power = [1.0, 2.0, 1.5][round % 3];
                ea.rm_plus(iters, power);
                crew_rm(eb, iters, power, threads);
                assert_eq!(rm_state(ea), rm_state(eb), "seed {seed} threads {threads} round {round}");
            }
        }
    }
    // The check is a check: the row sums added up in another order are other bits.
    let mut a = typed_root(1, 24, 17, 13, false);
    let e = a.nodes[0].exp.as_mut().unwrap();
    let (w0, w1) = (e.width[0], e.width[1]);
    let y: Vec<Vec<f64>> = e.y.clone();
    let row = |k: usize, i: usize| -> f64 { (0..w1).map(|b| e.vals[(k * w0 + i) * w1 + b] * y[k][b]).sum::<f64>() };
    let forward: Vec<f64> = (0..w0).map(|i| (0..24).fold(0.0, |u, k| u + e.w[k] * row(k, i))).collect();
    let backward: Vec<f64> = (0..w0).map(|i| (0..24).rev().fold(0.0, |u, k| u + e.w[k] * row(k, i))).collect();
    assert_ne!(forward.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), backward.iter().map(|v| v.to_bits()).collect::<Vec<_>>());
}

/// A Bayesian root of `kn` types (its cells finished games, a third of them a small game below)
/// read with the root's RM+ on a pool of `threads` (None: one thread).
fn typed_run(kn: usize, m: usize, n: usize, sims: usize, threads: Option<usize>) -> Tree<usize, ()> {
    let mut rng = Rng::new(7);
    let below = GNode {
        m: 3,
        n: 3,
        cells: (0..9).map(|_| vec![(1.0, None, rng.unit())]).collect(),
        by_type: Vec::new(),
        leaf: 0.4,
        prior: [uniform(3), uniform(3)],
        first: None,
    };
    let by_type: Vec<Vec<Vec<(f64, Option<usize>, f64)>>> = (0..kn)
        .map(|_| {
            (0..m * n)
                .map(|c| if c % 3 == 0 { vec![(0.5, Some(1), 0.0), (0.5, None, rng.unit())] } else { vec![(1.0, None, rng.unit())] })
                .collect()
        })
        .collect();
    let root = GNode {
        m,
        n,
        cells: by_type[0].clone(),
        by_type,
        leaf: 0.5,
        prior: [uniform(m), uniform(n)],
        first: Some((0..m * n).map(|_| rng.unit() as f32).collect()),
    };
    let game = Game { nodes: vec![root, below] };
    let params = Params { k0: m.max(n), ..Params::default() };
    let w: Vec<f64> = (0..kn).map(|k| (k + 1) as f64).collect();
    let total: f64 = w.iter().sum();
    let w: Vec<f64> = w.iter().map(|v| v / total).collect();
    let g = &game.nodes[0];
    let mut exp = expansion(g);
    exp.value = None;
    exp.first = exp.first.repeat(kn);
    let mut tree = Tree::new(params.clone(), 0usize, 0, g.leaf, exp, w, false);
    tree.table.insert(0, vec![0]);
    tree.pool = threads.map(crate::par::Pool::leaked);
    tree.crew_min_cells = 0;
    let mut env = GEnv { game: &game, leaves: 0 };
    for _ in 0..sims.div_ceil(params.batch.max(1)) {
        tree.batch(&mut env).unwrap();
    }
    tree
}

/// A tree whose root's RM+ ran on a crew (four and eight threads) reads the tree it reads on one
/// thread, to the bit: the root's strategies and value, every node's values, the counts.
#[test]
fn a_tree_with_its_root_on_a_crew_reads_the_same_tree() {
    let plain = typed_run(10, 12, 9, 1200, None);
    let digest = |t: &Tree<usize, ()>| -> (Vec<u64>, Vec<u64>, u64, usize, u64) {
        let root = t.root();
        let mut strat: Vec<u64> = root.avg_x().iter().map(|v| v.to_bits()).collect();
        for k in 0..root.kn() {
            strat.extend(root.avg_y(k).iter().map(|v| v.to_bits()));
        }
        strat.push(root.avg_value().to_bits());
        let vals: Vec<u64> = t.nodes.iter().filter_map(|n| n.exp.as_ref()).flat_map(|e| e.vals.iter().map(|v| v.to_bits())).collect();
        (strat, vals, t.counts.sims, t.nodes.len(), t.counts.leaf_evals)
    };
    assert!(plain.clock.backup_types > 0.0, "the root's RM+ was not timed");
    assert_eq!(plain.counts.crew_rm, 0);
    for threads in [4, 8] {
        let pooled = typed_run(10, 12, 9, 1200, Some(threads));
        assert_eq!(digest(&pooled), digest(&plain), "threads {threads}");
        // The positive control: the root's RM+ ran on the crew.
        assert!(pooled.counts.crew_rm > 0, "threads {threads}: no RM+ on the crew");
    }
}

/// Timing, not a check (`cargo test --release crew_timing -- --ignored --nocapture`): a batch's
/// sixteen root RM+ updates (two iterations each) on one thread and on a crew, by size.
#[test]
#[ignore]
fn crew_timing() {
    for threads in [4, 8] {
        let pool = crate::par::Pool::leaked(threads);
        for (kn, w) in [(2, 16), (3, 16), (3, 24), (6, 12), (6, 16), (6, 24), (6, 32), (12, 24), (12, 48), (24, 26), (24, 48)] {
            let mut a = typed_root(5, kn, w, w, false);
            let mut b = typed_root(5, kn, w, w, false);
            let reps = 200;
            let started = std::time::Instant::now();
            for _ in 0..reps {
                for _ in 0..16 {
                    a.nodes[0].exp.as_mut().unwrap().rm_plus(2, 2.0);
                }
            }
            let serial = started.elapsed().as_secs_f64() / (reps * 16) as f64 * 1e6;
            let e = std::sync::Mutex::new(b.nodes[0].exp.as_mut().unwrap());
            let started = std::time::Instant::now();
            for _ in 0..reps {
                let crew = crate::par::Crew::new(pool.threads());
                pool.team(&|member| {
                    if member == 0 {
                        let _stop = super::tree::StopCrew(&crew);
                        let mut e = e.lock().unwrap();
                        for _ in 0..16 {
                            e.rm_plus_crew(2, 2.0, &crew);
                        }
                    } else {
                        crew.serve(member);
                    }
                });
            }
            let crewed = started.elapsed().as_secs_f64() / (reps * 16) as f64 * 1e6;
            println!("t{threads} K{kn} w{w} cells {:6}: serial {serial:7.2} us, crew {crewed:7.2} us, x{:.2}", kn * w * w, serial / crewed);
        }
    }
}

// -----------------------------------------------------------------------------------------
// The front's own requests left with the server (`Env::turns_begin`, `Env::finish_begin`)
// -----------------------------------------------------------------------------------------

/// An environment whose turns and pending turns, where the tree lets them wait (`defer`), stay
/// with the "server" until read (`turns_end`, `finish_end`), as the real one's mid-turn and
/// replacement requests on the first connection; the tree lands the batch in flight meanwhile.
/// It counts the waits and those during which the tree read the landing batch's leaves, and
/// checks that the tree asks nothing else of the first connection while one waits. With
/// `fail_at`, the n-th wait's answer is a fault.
struct Late<E: Env> {
    inner: E,
    turns: Option<Vec<Turn<E::State, E::Pending>>>,
    done: Option<Vec<Branches<E::State>>>,
    deferred: u64,
    landed_meanwhile: u64,
    receives: u64,
    since: u64,
    fail_at: Option<u64>,
}

impl<E: Env> Late<E> {
    fn new(inner: E) -> Self {
        Late { inner, turns: None, done: None, deferred: 0, landed_meanwhile: 0, receives: 0, since: 0, fail_at: None }
    }
    fn idle(&self) {
        assert!(self.turns.is_none() && self.done.is_none(), "a request while one waits on the first connection");
    }
    fn wait(&mut self) {
        self.deferred += 1;
        self.since = self.receives;
    }
    fn answered(&mut self) -> Result<(), Fault> {
        if self.receives > self.since {
            self.landed_meanwhile += 1;
        }
        if self.fail_at == Some(self.deferred) {
            return Err(serde_json::json!({ "fault": "the server failed" }));
        }
        Ok(())
    }
}

impl<E: Env> Env for Late<E> {
    type State = E::State;
    type Menu = E::Menu;
    type Pending = E::Pending;
    fn key(&mut self, s: &E::State) -> u64 {
        self.inner.key(s)
    }
    fn same(&self, a: &E::State, b: &E::State) -> bool {
        self.inner.same(a, b)
    }
    fn leaves(&mut self, states: &[&E::State]) -> Result<Vec<f64>, Fault> {
        self.idle();
        self.inner.leaves(states)
    }
    fn expand(&mut self, states: &[&E::State]) -> Result<Vec<Option<Expansion<E::Menu>>>, Fault> {
        self.inner.expand(states)
    }
    fn turns(&mut self, asks: &[TurnAsk<'_, E::State, E::Menu>]) -> Result<Vec<Turn<E::State, E::Pending>>, Fault> {
        self.idle();
        self.inner.turns(asks)
    }
    fn finish(&mut self, pending: Vec<E::Pending>) -> Result<Vec<Branches<E::State>>, Fault> {
        self.idle();
        self.inner.finish(pending)
    }
    fn turns_begin(
        &mut self,
        asks: &[TurnAsk<'_, E::State, E::Menu>],
        defer: bool,
    ) -> Result<Option<Vec<Turn<E::State, E::Pending>>>, Fault> {
        self.idle();
        let got = self.inner.turns(asks)?;
        if !defer {
            return Ok(Some(got));
        }
        self.turns = Some(got);
        self.wait();
        Ok(None)
    }
    fn turns_end(&mut self) -> Result<Vec<Turn<E::State, E::Pending>>, Fault> {
        let got = self.turns.take().expect("turns waiting");
        self.answered()?;
        Ok(got)
    }
    fn finish_begin(&mut self, pending: Vec<E::Pending>, defer: bool) -> Result<Option<Vec<Branches<E::State>>>, Fault> {
        self.idle();
        let got = self.inner.finish(pending)?;
        if !defer {
            return Ok(Some(got));
        }
        self.done = Some(got);
        self.wait();
        Ok(None)
    }
    fn finish_end(&mut self) -> Result<Vec<Branches<E::State>>, Fault> {
        let got = self.done.take().expect("pending turns waiting");
        self.answered()?;
        Ok(got)
    }
    fn leaves_send(&mut self, states: &[&E::State]) -> Result<Option<Vec<f64>>, Fault> {
        self.idle();
        self.inner.leaves_send(states)
    }
    fn leaves_receive(&mut self) -> Result<Vec<f64>, Fault> {
        self.receives += 1;
        self.inner.leaves_receive()
    }
    fn leaves_alike(&self, part: &[&E::State], whole: usize) -> bool {
        self.inner.leaves_alike(part, whole)
    }
    fn leaves_joined(&mut self, extra: u64, dropped: usize) {
        self.inner.leaves_joined(extra, dropped)
    }
}

/// A pipelined read whose front's turns and pending turns wait on the server while the batch
/// in flight lands (its leaves read, its expansions read, its paths backed up: `Tree::window`)
/// reads the tree of one that waits for nothing, to the bit -- with narrow first widths
/// (`k0` 2), so backups widen the nodes whose pending cells are made after them. The waits
/// happened and the landing batch's leaves were read during them. The positive control: the
/// same read with another answer for one deferred request (a fault at it) stops.
#[test]
fn deferred_turns_read_the_same_pipelined_tree() {
    let game = wide_game(3);
    for (seed, batch, k0) in [(9u64, 16usize, 2usize), (4, 64, 2), (5, 7, 1), (6, 16, 6)] {
        let params = Params { seed, batch, k0, ..Params::default() };
        let fresh = || Deferring { inner: GEnv { game: &game, leaves: 0 }, held: None, trusting: false, requests: 0, joined: (0, 0) };
        let mut env = fresh();
        let mut tree = new_root(&game, &params, vec![1.0], false);
        pipe_until(&mut tree, &mut env, 4000);
        let mut late = Late::new(fresh());
        let mut waited = new_root(&game, &params, vec![1.0], false);
        pipe_until(&mut waited, &mut late, 4000);
        assert!(late.inner.held.is_none(), "seed {seed}: a leaf request left unread");
        landed_clean(&waited).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert!(late.deferred > 10 && late.landed_meanwhile > 0, "seed {seed}: {} waits, {} landed meanwhile", late.deferred, late.landed_meanwhile);
        assert_eq!(digest(&waited), digest(&tree), "seed {seed}: the waits moved the read");
        assert_eq!(late.inner.requests, env.requests, "seed {seed}: the same leaf requests");
        if k0 < 4 {
            let widened = waited.nodes.iter().filter_map(|n| n.exp.as_ref()).filter(|e| e.width[0] > k0 || e.width[1] > k0).count();
            assert!(widened > 0, "seed {seed}: no node widened");
        }
    }
    // The control: a fault at a deferred answer stops the read there.
    let params = Params { seed: 9, k0: 2, ..Params::default() };
    let mut late = Late::new(Deferring { inner: GEnv { game: &game, leaves: 0 }, held: None, trusting: false, requests: 0, joined: (0, 0) });
    late.fail_at = Some(3);
    let mut tree = new_root(&game, &params, vec![1.0], false);
    let mut flight = None;
    let mut stopped = false;
    for _ in 0..50 {
        match tree.pipe_step(&mut late, flight.take()) {
            Ok((next, _)) => flight = Some(next),
            Err(_) => {
                stopped = true;
                break;
            }
        }
    }
    assert!(stopped && late.deferred == 3, "the fault at the third wait did not stop the read ({} waits)", late.deferred);
}

/// A pending cell is made where its (k, a, b) lies when it is made: a backup between its
/// selection and its making that widens the node moves the cell's index (`make_cell`). The
/// positive control: the index the selection noted is another cell's after the widening.
#[test]
fn a_pending_cell_is_made_where_it_lies_after_a_widening() {
    let game = wide_game(3);
    let params = Params { seed: 9, batch: 16, k0: 2, ..Params::default() };
    let mut env = GEnv { game: &game, leaves: 0 };
    let mut tree = new_root(&game, &params, vec![1.0], false);
    let (mut leaf_q, mut exp_q, mut asks) = (Vec::new(), Vec::new(), Vec::new());
    tree.select(&mut leaf_q, &mut exp_q, &mut asks).unwrap();
    let &(at, idx, depth, k, a, b) = asks.iter().find(|q| q.0 == 0 && (q.4 > 0 || q.5 > 0)).expect("a root cell off its corner");
    let e = tree.nodes[0].exp.as_mut().unwrap();
    assert_eq!(e.at(k, a, b), idx);
    assert_eq!(e.cells[idx].chance, PENDING);
    e.widen_to([4, 4], 0.5);
    let moved = e.at(k, a, b);
    assert_ne!(moved, idx, "the widening did not move the cell");
    assert_eq!(e.cells[moved].chance, PENDING, "the widening lost the pending mark");
    let stale = e.cells[idx].chance;
    let branches = Some(vec![(1.0, Next::Done(0.25))]);
    tree.take_pending(&mut env, vec![(at, idx, depth, (k, a, b))], vec![branches], &mut leaf_q).unwrap();
    let e = tree.nodes[0].exp.as_ref().unwrap();
    assert!(e.cells[moved].chance > 0 && e.cells[moved].chance != PENDING, "the cell was not made where it lies");
    assert_eq!(e.cells[idx].chance, stale, "the stale index's cell was written");
}

// -----------------------------------------------------------------------------------------
// Skip done (`Params::skip_done`)
// -----------------------------------------------------------------------------------------

/// The live child of `done_or_live`: a mixed 2 x 2 game of finished cells (row plays 0.3 / 0.7,
/// worth 0.55), never decided.
const LIVE_P: [f64; 4] = [0.2, 0.9, 0.7, 0.4];

/// A one-cell root whose turn is a chance: a finished game worth `v_done` at weight 0.9 and,
/// at 0.1, `live` (None: the `LIVE_P` game; Some(v): a 2 x 2 node every cell of which is a
/// finished game worth v, decided once read). With the chance's exact value.
fn done_or_live(v_done: f64, live: Option<f64>) -> (Game, f64) {
    let p: Vec<f64> = match live {
        None => LIVE_P.to_vec(),
        Some(v) => vec![v; 4],
    };
    let (v_live, _, _) = lp_value(&p, 2, 2);
    let root = GNode {
        m: 1,
        n: 1,
        cells: vec![vec![(0.9, None, v_done), (0.1, Some(1), 0.0)]],
        by_type: Vec::new(),
        leaf: 0.5,
        prior: [uniform(1), uniform(1)],
        first: None,
    };
    let child = GNode {
        m: 2,
        n: 2,
        cells: p.iter().map(|v| vec![(1.0, None, *v)]).collect(),
        by_type: Vec::new(),
        leaf: 0.5,
        prior: [uniform(2), uniform(2)],
        first: None,
    };
    (Game { nodes: vec![root, child] }, 0.9 * v_done + 0.1 * v_live)
}

/// The root cell's chance: its kids' (weight, descents) and its value (`Tree::chance_value`).
fn root_chance(tree: &Tree<usize, ()>) -> (Vec<(f64, u32)>, f64) {
    let c = tree.root().cell(0, 0, 0).chance;
    assert!(c > 0 && c != PENDING, "the root cell was not made");
    let kids = tree.chances[(c - 1) as usize].kids.iter().map(|(w, _, n)| (*w, *n)).collect();
    (kids, tree.chance_value(c))
}

/// Test 1: a chance of a finished game (0.9) and a live node (0.1). With `skip_done` every
/// descent goes to the live node -- the finished game is never chosen -- and the cell's value
/// stays the chance's weighted mean, 0.9 v_done + 0.1 v_live, read to the live node's
/// convergence: no bias from the visits. The positive control: without it 9 descents in 10
/// replay the finished game and the live node gets a tenth of them.
#[test]
fn skip_done_sends_every_descent_to_the_live_child_and_keeps_the_chance_unbiased() {
    let (game, truth) = done_or_live(0.8, None);
    let sims = 4000;
    let on = run(&game, Params { seed: 5, skip_done: true, ..Params::default() }, sims);
    let off = run(&game, Params { seed: 5, ..Params::default() }, sims);
    let (kids_on, v_on) = root_chance(&on);
    let (kids_off, v_off) = root_chance(&off);
    let live_on = on.nodes[1].visits;
    let live_off = off.nodes[1].visits;
    eprintln!(
        "skip: kids {kids_on:?} value {v_on:.5} live visits {live_on} skips {}; plain: kids {kids_off:?} value \
         {v_off:.5} live visits {live_off}; truth {truth:.5}",
        on.counts.skips
    );
    assert_eq!(kids_on[0].1, 0, "a descent chose the finished game");
    assert!(kids_on[1].1 as u64 >= sims as u64 - 64, "the live child missed descents: {kids_on:?}");
    assert_eq!(on.counts.skips, kids_on[1].1 as u64, "each choice passed the finished game over");
    // The value is the weighted mean of the children's own values, exactly as before...
    let mean = |t: &Tree<usize, ()>| 0.9 * 0.8 + 0.1 * t.nodes[1].value;
    assert!((v_on - mean(&on)).abs() < 1e-12 && (v_off - mean(&off)).abs() < 1e-12);
    // ...and with ten times the live child's visits it reads the true chance value.
    assert!((v_on - truth).abs() < 1e-3, "skip_done biased the chance: {v_on} vs {truth}");
    assert!((on.root().avg_value() - truth).abs() < 1e-3, "{}", on.root().avg_value());
    // The control: the plain choice follows the weights and starves the live child.
    let share = kids_off[0].1 as f64 / (kids_off[0].1 + kids_off[1].1) as f64;
    assert!((share - 0.9).abs() < 0.01, "the plain choice is not stratified: {share}");
    assert!(live_on > 5 * live_off, "skip_done did not move the visits: {live_on} vs {live_off}");
    assert_eq!(off.counts.skips, 0);
}

/// Test 2: a chance whose children are all finished games, or a finished game and a node that
/// decides: the choice falls back to the plain stratified one (no live child to send it to)
/// without a stall, a panic or a loop -- the all-finished tree is the plain tree to the bit --
/// and the value stays the weighted mean of the known values.
#[test]
fn skip_done_falls_back_when_no_child_is_live() {
    // All finished.
    let mut game = done_or_live(0.8, None).0;
    game.nodes[0].cells[0] = vec![(0.9, None, 0.8), (0.1, None, 0.3)];
    let on = run(&game, Params { seed: 3, skip_done: true, ..Params::default() }, 2000);
    let off = run(&game, Params { seed: 3, ..Params::default() }, 2000);
    assert_eq!(digest(&on), digest(&off), "with nothing live the skip changed the tree");
    let (kids, v) = root_chance(&on);
    assert!((v - 0.75).abs() < 1e-12, "{v}");
    assert!(kids[0].1 > 0 && kids[1].1 > 0, "{kids:?}");
    assert_eq!(on.counts.skips, 0);
    // A finished game and a node that decides (every cell worth 1): once decided, the
    // descents go back to the finished game.
    let (game, truth) = done_or_live(0.8, Some(1.0));
    let on = run(&game, Params { seed: 3, skip_done: true, ..Params::default() }, 2000);
    let decided = on.nodes[1].exp.as_ref().is_some_and(|e| e.decided);
    let (kids, v) = root_chance(&on);
    eprintln!("decided child: kids {kids:?} value {v:.6} truth {truth:.6} skips {}", on.counts.skips);
    assert!(decided, "the all-1 child did not decide");
    assert!(on.counts.skips > 0, "the finished game was never passed over while the child was live");
    assert!(kids[0].1 > 1000, "the choice did not fall back to the finished game: {kids:?}");
    assert!((v - truth).abs() < 1e-9, "{v} vs {truth}");
}

/// Test 3: off (the default) is the tree before it, to the bit (`GOLDEN`: commit 222eb3b1), and
/// on it changes nothing where it may not act: under `Backup::Sample` (whose cell value is the
/// descents' mean, which skipping would bias) and with information sets (a member's reach is
/// refreshed on its edge's descents). The positive control: on the done-or-live game it moves
/// the tree.
#[test]
fn skip_done_off_is_the_tree_before_it_and_on_acts_only_under_nash_without_information_sets() {
    assert_eq!(golden_digests(), GOLDEN, "skip_done off moved the golden trees");
    let explicit_off = digest(&run(&depth2().0, Params { seed: 9, skip_done: false, ..Params::default() }, 3000));
    assert_eq!(explicit_off, GOLDEN[0]);
    let (game, _) = done_or_live(0.8, None);
    let sample = |skip_done: bool| {
        digest(&run(&game, Params { seed: 7, backup: Backup::Sample, skip_done, ..Params::default() }, 2000))
    };
    assert_eq!(sample(true), sample(false), "skip_done acted under the sample backup");
    for flip in [false, true] {
        let params = Params { skip_done: true, ..is_params(true) };
        assert_eq!(digest(&is_run(&safe_or_gamble(flip), params.clone(), 3000, vec![0.5, 0.5], flip)), GOLDEN[3 + 2 * flip as usize]);
        assert_eq!(digest(&is_run(&signaling(flip), params, 3000, vec![0.5, 0.5], flip)), GOLDEN[4 + 2 * flip as usize]);
    }
    let nash = |skip_done: bool| digest(&run(&game, Params { seed: 7, skip_done, ..Params::default() }, 2000));
    assert_ne!(nash(true), nash(false), "the control: skip_done did not act on the done-or-live game");
}

/// The pipelined read (`Tree::pipe_step`) skips alike and lands clean.
#[test]
fn skip_done_pipelined_lands_clean_and_skips() {
    let (game, truth) = done_or_live(0.8, None);
    let tree = run_pipe(&game, Params { seed: 5, skip_done: true, ..Params::default() }, 4000);
    landed_clean(&tree).unwrap();
    let (kids, v) = root_chance(&tree);
    assert_eq!(kids[0].1, 0, "{kids:?}");
    assert!((v - truth).abs() < 1e-3, "{v} vs {truth}");
}

// -----------------------------------------------------------------------------------------
// In-flight damping (`Params::vloss`), lanes (`lanes.rs`), adaptive `skip_done`
// -----------------------------------------------------------------------------------------

/// Every node's in-flight counts are zero (each descent counted at its draw was released).
fn fl_clear<S, M>(tree: &Tree<S, M>) -> Result<(), String> {
    for (id, node) in tree.nodes.iter().enumerate() {
        let Some(e) = &node.exp else { continue };
        for side in 0..2 {
            if let Some(f) = e.fl[side].iter().find(|f| **f > 0) {
                return Err(format!("node {id}: side {side} holds {f} descents in flight"));
            }
        }
    }
    Ok(())
}

/// A mirror matrix game: p[j][i] = 1 - p[i][j], worth 0.5, both sides alike.
fn mirror_game(m: usize, seed: u64) -> Game {
    let mut rng = Rng::new(seed);
    let mut p = vec![0.5; m * m];
    for i in 0..m {
        for j in (i + 1)..m {
            let v = rng.unit();
            p[i * m + j] = v;
            p[j * m + i] = 1.0 - v;
        }
    }
    matrix_game(&p, m, m, [uniform(m), uniform(m)], None)
}

/// With nothing in flight the damped draw is the plain one to the bit (the same index and one
/// `rng` draw, so the streams stay in step); with descents in flight at an index only that
/// index's weight shrinks, by `1 + vloss * fl`, the others keeping their ratios. And vloss 0 is
/// the tree before it, to the bit; on a batch of 16 it acts (the positive control).
#[test]
fn damping_with_nothing_in_flight_is_the_plain_draw() {
    type T = Tree<usize, ()>;
    let mut gen = Rng::new(5);
    for _ in 0..200 {
        let w = 2 + (gen.unit() * 6.0) as usize;
        let mut x: Vec<f64> = (0..w).map(|_| gen.unit()).collect();
        let s: f64 = x.iter().sum();
        x.iter_mut().for_each(|v| *v /= s);
        let prior: Vec<f64> = (0..w).map(|_| gen.unit()).collect();
        let act: Vec<u32> = (0..w).map(|_| (gen.unit() * 20.0) as u32).collect();
        let (n, gamma) = (1.0 + gen.unit() * 500.0, 0.05 + 0.3 * gen.unit());
        let seed = (gen.unit() * 1e9) as u64;
        let (mut r1, mut r2) = (Rng::new(seed), Rng::new(seed));
        let zeros = vec![0u32; w];
        for _ in 0..20 {
            let a = T::sample_masked(&mut r1, &x, &prior, &act, n, gamma, None);
            let (b, damped) = T::sample_damped(&mut r2, &x, &prior, &act, n, gamma, None, &zeros, 1.0);
            assert_eq!((a, damped), (b, false));
        }
        assert_eq!(r1.unit().to_bits(), r2.unit().to_bits(), "the damped draw took another count of draws");
    }
    // Index 0 with 3 in flight at vloss 1: its weight a quarter, the others' ratios kept.
    let (x, prior, act) = (vec![0.5, 0.3, 0.2], vec![1.0; 3], vec![0u32; 3]);
    let mut r = Rng::new(1);
    let mut got = [0u32; 3];
    for _ in 0..200_000 {
        let (a, damped) = T::sample_damped(&mut r, &x, &prior, &act, 1.0, 0.0, None, &[3, 0, 0], 1.0);
        assert!(damped);
        got[a] += 1;
    }
    let f: Vec<f64> = got.iter().map(|g| *g as f64 / 200_000.0).collect();
    let z = 0.125 + 0.3 + 0.2;
    eprintln!("damped draw shares {f:?}");
    for (fa, want) in f.iter().zip([0.125 / z, 0.3 / z, 0.2 / z]) {
        assert!((fa - want).abs() < 0.005, "{f:?}");
    }
    let (game, _) = depth2();
    assert_eq!(digest(&run(&game, Params { seed: 9, vloss: 0.0, ..Params::default() }, 3000)), GOLDEN[0]);
    let plain = digest(&run(&game, Params { seed: 1, batch: 16, ..Params::default() }, 3000));
    let damped = run(&game, Params { seed: 1, batch: 16, vloss: 1.0, ..Params::default() }, 3000);
    assert!(damped.counts.damped > 0, "the control: no draw met a descent in flight");
    assert_ne!(digest(&damped), plain, "the control: damping a batch's draws changed nothing");
    fl_clear(&damped).unwrap();
}

/// Damping is symmetric: on a mirror game both sides' draws are damped alike, so the read stays
/// worth a half with both sides playing alike (synchronous batches, pipelined, and on lanes);
/// and every descent counted in flight is released by its backup.
#[test]
fn damping_keeps_a_mirror_game_symmetric_and_releases_every_descent() {
    let game = mirror_game(5, 3);
    let check = |tree: &Tree<usize, ()>, what: &str| {
        let (x, y) = root_eq(tree);
        let v = tree.root().avg_value();
        eprintln!("{what}: value {v:.5}, TV(x, y) {:.5}, damped {}", tv(&x, &y), tree.counts.damped);
        assert!(tree.counts.damped > 0, "{what}: nothing was damped");
        assert!((v - 0.5).abs() < 0.005, "{what}: {v}");
        assert!(tv(&x, &y) < 0.02, "{what}: {x:?} {y:?}");
        fl_clear(tree).unwrap_or_else(|e| panic!("{what}: {e}"));
    };
    let params = Params { batch: 32, vloss: 1.0, ..Params::default() };
    check(&run(&game, params.clone(), 30_000), "batches");
    let t = run_pipe(&game, params.clone(), 30_000);
    landed_clean(&t).unwrap();
    check(&t, "pipelined");
    let (t, got) = run_lanes(&game, params, 30_000, 3, None);
    got.unwrap();
    landed_clean(&t).unwrap();
    check(&t, "lanes");
    // The positive control: a pipelined batch in flight holds its descents' counts.
    let mut env = Flying { inner: GEnv { game: &game, leaves: 0 }, held: None, sent: 0 };
    let mut tree = new_root(&game, &Params { batch: 32, vloss: 1.0, ..Params::default() }, vec![1.0], false);
    let (flight, _) = tree.pipe_step(&mut env, None).unwrap();
    assert!(fl_clear(&tree).is_err(), "the control: a batch in flight counted nothing");
    tree.pipe_drain(&mut env, flight).unwrap();
    fl_clear(&tree).unwrap();
}

/// A synthetic `LaneIo` over the game: each lane holds its stage's answer until read, as the
/// real lanes do; the `fail_at`-th read (from 0) faults.
struct GLanes<'a> {
    env: GEnv<'a>,
    held: Vec<GHeld>,
    reads: u64,
    fail_at: Option<u64>,
    /// The lanes in the order their answers were read.
    order: Vec<usize>,
}

#[derive(Default)]
struct GHeld {
    turns: Option<Vec<(Branches<usize>, bool)>>,
    kids: Vec<usize>,
    exps: Vec<usize>,
    eval: Option<(Vec<f64>, Vec<Option<Expansion<()>>>)>,
}

impl<'a> GLanes<'a> {
    fn new(game: &'a Game, lanes: usize, fail_at: Option<u64>) -> GLanes<'a> {
        GLanes { env: GEnv { game, leaves: 0 }, held: (0..lanes).map(|_| GHeld::default()).collect(), reads: 0, fail_at, order: Vec::new() }
    }

    fn read(&mut self, lane: usize) -> Result<(), Fault> {
        let n = self.reads;
        self.reads += 1;
        self.order.push(lane);
        if self.fail_at == Some(n) {
            return Err(serde_json::json!({ "fault": "an injected lane fault" }));
        }
        Ok(())
    }
}

impl LaneIo<usize, ()> for GLanes<'_> {
    fn send_turns(&mut self, lane: usize, asks: &[TurnAsk<'_, usize, ()>], exps: &[&usize], _exp_leaves: &[f64]) -> Result<(), Fault> {
        let h = &mut self.held[lane];
        assert!(h.turns.is_none() && h.eval.is_none(), "lane {lane} sent to while busy");
        let turns = self.env.turns(asks)?;
        let mut kids = Vec::new();
        let got: Vec<(Branches<usize>, bool)> = turns
            .into_iter()
            .map(|t| match t {
                Turn::Ready(b) => {
                    for (_, next) in b.iter().flatten() {
                        if let Next::State(s) = next {
                            kids.push(*s);
                        }
                    }
                    (b, false)
                }
                Turn::Pending(()) => unreachable!("the game's turns are ready"),
            })
            .collect();
        let h = &mut self.held[lane];
        h.turns = Some(got);
        h.kids = kids;
        h.exps = exps.iter().map(|s| **s).collect();
        Ok(())
    }
    fn recv_turns(&mut self, lane: usize) -> Result<Vec<(Branches<usize>, bool)>, Fault> {
        let got = self.held[lane].turns.take().expect("turns in flight");
        self.read(lane)?;
        Ok(got)
    }
    fn send_eval(&mut self, lane: usize, extra: &[&usize], fresh: &[usize]) -> Result<(), Fault> {
        let h = &self.held[lane];
        let states: Vec<usize> = extra.iter().map(|s| **s).chain(fresh.iter().map(|i| h.kids[*i])).collect();
        let exps = h.exps.clone();
        let refs: Vec<&usize> = states.iter().collect();
        let leaves = self.env.leaves(&refs)?;
        let refs: Vec<&usize> = exps.iter().collect();
        let expanded = self.env.expand(&refs)?;
        self.held[lane].eval = Some((leaves, expanded));
        Ok(())
    }
    fn recv_eval(&mut self, lane: usize) -> Result<(Vec<f64>, Vec<Option<Expansion<()>>>), Fault> {
        let got = self.held[lane].eval.take().expect("an evaluation in flight");
        self.read(lane)?;
        Ok(got)
    }
}

/// A read on `lanes` lanes of the synthetic `LaneIo` until `sims` simulations are landed or in
/// flight, then every batch in flight landed (on a fault: let go).
fn run_lanes(game: &Game, params: Params, sims: u64, lanes: usize, fail_at: Option<u64>) -> (Tree<usize, ()>, Result<(), Fault>) {
    let mut tree = new_root(game, &params, vec![1.0], false);
    let mut env = GEnv { game, leaves: 0 };
    let mut io = GLanes::new(game, lanes, fail_at);
    let mut q = Lanes::new(lanes);
    let got = lanes_until(&mut tree, &mut env, &mut io, &mut q, sims);
    if got.is_err() {
        tree.lanes_abandon(&mut q);
    }
    assert_eq!(q.in_flight(), 0);
    (tree, got)
}

fn lanes_until(tree: &mut Tree<usize, ()>, env: &mut GEnv, io: &mut GLanes, q: &mut Lanes, sims: u64) -> Result<(), Fault> {
    let mut steps = 0u64;
    while tree.counts.sims + q.sims() < sims {
        tree.lanes_step(env, io, q)?;
        steps += 1;
        assert!(steps < 50 * sims + 1000, "the lanes made no progress");
    }
    tree.lanes_drain(env, io, q)?;
    Ok(())
}

/// The lanes land every batch they send, and the answers' order (not the lanes' speed) makes the
/// read: on the depth-2 game at 1 to 4 lanes, with and without damping, the tree is clean (no
/// mark, pending cell, unbacked selection or descent in flight), the same to the bit on a second
/// run, and reads the backward-induction value. Its answers come back in send order.
#[test]
fn lanes_land_clean_deterministically_and_read_the_depth_two_game() {
    let (game, root_matrix) = depth2();
    let (v, _, _) = lp_value(&root_matrix, 3, 3);
    for lanes in 1..=4usize {
        for vloss in [0.0, 1.0] {
            let params = Params { batch: 16, vloss, ..Params::default() };
            let (t, got) = run_lanes(&game, params.clone(), 30_000, lanes, None);
            got.unwrap();
            landed_clean(&t).unwrap_or_else(|e| panic!("{lanes} lanes, vloss {vloss}: {e}"));
            fl_clear(&t).unwrap();
            let (again, _) = run_lanes(&game, params, 30_000, lanes, None);
            assert_eq!(digest(&t), digest(&again), "{lanes} lanes, vloss {vloss}: two runs read two trees");
            let (x, y) = root_eq(&t);
            let err = (t.root().avg_value() - v).abs();
            let gap = exploitability(&root_matrix, 3, 3, &x, &y);
            eprintln!(
                "{lanes} lanes, vloss {vloss}: value error {err:.5}, exploitability {gap:.5}, batches {}, empty {}, waits {}",
                t.counts.lane_batches, t.counts.lane_empty, t.counts.pipe_waits
            );
            assert!(err < DEPTH2_TOL && gap < DEPTH2_TOL, "{lanes} lanes, vloss {vloss}: {err} {gap}");
            if lanes > 1 {
                assert!(t.counts.pipe_waits > 0, "{lanes} lanes: no descent met a batch in flight");
            }
        }
    }
    // Answers are read in the order sent: with 3 lanes the reads cycle through the lanes.
    let mut tree = new_root(&game, &Params::default(), vec![1.0], false);
    let mut env = GEnv { game: &game, leaves: 0 };
    let mut io = GLanes::new(&game, 3, None);
    let mut q = Lanes::new(3);
    lanes_until(&mut tree, &mut env, &mut io, &mut q, 2000).unwrap();
    assert!(io.order.iter().any(|l| *l == 2), "a third lane never answered");
}

/// A fault lets every batch in flight go: the tree holds no trace of them (no mark, pending cell,
/// selection or descent in flight) and a later read on it goes on to the depth-2 game's value.
/// The positive control: the same fault without `lanes_abandon` leaves batches in the tree.
#[test]
fn a_lane_fault_lets_every_batch_in_flight_go() {
    let (game, root_matrix) = depth2();
    let (v, _, _) = lp_value(&root_matrix, 3, 3);
    let params = Params { batch: 16, vloss: 1.0, ..Params::default() };
    for fail_at in [0u64, 1, 4, 9] {
        let (mut tree, got) = run_lanes(&game, params.clone(), 30_000, 3, Some(fail_at));
        assert!(got.is_err(), "read {fail_at}: no fault");
        landed_clean(&tree).unwrap_or_else(|e| panic!("fault at read {fail_at}: {e}"));
        fl_clear(&tree).unwrap();
        let mut env = GEnv { game: &game, leaves: 0 };
        let mut io = GLanes::new(&game, 3, None);
        let mut q = Lanes::new(3);
        lanes_until(&mut tree, &mut env, &mut io, &mut q, 30_000).unwrap();
        landed_clean(&tree).unwrap();
        let (x, y) = root_eq(&tree);
        let err = (tree.root().avg_value() - v).abs();
        let gap = exploitability(&root_matrix, 3, 3, &x, &y);
        assert!(err < DEPTH2_TOL && gap < DEPTH2_TOL, "after a fault at read {fail_at}: {err} {gap}");
    }
    // The control.
    let mut tree = new_root(&game, &params, vec![1.0], false);
    let mut env = GEnv { game: &game, leaves: 0 };
    let mut io = GLanes::new(&game, 3, Some(4));
    let mut q = Lanes::new(3);
    assert!(lanes_until(&mut tree, &mut env, &mut io, &mut q, 30_000).is_err());
    assert!(q.in_flight() > 0, "the control: nothing was in flight at the fault");
    assert!(landed_clean(&tree).is_err(), "the control: the check passed a tree with batches let go unundone");
    tree.lanes_abandon(&mut q);
    landed_clean(&tree).unwrap();
}

/// `run` from a root whose `endgame` is set as given.
fn run_endgame(game: &Game, params: Params, sims: usize, endgame: bool) -> Tree<usize, ()> {
    let mut tree = new_root(game, &params, vec![1.0], false);
    tree.endgame = endgame;
    let mut env = GEnv { game, leaves: 0 };
    for _ in 0..sims.div_ceil(params.batch.max(1)) {
        tree.batch(&mut env).unwrap();
    }
    tree
}

/// Adaptive `skip_done` on the done-or-live chance (live share 0.1):
/// - a live floor above the share closes the gate: the tree is `skip_done` off's, to the bit;
/// - a stall floor the still rate reaches late closes it until then, unless the root is an
///   endgame, where the tree is `skip_done` on's, to the bit;
/// - a stall floor the finished game's replays reach opens it: the skip acts (the live child
///   gets far more than its tenth) and is gated on some descents as the still rate falls.
#[test]
fn adaptive_skip_done_opens_on_its_floors() {
    let (game, truth) = done_or_live(0.8, None);
    let base = Params { seed: 7, skip_done: true, ..Params::default() };
    let off = digest(&run_endgame(&game, Params { skip_done: false, ..base.clone() }, 3000, false));
    let on = digest(&run_endgame(&game, base.clone(), 3000, false));
    assert_ne!(off, on, "the control: skip_done did not act");
    let live_floor = run_endgame(&game, Params { skip_min_live: 0.25, ..base.clone() }, 3000, true);
    assert_eq!(digest(&live_floor), off, "a live share under the floor still skipped");
    assert!(live_floor.counts.skip_gated > 0);
    // A stall floor the batches reach only once every descent is still (the live child's cells
    // all made): gated until then, but an endgame opens it from the first descent.
    let stall_high = Params { skip_min_live: 0.05, skip_min_still: 0.999, ..base.clone() };
    let late = run_endgame(&game, stall_high.clone(), 3000, false);
    assert!(late.counts.skip_gated > 0, "a stall floor of 0.999 never closed the gate");
    assert_ne!(digest(&late), on, "a stall floor of 0.999 skipped as skip_done on");
    let endgame = run_endgame(&game, stall_high, 3000, true);
    assert_eq!(digest(&endgame), on, "an endgame did not open the gate");
    assert_eq!(endgame.counts.skip_gated, 0);
    let stall = run_endgame(&game, Params { skip_min_live: 0.05, skip_min_still: 0.5, ..base.clone() }, 3000, false);
    let (kids, value) = root_chance(&stall);
    eprintln!("adaptive: kids {kids:?}, value {value:.5} (truth {truth:.5}), gated {}, still rate {:.3}", stall.counts.skip_gated, stall.still_rate);
    assert!(stall.counts.skips > 0 && stall.counts.skip_gated > 0, "the gate never opened or never closed");
    assert!(kids[1].1 as f64 > 0.3 * (kids[0].1 + kids[1].1) as f64, "the live child kept its tenth: {kids:?}");
    assert!((value - truth).abs() < 0.01, "{value} vs {truth}");
    // Off by default: the golden trees.
    assert_eq!(golden_digests(), GOLDEN);
}

//! The deepening's unit tests (the LPs, the child oracle's stages, the cache, the heap).

use super::*;

#[test]
fn a_bayesian_game_of_one_completion_is_the_zero_sum_game() {
    let p = vec![0.2, 0.7, 0.6, 0.3];
    let zero = solve_zero(&p, 2, 2).unwrap();
    let bayes = solve_bayes(&[p.clone()], 2, 2, &[1.0]).unwrap();
    assert!((zero.value - bayes.value).abs() < 1e-9);
    assert!((zero.value - 0.45).abs() < 1e-9, "{}", zero.value);
    for (a, b) in zero.x.iter().zip(&bayes.x) {
        assert!((a - b).abs() < 1e-9);
    }
    // Mixed: no action loses at equilibrium.
    assert!(zero.row_loss.iter().all(|l| l.abs() < 1e-9));
}

/// A child's machine run to its end, its fills in its rows and columns and what it spent.
struct OracleOut {
    filled: Filled,
    eq: Option<Eq>,
    rows: Vec<usize>,
    cols: Vec<usize>,
    cells: u64,
    requests: u64,
    count: ChildOracleCount,
}

/// A game of `m` x `n` actions in the Q's order whose cells are `cell(i, j)`, read by a
/// `ChildRun` under `oracle` whose rectangles are answered one at a time, as requests in
/// order, up to the first refusal; every cell asked is recorded, and asking one twice fails.
fn read_oracle(
    m: usize,
    n: usize,
    oracle: ChildOracle,
    cell: &dyn Fn(usize, usize) -> f64,
    refuse: &dyn Fn(usize, usize) -> bool,
) -> (OracleOut, Vec<(usize, usize)>) {
    let mut asked: Vec<(usize, usize)> = Vec::new();
    let mut run = ChildRun::new([m, n], Some(oracle));
    while run.got.is_none() {
        let mut answers: Vec<RectGot> = Vec::new();
        for rect in &run.asks {
            for &i in &rect.rows {
                for &j in &rect.cols {
                    assert!(!asked.contains(&(i, j)), "({i}, {j}) asked twice");
                    asked.push((i, j));
                }
            }
            if rect.rows.iter().any(|&i| rect.cols.iter().any(|&j| refuse(i, j))) {
                answers.push(Ok(Err("refused".into())));
                break;
            }
            let flat = rect.rows.iter().flat_map(|&i| rect.cols.iter().map(move |&j| cell(i, j))).collect();
            answers.push(Ok(Ok((flat, Vec::new()))));
        }
        run.take(answers);
    }
    let got = match run.got.take().expect("done") {
        Err(fault) => Err(fault),
        Ok(Err(why)) => Ok(Err(why)),
        Ok(Ok(())) => Ok(Ok(run.payoff.clone())),
    };
    let filled = Filled { notes: run.notes, wait_us: 0.0, served: 0, got };
    let out = OracleOut {
        filled,
        eq: run.eq,
        rows: run.rows,
        cols: run.cols,
        cells: run.cells,
        requests: run.requests,
        count: run.count,
    };
    (out, asked)
}

/// A smooth game in (0, 1) with no action far ahead of another.
fn plain(i: usize, j: usize) -> f64 {
    0.5 + 0.2 * ((i as f64 * 1.7 + j as f64 * 0.9).sin() * (j as f64 * 1.3 - i as f64 * 0.4).cos())
}

#[test]
fn the_child_oracle_finds_a_reply_the_q_ranked_past_its_base() {
    // Row 9 (the Q's tenth) beats every column the first six play; column 7 holds row 9
    // to 0.3. A base of 6 misses both.
    let cell = |i: usize, j: usize| match (i, j) {
        (9, 7) => 0.3,
        (9, _) => 0.95,
        _ => plain(i, j),
    };
    let oracle = ChildOracle { base: 6, pool: 12, rounds: 1, tol: 1e-3 };
    let (out, asked) = read_oracle(12, 12, oracle, &cell, &|_, _| false);
    assert!(out.rows.contains(&9), "{:?}", out.rows);
    assert_eq!(&out.rows[..6], &[0, 1, 2, 3, 4, 5]);
    assert_eq!(&out.cols[..6], &[0, 1, 2, 3, 4, 5]);
    assert!(out.count.added >= 2 && out.count.nodes == 1 && out.count.refused == 0);
    // The matrix is the game's own cells, and every cell was counted once.
    let flat = out.filled.got.as_ref().unwrap().as_ref().unwrap();
    let want: Vec<f64> = out.rows.iter().flat_map(|&i| out.cols.iter().map(move |&j| cell(i, j))).collect();
    assert_eq!(flat, &want);
    assert_eq!(out.cells as usize, asked.len());
    // One round's probes: the six candidates of each side against the other side's support.
    let base: Vec<f64> = (0..6).flat_map(|i| (0..6).map(move |j| cell(i, j))).collect();
    let six = solve_zero(&base, 6, 6).unwrap();
    let sx = six.x.iter().filter(|v| **v > SUPPORT).count() as u64;
    let sy = six.ys[0].iter().filter(|v| **v > SUPPORT).count() as u64;
    assert_eq!(out.count.probe_cells, 6 * sy + sx * 6);
    // The 6 x 6 game alone is worth more to the rows than the grown one.
    let grown = out.eq.as_ref().unwrap();
    assert!((grown.value - six.value).abs() > 1e-3, "{} {}", grown.value, six.value);
}

#[test]
fn a_pool_no_wider_than_the_base_is_the_plain_fill() {
    let oracle = ChildOracle { base: 6, pool: 6, rounds: 1, tol: 1e-3 };
    let (out, asked) = read_oracle(12, 12, oracle, &plain, &|_, _| false);
    assert_eq!((out.rows.len(), out.cols.len(), out.cells, out.requests), (6, 6, 36, 1));
    assert_eq!(asked.len(), 36);
    assert_eq!(out.count.nodes, 0);
    // Nor is a child whose two sides both fit in the base.
    let wide = ChildOracle { base: 6, pool: 12, rounds: 1, tol: 1e-3 };
    let (small, asked) = read_oracle(4, 6, wide, &plain, &|_, _| false);
    assert_eq!((small.rows.len(), small.cols.len(), small.cells, small.requests, small.count.nodes), (4, 6, 24, 1, 0));
    assert_eq!(asked.len(), 24);
}

#[test]
fn a_side_of_one_action_still_has_the_other_side_probed() {
    // One row against twelve columns: the base is 1 x 6; the six columns ranked past it are
    // probed against the row (six cells, one rectangle), and column 9, which holds the row
    // to 0.1 where the base's best holds it to 0.4 or more, joins the child.
    let cell = |_: usize, j: usize| match j {
        9 => 0.1,
        j => 0.4 + 0.05 * j as f64,
    };
    let oracle = ChildOracle { base: 6, pool: 12, rounds: 1, tol: 1e-3 };
    let (out, asked) = read_oracle(1, 12, oracle, &cell, &|_, _| false);
    assert_eq!(out.rows, vec![0]);
    assert_eq!(out.cols, vec![0, 1, 2, 3, 4, 5, 9]);
    assert_eq!((out.count.nodes, out.count.added, out.count.probe_cells), (1, 1, 6));
    // The base's six cells and the six probes, each once; the grown menus ask nothing more.
    assert_eq!((out.cells, asked.len()), (12, 12));
    assert_eq!(out.requests, 2);
    let eq = out.eq.as_ref().unwrap();
    assert!((eq.value - 0.1).abs() < 1e-9, "{}", eq.value);
    assert!(eq.ys[0][6] > 1.0 - 1e-9, "{:?}", eq.ys[0]);
    // And the rows' side the same way: twelve rows against one column.
    let (rows, _) = read_oracle(12, 1, oracle, &|i, _| if i == 8 { 0.9 } else { 0.2 + 0.01 * i as f64 }, &|_, _| false);
    assert_eq!((rows.rows.clone(), rows.cols.clone()), (vec![0, 1, 2, 3, 4, 5, 8], vec![0]));
    assert!((rows.eq.as_ref().unwrap().value - 0.9).abs() < 1e-9);
}

#[test]
fn a_refused_probe_keeps_the_childs_menus() {
    let oracle = ChildOracle { base: 4, pool: 10, rounds: 1, tol: 1e-3 };
    let (out, asked) = read_oracle(10, 10, oracle, &plain, &|i, _| i == 7);
    assert_eq!((out.rows.clone(), out.cols.clone()), ((0..4).collect(), (0..4).collect()));
    assert_eq!(out.count.refused, 1);
    assert!(out.filled.notes.iter().any(|n| n.contains("probe was refused")));
    let flat = out.filled.got.as_ref().unwrap().as_ref().unwrap();
    assert_eq!(flat.len(), 16);
    // The refused request's cells were asked but not counted.
    assert!(out.cells < asked.len() as u64);
    assert!(out.eq.is_some());
}

#[test]
fn rounds_never_ask_a_cell_twice() {
    // `read_oracle` fails on a cell asked twice; three rounds over a game that keeps moving.
    let cell = |i: usize, j: usize| match (i, j) {
        (8, 9) | (10, 11) => 0.1,
        (8, _) | (10, _) => 0.9,
        _ => plain(i, j),
    };
    let oracle = ChildOracle { base: 5, pool: 12, rounds: 3, tol: 1e-3 };
    let (out, asked) = read_oracle(12, 12, oracle, &cell, &|_, _| false);
    assert_eq!(out.cells as usize, asked.len());
    assert!(out.count.added >= 2);
    let flat = out.filled.got.as_ref().unwrap().as_ref().unwrap();
    let want: Vec<f64> = out.rows.iter().flat_map(|&i| out.cols.iter().map(move |&j| cell(i, j))).collect();
    assert_eq!(flat, &want);
}

#[test]
fn a_child_refused_in_a_stage_leaves_the_others_their_values() {
    // Four children's rectangles in one request (each "leaves" its own values): B's second is
    // refused, C's first is a fault. A and D read their own places; B reads its first and
    // stops at the refusal (its third is not served); C stops at once.
    type P = Result<Result<Vec<f64>, String>, Value>;
    let ok = |v: &[f64]| -> P { Ok(Ok(v.to_vec())) };
    let prepped: Vec<Vec<P>> = vec![
        vec![ok(&[0.0, 0.0]), ok(&[0.0, 0.0, 0.0])],
        vec![ok(&[0.0]), Ok(Err("no".into())), ok(&[0.0; 4])],
        vec![Err(json!({ "fault": "c" })), ok(&[0.0])],
        vec![ok(&[0.0, 0.0])],
    ];
    let places = stage_places(&prepped, |l| l.len());
    assert_eq!(places, vec![vec![(0, 2), (2, 3)], vec![(5, 1)], vec![], vec![(6, 2)]]);
    let fold = |_: Vec<f64>, v: &[f64]| -> RectGot { Ok(Ok((v.to_vec(), Vec::new()))) };
    let values: Result<Vec<f64>, Value> = Ok((0..8).map(f64::from).collect());
    let got = stage_answers(prepped.clone(), places.clone(), &values, fold);
    let flat = |a: &RectGot| a.as_ref().ok().and_then(|r| r.as_ref().ok()).map(|(m, _)| m.clone());
    assert_eq!(got.iter().map(Vec::len).collect::<Vec<_>>(), vec![2, 2, 1, 1]);
    assert_eq!((flat(&got[0][0]), flat(&got[0][1])), (Some(vec![0.0, 1.0]), Some(vec![2.0, 3.0, 4.0])));
    assert_eq!(flat(&got[1][0]), Some(vec![5.0]));
    assert!(matches!(&got[1][1], Ok(Err(why)) if why == "no"));
    assert!(matches!(&got[2][0], Err(f) if f["fault"] == "c"));
    assert_eq!(flat(&got[3][0]), Some(vec![6.0, 7.0]));
    // A failed request is a fault of every child that asked in it; C's own fault stands.
    let failed: Result<Vec<f64>, Value> = Err(json!({ "fault": "server" }));
    let got = stage_answers(prepped, places, &failed, fold);
    assert_eq!(got.iter().map(Vec::len).collect::<Vec<_>>(), vec![1, 1, 1, 1]);
    for (k, want) in ["server", "server", "c", "server"].iter().enumerate() {
        assert!(matches!(&got[k][0], Err(f) if f["fault"] == *want), "{k}");
    }
    // The machines read their own answers: a child whose grown menus' fill is refused (row 9
    // against a column past the base) keeps its base, while the one beside it in the same
    // stages grows.
    let cell = |i: usize, j: usize| match (i, j) {
        (9, 7) => 0.3,
        (9, _) => 0.95,
        _ => plain(i, j),
    };
    let oracle = ChildOracle { base: 6, pool: 12, rounds: 1, tol: 1e-3 };
    let mut runs = [ChildRun::new([12, 12], Some(oracle)), ChildRun::new([12, 12], Some(oracle))];
    while runs.iter().any(|r| r.got.is_none()) {
        let prepped: Vec<Vec<P>> = runs
            .iter()
            .enumerate()
            .map(|(k, run)| {
                run.asks
                    .iter()
                    .map(|rect| {
                        if k == 0 && rect.rows.contains(&9) && !rect.cols.iter().all(|&j| j < 6) {
                            return Ok(Err("refused".into()));
                        }
                        Ok(Ok(rect.rows.iter().flat_map(|&i| rect.cols.iter().map(move |&j| cell(i, j))).collect()))
                    })
                    .collect()
            })
            .collect();
        let places = stage_places(&prepped, |l| l.len());
        let values: Vec<f64> = prepped.iter().zip(&places).flat_map(|(p, m)| {
            p.iter().take(m.len()).flat_map(|x| x.as_ref().unwrap().as_ref().unwrap().clone())
        }).collect();
        let answers = stage_answers(prepped, places, &Ok(values), fold);
        for (run, answers) in runs.iter_mut().zip(answers) {
            if run.got.is_none() {
                run.take(answers);
            }
        }
    }
    let (refused, grown) = (&runs[0], &runs[1]);
    assert!(matches!(refused.got, Some(Ok(Ok(())))));
    assert_eq!(refused.count.refused, 1);
    assert_eq!(refused.rows, (0..6).collect::<Vec<_>>());
    assert_eq!(grown.count.refused, 0);
    assert!(grown.rows.contains(&9) && grown.count.added >= 2);
}

#[test]
fn a_cached_child_is_charged_once_and_a_fault_is_not_kept() {
    let fill = |cells: u64, got: Result<Result<Vec<f64>, String>, Value>| ChildFill {
        filled: Filled { notes: vec!["n".into()], wait_us: 0.0, served: 0, got },
        eq: solve_zero(&[0.5], 1, 1),
        menus: None,
        cells,
        requests: 2,
        folded: 1,
        oracle: ChildOracleCount { nodes: 1, probe_cells: 3, added: 1, refused: 0, still: 0, rects: 2 },
    };
    let mut cache = ChildCache::default();
    // The first adopted pays; a copy pays nothing and is the first one's matrix and LP.
    let first = cache.adopt("a".into(), Some(fill(9, Ok(Ok(vec![0.5])))));
    assert_eq!((first.cells, first.requests, first.oracle.added), (9, 2, 1));
    let copy = cache.adopt("a".into(), Some(fill(7, Ok(Ok(vec![0.25])))));
    assert_eq!((copy.cells, copy.requests, copy.folded, copy.oracle.nodes, copy.oracle.probe_cells), (0, 0, 0, 0, 0));
    assert_eq!(copy.oracle.rects, 0);
    assert_eq!(copy.filled.got.as_ref().unwrap().as_ref().unwrap(), &vec![0.5]);
    assert_eq!(copy.eq.as_ref().map(|e| e.value), first.eq.as_ref().map(|e| e.value));
    let again = cache.adopt("a".into(), None);
    assert_eq!(again.cells, 0);
    assert_eq!(cache.saved_cells, 9 + 9);
    // A refusal is kept (the copy is refused too) and saves nothing: the read never charges
    // a refused child's cells. A fault is not kept.
    cache.adopt("r".into(), Some(fill(4, Ok(Err("no".into())))));
    assert!(matches!(cache.adopt("r".into(), None).filled.got, Ok(Err(_))));
    cache.adopt("f".into(), Some(fill(4, Err(json!({ "fault": "x" })))));
    assert!(!cache.fills.contains_key("f"));
    assert_eq!((cache.hits, cache.misses, cache.saved_cells), (3, 3, 9 + 9));
}

#[test]
fn the_child_oracle_reads_its_settings() {
    assert_eq!(ChildOracle::from_json(None).unwrap(), None);
    assert_eq!(ChildOracle::from_json(Some(&Value::Null)).unwrap(), None);
    let got = ChildOracle::from_json(Some(&json!({ "base": 6, "pool": 12, "rounds": 1 }))).unwrap().unwrap();
    assert_eq!(got, ChildOracle { base: 6, pool: 12, rounds: 1, tol: CHILD_ORACLE_TOL });
    for bad in [
        json!({ "base": 0, "pool": 12, "rounds": 1 }),
        json!({ "base": 6, "pool": 5, "rounds": 1 }),
        json!({ "base": 6, "pool": 12, "rounds": 0 }),
        json!({ "base": 6, "pool": 12, "rounds": 1, "tol": -1.0 }),
        json!({ "base": 6, "pool": 12 }),
    ] {
        assert!(ChildOracle::from_json(Some(&bad)).is_err(), "{bad}");
    }
}

#[test]
fn the_heap_opens_the_largest_bound_first_and_the_first_met_on_a_tie() {
    let mut heap = BinaryHeap::new();
    heap.push(Open { bound: 0.5, order: 2, at: Some(2), inherited: None });
    heap.push(Open { bound: 0.9, order: 3, at: Some(3), inherited: None });
    heap.push(Open { bound: 0.5, order: 1, at: Some(1), inherited: None });
    let order: Vec<usize> = std::iter::from_fn(|| heap.pop()).map(|o| o.at.unwrap()).collect();
    assert_eq!(order, vec![3, 1, 2]);
}

#[test]
fn root_pair_for_uses_each_worlds_own_action_slots() {
    use crate::id::Id;
    let mv = |id: &str, idx: usize| -> SideAct {
        vec![
            Act::Move { slot: 0, index: idx, move_id: Id::new(id), target: Some(1), mega: false },
            Act::Pass { slot: 1 },
        ]
    };
    let sw = |party_slot: usize| -> SideAct {
        vec![
            Act::Switch { slot: 0, party: party_slot, species: Id::new("incineroar") },
            Act::Pass { slot: 1 },
        ]
    };
    let w0 = vec![mv("earthpower", 1), mv("protect", 2), sw(2)];
    let w1 = vec![mv("magmastorm", 1), mv("protect", 4), sw(3)];
    let (union, avail, world_cols) = union_menus(&[w0.clone(), w1.clone()]);
    assert_eq!(union.len(), 4); // earthpower, protect, switch(incineroar), magmastorm
    let root = Root {
        side: 0,
        own: vec![mv("closecombat", 1)],
        other: union,
        comps: Vec::new(),
        w: vec![0.5, 0.5],
        prices: Vec::new(),
        eq: Eq { value: 0.5, row_loss: vec![0.0], col_loss: vec![], x: vec![1.0], ys: vec![] },
        children: BTreeMap::new(),
        refused: BTreeSet::new(),
        solves: 0,
        avail: Some(avail),
        world_cols: Some(world_cols),
        world_menus: Some(vec![w0, w1]),
    };
    // Union col 1 is `protect`: world 0 uses index 2, world 1 uses index 4.
    let p0 = root.pair_for(0, 0, 1);
    let p1 = root.pair_for(1, 0, 1);
    assert!(matches!(&p0[1][0], Act::Move { index: 2, .. }));
    assert!(matches!(&p1[1][0], Act::Move { index: 4, .. }));
    // Union col 2 is switch to incineroar: world 0 uses party slot 2, world 1 uses party slot 3.
    let s0 = root.pair_for(0, 0, 2);
    let s1 = root.pair_for(1, 0, 2);
    assert!(matches!(&s0[1][0], Act::Switch { party: 2, .. }));
    assert!(matches!(&s1[1][0], Act::Switch { party: 3, .. }));
}

/// The swap oracle's cells keyed by interned ids (`Oracle::intern`) answer what the cells keyed
/// by the two choice texts answered: the same pairs known, the same lines, over asks that
/// repeat and overwrite cells and actions never asked.
#[test]
fn the_oracle_keys_its_cells_by_ids_as_it_keyed_them_by_texts() {
    let reg = crate::encoded_node::tests::reg();
    let value = crate::encoded_node::tests::request_json(&reg, 40);
    let pos = Position::from_json(&value["position"]);
    let lists = [crate::legal::legal_pool(&reg, &pos, 0), crate::legal::legal_pool(&reg, &pos, 1)];
    assert!(lists[0].len() >= 4 && lists[1].len() >= 4, "{} {}", lists[0].len(), lists[1].len());
    let mut oracle = Oracle {
        candidates: [Vec::new(), Vec::new()],
        ids: HashMap::new(),
        known: HashMap::new(),
        dropped: [HashSet::new(), HashSet::new()],
        left: HashSet::new(),
        cap: 0,
        stalled: false,
        probes: 0,
        probed: 0,
        widened: 0,
        swapped: 0,
    };
    let mut by_text: HashMap<(String, String), Vec<f64>> = HashMap::new();
    let mut rng = 12345u64;
    let mut next = |n: usize| {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (rng >> 33) as usize % n
    };
    for ask in 0..40 {
        let rows: Vec<&SideAct> = (0..1 + next(4)).map(|_| &lists[0][next(lists[0].len() - 1)]).collect();
        let cols: Vec<&SideAct> = (0..1 + next(5)).map(|_| &lists[1][next(lists[1].len() - 1)]).collect();
        let row_ids: Vec<u32> = rows.iter().map(|a| oracle.intern(a)).collect();
        let col_ids: Vec<u32> = cols.iter().map(|b| oracle.intern(b)).collect();
        for (r, a) in rows.iter().enumerate() {
            for (c, b) in cols.iter().enumerate() {
                let line = vec![ask as f64, (r * 7 + c) as f64];
                by_text.insert((choice(a), choice(b)), line.clone());
                oracle.known.insert((row_ids[r], col_ids[c]), line);
            }
        }
    }
    let mut seen = 0;
    for a in &lists[0] {
        for b in &lists[1] {
            let (ia, ib) = (oracle.id(a), oracle.id(b));
            let want = by_text.get(&(choice(a), choice(b)));
            assert_eq!(oracle.known_ids(ia, ib), want.is_some());
            if let Some(line) = want {
                assert_eq!(&oracle.known[&(ia.unwrap(), ib.unwrap())], line);
                seen += 1;
            }
        }
    }
    assert_eq!(seen, by_text.len());
    // Each side's last action was never asked: no id, nothing known.
    for list in &lists {
        let last = &list[list.len() - 1];
        if list.iter().filter(|a| choice(a) == choice(last)).count() == 1 {
            assert!(oracle.id(last).is_none());
        }
    }
}

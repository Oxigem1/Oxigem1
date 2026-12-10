use super::*;
use crate::perft::CASES;

fn game(fen: &str) -> Game {
    Game::new(Position::from_fen(fen).unwrap())
}

fn at_depth(fen: &str, depth: u32) -> SearchResult {
    let limits = Limits {
        depth: Some(depth),
        ..Limits::default()
    };
    search(&game(fen), &limits)
}

fn best(result: &SearchResult) -> String {
    result.best_move.unwrap().to_string()
}

#[test]
fn contempt_makes_a_draw_bad_for_the_own_side() {
    let root = game("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    let limits = Limits {
        contempt: 20,
        ..Limits::default()
    };
    let table = Table::new(1);
    let searcher = Searcher::new(&root, &limits, &table);
    let black = Position::from_fen("4k3/8/8/8/8/8/8/4K3 b - - 0 1").unwrap();
    assert_eq!(searcher.draw_score(root.position()), -20);
    assert_eq!(searcher.draw_score(&black), 20);
    // Without contempt a draw is exactly 0.
    let limits = Limits::default();
    let searcher = Searcher::new(&root, &limits, &table);
    assert_eq!(searcher.draw_score(&black), 0);
}

#[test]
fn finds_mates() {
    let result = at_depth("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", 4);
    assert_eq!((best(&result).as_str(), result.score), ("a1a8", MATE - 1));
    let result = at_depth("7k/8/8/8/8/8/R7/1R2K3 w - - 0 1", 4);
    assert_eq!(result.score, MATE - 3);
}

#[test]
fn handles_finished_games() {
    let mate = at_depth("R5k1/5ppp/8/8/8/8/8/4K3 b - - 0 1", 3);
    assert_eq!((mate.best_move, mate.score), (None, -MATE));
    let stalemate = at_depth("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 3);
    assert_eq!((stalemate.best_move, stalemate.score), (None, 0));
}

#[test]
fn does_not_take_a_protected_pawn_with_the_queen() {
    // At depth 1 only quiescence can see the recapture.
    let result = at_depth("4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1", 1);
    assert_ne!(best(&result), "d1d5");
}

#[test]
fn losing_side_repeats_position_for_a_draw() {
    // The queen gives endless checks; black would otherwise win easily.
    let mut g = game("6k1/5p1p/6p1/8/8/1q6/r4r2/4Q2K w - - 0 1");
    for text in ["e1e8", "g8g7", "e8e5", "g7g8", "e5e8"] {
        let mv = legal_moves(g.position())
            .into_iter()
            .find(|m| m.to_string() == text)
            .unwrap();
        assert!(g.play(mv));
    }
    let limits = Limits {
        depth: Some(3),
        ..Limits::default()
    };
    // Only legal move; the position after it has been seen before.
    assert_eq!(search(&g, &limits).score, 0);
}

/// Reference without pruning: alpha-beta must give the same score.
fn minimax(s: &mut Searcher, pos: &Position, mut depth: u32, ply: usize) -> i32 {
    let in_check = pos.in_check(pos.side);
    if in_check {
        depth += 1;
    }
    if depth == 0 {
        return s.quiescence(pos, ply, -INFINITY, INFINITY);
    }
    if ply > 0 && s.is_draw(pos) {
        return 0;
    }
    let mut best = -INFINITY;
    for mv in pseudo_legal_moves(pos) {
        if let Some(next) = pos.make_move(mv) {
            s.path.push(pos.hash());
            best = best.max(-minimax(s, &next, depth - 1, ply + 1));
            s.path.pop();
        }
    }
    if best == -INFINITY {
        return no_moves_score(in_check, ply);
    }
    best
}

#[test]
fn pruning_does_not_change_the_score() {
    for (name, fen, _) in CASES {
        let root = game(fen);
        // The root itself gets no check extension.
        if root.position().in_check(root.position().side) {
            continue;
        }
        for depth in 1..=2 {
            let limits = Limits::default();
            let table = Table::new(1);
            let mut reference = Searcher::new(&root, &limits, &table);
            let expected = minimax(&mut reference, root.position(), depth, 0);
            // Forward pruning may change the score on purpose.
            let limits = Limits {
                depth: Some(depth),
                ..Limits::default()
            };
            let table = Table::new(1);
            let mut searcher = Searcher::new(&root, &limits, &table);
            searcher.forward_pruning = false;
            let score = searcher.run_mut(&mut |_| {}).score;
            assert_eq!(score, expected, "{name}, depth {depth}");
        }
    }
}

#[test]
fn respects_the_time_limit() {
    let limits = Limits {
        time: Some(Duration::from_millis(50)),
        ..Limits::default()
    };
    let start = Instant::now();
    let result = search(&Game::new(Position::start()), &limits);
    assert!(start.elapsed() < Duration::from_millis(500));
    assert!(result.best_move.is_some());
}

fn clock_search(fen: &str) -> Duration {
    let limits = Limits {
        time: Some(Duration::from_secs(40)),
        soft_time: Some(Duration::from_secs(10)),
        ..Limits::default()
    };
    let start = Instant::now();
    assert!(search(&game(fen), &limits).best_move.is_some());
    start.elapsed()
}

#[test]
fn only_legal_move_is_played_at_once() {
    let time = clock_search("7k/8/8/8/8/8/6q1/7K w - - 0 1");
    assert!(time < Duration::from_millis(50));
}

#[test]
fn clear_move_is_played_quickly() {
    // Takes a free pawn: 1. Nf3 e5 2. Nxe5
    let time = clock_search("rnbqkbnr/pppp1ppp/8/4p3/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 0 2");
    // Uses well under the planned 10 seconds. With better move ordering
    // the other moves look a bit closer, so it takes about one more depth
    // (about 5.3 s) before it is sure.
    assert!(time < Duration::from_secs(7), "{time:?}");
}

#[test]
fn several_threads_find_legal_moves_and_mates() {
    for threads in [2, 4] {
        let limits = Limits {
            depth: Some(6),
            threads,
            ..Limits::default()
        };
        for (name, fen, _) in CASES {
            let g = game(fen);
            let result = search(&g, &limits);
            let mv = result.best_move.expect("a move");
            assert!(legal_moves(g.position()).contains(&mv), "{name}: {mv}");
        }
        let mate = search(&game("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"), &limits);
        assert_eq!((best(&mate).as_str(), mate.score), ("a1a8", MATE - 1));
    }
}

#[test]
fn node_limit_means_one_thread() {
    let limits = |threads| Limits {
        nodes: Some(20_000),
        threads,
        ..Limits::default()
    };
    let g = game(CASES[1].1);
    // One thread with a node limit is deterministic, so the results agree.
    let one = search(&g, &limits(1));
    let many = search(&g, &limits(8));
    assert_eq!((one.best_move, one.nodes), (many.best_move, many.nodes));
}

#[test]
fn stop_flag_still_gives_a_move() {
    let limits = Limits {
        stop: Some(Arc::new(AtomicBool::new(true))),
        ..Limits::default()
    };
    let result = search(&Game::new(Position::start()), &limits);
    assert!(result.best_move.is_some());
    assert_eq!(result.depth, 1);
}

#[test]
fn pondering_ignores_the_clock_until_ponderhit() {
    let ponder = Arc::new(Ponder::new());
    let limits = Limits {
        time: Some(Duration::from_millis(100)),
        soft_time: Some(Duration::from_millis(50)),
        ponder: Some(ponder.clone()),
        threads: 2,
        ..Limits::default()
    };
    let start = Instant::now();
    let result = std::thread::scope(|scope| {
        let search = scope.spawn(|| search(&game(CASES[1].1), &limits));
        std::thread::sleep(Duration::from_millis(600));
        // Still searching, although the time is long over.
        assert!(!search.is_finished());
        ponder.hit();
        search.join().unwrap()
    });
    assert!(!ponder.is_pondering() && result.best_move.is_some());
    // After the hit the normal limit (100 ms) counts, plus some slack.
    assert!(start.elapsed() < Duration::from_millis(1100), "{:?}", start.elapsed());
}

/// Ponder miss as lichess-bot does it: "go ponder" on the expected
/// position, then "stop", then a new search of the real position with
/// the same table. Position from the game against PieBot before 42...Kf7,
/// where the rook d6 is pinned and only the king protects it.
#[test]
fn ponder_miss_does_not_spoil_the_next_search() {
    const REAL: &str = "3n4/4k1pp/1P1r1p2/2Q1pb2/8/1N6/P4P1P/K7 b - - 0 42";
    // The expected reply was a different queen move.
    const EXPECTED: &str = "3n4/4k1pp/1P1r1p2/Q3pb2/8/1N6/P4P1P/K7 b - - 0 42";
    let table = Table::new(32);
    let clock = crate::time::plan_move(Duration::from_secs(20), Duration::ZERO, None);
    let stop = Arc::new(AtomicBool::new(false));
    let pondering = Limits {
        time: Some(clock.hard),
        soft_time: Some(clock.soft),
        stop: Some(stop.clone()),
        ponder: Some(Arc::new(Ponder::new())),
        threads: 2,
        contempt: 20,
        ..Limits::default()
    };
    std::thread::scope(|scope| {
        let search = scope.spawn(|| search_with(&game(EXPECTED), &pondering, &table, &mut |_| {}));
        std::thread::sleep(Duration::from_millis(400));
        stop.store(true, Ordering::Relaxed);
        assert!(search.join().unwrap().best_move.is_some());
    });
    let real = Limits {
        time: Some(clock.hard),
        soft_time: Some(clock.soft),
        stop: Some(Arc::new(AtomicBool::new(false))),
        threads: 2,
        contempt: 20,
        ..Limits::default()
    };
    let result = search_with(&game(REAL), &real, &table, &mut |_| {});
    let mv = result.best_move.expect("a move").to_string();
    assert!(legal_moves(&Position::from_fen(REAL).unwrap()).iter().any(|m| m.to_string() == mv));
    assert_ne!(mv, "e7f7");
    assert!(result.score > -300, "{mv} {}", result.score);
}

/// A small network with fixed pseudo-random weights.
fn test_network(hidden: usize, buckets: usize) -> Arc<Network> {
    let mut state = 99u64;
    let mut value = |limit: u64| {
        (crate::types::next_random(&mut state) % (2 * limit + 1)) as i32 - limit as i32
    };
    let inputs = crate::nnue::INPUTS;
    let w1 = (0..inputs * hidden).map(|_| value(40) as i16).collect();
    let b1 = (0..hidden).map(|_| value(60) as i16).collect();
    let w2 = (0..buckets * 2 * hidden).map(|_| value(120) as i16).collect();
    let b2 = (0..buckets).map(|_| value(2000)).collect();
    Arc::new(
        Network::from_parts(hidden, buckets, crate::nnue::QB_DEFAULT, 400, 1000, w1, b1, w2, b2)
            .unwrap(),
    )
}

/// Searches with a network over the perft positions (castling, en
/// passant, promotions, null moves in the search). In the tests every
/// network evaluation checks that the updated accumulator is exactly the
/// one computed from scratch (debug_assert in NnueStack::evaluate).
#[test]
fn network_search_keeps_the_accumulators_exact() {
    let net = test_network(32, 8);
    for (_, fen, _) in CASES {
        let limits = Limits {
            depth: Some(5),
            nnue: Some(net.clone()),
            ..Limits::default()
        };
        let result = search(&game(fen), &limits);
        let pos = Position::from_fen(fen).unwrap();
        assert!(legal_moves(&pos).contains(&result.best_move.unwrap()));
        assert!(result.score.abs() < MATE_THRESHOLD || result.score.abs() > MATE - 100);
    }
}

#[test]
fn network_search_finds_mates_with_threads() {
    let net = test_network(16, 1);
    let limits = Limits {
        depth: Some(4),
        threads: 2,
        nnue: Some(net),
        ..Limits::default()
    };
    let result = search(&game("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1"), &limits);
    assert_eq!(best(&result), "a1a8");
    assert_eq!(result.score, MATE - 1);
}

/// The levels keep their own evaluation even if a network is given.
#[test]
fn levels_ignore_the_network() {
    let fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3";
    let level = Limits {
        depth: Some(6),
        level_eval: true,
        ..Limits::default()
    };
    let with_net = Limits {
        nnue: Some(test_network(16, 1)),
        ..level.clone()
    };
    let (a, b) = (search(&game(fen), &level), search(&game(fen), &with_net));
    assert_eq!((a.best_move, a.score, a.nodes), (b.best_move, b.score, b.nodes));
}

/// The small real tables in tests/syzygy (KPvK with DTZ, the 3-piece
/// WDL tables a promotion leads to).
fn test_tables() -> Syzygy {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/syzygy");
    Syzygy {
        tables: Arc::new(Tablebases::open(dir)),
        probe_depth: Syzygy::DEFAULT_PROBE_DEPTH,
        rule50: true,
        probe_limit: Syzygy::DEFAULT_PROBE_LIMIT,
    }
}

#[test]
fn tables_keep_the_quickest_win_near_the_fifty_move_limit() {
    let tb = test_tables();
    let (relaxed, score) = table_root_moves(&game("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1"), &tb).unwrap();
    assert_eq!(score, TB_WIN - 1);
    let (tight, _) = table_root_moves(&game("4k3/8/4K3/4P3/8/8/8/8 w - - 97 80"), &tb).unwrap();
    assert!(!tight.is_empty() && tight.len() <= relaxed.len());
    assert!(tight.iter().all(|m| relaxed.contains(m)));
    // Every kept move still wins.
    for mv in relaxed {
        let next = game("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1").position().make_move(mv).unwrap();
        assert!(tb.tables.probe_wdl(&next).unwrap() < 0, "{mv}");
    }
    // Drawn: only drawing moves, shown as 0.
    let (_, draw) = table_root_moves(&game("8/8/8/8/8/k7/P7/K7 w - - 0 1"), &tb).unwrap();
    assert_eq!(draw, 0);
}

#[test]
fn tables_win_a_pawn_endgame_in_time() {
    let limits = Limits {
        depth: Some(5),
        syzygy: Some(test_tables()),
        ..Limits::default()
    };
    for fen in ["4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", "8/8/8/8/4p3/4k3/8/4K3 b - - 0 1"] {
        let mut g = game(fen);
        let winner = g.position().side;
        let mut plies = 0;
        loop {
            let pos = *g.position();
            if legal_moves(&pos).is_empty() {
                assert!(pos.in_check(pos.side) && pos.side != winner, "{fen}: no mate");
                break;
            }
            assert!(pos.halfmove_clock < 100 && plies < 150, "{fen}: too slow");
            let result = search(&g, &limits);
            assert!(g.play(result.best_move.unwrap()));
            plies += 1;
        }
    }
}

#[test]
fn levels_ignore_the_tables() {
    let fen = "4k3/8/4K3/4P3/8/8/8/8 w - - 0 1";
    let level = Limits {
        depth: Some(6),
        level_eval: true,
        ..Limits::default()
    };
    let with_tables = Limits {
        syzygy: Some(test_tables()),
        ..level.clone()
    };
    let (a, b) = (search(&game(fen), &level), search(&game(fen), &with_tables));
    assert_eq!((a.best_move, a.score, a.nodes, b.tb_hits), (b.best_move, b.score, b.nodes, 0));
}

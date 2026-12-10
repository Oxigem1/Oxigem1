use engine::arena::{MatchSettings, OPENING_PLIES, parse_options, run_match};
use engine::datagen::{
    DEFAULT_CHUNK_POSITIONS, DEFAULT_NODES, DatagenSettings, run_datagen, summarize,
};
use engine::movegen::legal_moves;
use engine::perft::{CASES, EDGE_CASES, divide, perft};
use engine::play::{TimeControl, play};
use engine::position::Position;
use engine::sprt::{SprtSettings, default_concurrency, run_sprt};
use engine::time::game_time;
use engine::types::Color;
use engine::uci;
use std::process::ExitCode;
use std::time::{Duration, Instant};

const USAGE: &str = "Usage:
  engine [uci]                 talk UCI (for chess programs)
  engine board [FEN]           show a position and its legal moves
  engine play [white|black] [TIME]
                               play against the engine
                               TIME: 5 = 5 seconds per engine move (default 1),
                               10m = clock with 10 minutes per side (1m to 180m)
  engine match --opponent NAME [--games N] [--ms N] [--opponent-ms N] [--clock SECONDS] [--inc MS]
                               [--random-moves N] [--level ELO] [--opponent-level ELO]
                               [--threads N] [--concurrency N]
                               [--options \"Name=Value;...\"] [--opponent-options \"Name=Value;...\"]
                               test games against an earlier version
                               NAME: baseline, 3.1.2, a git commit (e.g. HEAD), self,
                               or the path of another UCI program (e.g. Stockfish)
                               --level: play at a strength level (200 to 2000)
                               --opponent-level: the same for the opponent (UCI_Elo)
                               default: 40 games, 100 ms per move for both sides
  engine sprt --opponent NAME [--ms N] [--elo0 E] [--elo1 E] [--alpha A] [--beta B]
                               [--games N] [--concurrency N] [--book-plies N]
                               [--clock SECONDS] [--inc MS] [--min-games N]
                               [--threads N] [--opponent-threads N]
                               [--options \"Name=Value;...\"] [--opponent-options \"Name=Value;...\"]
                               test until it is clear whether the current version
                               is better (SPRT); openings from the book, each with
                               both colors. Default: 100 ms per move, elo0 0, elo1 10,
                               alpha and beta 0.05, at most 4000 games, all cores
                               but two, 8 book plies.
                               For \"not worse\": --elo0 -10 --elo1 0
  engine makebook OUTPUT LIST...
                               build the opening book from opening lists
  engine perft DEPTH [FEN]     count move sequences, split by first move
  engine perfttest             run all perft tests at full depth
  engine bench [DEPTH] [--evalfile FILE | --classic]
                               speed test: fixed positions to a fixed depth (default 10)
                               with the built-in network; --evalfile: that network
                               (format OXQNN002), --classic: hand-written evaluation.
                               The last lines show time, nodes and nodes per second.
  engine datagen [--positions N] [--threads N] [--nodes N] [--dir FOLDER] [--chunk N]
                 [--evalfile FILE | --classic] [--low-priority]
                               training data for a neural network: Oxigem plays
                               itself and keeps quiet positions with score and
                               result. Default: 500000000 positions, all cores
                               but two, 5000 nodes per move, folder
                               daten_gen2 (next to engine/), 1000000 positions per chunk
                               file (finished chunks: .bin), evaluation with the
                               built-in network (--evalfile: another network,
                               --classic: hand-written evaluation, as in daten\\).
                               --low-priority: low process priority, the PC stays usable.
                               A folder only takes data of one evaluation.
                               Can be stopped (Ctrl+C) and started again: it goes on.
  engine tbprobe [--syzygy FOLDERS] [FEN]
                               look up a position in the Syzygy endgame tables
                               (default folder: syzygy, next to engine/)
  engine tbcheck [--syzygy FOLDERS] [N]
                               self-check of the tables: N random positions
                               (default 100000) must fit the results of their moves
  engine datacheck [--dir FOLDER]
                               checks the training data and shows a few positions";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn run(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        None | Some("uci") => uci::run().map_err(|e| e.to_string()),
        Some("board") => show_board(&args[1..]),
        Some("play") => run_play(&args[1..]),
        Some("match") => run_match_command(&args[1..]),
        Some("sprt") => run_sprt_command(&args[1..]),
        Some("makebook") => make_book(&args[1..]),
        Some("perft") => run_perft(&args[1..]),
        Some("perfttest") => run_perft_tests(),
        Some("bench") => run_bench(&args[1..]),
        Some("datagen") => run_datagen_command(&args[1..]),
        Some("datacheck") => run_datacheck(&args[1..]),
        Some("tbprobe") => run_tbprobe(&args[1..]),
        Some("tbcheck") => run_tbcheck(&args[1..]),
        _ => Err(USAGE.into()),
    }
}

fn read_position(fen_args: &[String]) -> Result<Position, String> {
    if fen_args.is_empty() {
        Ok(Position::start())
    } else {
        Position::from_fen(&fen_args.join(" "))
    }
}

fn show_board(args: &[String]) -> Result<(), String> {
    let pos = read_position(args)?;
    let moves: Vec<String> = legal_moves(&pos).iter().map(|m| m.to_string()).collect();
    println!("{pos}\nFEN: {}", pos.to_fen());
    println!(
        "{:?} to move, {} legal moves:\n{}",
        pos.side,
        moves.len(),
        moves.join(" ")
    );
    Ok(())
}

fn run_play(args: &[String]) -> Result<(), String> {
    let human = match args.first().map(String::as_str) {
        None | Some("white") => Color::White,
        Some("black") => Color::Black,
        _ => return Err(USAGE.into()),
    };
    let control = match args.get(1) {
        None => TimeControl::PerMove(Duration::from_secs(1)),
        Some(text) => parse_time_control(text)?,
    };
    play(human, control).map_err(|e| e.to_string())
}

fn parse_time_control(text: &str) -> Result<TimeControl, String> {
    if let Some(minutes) = text.strip_suffix('m') {
        let minutes = minutes.parse().map_err(|_| USAGE)?;
        return game_time(minutes).map(TimeControl::Clock);
    }
    let seconds: f64 = text.parse().map_err(|_| USAGE)?;
    if !(0.01..=3600.0).contains(&seconds) {
        return Err("seconds must be between 0.01 and 3600".into());
    }
    Ok(TimeControl::PerMove(Duration::from_secs_f64(seconds)))
}

fn run_match_command(args: &[String]) -> Result<(), String> {
    let mut opponent = None;
    let (mut games, mut new_ms, mut opponent_ms) = (40, 100, None);
    let (mut clock, mut increment_ms) = (None, 0);
    let mut opening_plies = OPENING_PLIES;
    let (mut new_elo, mut opponent_elo) = (None, None);
    let (mut threads, mut concurrency) = (1, None);
    let (mut new_options, mut opponent_options) = (Vec::new(), Vec::new());
    for pair in args.chunks(2) {
        let [name, value] = pair else {
            return Err(USAGE.into());
        };
        match name.as_str() {
            "--opponent" => opponent = Some(value.clone()),
            "--games" => games = value.parse().map_err(|_| USAGE)?,
            "--ms" => new_ms = value.parse().map_err(|_| USAGE)?,
            "--opponent-ms" => opponent_ms = Some(value.parse().map_err(|_| USAGE)?),
            "--random-moves" => opening_plies = value.parse().map_err(|_| USAGE)?,
            "--clock" => clock = Some(value.parse().map_err(|_| USAGE)?),
            "--inc" => increment_ms = value.parse().map_err(|_| USAGE)?,
            "--level" => new_elo = Some(value.clone()),
            "--opponent-level" => opponent_elo = Some(value.clone()),
            "--threads" => threads = value.parse().map_err(|_| USAGE)?,
            "--concurrency" => concurrency = Some(value.parse().map_err(|_| USAGE)?),
            "--options" => new_options = parse_options(value)?,
            "--opponent-options" => opponent_options = parse_options(value)?,
            _ => return Err(USAGE.into()),
        }
    }
    let settings = MatchSettings {
        opponent: opponent.ok_or(USAGE)?,
        games,
        new_ms,
        opponent_ms: opponent_ms.unwrap_or(new_ms),
        clock,
        increment_ms,
        opening_plies,
        book_openings: false,
        no_book: false,
        new_elo,
        opponent_elo,
        new_threads: threads,
        opponent_threads: 1,
        new_options,
        opponent_options,
        // With several threads one game at a time, so that games do not
        // take computing time from each other.
        concurrency: concurrency.unwrap_or(if threads > 1 { 1 } else { 0 }),
    };
    if settings.games == 0 || threads == 0 || clock == Some(0) {
        return Err(USAGE.into());
    }
    run_match(&settings)
}

fn run_sprt_command(args: &[String]) -> Result<(), String> {
    let mut s = SprtSettings {
        opponent: String::new(),
        ms: 100,
        clock: None,
        increment_ms: 0,
        min_games: 0,
        elo0: 0.0,
        elo1: 10.0,
        alpha: 0.05,
        beta: 0.05,
        max_games: 4000,
        concurrency: default_concurrency(),
        opening_plies: 8,
        threads: 1,
        opponent_threads: 1,
        options: Vec::new(),
        opponent_options: Vec::new(),
    };
    for pair in args.chunks(2) {
        let [name, value] = pair else {
            return Err(USAGE.into());
        };
        let number = || value.parse::<f64>().map_err(|_| USAGE.to_string());
        match name.as_str() {
            "--opponent" => s.opponent = value.clone(),
            "--ms" => s.ms = value.parse().map_err(|_| USAGE)?,
            "--clock" => s.clock = Some(value.parse().map_err(|_| USAGE)?),
            "--inc" => s.increment_ms = value.parse().map_err(|_| USAGE)?,
            "--min-games" => s.min_games = value.parse().map_err(|_| USAGE)?,
            "--elo0" => s.elo0 = number()?,
            "--elo1" => s.elo1 = number()?,
            "--alpha" => s.alpha = number()?,
            "--beta" => s.beta = number()?,
            "--games" => s.max_games = value.parse().map_err(|_| USAGE)?,
            "--concurrency" => s.concurrency = value.parse().map_err(|_| USAGE)?,
            "--book-plies" => s.opening_plies = value.parse().map_err(|_| USAGE)?,
            "--threads" => s.threads = value.parse().map_err(|_| USAGE)?,
            "--opponent-threads" => s.opponent_threads = value.parse().map_err(|_| USAGE)?,
            "--options" => s.options = parse_options(value)?,
            "--opponent-options" => s.opponent_options = parse_options(value)?,
            _ => return Err(USAGE.into()),
        }
    }
    let valid = |p: f64| p > 0.0 && p < 0.5;
    if s.opponent.is_empty()
        || s.elo1 <= s.elo0
        || !valid(s.alpha)
        || !valid(s.beta)
        || s.max_games < 2
        || s.concurrency == 0
        || s.threads == 0
        || s.opponent_threads == 0
        || s.clock == Some(0)
    {
        return Err(USAGE.into());
    }
    run_sprt(&s).map(|_| ())
}

/// Positions for the speed test: the perft positions and some middle games.
const BENCH_FENS: [&str; 6] = [
    "r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N2N2/PP2BPPP/R1BQ1RK1 w - - 0 9",
    "r2q1rk1/1b1nbppp/p2ppn2/1p6/3NPP2/1BN1B3/PPP1Q1PP/R4RK1 w - - 0 12",
    "2rq1rk1/pp1bppbp/3p1np1/n7/3NP3/1BN1BP2/PPPQ2PP/2KR3R w - - 0 12",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/5pk1/6p1/2p4p/2P1P2P/1P3PK1/8/8 w - - 0 40",
    "6k1/5p2/3q2p1/p2p3p/P2Pr3/1Q3P1P/6P1/2R3K1 b - - 0 35",
];

/// Searches fixed positions to a fixed depth: the node count shows whether the
/// search changed, the speed whether it got faster.
/// Without options it measures what plays at full strength: the built-in
/// network. The last lines are the totals, so that testers can read the
/// node count (the "bench signature") from the end of the output.
fn run_bench(args: &[String]) -> Result<(), String> {
    let (mut depth, mut net_file, mut classic) = (10, None, false);
    let mut words = args.iter();
    while let Some(word) = words.next() {
        match word.as_str() {
            "--evalfile" => net_file = Some(words.next().ok_or(USAGE)?),
            "--classic" => classic = true,
            d => depth = d.parse().ok().filter(|&d| d >= 1).ok_or(USAGE)?,
        }
    }
    if classic && net_file.is_some() {
        return Err(USAGE.into());
    }
    let network = if classic {
        println!("Evaluation: hand-written (no network)");
        None
    } else {
        let (name, net) = match net_file {
            Some(file) => {
                let bytes = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
                let net = engine::nnue::Network::from_bytes(&bytes)?;
                (file.as_str(), std::sync::Arc::new(net))
            }
            None => (engine::nnue::BUILTIN_NAME, engine::nnue::builtin()?),
        };
        println!(
            "Network {name}: width {}, buckets {}, {}",
            net.hidden,
            net.buckets,
            if engine::nnue::simd::uses_avx2() {
                "AVX2"
            } else {
                "plain loops (no AVX2)"
            }
        );
        Some(net)
    };
    let fens = CASES.iter().map(|(_, fen, _)| *fen).chain(BENCH_FENS);
    let (mut nodes, start) = (0, Instant::now());
    for fen in fens {
        let game = engine::game::Game::new(Position::from_fen(fen)?);
        let limits = engine::search::Limits {
            depth: Some(depth),
            nnue: network.clone(),
            ..Default::default()
        };
        nodes += engine::search::search(&game, &limits).nodes;
    }
    let elapsed = start.elapsed();
    let seconds = elapsed.as_secs_f64();
    println!(
        "Bench depth {depth}: {nodes} nodes, {seconds:.2} s, {:.0} nodes per second",
        nodes as f64 / seconds
    );
    // Only for another network file: compare its speed with the
    // hand-written evaluation.
    if let (Some(net), Some(_)) = (&network, net_file) {
        evaluation_speed(net);
    }
    println!("===========================");
    println!("Total time (ms) : {}", elapsed.as_millis());
    println!("Nodes searched  : {nodes}");
    println!("Nodes/second    : {:.0}", nodes as f64 / seconds);
    Ok(())
}

/// Evaluations per second on the same positions (every position after one
/// move from the bench positions): the hand-written evaluation against the
/// network, which updates the parent's accumulator as the search does.
fn evaluation_speed(net: &engine::nnue::Network) {
    use engine::movegen::legal_moves;
    let mut pairs = Vec::new();
    for fen in CASES.iter().map(|(_, fen, _)| *fen).chain(BENCH_FENS) {
        let Ok(parent) = Position::from_fen(fen) else { continue };
        for mv in legal_moves(&parent) {
            if let Some(child) = parent.make_move(mv) {
                pairs.push((parent, child));
            }
        }
    }
    let rounds = 200;
    let count = (pairs.len() * rounds) as f64;
    let mut check = 0i64;
    let start = Instant::now();
    for _ in 0..rounds {
        for (_, child) in &pairs {
            check += i64::from(engine::eval::evaluate(std::hint::black_box(child)));
        }
    }
    let classic = count / start.elapsed().as_secs_f64();
    let parents: Vec<_> = pairs.iter().map(|(p, _)| net.refresh(p)).collect();
    let mut acc = parents[0].clone();
    let start = Instant::now();
    for _ in 0..rounds {
        for ((parent, child), parent_acc) in pairs.iter().zip(&parents) {
            acc.copy_from(parent_acc);
            acc.update(net, parent, std::hint::black_box(child));
            check += i64::from(net.evaluate_with(&acc, child.side, child.all().count_ones()));
        }
    }
    let network = count / start.elapsed().as_secs_f64();
    std::hint::black_box(check);
    println!(
        "Evaluations per second ({} positions): without network {:.2} M, with network {:.2} M (network takes {:.1} times as long)",
        pairs.len(),
        classic / 1e6,
        network / 1e6,
        classic / network
    );
}

/// Search depth used to check the book moves.
const BOOK_CHECK_DEPTH: u32 = 10;

fn make_book(args: &[String]) -> Result<(), String> {
    let [output, lists @ ..] = args else {
        return Err(USAGE.into());
    };
    let texts = lists
        .iter()
        .map(|path| std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    let book = engine::book::build(&texts, BOOK_CHECK_DEPTH, threads)?;
    std::fs::write(output, book).map_err(|e| format!("{output}: {e}"))
}

fn run_perft(args: &[String]) -> Result<(), String> {
    let depth: u32 = args
        .first()
        .and_then(|s| s.parse().ok())
        .filter(|&d| d >= 1)
        .ok_or(USAGE)?;
    let pos = read_position(&args[1..])?;
    let start = Instant::now();
    let mut total = 0;
    for (mv, count) in divide(&pos, depth) {
        println!("{mv}: {count}");
        total += count;
    }
    println!("\nTotal: {total} ({:.2} s)", start.elapsed().as_secs_f64());
    Ok(())
}

fn run_perft_tests() -> Result<(), String> {
    let start = Instant::now();
    let mut failures = 0;
    for (name, fen, expected) in CASES {
        let pos = Position::from_fen(fen)?;
        for (i, &count) in expected.iter().enumerate() {
            let depth = i as u32 + 1;
            let found = perft(&pos, depth);
            let ok = found == count;
            failures += u32::from(!ok);
            let verdict = if ok { "OK" } else { "WRONG" };
            println!("{verdict:5}  {name}, depth {depth}: {found} (expected {count})");
        }
    }
    for (name, fen, depth, count) in EDGE_CASES {
        let found = perft(&Position::from_fen(fen)?, depth);
        let ok = found == count;
        failures += u32::from(!ok);
        let verdict = if ok { "OK" } else { "WRONG" };
        println!("{verdict:5}  {name}, depth {depth}: {found} (expected {count})");
    }
    println!("\nTime: {:.1} s", start.elapsed().as_secs_f64());
    if failures == 0 {
        println!("All perft tests passed.");
        Ok(())
    } else {
        Err(format!("{failures} perft tests failed."))
    }
}

/// Folder of the Syzygy tables (not in git) and the remaining arguments.
fn syzygy_args(args: &[String]) -> (String, &[String]) {
    match args {
        [flag, folders, rest @ ..] if flag == "--syzygy" => (folders.clone(), rest),
        _ => (project_folder("syzygy").display().to_string(), args),
    }
}

fn wdl_name(wdl: i32) -> &'static str {
    match wdl {
        2 => "win",
        1 => "win, but a draw by the fifty-move rule (cursed win)",
        0 => "draw",
        -1 => "loss, but a draw by the fifty-move rule (blessed loss)",
        _ => "loss",
    }
}

/// `engine tbprobe`: the table result of one position, for every legal move
/// too, from the point of view of the side to move.
fn run_tbprobe(args: &[String]) -> Result<(), String> {
    let (folders, rest) = syzygy_args(args);
    let tb = engine::syzygy::Tablebases::open(&folders);
    for problem in tb.take_problems() {
        println!("note: {problem}");
    }
    println!("Tables: {} ({folders})", tb.summary());
    let pos = read_position(rest)?;
    println!("{pos}\nFEN: {}", pos.to_fen());
    let name = tb.table_name(&pos).unwrap_or("no table");
    let dtz = |p: &Position| tb.probe_dtz(p).map_or("DTZ unknown".to_string(), |d| format!("DTZ {d}"));
    match tb.probe_wdl(&pos) {
        Some(wdl) => println!("{name}: {} for {:?}, {}", wdl_name(wdl), pos.side, dtz(&pos)),
        None => println!("{name}: unknown"),
    }
    for mv in legal_moves(&pos) {
        let Some(next) = pos.make_move(mv) else { continue };
        // After the move, seen from the side that moved.
        match (tb.probe_wdl(&next), tb.probe_dtz(&next)) {
            (Some(wdl), Some(d)) => println!("  {mv:<6} {} (DTZ after the move {})", wdl_name(-wdl), -d),
            (Some(wdl), None) => println!("  {mv:<6} {}", wdl_name(-wdl)),
            _ => println!("  {mv:<6} unknown"),
        }
    }
    let syzygy = engine::search::Syzygy {
        tables: std::sync::Arc::new(tb),
        probe_depth: engine::search::Syzygy::DEFAULT_PROBE_DEPTH,
        rule50: true,
        probe_limit: engine::search::Syzygy::DEFAULT_PROBE_LIMIT,
    };
    let game = engine::game::Game::new(pos);
    if let Some((moves, score)) = engine::search::table_root_moves(&game, &syzygy) {
        let moves: Vec<String> = moves.iter().map(|m| m.to_string()).collect();
        println!("Oxigem keeps: {} (score {score})", moves.join(" "));
    }
    for problem in syzygy.tables.take_problems() {
        println!("note: {problem}");
    }
    Ok(())
}

/// `engine tbcheck`: random positions must fit the results of their moves.
fn run_tbcheck(args: &[String]) -> Result<(), String> {
    let (folders, rest) = syzygy_args(args);
    let samples: u64 = match rest.first() {
        Some(n) => n.parse().map_err(|_| format!("not a number: {n}"))?,
        None => 100_000,
    };
    let tb = engine::syzygy::Tablebases::open(&folders);
    for problem in tb.take_problems() {
        println!("note: {problem}");
    }
    println!("Tables: {} ({folders})", tb.summary());
    if tb.largest() == 0 {
        return Err("no tables found".into());
    }
    let start = Instant::now();
    let seed = start.elapsed().as_nanos() as u64 ^ 0x9E37_79B9_7F4A_7C15;
    let report = tb.self_check(samples, seed);
    for problem in tb.take_problems() {
        println!("note: {problem}");
    }
    let [loss, draw, win] = report.results;
    println!(
        "{} positions checked (win {win}, draw {draw}, loss {loss}), {} skipped, {} errors, {:.1} s",
        report.checked,
        report.skipped,
        report.errors.len(),
        start.elapsed().as_secs_f64()
    );
    for error in report.errors.iter().take(20) {
        println!("  {error}");
    }
    if report.errors.is_empty() { Ok(()) } else { Err("the tables do not fit".into()) }
}

/// Folders for training data next to `engine/` (not in git): `daten` (first
/// generation, hand-written evaluation) and `daten_gen2` (second generation,
/// with the network; the default of `engine datagen`).
fn data_dir() -> std::path::PathBuf {
    project_folder("daten")
}

fn data_dir_gen2() -> std::path::PathBuf {
    project_folder("daten_gen2")
}

fn project_folder(name: &str) -> std::path::PathBuf {
    let engine = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    engine.parent().unwrap_or(engine).join(name)
}

/// The network for `engine datagen` and its name for the metadata file:
/// the file name and its SHA-256 (as PowerShell `Get-FileHash` shows it).
/// The text stays German: it goes into `info.txt`, whose format is kept so
/// that existing data folders stay readable.
fn datagen_network(
    file: Option<&str>,
) -> Result<(std::sync::Arc<engine::nnue::Network>, String), String> {
    use engine::nnue::{BUILTIN_BYTES, BUILTIN_NAME, Network, builtin};
    let (net, bytes, name) = match file {
        None => (
            builtin()?,
            BUILTIN_BYTES.to_vec(),
            format!("{BUILTIN_NAME}.onn (eingebaut, engine/nets/{BUILTIN_NAME}.onn)"),
        ),
        Some(path) => {
            let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
            let net = Network::from_bytes(&bytes).map_err(|e| format!("{path}: {e}"))?;
            (std::sync::Arc::new(net), bytes, path.to_string())
        }
    };
    let text = format!(
        "NNUE {name}, Breite {}, Buckets {}, SHA-256 {}",
        net.hidden,
        net.buckets,
        engine::sha256::hex(&bytes).to_uppercase()
    );
    Ok((net, text))
}

/// "Oxigem 1.1.5, Commit 770b2bc" (plus a note if the code has changes that
/// are not committed), for the metadata of the training data. German like
/// the rest of `info.txt`, whose format stays unchanged.
fn engine_source() -> String {
    let project = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(project)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let commit = git(&["rev-parse", "--short", "HEAD"]).unwrap_or_else(|| "unbekannt".into());
    let changed = git(&["status", "--porcelain", "--", "."]).is_some_and(|s| !s.is_empty());
    let note = if changed {
        " (mit nicht committeten Änderungen)"
    } else {
        ""
    };
    format!(
        "{} {}, Commit {commit}{note}",
        engine::NAME,
        engine::RELEASE
    )
}

fn run_datagen_command(args: &[String]) -> Result<(), String> {
    let mut settings = DatagenSettings {
        positions: 500_000_000,
        threads: default_concurrency(),
        nodes: DEFAULT_NODES,
        dir: data_dir_gen2(),
        chunk: DEFAULT_CHUNK_POSITIONS,
        source: engine_source(),
        nnue: None,
        evaluation: String::new(),
        low_priority: false,
    };
    let (mut eval_file, mut classic) = (None, false);
    let mut rest = args.iter();
    while let Some(flag) = rest.next() {
        let mut value = || rest.next().ok_or(USAGE);
        match flag.as_str() {
            "--positions" => settings.positions = value()?.parse().map_err(|_| USAGE)?,
            "--threads" => settings.threads = value()?.parse().map_err(|_| USAGE)?,
            "--nodes" => settings.nodes = value()?.parse().map_err(|_| USAGE)?,
            "--dir" => settings.dir = value()?.into(),
            "--chunk" => settings.chunk = value()?.parse().map_err(|_| USAGE)?,
            "--evalfile" => eval_file = Some(value()?.clone()),
            "--classic" => classic = true,
            "--low-priority" => settings.low_priority = true,
            _ => return Err(USAGE.into()),
        }
    }
    if classic && eval_file.is_some() {
        return Err("--classic and --evalfile cannot be combined".into());
    }
    if classic {
        settings.evaluation = engine::datagen::CLASSIC_EVALUATION.into();
    } else {
        let (net, text) = datagen_network(eval_file.as_deref())?;
        settings.nnue = Some(net);
        settings.evaluation = text;
    }
    if settings.low_priority {
        engine::datagen::lower_priority()?;
    }
    println!(
        "Training data: target {} positions, {} threads, {} nodes per move, folder {}",
        settings.positions,
        settings.threads,
        settings.nodes,
        settings.dir.display()
    );
    println!(
        "Evaluation: {}{}",
        settings.evaluation,
        if settings.low_priority {
            ", low priority"
        } else {
            ""
        }
    );
    println!("Stop with Ctrl+C; the next start continues from there.");
    let target = settings.positions;
    let total = run_datagen(&settings, &mut |done, rate, games| {
        let left = target.saturating_sub(done) as f64 / rate.max(1.0);
        println!(
            "{done} positions ({:.1} %), {rate:.0} per second, {games} games, about {} left",
            100.0 * done as f64 / target as f64,
            duration_text(left)
        );
    })?;
    println!("Done: {total} positions in {}", settings.dir.display());
    Ok(())
}

fn duration_text(seconds: f64) -> String {
    let minutes = (seconds / 60.0).round() as u64;
    match minutes {
        0..60 => format!("{minutes} min"),
        60..2880 => format!("{} h {} min", minutes / 60, minutes % 60),
        _ => format!("{:.1} days", minutes as f64 / 1440.0),
    }
}

fn run_datacheck(args: &[String]) -> Result<(), String> {
    let dir = match args {
        [] => data_dir(),
        [flag, value] if flag == "--dir" => value.into(),
        _ => return Err(USAGE.into()),
    };
    let summary = summarize(&dir, 8)?;
    let total = summary.positions.max(1) as f64;
    println!(
        "Folder {}: {} files, {} finished (.bin) and {} still growing (.part)",
        dir.display(),
        summary.files,
        summary.files - summary.growing,
        summary.growing
    );
    println!(
        "Positions: {}, broken: {}",
        summary.positions, summary.broken
    );
    println!(
        "Results: White wins {:.1} %, draw {:.1} %, Black wins {:.1} %",
        100.0 * summary.results[2] as f64 / total,
        100.0 * summary.results[1] as f64 / total,
        100.0 * summary.results[0] as f64 / total
    );
    println!(
        "White to move: {:.1} %, mean absolute score: {:.0} cp",
        100.0 * summary.white_to_move as f64 / total,
        summary.mean_abs_score
    );
    println!("Samples:");
    for sample in &summary.samples {
        println!("  {sample}");
    }
    Ok(())
}

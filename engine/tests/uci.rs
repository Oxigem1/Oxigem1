//! Starts the real engine program and talks UCI with it, like a GUI would.

use engine::game::{Game, Status};
use engine::movegen::legal_moves;
use engine::position::Position;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::time::{Duration, Instant};

struct Client {
    process: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl Client {
    fn start() -> Client {
        let mut process = Command::new(env!("CARGO_BIN_EXE_engine"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        Client {
            input: process.stdin.take().unwrap(),
            output: BufReader::new(process.stdout.take().unwrap()),
            process,
        }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.input, "{line}").unwrap();
    }

    /// Reads lines until one starts with `prefix`; returns all of them.
    fn read_until(&mut self, prefix: &str) -> Vec<String> {
        let mut lines = Vec::new();
        loop {
            let mut line = String::new();
            let count = self.output.read_line(&mut line).unwrap();
            assert!(count > 0, "engine closed its output, waiting for {prefix}");
            lines.push(line.trim().to_string());
            if line.starts_with(prefix) {
                return lines;
            }
        }
    }

    fn best_move(&mut self) -> String {
        let lines = self.read_until("bestmove");
        let line = lines.last().unwrap();
        line.split_whitespace().nth(1).unwrap().to_string()
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

#[test]
fn handshake_search_and_quit() {
    let mut c = Client::start();
    c.send("uci");
    let lines = c.read_until("uciok");
    assert!(lines.iter().any(|l| l.contains("UCI_Elo")));
    c.send("isready");
    c.read_until("readyok");

    c.send("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1");
    c.send("go depth 4");
    assert_eq!(c.best_move(), "a1a8");

    c.send("position startpos moves e2e4 e7e5");
    let start = Instant::now();
    c.send("go movetime 300");
    c.best_move();
    assert!(start.elapsed() < Duration::from_millis(1000));

    // No legal move.
    c.send("position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    c.send("go depth 3");
    assert_eq!(c.best_move(), "0000");

    c.send("quit");
    assert!(c.process.wait().unwrap().success());
}

#[test]
fn stop_ends_an_infinite_search() {
    let mut c = Client::start();
    c.send("position startpos");
    c.send("go infinite");
    c.read_until("info depth 3");
    // Must answer while searching.
    c.send("isready");
    c.read_until("readyok");
    let start = Instant::now();
    c.send("stop");
    c.best_move();
    assert!(start.elapsed() < Duration::from_millis(500));

    // A finished infinite search (mate found) still waits for "stop".
    c.send("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1");
    c.send("go infinite");
    c.read_until("info depth");
    c.send("isready");
    let lines = c.read_until("readyok");
    assert!(!lines.iter().any(|l| l.starts_with("bestmove")));
    c.send("stop");
    assert_eq!(c.best_move(), "a1a8");
}

/// A ponder miss exactly as lichess-bot (python-chess) sends it: "go ponder"
/// on the expected position, "stop" when the opponent played something
/// else, the answer to "stop" is thrown away, then the real position and a
/// new "go". Position of the game against PieBot before 42...Kf7: the rook
/// d6 is pinned and only the king protects it.
#[test]
fn ponder_miss_searches_the_real_position() {
    const BEFORE: &str = "3n4/4k1pp/1P1r1p2/Q3pb2/8/1N6/P4P1P/K7 w - - 0 42";
    let mut c = Client::start();
    c.send("setoption name Threads value 2");
    c.send("setoption name Hash value 32");
    // The score limit below was measured with the classic evaluation (the
    // network rates the position about -3.5 without losing the rook).
    c.send("setoption name UseNNUE value false");
    c.send("isready");
    c.read_until("readyok");
    // Expected reply 42.Qb4, searched in advance.
    c.send(&format!("position fen {BEFORE} moves a5b4"));
    c.send("go ponder wtime 20000 btime 20000 winc 0 binc 0");
    c.read_until("info depth 4");
    // The opponent played 42.Qc5 instead.
    c.send("stop");
    c.best_move();
    c.send(&format!("position fen {BEFORE} moves a5c5"));
    c.send("go wtime 20000 btime 20000 winc 0 binc 0");
    let lines = c.read_until("bestmove");
    let best = lines.last().unwrap().split_whitespace().nth(1).unwrap().to_string();
    assert_ne!(best, "e7f7", "{lines:?}");
    // The last report must not show a lost rook.
    let info = lines.iter().rev().find(|l| l.starts_with("info depth")).unwrap();
    let words: Vec<&str> = info.split_whitespace().collect();
    let score = words.iter().position(|&w| w == "cp").map(|i| words[i + 1].parse::<i32>().unwrap());
    assert!(score.is_some_and(|s| s > -300), "{info}");
}

/// UseNNUE and EvalFile over UCI: a network file in a folder with a space
/// in its name is loaded, the search uses it, a broken file is refused.
#[test]
fn network_options() {
    let dir = std::env::temp_dir().join(format!("oxigem nnue {}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (hidden, buckets) = (16, 8);
    let mut state = 5u64;
    let mut value = |limit: u64| {
        (engine::types::next_random(&mut state) % (2 * limit + 1)) as i32 - limit as i32
    };
    let inputs = engine::nnue::INPUTS;
    let net = engine::nnue::Network::from_parts(
        hidden,
        buckets,
        engine::nnue::QB_DEFAULT,
        400,
        1000,
        (0..inputs * hidden).map(|_| value(40) as i16).collect(),
        (0..hidden).map(|_| value(60) as i16).collect(),
        (0..buckets * 2 * hidden).map(|_| value(120) as i16).collect(),
        (0..buckets).map(|_| value(2000)).collect(),
    )
    .unwrap();
    let path = dir.join("test net.onn");
    std::fs::write(&path, net.to_bytes()).unwrap();
    let broken = dir.join("broken.onn");
    std::fs::write(&broken, &net.to_bytes()[..100]).unwrap();

    let mut c = Client::start();
    c.send("uci");
    let lines = c.read_until("uciok");
    assert!(lines.iter().any(|l| l == "option name UseNNUE type check default true"));
    // Without any option the built-in network is in use.
    assert!(lines.iter().any(|l| l.contains("NNUE: built-in network g2-384b8-full")), "{lines:?}");
    assert!(lines.iter().any(|l| l.starts_with("option name EvalFile type string")));
    c.send(&format!("setoption name EvalFile value {}", broken.display()));
    c.send(&format!("setoption name EvalFile value {}", path.display()));
    c.send("setoption name UseNNUE value true");
    c.send("isready");
    let lines = c.read_until("readyok");
    assert!(lines.iter().any(|l| l.contains("error: EvalFile") && l.contains("without a network")), "{lines:?}");
    assert!(lines.iter().any(|l| l.contains("NNUE loaded") && l.contains("width 16")), "{lines:?}");

    c.send("position fen 6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1");
    c.send("go depth 4");
    assert_eq!(c.best_move(), "a1a8");
    c.send("position startpos moves e2e4 e7e5");
    c.send("go depth 6");
    let best = c.best_move();
    assert_eq!(best.len(), 4, "{best}");
    c.send("quit");
    assert!(c.process.wait().unwrap().success());
    std::fs::remove_dir_all(&dir).unwrap();
}

/// The engine plays itself with real clocks and must never run out of time.
fn play_with_clock(time: Duration) {
    let mut c = Client::start();
    // The test build checks every network accumulator from scratch, which
    // makes it about 2.6 times slower than the real program with the
    // network. The clock is therefore tested with the classic evaluation;
    // the release build with the network was checked separately.
    c.send("setoption name UseNNUE value false");
    let mut game = Game::new(Position::start());
    let mut clocks = [time; 2];
    let mut moves: Vec<String> = Vec::new();

    while game.status() == Status::Running && moves.len() < 400 {
        let side = game.position().side as usize;
        c.send(&format!("position startpos moves {}", moves.join(" ")));
        let start = Instant::now();
        c.send(&format!(
            "go wtime {} btime {}",
            clocks[0].as_millis(),
            clocks[1].as_millis()
        ));
        let text = c.best_move();
        let used = start.elapsed();
        let number = moves.len() + 1;
        assert!(used < clocks[side], "out of time at half move {number}");
        clocks[side] -= used;
        let mv = legal_moves(game.position())
            .into_iter()
            .find(|m| m.to_string() == text)
            .unwrap_or_else(|| panic!("illegal move {text}"));
        assert!(game.play(mv));
        moves.push(text);
    }
    println!(
        "{time:?} per side: {:?} after {} half moves, left over: {:.1?} and {:.1?}",
        game.status(),
        moves.len(),
        clocks[0],
        clocks[1]
    );
}

#[test]
fn never_runs_out_of_time() {
    play_with_clock(Duration::from_secs(3));
}

#[test]
#[ignore = "takes up to two minutes"]
fn never_runs_out_of_time_in_a_one_minute_game() {
    play_with_clock(Duration::from_secs(60));
}

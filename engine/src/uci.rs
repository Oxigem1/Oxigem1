//! UCI: the text protocol chess programs use to talk to engines.

use crate::book::{MAX_BOOK_MOVES, book_move};
use crate::game::Game;
use crate::movegen::legal_moves;
use crate::nnue::{self, Network};
use crate::position::Position;
use crate::search::{DECISIVE, Limits, MATE, Ponder, SearchResult, Syzygy, TB_WIN, search_with};
use crate::strength::{self, MAX_ELO, MIN_ELO};
use crate::syzygy::Tablebases;
use crate::table::{DEFAULT_MEGABYTES, Table};
use crate::time::{
    DEFAULT_OVERHEAD, MAX_OVERHEAD_MS, fixed_move_time, plan_level_move_with, plan_move_with,
};
use crate::types::*;
use std::io::{self, BufRead, Write};
use std::str::{FromStr, SplitWhitespace};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Hash at most, in MB (64 GB, for large machines). A value the PC cannot
/// provide gives an error message instead of a crash.
const MAX_MEGABYTES: usize = 65_536;
/// Search threads at most (UCI option Threads).
pub const MAX_THREADS: usize = 1024;

/// Playing strength as set by the GUI.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Strength {
    limited: bool,
    elo: u32,
}

/// A search running in its own thread, so that "stop" can be read meanwhile.
struct RunningSearch {
    stop: Arc<AtomicBool>,
    /// Set while the search runs in the opponent's time.
    ponder: Option<Arc<Ponder>>,
    thread: JoinHandle<()>,
}

struct Engine {
    game: Game,
    strength: Strength,
    table: Arc<Mutex<Table>>,
    /// UCI BookMoves: last move number that may come from the opening book;
    /// 0 = no book. None = never set: no book at full strength (for testers),
    /// and the levels use their own measured book.
    book_moves: Option<u32>,
    custom_level: Option<strength::Level>,
    /// Search threads at full strength. The levels always use one.
    threads: usize,
    search: Option<RunningSearch>,
    /// Opening time brake: the first `brake_moves` own searched moves of a
    /// game take at most `brake_time`. 0 moves = off (the default).
    brake_moves: u32,
    brake_time: Duration,
    /// Move number of the first searched move in this game, and of the last
    /// "go". A smaller move number than before means a new game.
    first_searched_move: Option<u32>,
    last_move_number: u32,
    /// Contempt in centipawns at full strength: a draw counts as this much
    /// worse than 0, so the engine avoids draws unless it stands worse.
    contempt: i32,
    /// UCI UseNNUE: the network evaluates at full strength (on by default).
    /// The levels always keep their own evaluation.
    use_nnue: bool,
    /// The network: the built-in one, or the one loaded with UCI EvalFile.
    /// None = none could be loaded, the engine evaluates the classic way.
    network: Option<Arc<Network>>,
    /// UCI "Move Overhead": kept back from the clock for the GUI.
    move_overhead: Duration,
    /// Syzygy endgame tables (UCI SyzygyPath); None = no tables (default).
    syzygy_tables: Option<Arc<Tablebases>>,
    syzygy_probe_depth: u32,
    syzygy_rule50: bool,
    syzygy_probe_limit: u32,
}

/// Default and maximum of the UCI option Contempt (centipawns).
const DEFAULT_CONTEMPT: i32 = 20;
const MAX_CONTEMPT: i32 = 100;

/// Limits of the UCI options of the opening time brake.
const MAX_BRAKE_MOVES: u32 = 40;
const MAX_BRAKE_MS: u64 = 60_000;
const DEFAULT_BRAKE_MS: u64 = 4_000;

pub fn run() -> io::Result<()> {
    let mut engine = Engine::new();
    for line in io::stdin().lock().lines() {
        if !engine.handle_command(&line?) {
            break;
        }
    }
    engine.stop_search();
    Ok(())
}

/// Prints one line. Errors are ignored: the GUI may already be closed.
fn send(line: &str) {
    let _ = writeln!(io::stdout().lock(), "{line}");
}

impl Engine {
    fn new() -> Engine {
        Engine {
            game: Game::new(Position::start()),
            strength: Strength {
                limited: false,
                elo: MAX_ELO,
            },
            table: Arc::new(Mutex::new(Table::new(DEFAULT_MEGABYTES))),
            book_moves: None,
            custom_level: None,
            threads: 1,
            search: None,
            brake_moves: 0,
            brake_time: Duration::from_millis(DEFAULT_BRAKE_MS),
            first_searched_move: None,
            last_move_number: 0,
            contempt: DEFAULT_CONTEMPT,
            use_nnue: true,
            network: nnue::builtin().ok(),
            move_overhead: DEFAULT_OVERHEAD,
            syzygy_tables: None,
            syzygy_probe_depth: Syzygy::DEFAULT_PROBE_DEPTH,
            syzygy_rule50: true,
            syzygy_probe_limit: Syzygy::DEFAULT_PROBE_LIMIT,
        }
    }

    /// Says which network the engine uses, or that the built-in one could
    /// not be loaded (then it evaluates the classic way).
    fn report_network(&self) {
        let builtin = nnue::builtin();
        match (&self.network, &builtin) {
            (None, Err(e)) => send(&format!(
                "info string error: built-in network {}: {e}. Oxigem evaluates without a network",
                nnue::BUILTIN_NAME
            )),
            (Some(net), Ok(own)) if Arc::ptr_eq(net, own) => send(&format!(
                "info string NNUE: built-in network {} (width {}, buckets {})",
                nnue::BUILTIN_NAME, net.hidden, net.buckets
            )),
            _ => {}
        }
    }

    /// Opening time brake at full strength with a real clock: in the first
    /// `brake_moves` moves that the engine itself searches in a game (that
    /// is, after the book), a move takes at most `brake_time`.
    fn apply_opening_brake(&mut self, go: &mut Go) {
        let number = self.game.position().fullmove_number;
        if number < self.last_move_number {
            self.first_searched_move = None;
        }
        self.last_move_number = number;
        // While pondering the limits count from the ponderhit, so the cap
        // works there as well.
        if self.brake_moves == 0 || self.strength.limited || !go.clock {
            return;
        }
        let first = *self.first_searched_move.get_or_insert(number);
        if number >= first + self.brake_moves {
            return;
        }
        let cap = self.brake_time;
        go.limits.time = go.limits.time.map(|t| t.min(cap));
        go.limits.soft_time = go.limits.soft_time.map(|t| t.min(cap));
    }

    /// Executes one command. Returns false when the engine should quit.
    fn handle_command(&mut self, line: &str) -> bool {
        let mut words = line.split_whitespace();
        match words.next() {
            Some("uci") => {
                send(&format!("id name {}", crate::FULL_NAME));
                send("id author Oxigem developers");
                // Not in the UCI standard; GUIs ignore or just store it.
                send(&format!("id version {}", crate::RELEASE));
                send("option name UCI_LimitStrength type check default false");
                send(&format!(
                    "option name UCI_Elo type spin default {MAX_ELO} min {MIN_ELO} max {MAX_ELO}"
                ));
                send(&format!(
                    "option name BookMoves type spin default 0 min 0 max {MAX_BOOK_MOVES}"
                ));
                send(&format!(
                    "option name Hash type spin default {DEFAULT_MEGABYTES} min 1 max {MAX_MEGABYTES}"
                ));
                send(&format!(
                    "option name Threads type spin default 1 min 1 max {MAX_THREADS}"
                ));
                // Tells the GUI that the engine can think in the opponent's time.
                send("option name Ponder type check default false");
                send(&format!(
                    "option name OpeningBrakeMoves type spin default 0 min 0 max {MAX_BRAKE_MOVES}"
                ));
                send(&format!(
                    "option name OpeningBrakeMs type spin default {DEFAULT_BRAKE_MS} min 100 max {MAX_BRAKE_MS}"
                ));
                send(&format!(
                    "option name Contempt type spin default {DEFAULT_CONTEMPT} min 0 max {MAX_CONTEMPT}"
                ));
                // The own network, on by default. EvalFile empty = the
                // network built into the engine.
                send("option name UseNNUE type check default true");
                send("option name EvalFile type string default <empty>");
                send(&format!(
                    "option name Move Overhead type spin default {} min 0 max {MAX_OVERHEAD_MS}",
                    DEFAULT_OVERHEAD.as_millis()
                ));
                // Endgame tables: without a path the engine plays as before.
                send("option name SyzygyPath type string default <empty>");
                send(&format!(
                    "option name SyzygyProbeDepth type spin default {} min 1 max {}",
                    Syzygy::DEFAULT_PROBE_DEPTH,
                    Syzygy::MAX_PROBE_DEPTH
                ));
                send("option name Syzygy50MoveRule type check default true");
                send(&format!(
                    "option name SyzygyProbeLimit type spin default {} min 0 max 7",
                    Syzygy::DEFAULT_PROBE_LIMIT
                ));
                self.report_network();
                send("uciok");
            }
            Some("isready") => send("readyok"),
            Some("ucinewgame") => {
                self.stop_search();
                self.game = Game::new(Position::start());
                self.lock_table().clear();
                self.first_searched_move = None;
                self.last_move_number = 0;
            }
            Some("position") => {
                self.stop_search();
                match parse_position(words) {
                    Ok(game) => self.game = game,
                    Err(e) => send(&format!("info string error: {e}")),
                }
            }
            Some("go") => {
                self.stop_search();
                match parse_go(
                    words,
                    self.game.position().side,
                    self.strength.limited,
                    self.move_overhead,
                ) {
                    Ok(mut go) => {
                        self.apply_opening_brake(&mut go);
                        self.start_search(go)
                    }
                    Err(e) => send(&format!("info string error: {e}")),
                }
            }
            Some("setoption") => {
                if let Err(e) = self.set_option(words) {
                    send(&format!("info string error: {e}"));
                }
            }
            Some("stop") => self.stop_search(),
            // The opponent played the expected move: the search goes on, now
            // with the normal time limits.
            Some("ponderhit") => {
                if let Some(ponder) = self.search.as_ref().and_then(|s| s.ponder.as_ref()) {
                    ponder.hit();
                }
            }
            Some("quit") => return false,
            // Not part of UCI, but handy for testing by hand.
            Some("d") => send(&format!(
                "{}\nFEN: {}",
                self.game.position(),
                self.game.position().to_fen()
            )),
            // UCI demands that unknown commands are ignored.
            _ => {}
        }
        true
    }

    /// Only waits while a search runs. A crashed search must not block it.
    fn lock_table(&self) -> MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn start_search(&mut self, go: Go) {
        // Book moves are played at once. Infinite analysis always searches.
        let level = self.strength.limited.then(|| {
            self.custom_level
                .unwrap_or(strength::level(self.strength.elo))
        });
        let book_moves = self.book_depth(level.as_ref());
        let book = if go.infinite {
            None
        } else {
            book_move(self.game.position(), book_moves, random_seed())
        };
        if let Some(mv) = book
            && !go.ponder
        {
            send("info string book move");
            send(&format!("bestmove {mv}"));
            return;
        }
        let stop = Arc::new(AtomicBool::new(false));
        let ponder = go.ponder.then(|| Arc::new(Ponder::new()));
        let limits = Limits {
            stop: Some(stop.clone()),
            threads: self.threads,
            ponder: ponder.clone(),
            // The levels treat a draw as 0, as they were measured.
            contempt: if self.strength.limited { 0 } else { self.contempt },
            // The levels keep their own evaluation.
            nnue: if self.use_nnue && !self.strength.limited {
                self.network.clone()
            } else {
                None
            },
            // The levels never use the endgame tables.
            syzygy: self.syzygy_tables.clone().filter(|_| !self.strength.limited).map(|tables| {
                Syzygy {
                    tables,
                    probe_depth: self.syzygy_probe_depth,
                    rule50: self.syzygy_rule50,
                    probe_limit: self.syzygy_probe_limit,
                }
            }),
            ..go.limits
        };
        let game = self.game.clone();
        let flag = stop.clone();
        let table = self.table.clone();
        let waiting = ponder.clone();
        let thread = thread::spawn(move || {
            let start = Instant::now();
            let result = if let Some(mv) = book {
                send("info string book move");
                SearchResult {
                    best_move: Some(mv),
                    score: 0,
                    depth: 0,
                    nodes: 0,
                    line: vec![mv],
                    tb_hits: 0,
                }
            } else {
                let mut table = table.lock().unwrap_or_else(|e| e.into_inner());
                match level {
                    Some(level) => {
                        let result =
                            strength::choose(&game, &level, &limits, &mut table, random_seed());
                        send(&info_line(&result, start.elapsed()));
                        result
                    }
                    None => search_with(&game, &limits, &table, &mut |r| {
                        send(&info_line(r, start.elapsed()));
                    }),
                }
            };
            // In infinite mode, and while pondering, the answer must wait for
            // "stop" or "ponderhit".
            let must_wait = || go.infinite || waiting.as_ref().is_some_and(|p| p.is_pondering());
            while must_wait() && !flag.load(Ordering::Relaxed) {
                thread::sleep(Duration::from_millis(5));
            }
            if let Some(syzygy) = &limits.syzygy {
                for problem in syzygy.tables.take_problems() {
                    send(&format!("info string Syzygy: {problem}"));
                }
            }
            send(&bestmove_line(&result));
        });
        self.search = Some(RunningSearch {
            stop,
            ponder,
            thread,
        });
    }

    /// How many moves may come from the book. Full strength: BookMoves, no
    /// book if it was never set. A level: its own measured book depth, at
    /// most BookMoves if that was set.
    fn book_depth(&self, level: Option<&strength::Level>) -> u32 {
        match (level, self.book_moves) {
            (Some(level), set) => level.book_moves.min(set.unwrap_or(MAX_BOOK_MOVES)),
            (None, set) => set.unwrap_or(0),
        }
    }

    /// Ends a running search and waits until it has sent its move.
    fn stop_search(&mut self) {
        if let Some(search) = self.search.take() {
            search.stop.store(true, Ordering::Relaxed);
            if search.thread.join().is_err() {
                send("info string error: search crashed");
            }
        }
    }

    /// setoption name NAME value VALUE. The name may have several words
    /// ("Move Overhead"); the value may contain spaces (a file path) or be
    /// empty.
    fn set_option(&mut self, words: SplitWhitespace) -> Result<(), String> {
        let words: Vec<&str> = words.collect();
        let split = words.iter().position(|&w| w == "value");
        let (name, value) = match (words.first(), split) {
            (Some(&"name"), Some(i)) if i >= 2 => (words[1..i].join(" "), words[i + 1..].join(" ")),
            _ => return Err("expected: setoption name NAME value VALUE".into()),
        };
        let value = value.as_str();
        match name.to_ascii_lowercase().as_str() {
            "uci_limitstrength" => self.strength.limited = parse(value)?,
            "uci_elo" => {
                let elo: u32 = parse(value)?;
                if !(MIN_ELO..=MAX_ELO).contains(&elo) {
                    return Err(format!("UCI_Elo must be {MIN_ELO} to {MAX_ELO}"));
                }
                self.strength.elo = elo;
            }
            // Not announced: a custom level, for calibrating the levels.
            "levelspec" => {
                let level =
                    strength::parse_level(value).ok_or("expected depth,nodes,tolerance,book")?;
                self.custom_level = Some(level);
                self.strength.limited = true;
            }
            "bookmoves" => {
                let moves: u32 = parse(value)?;
                if moves > MAX_BOOK_MOVES {
                    return Err(format!("BookMoves must be 0 to {MAX_BOOK_MOVES}"));
                }
                self.book_moves = Some(moves);
                return Ok(());
            }
            "openingbrakemoves" => {
                let moves: u32 = parse(value)?;
                if moves > MAX_BRAKE_MOVES {
                    return Err(format!("OpeningBrakeMoves must be 0 to {MAX_BRAKE_MOVES}"));
                }
                self.brake_moves = moves;
                return Ok(());
            }
            "openingbrakems" => {
                let ms: u64 = parse(value)?;
                if !(100..=MAX_BRAKE_MS).contains(&ms) {
                    return Err(format!("OpeningBrakeMs must be 100 to {MAX_BRAKE_MS}"));
                }
                self.brake_time = Duration::from_millis(ms);
                return Ok(());
            }
            "contempt" => {
                let contempt: i32 = parse(value)?;
                if !(0..=MAX_CONTEMPT).contains(&contempt) {
                    return Err(format!("Contempt must be 0 to {MAX_CONTEMPT}"));
                }
                self.contempt = contempt;
                return Ok(());
            }
            // The GUI decides when to ponder; the engine needs nothing else.
            "ponder" => {
                parse::<bool>(value)?;
                return Ok(());
            }
            "threads" => {
                let threads: usize = parse(value)?;
                if !(1..=MAX_THREADS).contains(&threads) {
                    return Err(format!("Threads must be 1 to {MAX_THREADS}"));
                }
                self.threads = threads;
                return Ok(());
            }
            "usennue" => {
                self.use_nnue = parse(value)?;
                if self.use_nnue && self.network.is_none() {
                    send("info string UseNNUE is on, but no network is loaded (EvalFile): Oxigem evaluates without a network");
                }
                return Ok(());
            }
            "evalfile" => {
                self.network = None;
                if value.is_empty() || value == "<empty>" {
                    self.network = nnue::builtin().ok();
                    self.report_network();
                    return Ok(());
                }
                let fallback = "Oxigem evaluates without a network";
                let bytes = std::fs::read(value)
                    .map_err(|e| format!("EvalFile {value}: {e}. {fallback}"))?;
                let net = Network::from_bytes(&bytes)
                    .map_err(|e| format!("EvalFile {value}: {e}. {fallback}"))?;
                send(&format!(
                    "info string NNUE loaded: {value} (width {}, buckets {}, QB {})",
                    net.hidden, net.buckets, net.qb
                ));
                for warning in net.warnings() {
                    send(&format!("info string NNUE warning: {warning}"));
                }
                self.network = Some(Arc::new(net));
                return Ok(());
            }
            "syzygypath" => {
                self.syzygy_tables = None;
                if value.is_empty() || value == "<empty>" {
                    return Ok(());
                }
                let tables = Tablebases::open(value);
                for problem in tables.take_problems() {
                    send(&format!("info string Syzygy: {problem}"));
                }
                if tables.largest() == 0 {
                    return Err(format!(
                        "SyzygyPath {value}: no tables found, Oxigem plays without tables"
                    ));
                }
                send(&format!("info string Syzygy: {}", tables.summary()));
                self.syzygy_tables = Some(Arc::new(tables));
                return Ok(());
            }
            "syzygyprobedepth" => {
                let depth: u32 = parse(value)?;
                if !(1..=Syzygy::MAX_PROBE_DEPTH).contains(&depth) {
                    return Err(format!("SyzygyProbeDepth must be 1 to {}", Syzygy::MAX_PROBE_DEPTH));
                }
                self.syzygy_probe_depth = depth;
                return Ok(());
            }
            "syzygy50moverule" => {
                self.syzygy_rule50 = parse(value)?;
                return Ok(());
            }
            "syzygyprobelimit" => {
                let limit: u32 = parse(value)?;
                if limit > 7 {
                    return Err("SyzygyProbeLimit must be 0 to 7".into());
                }
                self.syzygy_probe_limit = limit;
                return Ok(());
            }
            "move overhead" | "moveoverhead" => {
                let ms: u64 = parse(value)?;
                if ms > MAX_OVERHEAD_MS {
                    return Err(format!("Move Overhead must be 0 to {MAX_OVERHEAD_MS}"));
                }
                self.move_overhead = Duration::from_millis(ms);
                return Ok(());
            }
            "hash" => {
                let megabytes: usize = parse(value)?;
                if !(1..=MAX_MEGABYTES).contains(&megabytes) {
                    return Err(format!("Hash must be 1 to {MAX_MEGABYTES}"));
                }
                self.stop_search();
                let mut table = self.lock_table();
                // Free the old table first, so that its memory can be reused.
                *table = Table::new(1);
                match Table::try_new(megabytes) {
                    Ok(new) => *table = new,
                    Err(e) => {
                        *table = Table::new(DEFAULT_MEGABYTES);
                        return Err(format!(
                            "Hash {megabytes}: {e}, using {DEFAULT_MEGABYTES} MB"
                        ));
                    }
                }
                return Ok(());
            }
            _ => return Err(format!("unknown option '{name}'")),
        }
        Ok(())
    }
}

/// Different in every call, so that book games vary.
fn random_seed() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(1, |t| t.as_nanos() as u64 | 1)
}

fn parse<T: FromStr>(text: &str) -> Result<T, String> {
    text.parse().map_err(|_| format!("bad value '{text}'"))
}

/// position startpos|fen FEN [moves MOVE...]
fn parse_position(words: SplitWhitespace) -> Result<Game, String> {
    let words: Vec<&str> = words.collect();
    let split = words.iter().position(|&w| w == "moves");
    let (setup, moves) = match split {
        Some(i) => (&words[..i], &words[i + 1..]),
        None => (&words[..], &[][..]),
    };
    let position = match setup {
        ["startpos"] => Position::start(),
        ["fen", fen @ ..] => Position::from_fen(&fen.join(" "))?,
        _ => return Err("expected: position startpos or position fen FEN".into()),
    };
    let mut game = Game::new(position);
    for text in moves {
        let mv = legal_moves(game.position())
            .into_iter()
            .find(|m| m.to_string() == *text)
            .ok_or_else(|| format!("illegal move '{text}'"))?;
        game.play(mv);
    }
    Ok(game)
}

struct Go {
    limits: Limits,
    infinite: bool,
    /// "go ponder": think in the opponent's time until "ponderhit".
    ponder: bool,
    /// The time comes from a real clock (wtime/btime), not from movetime.
    clock: bool,
}

/// `level`: a strength level plays, which keeps the time planning of V1.
/// `overhead`: kept back from the clock for the GUI (not from movetime).
fn parse_go(
    mut words: SplitWhitespace,
    side: Color,
    level: bool,
    overhead: Duration,
) -> Result<Go, String> {
    let (mut remaining, mut increment) = ([None; 2], [Duration::ZERO; 2]);
    let (mut moves_to_go, mut move_time) = (None, None);
    let mut limits = Limits::default();
    let mut infinite = false;
    let mut ponder = false;

    while let Some(word) = words.next() {
        let mut number = || -> Result<u64, String> {
            let text = words.next().ok_or(format!("'{word}' needs a number"))?;
            // Some GUIs send negative times when a clock has run out.
            parse::<i64>(text).map(|n| n.max(0) as u64)
        };
        match word {
            "wtime" => remaining[0] = Some(Duration::from_millis(number()?)),
            "btime" => remaining[1] = Some(Duration::from_millis(number()?)),
            "winc" => increment[0] = Duration::from_millis(number()?),
            "binc" => increment[1] = Duration::from_millis(number()?),
            "movestogo" => moves_to_go = Some(number()?.min(1000) as u32),
            "movetime" => move_time = Some(Duration::from_millis(number()?)),
            "depth" => limits.depth = Some(number()?.min(1000) as u32),
            "nodes" => limits.nodes = Some(number()?),
            "infinite" => infinite = true,
            "ponder" => ponder = true,
            _ => {}
        }
    }

    if infinite {
        // Think until "stop", whatever else was given.
        return Ok(Go {
            limits: Limits::default(),
            infinite,
            ponder: false,
            clock: false,
        });
    }
    let clock = move_time.is_none() && remaining[side as usize].is_some();
    if let Some(time) = move_time {
        limits.time = Some(fixed_move_time(time));
    } else if let Some(time) = remaining[side as usize] {
        let plan = if level {
            plan_level_move_with
        } else {
            plan_move_with
        };
        let budget = plan(time, increment[side as usize], moves_to_go, overhead);
        limits.time = Some(budget.hard);
        limits.soft_time = Some(budget.soft);
    }
    // A bare "go" also means: think until "stop".
    let unlimited = limits.time.is_none() && limits.depth.is_none() && limits.nodes.is_none();
    Ok(Go {
        limits,
        infinite: unlimited,
        ponder,
        clock,
    })
}

/// "bestmove MOVE ponder REPLY": the reply is the opponent move the engine
/// expects, so that the GUI can let it think about it in advance.
fn bestmove_line(result: &SearchResult) -> String {
    let mv = result.best_move.map_or("0000".into(), |m| m.to_string());
    match result.line.get(1) {
        Some(reply) if result.best_move.is_some() => format!("bestmove {mv} ponder {reply}"),
        _ => format!("bestmove {mv}"),
    }
}

fn info_line(result: &SearchResult, elapsed: Duration) -> String {
    let line: Vec<String> = result.line.iter().map(|m| m.to_string()).collect();
    let nodes_per_second = result.nodes as f64 / elapsed.as_secs_f64().max(0.000_001);
    let tb_hits = if result.tb_hits > 0 {
        format!(" tbhits {}", result.tb_hits)
    } else {
        String::new()
    };
    format!(
        "info depth {} score {} nodes {} nps {} time {}{tb_hits} pv {}",
        result.depth,
        format_score(result.score),
        result.nodes,
        nodes_per_second as u64,
        elapsed.as_millis(),
        line.join(" ")
    )
}

fn format_score(score: i32) -> String {
    let distance = MATE - score.abs();
    if distance < 1000 {
        let moves = (distance + 1) / 2;
        format!("mate {}", if score > 0 { moves } else { -moves })
    } else if score.abs() > DECISIVE {
        // A table win: large, but clearly not a mate (as Stockfish shows it).
        let cp = TB_CP - (TB_WIN - score.abs());
        format!("cp {}", if score > 0 { cp } else { -cp })
    } else {
        format!("cp {score}")
    }
}

/// Centipawns shown for a table win found at the root.
const TB_CP: i32 = 20_000;

#[cfg(test)]
mod tests {
    use super::*;

    fn go(text: &str, side: Color) -> Go {
        parse_go(text.split_whitespace(), side, false, DEFAULT_OVERHEAD).unwrap()
    }

    #[test]
    fn reads_positions() {
        let game = parse_position("startpos moves e2e4 e7e5".split_whitespace()).unwrap();
        assert!(
            game.position()
                .to_fen()
                .starts_with("rnbqkbnr/pppp1ppp/8/4p3/4P3")
        );
        let fen = "8/P6k/8/8/8/8/8/K7 w - - 0 1";
        let text = format!("fen {fen} moves a7a8q");
        let game = parse_position(text.split_whitespace()).unwrap();
        assert!(game.position().to_fen().starts_with("Q7/7k"));
        for bad in ["", "startpos moves e2e5", "fen 8/8 w - -"] {
            assert!(parse_position(bad.split_whitespace()).is_err());
        }
    }

    #[test]
    fn uses_the_clock_of_the_side_to_move() {
        let text = "wtime 600000 btime 60000";
        let white = go(text, Color::White).limits;
        let black = go(text, Color::Black).limits;
        assert!(white.time > black.time && white.soft_time > black.soft_time);
        assert!(!go(text, Color::White).infinite);
    }

    #[test]
    fn reads_other_limits() {
        assert_eq!(go("depth 5", Color::White).limits.depth, Some(5));
        assert!(go("movetime 1000", Color::White).limits.time < Some(Duration::from_secs(1)));
        assert!(go("infinite", Color::White).infinite && go("", Color::White).infinite);
        assert!(go("wtime -20 btime 5", Color::White).limits.time.is_some());
        assert!(parse_go(
            "depth x".split_whitespace(),
            Color::White,
            false,
            DEFAULT_OVERHEAD
        ).is_err());
    }

    #[test]
    fn stores_the_strength() {
        let mut engine = Engine::new();
        engine.handle_command("setoption name UCI_LimitStrength value true");
        engine.handle_command("setoption name UCI_Elo value 900");
        engine.handle_command("setoption name UCI_Elo value 9000");
        let expected = Strength {
            limited: true,
            elo: 900,
        };
        assert_eq!(engine.strength, expected);
    }

    #[test]
    fn opening_brake_caps_the_first_searched_moves() {
        let mut engine = Engine::new();
        let clock = "wtime 300000 btime 300000 winc 3000 binc 3000";
        let think = |engine: &mut Engine, moves: &str| {
            engine.handle_command(&format!("position startpos moves {moves}"));
            let mut g = go(clock, engine.game.position().side);
            engine.apply_opening_brake(&mut g);
            g.limits.time.unwrap()
        };
        // Off by default: the normal plan of 1.1.2 allows far more than 2 s.
        assert!(think(&mut engine, "e2e4") > Duration::from_secs(5));
        engine.handle_command("setoption name OpeningBrakeMoves value 2");
        engine.handle_command("setoption name OpeningBrakeMs value 2000");
        // New game: Black searches from move 1 on; moves 1 and 2 are capped.
        engine.handle_command("ucinewgame");
        let cap = Duration::from_millis(2000);
        assert!(think(&mut engine, "e2e4") <= cap);
        assert!(think(&mut engine, "e2e4 e7e5 g1f3") <= cap);
        assert!(think(&mut engine, "e2e4 e7e5 g1f3 b8c6 f1b5") > cap);
        // A new game without "ucinewgame" is noticed by the smaller move number.
        assert!(think(&mut engine, "d2d4") <= cap);
        // movetime and the levels are never braked.
        engine.handle_command("position startpos");
        let mut fixed = go("movetime 5000", Color::White);
        engine.apply_opening_brake(&mut fixed);
        assert!(fixed.limits.time.unwrap() > cap);
    }

    #[test]
    fn own_book_is_off_at_full_strength_unless_set() {
        let mut engine = Engine::new();
        let level = strength::level(1500);
        assert!(level.book_moves > 0);
        // Not set: no book at full strength, the level keeps its own book.
        assert_eq!(engine.book_depth(None), 0);
        assert_eq!(engine.book_depth(Some(&level)), level.book_moves);
        // Set (as a GUI may do): full strength uses it, a level at most that.
        engine.handle_command(&format!("setoption name BookMoves value {MAX_BOOK_MOVES}"));
        assert_eq!(engine.book_depth(None), MAX_BOOK_MOVES);
        assert_eq!(engine.book_depth(Some(&level)), level.book_moves);
        engine.handle_command("setoption name BookMoves value 0");
        assert_eq!(engine.book_depth(Some(&level)), 0);
    }

    #[test]
    fn book_depth_can_be_set() {
        let mut engine = Engine::new();
        engine.handle_command("setoption name BookMoves value 4");
        assert_eq!(engine.book_moves, Some(4));
        engine.handle_command("setoption name BookMoves value 13");
        assert_eq!(engine.book_moves, Some(4));
        engine.handle_command("setoption name BookMoves value 0");
        assert_eq!(engine.book_moves, Some(0));
        engine.handle_command("setoption name Threads value 4");
        assert_eq!(engine.threads, 4);
        engine.handle_command("setoption name Threads value 0");
        assert_eq!(engine.threads, 4);
        assert_eq!(engine.contempt, DEFAULT_CONTEMPT);
        engine.handle_command("setoption name Contempt value 35");
        // Values with spaces and empty values reach the option.
        engine.handle_command("setoption name EvalFile value C:\\no such folder\\net.onn");
        assert!(engine.network.is_none());
        // An empty EvalFile brings the built-in network back.
        engine.handle_command("setoption name EvalFile value");
        engine.handle_command("setoption name UseNNUE value true");
        assert!(engine.use_nnue && engine.network.is_some());
        assert_eq!(engine.contempt, 35);
        engine.handle_command("setoption name Contempt value 500");
        assert_eq!(engine.contempt, 35);
    }

    #[test]
    fn reads_ponder_and_names_the_expected_reply() {
        let ponder = go("ponder wtime 60000 btime 60000", Color::White);
        assert!(ponder.ponder && !ponder.infinite && ponder.limits.time.is_some());
        assert!(!go("wtime 60000 btime 60000", Color::White).ponder);
        let game = parse_position("startpos".split_whitespace()).unwrap();
        let moves = legal_moves(game.position());
        let mut result = SearchResult {
            best_move: Some(moves[0]),
            score: 0,
            depth: 1,
            nodes: 1,
            line: vec![moves[0]],
            tb_hits: 0,
        };
        assert_eq!(bestmove_line(&result), format!("bestmove {}", moves[0]));
        result.line.push(moves[1]);
        assert_eq!(
            bestmove_line(&result),
            format!("bestmove {} ponder {}", moves[0], moves[1])
        );
    }

    #[test]
    fn syzygy_options_never_break_the_engine() {
        let mut engine = Engine::new();
        assert!(engine.syzygy_tables.is_none());
        engine.handle_command("setoption name SyzygyPath value C:\\no such folder\\syzygy");
        assert!(engine.syzygy_tables.is_none());
        engine.handle_command("setoption name SyzygyPath value <empty>");
        assert!(engine.syzygy_tables.is_none());
        engine.handle_command("setoption name SyzygyProbeDepth value 5");
        engine.handle_command("setoption name SyzygyProbeDepth value 0");
        assert_eq!(engine.syzygy_probe_depth, 5);
        engine.handle_command("setoption name Syzygy50MoveRule value false");
        assert!(!engine.syzygy_rule50);
        engine.handle_command("setoption name SyzygyProbeLimit value 4");
        engine.handle_command("setoption name SyzygyProbeLimit value 8");
        assert_eq!(engine.syzygy_probe_limit, 4);
    }

    #[test]
    fn move_overhead_is_kept_back_from_the_clock() {
        let mut engine = Engine::new();
        assert_eq!(engine.move_overhead, DEFAULT_OVERHEAD);
        engine.handle_command("setoption name Move Overhead value 2000");
        assert_eq!(engine.move_overhead, Duration::from_millis(2000));
        engine.handle_command("setoption name Move Overhead value 99999");
        assert_eq!(engine.move_overhead, Duration::from_millis(2000));
        let clock = |overhead| {
            parse_go("wtime 10000 btime 10000".split_whitespace(), Color::White, false, overhead)
                .unwrap()
                .limits
                .time
                .unwrap()
        };
        assert!(clock(Duration::from_millis(2000)) < clock(DEFAULT_OVERHEAD));
        // movetime keeps its own small overhead.
        let fixed = |overhead| {
            parse_go("movetime 1000".split_whitespace(), Color::White, false, overhead)
                .unwrap()
                .limits
                .time
        };
        assert_eq!(fixed(Duration::from_millis(2000)), fixed(DEFAULT_OVERHEAD));
    }

    #[test]
    fn formats_scores() {
        assert_eq!(format_score(35), "cp 35");
        assert_eq!(format_score(MATE - 3), "mate 2");
        assert_eq!(format_score(2 - MATE), "mate -1");
        assert_eq!(format_score(TB_WIN - 1), "cp 19999");
        assert_eq!(format_score(5 - TB_WIN), "cp -19995");
    }
}

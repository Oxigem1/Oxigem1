//! Test games: the current engine against an earlier version. All players
//! except the baseline run as separate programs and are controlled through UCI.

use crate::baseline;
use crate::book::{MAX_BOOK_MOVES, book_move};
use crate::search::{Limits, search};
use crate::game::{Game, Status};
use crate::movegen::legal_moves;
use crate::opponents::Version;
use crate::position::Position;
use crate::types::*;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

/// Random moves at the start of each game, unless set otherwise.
pub const OPENING_PLIES: u32 = 6;
/// Longer games are scored as a draw.
const MAX_PLIES: u32 = 300;
/// The plain baseline search can not watch the clock.
const BASELINE_DEPTH: u32 = 3;

pub struct MatchSettings {
    /// "baseline", a release, a git commit, "self" or a UCI program.
    pub opponent: String,
    pub games: u32,
    /// Thinking time per move.
    pub new_ms: u64,
    pub opponent_ms: u64,
    /// Plays with a clock of this many seconds per side instead.
    pub clock: Option<u64>,
    /// Added to the clock after every move, in milliseconds.
    pub increment_ms: u64,
    /// Random moves at the start of each game.
    pub opening_plies: u32,
    /// Take the opening moves from the book instead of playing random moves.
    pub book_openings: bool,
    /// Turns the players' own opening book off, so that every move after the
    /// opening is searched.
    pub no_book: bool,
    /// Strength levels (UCI_Elo); None plays at full strength.
    /// An Elo number, or "depth,nodes,tolerance,book" for calibration.
    pub new_elo: Option<String>,
    pub opponent_elo: Option<String>,
    /// Search threads (UCI option Threads); 1 does not send the option.
    pub new_threads: usize,
    pub opponent_threads: usize,
    /// Games at the same time in a match; 0 means half of the logical cores.
    pub concurrency: usize,
    /// More UCI options per side (name, value), sent after the others, e.g.
    /// UseNNUE and EvalFile (see `parse_options`).
    pub new_options: Vec<(String, String)>,
    pub opponent_options: Vec<(String, String)>,
}

/// Reads "Name=Value;Name=Value" (for --options and --opponent-options).
/// Values may contain spaces; an empty text gives no options.
pub fn parse_options(text: &str) -> Result<Vec<(String, String)>, String> {
    text.split(';')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .map(|part| match part.split_once('=') {
            Some((name, value)) if !name.trim().is_empty() => {
                Ok((name.trim().to_string(), value.trim().to_string()))
            }
            _ => Err(format!("option '{part}': expected Name=Value")),
        })
        .collect()
}

/// The options as "Name=Value; ..." for the output.
pub fn options_text(options: &[(String, String)]) -> String {
    let parts: Vec<String> = options.iter().map(|(n, v)| format!("{n}={v}")).collect();
    parts.join("; ")
}

pub(crate) enum Opponent {
    Baseline,
    Program(PathBuf),
}

enum Player {
    Baseline,
    Uci(UciPlayer),
}

impl Player {
    /// `go` is the UCI command that tells the available time.
    fn choose(&mut self, game: &Game, moves: &[String], go: &str) -> Result<String, String> {
        match self {
            Player::Baseline => baseline::best_moves(game, BASELINE_DEPTH)
                .0
                .first()
                .map(|m| m.to_string())
                .ok_or("no legal move".into()),
            Player::Uci(program) => program.choose(moves, go),
        }
    }
}

struct UciPlayer {
    process: Child,
    input: ChildStdin,
    output: BufReader<ChildStdout>,
}

impl UciPlayer {
    fn start(
        program: &Path,
        elo: Option<&str>,
        no_book: bool,
        threads: usize,
        options: &[(String, String)],
    ) -> Result<UciPlayer, String> {
        let mut process = Command::new(program)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", program.display()))?;
        let input = process.stdin.take().expect("stdin is piped");
        let output = BufReader::new(process.stdout.take().expect("stdout is piped"));
        let mut player = UciPlayer {
            process,
            input,
            output,
        };
        player.send("uci")?;
        player.read("uciok")?;
        if let Some(elo) = elo {
            player.send("setoption name UCI_LimitStrength value true")?;
            let name = if elo.contains(',') {
                "LevelSpec"
            } else {
                "UCI_Elo"
            };
            player.send(&format!("setoption name {name} value {elo}"))?;
        }
        if no_book {
            // Programs that do not know the option ignore it.
            player.send("setoption name BookMoves value 0")?;
        } else if elo.is_none() {
            // Since 3.1.2 the own book is off unless set; matches keep it on
            // at full strength, as before (levels use their own book).
            player.send(&format!("setoption name BookMoves value {MAX_BOOK_MOVES}"))?;
        }
        if threads > 1 {
            player.send(&format!("setoption name Threads value {threads}"))?;
        }
        if !options.is_empty() {
            for (name, value) in options {
                player.send(&format!("setoption name {name} value {value}"))?;
            }
            // An option the engine refuses (for example a network file that
            // cannot be loaded) must stop the test: otherwise it would
            // quietly measure something else.
            player.send("isready")?;
            loop {
                let mut line = String::new();
                match player.output.read_line(&mut line) {
                    Ok(0) => return Err("engine ended unexpectedly".into()),
                    Ok(_) if line.starts_with("readyok") => break,
                    Ok(_) if line.starts_with("info string error") => {
                        return Err(format!("{}: {}", program.display(), line.trim()));
                    }
                    Ok(_) => {}
                    Err(e) => return Err(format!("cannot read from engine: {e}")),
                }
            }
        }
        Ok(player)
    }

    fn send(&mut self, line: &str) -> Result<(), String> {
        writeln!(self.input, "{line}").map_err(|e| format!("engine does not listen: {e}"))
    }

    /// Reads up to the first line that starts with `prefix`.
    fn read(&mut self, prefix: &str) -> Result<String, String> {
        loop {
            let mut line = String::new();
            match self.output.read_line(&mut line) {
                Ok(0) => return Err("engine ended unexpectedly".into()),
                Ok(_) if line.starts_with(prefix) => return Ok(line),
                Ok(_) => {}
                Err(e) => return Err(format!("cannot read from engine: {e}")),
            }
        }
    }

    fn choose(&mut self, moves: &[String], go: &str) -> Result<String, String> {
        self.send(&format!("position startpos moves {}", moves.join(" ")))?;
        self.send(go)?;
        let line = self.read("bestmove")?;
        let mv = line.split_whitespace().nth(1);
        mv.map(str::to_string).ok_or("bestmove without move".into())
    }
}

impl Drop for UciPlayer {
    fn drop(&mut self) {
        let _ = self.process.kill();
        let _ = self.process.wait();
    }
}

/// Time and number of moves used by one player, and with a clock what was
/// left of it.
#[derive(Clone, Copy, Default)]
pub(crate) struct Usage {
    time: Duration,
    moves: u32,
    /// The longest single move.
    longest: Duration,
    /// Sum over the games of the clock at the end, and the games counted.
    end_clock: Duration,
    games: u32,
    /// The lowest the clock ever was right after a move.
    lowest_clock: Option<Duration>,
}

impl Usage {
    pub(crate) fn add(&mut self, other: Usage) {
        self.time += other.time;
        self.moves += other.moves;
        self.longest = self.longest.max(other.longest);
        self.end_clock += other.end_clock;
        self.games += other.games;
        self.lowest_clock = match (self.lowest_clock, other.lowest_clock) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
    }

    fn average_ms(&self) -> f64 {
        self.time.as_secs_f64() * 1000.0 / f64::from(self.moves.max(1))
    }

    /// Clock statistics in one line, for matches with a clock.
    pub(crate) fn clock_text(&self) -> String {
        let end = self.end_clock.as_secs_f64() / f64::from(self.games.max(1));
        let lowest = self.lowest_clock.unwrap_or_default().as_secs_f64();
        format!(
            "{:.0} ms per move, longest move {:.1} s, clock at the end {end:.1} s on average, lowest {lowest:.2} s",
            self.average_ms(),
            self.longest.as_secs_f64()
        )
    }
}

#[derive(Default)]
struct Totals {
    wins: u32,
    draws: u32,
    losses: u32,
    unfinished: u32,
    new_time_losses: u32,
    old_time_losses: u32,
    new: Usage,
    old: Usage,
    error: Option<String>,
}

pub fn run_match(settings: &MatchSettings) -> Result<(), String> {
    let opponent = find_opponent(&settings.opponent)?;
    let name = &settings.opponent;
    let level = |elo: &Option<String>| elo.as_deref().unwrap_or("full strength").to_string();
    println!(
        "Levels: current {}, {name} {}",
        level(&settings.new_elo),
        level(&settings.opponent_elo)
    );
    let opponent_limit = match opponent {
        Opponent::Baseline => format!("depth {BASELINE_DEPTH}"),
        Opponent::Program(_) => format!("{} ms", settings.opponent_ms),
    };
    match settings.clock {
        Some(seconds) => println!(
            "{} games: current version against {name}, {seconds} seconds per side + {} ms per move",
            settings.games, settings.increment_ms
        ),
        None => println!(
            "{} games: current version ({} ms per move) against {name} ({opponent_limit})",
            settings.games, settings.new_ms
        ),
    }

    let totals = Mutex::new(Totals::default());
    let next_game = AtomicU32::new(0);
    // Leave half of the logical cores free, so that timing stays reliable.
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let threads = match settings.concurrency {
        0 => (cores / 2).max(1),
        n => n,
    };
    if settings.new_threads > 1 {
        println!(
            "Threads: current version {}, {threads} game(s) at the same time",
            settings.new_threads
        );
    }

    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| {
                loop {
                    let index = next_game.fetch_add(1, Ordering::Relaxed);
                    let failed = totals.lock().unwrap().error.is_some();
                    if index >= settings.games || failed {
                        break;
                    }
                    match play_game(index, settings, &opponent) {
                        Ok(result) => {
                            println!("{}", result.text);
                            add_result(&mut totals.lock().unwrap(), &result);
                        }
                        Err(e) => {
                            totals.lock().unwrap().error = Some(format!("game {}: {e}", index + 1));
                        }
                    }
                }
            });
        }
    });

    let t = totals.into_inner().unwrap();
    if let Some(error) = t.error {
        return Err(error);
    }
    let (percent, margin) = score_with_margin(t.wins, t.draws, t.losses);
    println!(
        "\nCurrent version: {} wins, {} draws, {} losses",
        t.wins, t.draws, t.losses
    );
    println!("Score: {percent:.1} % (margin of error about +-{margin:.0} %)");
    let (elo, low, high) = elo_difference(t.wins, t.draws, t.losses);
    println!("Elo difference: {elo:+.0} (95 % range {low:+.0} to {high:+.0})");
    println!("Draws because of the move limit: {}", t.unfinished);
    if settings.clock.is_some() {
        println!(
            "Lost on time: current {}, {name} {}",
            t.new_time_losses, t.old_time_losses
        );
    }
    if settings.clock.is_some() {
        println!("Time current: {}", t.new.clock_text());
        println!("Time {name}: {}", t.old.clock_text());
    } else {
        println!(
            "Average time per move: current {:.1} ms, {name} {:.1} ms",
            t.new.average_ms(),
            t.old.average_ms()
        );
    }
    Ok(())
}

pub(crate) fn find_opponent(name: &str) -> Result<Opponent, String> {
    if name == "baseline" {
        return Ok(Opponent::Baseline);
    }
    if name == "self" {
        let program = std::env::current_exe().map_err(|e| e.to_string())?;
        return Ok(Opponent::Program(program));
    }
    // Any other UCI program, e.g. Stockfish for calibrating the levels.
    let path = Path::new(name);
    if path.is_file() {
        return Ok(Opponent::Program(path.to_path_buf()));
    }
    Ok(Opponent::Program(Version::find(name)?.program()?))
}

/// Score in percent and its approximate 95 % margin of error.
fn score_with_margin(wins: u32, draws: u32, losses: u32) -> (f64, f64) {
    let n = f64::from(wins + draws + losses);
    let (w, d) = (f64::from(wins) / n, f64::from(draws) / n);
    let mean = w + d / 2.0;
    let variance = (w + d / 4.0 - mean * mean).max(0.0);
    (100.0 * mean, 196.0 * (variance / n).sqrt())
}

/// Elo difference that belongs to a score, with its 95 % range.
pub fn elo_difference(wins: u32, draws: u32, losses: u32) -> (f64, f64, f64) {
    let (percent, margin) = score_with_margin(wins, draws, losses);
    let elo = |p: f64| {
        let p = (p / 100.0).clamp(0.001, 0.999);
        -400.0 * (1.0 / p - 1.0).log10()
    };
    (elo(percent), elo(percent - margin), elo(percent + margin))
}

/// What one game ended with, from the point of view of the current version.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Outcome {
    Win,
    Draw,
    Loss,
}

impl Outcome {
    /// 1 for a win, 0.5 for a draw, 0 for a loss.
    pub(crate) fn points(self) -> f64 {
        match self {
            Outcome::Win => 1.0,
            Outcome::Draw => 0.5,
            Outcome::Loss => 0.0,
        }
    }
}

pub(crate) struct GameResult {
    pub(crate) outcome: Outcome,
    /// Draw because the game reached the move limit.
    unfinished: bool,
    /// Which side lost on time: Loss = the current version, Win = the opponent.
    pub(crate) time_loss: Option<Outcome>,
    pub(crate) new: Usage,
    pub(crate) old: Usage,
    /// One line for the list of games.
    pub(crate) text: String,
}

/// Two games in a row share an opening, with swapped colors.
pub(crate) fn play_game(
    index: u32,
    settings: &MatchSettings,
    opponent: &Opponent,
) -> Result<GameResult, String> {
    let seed = u64::from(index / 2) + 1;
    let (mut game, mut moves) = if settings.book_openings {
        book_opening(seed, settings.opening_plies)
    } else {
        random_opening(seed, settings.opening_plies)
    };
    let new_color = if index.is_multiple_of(2) {
        Color::White
    } else {
        Color::Black
    };
    let own_program = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut new_player = Player::Uci(UciPlayer::start(
        &own_program,
        settings.new_elo.as_deref(),
        settings.no_book,
        settings.new_threads,
        &settings.new_options,
    )?);
    let mut old_player = match opponent {
        Opponent::Baseline => Player::Baseline,
        Opponent::Program(path) => Player::Uci(UciPlayer::start(
            path,
            settings.opponent_elo.as_deref(),
            settings.no_book,
            settings.opponent_threads,
            &settings.opponent_options,
        )?),
    };
    let (mut new, mut old) = (Usage::default(), Usage::default());

    let mut clocks = settings.clock.map(|s| [Duration::from_secs(s); 2]);
    let mut out_of_time = None;
    let mut status = game.status();
    for _ in 0..MAX_PLIES {
        if status != Status::Running {
            break;
        }
        let side = game.position().side;
        let (player, usage, name, ms) = if side == new_color {
            (&mut new_player, &mut new, "current", settings.new_ms)
        } else {
            let name = settings.opponent.as_str();
            (&mut old_player, &mut old, name, settings.opponent_ms)
        };
        let increment = Duration::from_millis(settings.increment_ms);
        let go = match clocks {
            Some([w, b]) if increment.is_zero() => {
                format!("go wtime {} btime {}", w.as_millis(), b.as_millis())
            }
            Some([w, b]) => format!(
                "go wtime {} btime {} winc {inc} binc {inc}",
                w.as_millis(),
                b.as_millis(),
                inc = increment.as_millis()
            ),
            None => format!("go movetime {ms}"),
        };
        let start = Instant::now();
        let text = player
            .choose(&game, &moves, &go)
            .map_err(|e| format!("{name}: {e}"))?;
        let time = start.elapsed();
        usage.add(Usage {
            time,
            moves: 1,
            longest: time,
            ..Usage::default()
        });
        if let Some(clocks) = &mut clocks {
            let clock = &mut clocks[side as usize];
            *clock = clock.saturating_sub(time);
            if clock.is_zero() {
                out_of_time = Some(side);
                break;
            }
            usage.add(Usage {
                lowest_clock: Some(*clock),
                ..Usage::default()
            });
            *clock += increment;
        }
        let mv = legal_moves(game.position())
            .into_iter()
            .find(|m| m.to_string() == text)
            .ok_or_else(|| format!("{name} played illegal move {text}"))?;
        game.play(mv);
        moves.push(text);
        status = game.status();
    }

    if let Some(clocks) = clocks {
        for (usage, color) in [(&mut new, new_color), (&mut old, new_color.opposite())] {
            usage.add(Usage {
                end_clock: clocks[color as usize],
                games: 1,
                ..Usage::default()
            });
        }
    }
    let (outcome, time_loss, result) = match status {
        _ if out_of_time == Some(new_color) => (
            Outcome::Loss,
            Some(Outcome::Loss),
            "current loses on time",
        ),
        _ if out_of_time.is_some() => (
            Outcome::Win,
            Some(Outcome::Win),
            "opponent loses on time",
        ),
        Status::Checkmate(winner) if winner == new_color => (Outcome::Win, None, "current wins"),
        Status::Checkmate(_) => (Outcome::Loss, None, "opponent wins"),
        _ => (Outcome::Draw, None, "draw"),
    };
    Ok(GameResult {
        outcome,
        unfinished: out_of_time.is_none() && status == Status::Running,
        time_loss,
        new,
        old,
        text: format!(
            "Game {:3}: current plays {new_color:?}, {result} ({status:?})",
            index + 1
        ),
    })
}

fn add_result(t: &mut Totals, r: &GameResult) {
    t.new.add(r.new);
    t.old.add(r.old);
    match r.outcome {
        Outcome::Win => t.wins += 1,
        Outcome::Draw => t.draws += 1,
        Outcome::Loss => t.losses += 1,
    }
    t.unfinished += u32::from(r.unfinished);
    match r.time_loss {
        Some(Outcome::Loss) => t.new_time_losses += 1,
        Some(_) => t.old_time_losses += 1,
        None => {}
    }
}

/// Random moves after the book line. The book has only about 160 different
/// lines, these make many more openings out of them.
const EXTRA_PLIES: u32 = 2;
/// Openings that are more uneven than this (in centipawns) are not used.
const MAX_OPENING_SCORE: i32 = 150;
/// Depth of the search that checks an opening.
const OPENING_CHECK_DEPTH: u32 = 5;

/// An opening from the book: up to `plies` book moves, chosen by `seed`,
/// then a few random moves. Only fairly even openings are taken.
pub(crate) fn book_opening(seed: u64, plies: u32) -> (Game, Vec<String>) {
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    loop {
        let mut game = Game::new(Position::start());
        let mut played = Vec::new();
        for _ in 0..plies {
            let choice = next_random(&mut state);
            let Some(mv) = book_move(game.position(), MAX_BOOK_MOVES, choice) else {
                break;
            };
            game.play(mv);
            played.push(mv.to_string());
        }
        for _ in 0..EXTRA_PLIES {
            let moves = legal_moves(game.position());
            if moves.is_empty() {
                break;
            }
            let mv = moves[(next_random(&mut state) % moves.len() as u64) as usize];
            game.play(mv);
            played.push(mv.to_string());
        }
        let limits = Limits {
            depth: Some(OPENING_CHECK_DEPTH),
            ..Limits::default()
        };
        if game.status() == Status::Running
            && search(&game, &limits).score.abs() <= MAX_OPENING_SCORE
        {
            return (game, played);
        }
    }
}

fn random_opening(seed: u64, plies: u32) -> (Game, Vec<String>) {
    // Multiplying spreads small seeds over all bits.
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    loop {
        let mut game = Game::new(Position::start());
        let mut played = Vec::new();
        for _ in 0..plies {
            let moves = legal_moves(game.position());
            if moves.is_empty() {
                break;
            }
            let index = next_random(&mut state) % moves.len() as u64;
            let mv = moves[index as usize];
            game.play(mv);
            played.push(mv.to_string());
        }
        if game.status() == Status::Running {
            return (game, played);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_score_and_margin() {
        assert_eq!(score_with_margin(40, 0, 0), (100.0, 0.0));
        let (percent, margin) = score_with_margin(20, 0, 20);
        assert_eq!(percent, 50.0);
        assert!((margin - 15.5).abs() < 0.1);
    }

    #[test]
    fn converts_scores_to_elo() {
        let (elo, low, high) = elo_difference(64, 0, 36);
        assert!((elo - 100.0).abs() < 2.0, "{elo}");
        assert!(low < elo && elo < high);
        assert_eq!(elo_difference(10, 0, 10).0.round(), 0.0);
    }

    #[test]
    fn reads_uci_options() {
        let options = parse_options("UseNNUE=true; EvalFile=C:\\nets\\my net.onn;Hash=64;").unwrap();
        assert_eq!(
            options,
            [
                ("UseNNUE".to_string(), "true".to_string()),
                ("EvalFile".to_string(), "C:\\nets\\my net.onn".to_string()),
                ("Hash".to_string(), "64".to_string()),
            ]
        );
        assert!(parse_options("").unwrap().is_empty());
        assert!(parse_options("UseNNUE").is_err());
        assert!(parse_options("=5").is_err());
    }

    #[test]
    fn unknown_opponent_is_an_error() {
        assert!(find_opponent("no-such-version").is_err());
    }
}

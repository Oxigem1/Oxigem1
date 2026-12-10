//! Terminal mode to play against the engine (a development helper).

use crate::book::{MAX_BOOK_MOVES, book_move};
use crate::draw::{self, Offer, Reason};
use crate::game::{Game, Status};
use crate::movegen::legal_moves;
use crate::position::Position;
use crate::search::{Limits, MATE, MATE_THRESHOLD, SearchResult, search};
use crate::time::plan_move;
use crate::types::*;
use std::io::{self, BufRead, Write};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const HELP: &str = "Input:
  e2e4    move: from square and to square
  e1g1    castling: move only the king
  e7e8q   promotion: q queen, r rook, b bishop, n knight
  moves   list all legal moves
  board   show the board again
  help    show this help
  draw    offer a draw (also: patt)
  resign  resign (also: loose)";

#[derive(Clone, Copy)]
pub enum TimeControl {
    /// Fixed thinking time of the engine for each move, no clock for the player.
    PerMove(Duration),
    /// Both sides have a clock for the whole game.
    Clock(Duration),
}

pub fn play(human: Color, control: TimeControl) -> io::Result<()> {
    let mut clocks = match control {
        TimeControl::PerMove(_) => None,
        TimeControl::Clock(time) => Some([time; 2]),
    };
    let mut game = Game::new(Position::start());
    let mut input = io::stdin().lock();
    // The engine's opinion after its last move.
    let mut engine_score = None;
    println!("You play {}.\n\n{HELP}\n", color_name(human));

    loop {
        println!("{}", game.position());
        if let Some(text) = ending(game.status()) {
            println!("{text}");
            return Ok(());
        }
        let side = game.position().side;
        if game.position().in_check(side) {
            println!("Check!");
        }
        if let Some([white, black]) = clocks {
            println!(
                "Clock: White {}, Black {}",
                clock_text(white),
                clock_text(black)
            );
        }
        let start = Instant::now();
        let mv = if side == human {
            match read_move(&game, &mut input, engine_score)? {
                Some(mv) => mv,
                None => return Ok(()),
            }
        } else {
            if let Some(mv) = book_move(game.position(), MAX_BOOK_MOVES, random_seed()) {
                println!("Engine plays: {mv} (from the opening book)\n");
                game.play(mv);
                continue;
            }
            println!("The engine is thinking ...");
            let (time, soft_time) = match (control, clocks) {
                (_, Some(clocks)) => {
                    let budget = plan_move(clocks[side as usize], Duration::ZERO, None);
                    (budget.hard, Some(budget.soft))
                }
                (TimeControl::PerMove(time) | TimeControl::Clock(time), None) => (time, None),
            };
            let limits = Limits {
                time: Some(time),
                soft_time,
                seed: random_seed(),
                ..Limits::default()
            };
            let result = search(&game, &limits);
            engine_score = Some(result.score);
            let mv = result.best_move.expect("running game has a move");
            println!("Engine plays: {mv}");
            println!("({})\n", describe(&result));
            mv
        };
        if let Some(clocks) = &mut clocks {
            let clock = &mut clocks[side as usize];
            *clock = clock.saturating_sub(start.elapsed());
            if clock.is_zero() {
                println!("{}", time_over(&game, side));
                return Ok(());
            }
        }
        game.play(mv);
    }
}

/// Running out of time loses, unless the opponent only has a bare king.
fn time_over(game: &Game, loser: Color) -> String {
    let name = color_name(loser);
    let winner = loser.opposite();
    if game.position().color(winner).count_ones() == 1 {
        format!("{name} ran out of time, but the opponent has only the king: draw.")
    } else {
        format!(
            "{name} ran out of time. {} wins.",
            color_name(winner)
        )
    }
}

/// Minutes and seconds, e.g. "9:05".
fn clock_text(time: Duration) -> String {
    let seconds = time.as_secs();
    format!("{}:{:02}", seconds / 60, seconds % 60)
}

/// Asks until a legal move is entered. None means the game is over: the
/// player resigns or leaves, or the engine accepts a draw.
fn read_move(
    game: &Game,
    input: &mut impl BufRead,
    engine_score: Option<i32>,
) -> io::Result<Option<Move>> {
    let legal = legal_moves(game.position());
    loop {
        print!("Your move: ");
        io::stdout().flush()?;
        let mut line = String::new();
        if input.read_line(&mut line)? == 0 {
            println!("\nInput closed.");
            return Ok(None);
        }
        let text = line.trim().to_lowercase();
        match text.as_str() {
            "" => continue,
            "help" | "hilfe" => println!("{HELP}"),
            "board" | "brett" => println!("{}", game.position()),
            "moves" | "zuege" | "züge" => {
                let names: Vec<String> = legal.iter().map(|m| m.to_string()).collect();
                println!("{}", names.join(" "));
            }
            "resign" | "loose" => {
                println!("You resign. The engine wins.");
                return Ok(None);
            }
            "draw" | "patt" => {
                let offer = Offer {
                    position: game.position(),
                    plies: game.history().len() - 1,
                    engine_score,
                    engine_elo: None,
                };
                match draw::accepts(&offer) {
                    None => println!("The engine declines the draw. The game goes on."),
                    Some(reason) => {
                        let why = match reason {
                            Reason::WorseAfterEnoughMoves => "is worse",
                            Reason::MateInOne => "sees your mate in 1",
                            Reason::MateInTwo => "sees your mate in 2",
                        };
                        println!("Draw: the engine {why} and accepts.");
                        return Ok(None);
                    }
                }
            }
            _ => {
                if let Some(&mv) = legal.iter().find(|m| m.to_string() == text) {
                    println!();
                    return Ok(Some(mv));
                }
                if legal.iter().any(|m| m.to_string() == format!("{text}q")) {
                    println!("Choose a piece and add q, r, b or n, e.g. {text}q");
                } else {
                    println!("Not possible: \"{text}\". Type moves to list all legal moves.");
                }
            }
        }
    }
}

fn ending(status: Status) -> Option<String> {
    let text = match status {
        Status::Running => return None,
        Status::Checkmate(winner) => {
            return Some(format!("Checkmate. {} wins.", color_name(winner)));
        }
        Status::Stalemate => "Draw: stalemate.",
        Status::ThreefoldRepetition => "Draw: threefold repetition.",
        Status::FiftyMoves => "Draw: fifty-move rule.",
        Status::InsufficientMaterial => "Draw: insufficient material.",
    };
    Some(text.to_string())
}

fn color_name(color: Color) -> &'static str {
    match color {
        Color::White => "White",
        Color::Black => "Black",
    }
}

/// Depth, score and speed of a search, as seen by the engine.
fn describe(result: &SearchResult) -> String {
    let score = if result.score.abs() > MATE_THRESHOLD {
        let moves = (MATE - result.score.abs() + 1) / 2;
        let winner = if result.score > 0 { "the engine" } else { "you" };
        format!("mate in {moves} for {winner}")
    } else {
        format!("{:+.2}", f64::from(result.score) / 100.0)
    };
    format!(
        "depth {}, engine score {score}, {} nodes",
        result.depth, result.nodes
    )
}

/// Varies the choice between equally good moves.
fn random_seed() -> u64 {
    let now = SystemTime::now().duration_since(UNIX_EPOCH);
    now.map_or(1, |t| t.as_nanos() as u64 | 1)
}

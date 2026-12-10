//! Opening book: good moves for the first moves of a game, so that the engine
//! does not need to think there.
//!
//! The candidate lines come from the Lichess list of chess opening names
//! (public domain, CC0, see `book/SOURCE.md`). Our own search checked every
//! candidate move; only good ones made it into `book/book.txt`.

use crate::game::Game;
use crate::movegen::legal_moves;
use crate::position::{Position, START_FEN};
use crate::search::{Limits, search_with};
use crate::table::Table;
use crate::types::*;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

/// The book reaches this many moves per side at most.
pub const MAX_BOOK_MOVES: u32 = 12;

/// Book positions (by hash) and their good moves.
static BOOK: LazyLock<HashMap<u64, Vec<String>>> =
    LazyLock::new(|| parse(include_str!("../book/book.txt")));

fn parse(text: &str) -> HashMap<u64, Vec<String>> {
    let mut book = HashMap::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let Some((epd, moves)) = line.split_once(';') else {
            continue;
        };
        if let Ok(pos) = Position::from_fen(&format!("{epd} 0 1")) {
            let moves = moves.split_whitespace().map(str::to_string).collect();
            book.insert(pos.hash(), moves);
        }
    }
    book
}

/// A book move for the position, or None. `max_moves` is the last move number
/// that may come from the book; 0 turns the book off. `seed` picks one of
/// several good moves.
pub fn book_move(pos: &Position, max_moves: u32, seed: u64) -> Option<Move> {
    if pos.fullmove_number > max_moves {
        return None;
    }
    let candidates = BOOK.get(&pos.hash())?;
    let legal = legal_moves(pos);
    let moves: Vec<Move> = candidates
        .iter()
        .filter_map(|text| legal.iter().find(|m| m.to_string() == *text).copied())
        .collect();
    if moves.is_empty() {
        return None;
    }
    let mut state = seed | 1;
    Some(moves[(next_random(&mut state) % moves.len() as u64) as usize])
}

/// Is `mv` one of the book moves of the position? Used by the game analysis;
/// the engine itself picks its moves with `book_move`.
pub fn is_book_move(pos: &Position, mv: Move) -> bool {
    BOOK.get(&pos.hash())
        .is_some_and(|moves| moves.iter().any(|m| *m == mv.to_string()))
}

/// Finds the move written in standard notation (SAN), e.g. "Nf3", "exd5",
/// "O-O" or "e8=Q+".
pub fn parse_san(pos: &Position, san: &str) -> Option<Move> {
    let text = san.trim_end_matches(['+', '#', '!', '?']);
    let legal = legal_moves(pos);
    let castle = match text {
        "O-O" | "0-0" => Some(MoveKind::CastleKing),
        "O-O-O" | "0-0-0" => Some(MoveKind::CastleQueen),
        _ => None,
    };
    if let Some(kind) = castle {
        return legal.into_iter().find(|m| m.kind == kind);
    }

    let (text, promotion) = match text.split_once('=') {
        Some((rest, piece)) => (rest, Some(Piece::from_char(piece.chars().next()?)?)),
        None => (text, None),
    };
    let piece = match text.chars().next()? {
        c @ ('N' | 'B' | 'R' | 'Q' | 'K') => Piece::from_char(c)?,
        _ => Piece::Pawn,
    };
    let body = if piece == Piece::Pawn {
        text
    } else {
        &text[1..]
    };
    let body = body.replace('x', "");
    if body.len() < 2 {
        return None;
    }
    let to = parse_square(&body[body.len() - 2..])?;
    let hint = &body[..body.len() - 2];

    let matches: Vec<Move> = legal
        .into_iter()
        .filter(|m| {
            let name = square_name(m.from);
            let promoted = match m.kind {
                MoveKind::Promotion(p) | MoveKind::PromotionCapture(p) => Some(p),
                _ => None,
            };
            m.to == to
                && pos.piece_at(m.from).map(|(_, p)| p) == Some(piece)
                && promoted == promotion
                && hint.chars().all(|c| name.contains(c))
        })
        .collect();
    // Ambiguous or unknown notation is rejected.
    (matches.len() == 1).then(|| matches[0])
}

/// Builds the book text from opening lists in the Lichess format (tab
/// separated: eco, name, pgn). Every candidate move is searched to `depth`;
/// moves that are clearly worse than the best candidate are left out.
pub fn build(lists: &[String], depth: u32, threads: usize) -> Result<String, String> {
    // Collect the tree: position -> candidate moves, up to MAX_BOOK_MOVES.
    let mut tree: HashMap<u64, (Position, Vec<Move>)> = HashMap::new();
    for line in lists
        .iter()
        .flat_map(|l| l.lines())
        .filter(|l| !l.starts_with("eco	"))
    {
        let Some(pgn) = line.split('\t').nth(2) else {
            continue;
        };
        let mut pos = Position::start();
        for san in pgn.split_whitespace().filter(|w| !w.ends_with('.')) {
            if pos.fullmove_number > MAX_BOOK_MOVES {
                break;
            }
            let mv = parse_san(&pos, san).ok_or_else(|| format!("bad move {san} in: {line}"))?;
            let entry = tree.entry(pos.hash()).or_insert((pos, Vec::new()));
            if !entry.1.contains(&mv) {
                entry.1.push(mv);
            }
            pos = pos.make_move(mv).expect("legal move");
        }
    }

    // Search every candidate. Done in parallel: thousands of searches.
    let jobs: Vec<(u64, Position, Move)> = tree
        .iter()
        .flat_map(|(&key, (pos, moves))| moves.iter().map(move |&mv| (key, *pos, mv)))
        .collect();
    let next = AtomicUsize::new(0);
    let (sender, receiver) = mpsc::channel();
    thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            let sender = sender.clone();
            let (jobs, next) = (&jobs, &next);
            scope.spawn(move || {
                let table = Table::new(16);
                let limits = Limits {
                    depth: Some(depth),
                    ..Limits::default()
                };
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(key, pos, mv)) = jobs.get(index) else {
                        break;
                    };
                    let after = Game::new(pos.make_move(mv).expect("legal move"));
                    table.clear();
                    let result = search_with(&after, &limits, &table, &mut |_| {});
                    // The score is seen from the opponent; turn it around.
                    sender
                        .send((key, mv, -result.score))
                        .expect("receiver waits");
                    if index % 500 == 0 {
                        eprintln!("searched {index} of {} moves", jobs.len());
                    }
                }
            });
        }
    });
    drop(sender);
    let mut scores: HashMap<u64, Vec<(Move, i32)>> = HashMap::new();
    for (key, mv, score) in receiver {
        scores.entry(key).or_default().push((mv, score));
    }

    // Keep good moves only, then only positions that can still be reached.
    let mut good: HashMap<u64, Vec<Move>> = HashMap::new();
    for (key, moves) in scores {
        let best = moves.iter().map(|&(_, s)| s).max().unwrap_or(0);
        let kept: Vec<Move> = moves
            .into_iter()
            .filter(|&(_, s)| s >= best - KEEP_MARGIN && s >= WORST_SCORE)
            .map(|(m, _)| m)
            .collect();
        if !kept.is_empty() {
            good.insert(key, kept);
        }
    }
    let mut lines = Vec::new();
    let mut seen = HashSet::new();
    let mut todo = vec![Position::start()];
    while let Some(pos) = todo.pop() {
        if !seen.insert(pos.hash()) {
            continue;
        }
        let Some(moves) = good.get(&pos.hash()) else {
            continue;
        };
        let mut names: Vec<String> = moves.iter().map(|m| m.to_string()).collect();
        names.sort();
        lines.push(format!("{};{}", epd(&pos), names.join(" ")));
        todo.extend(moves.iter().map(|&m| pos.make_move(m).expect("legal move")));
    }
    lines.sort();
    let header = format!(
        "# Opening book, generated by `engine makebook` with search depth {depth}.\n\
         # Candidates: Lichess chess-openings (CC0), see SOURCE.md.\n\
         # Format: position (FEN without move counters);good moves\n"
    );
    Ok(header + &lines.join("\n") + "\n")
}

/// A move is kept if it is at most this much worse than the best candidate...
const KEEP_MARGIN: i32 = 20;
/// ...and does not leave the side clearly worse.
const WORST_SCORE: i32 = -30;

fn epd(pos: &Position) -> String {
    let fen = pos.to_fen();
    fen.rsplitn(3, ' ').nth(2).unwrap_or(&fen).to_string()
}

/// Whether the start position is in the book (a quick self check).
pub fn is_available() -> bool {
    Position::from_fen(START_FEN).is_ok_and(|p| BOOK.contains_key(&p.hash()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn play(moves: &[&str]) -> Position {
        let mut pos = Position::start();
        for san in moves {
            pos = pos.make_move(parse_san(&pos, san).unwrap()).unwrap();
        }
        pos
    }

    #[test]
    fn reads_standard_notation() {
        let pos = play(&["e4", "e5", "Nf3", "Nc6", "Bb5", "a6", "Bxc6", "dxc6", "O-O"]);
        assert!(
            pos.to_fen()
                .starts_with("r1bqkbnr/1pp2ppp/p1p5/4p3/4P3/5N2/PPPP1PPP/RNBQ1RK1 b kq")
        );
        // Two knights can go to d2: the file tells which one.
        let pos = Position::from_fen("4k3/8/8/8/8/5N2/8/1N2K3 w - - 0 1").unwrap();
        assert!(parse_san(&pos, "Nd2").is_none());
        assert_eq!(parse_san(&pos, "Nbd2").unwrap().to_string(), "b1d2");
        let pos = Position::from_fen("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        assert_eq!(parse_san(&pos, "b8=N+").unwrap().to_string(), "b7b8n");
        assert!(parse_san(&pos, "Ke9").is_none());
    }

    #[test]
    fn book_knows_the_start_and_respects_the_depth() {
        assert!(is_available());
        let start = Position::start();
        assert!(book_move(&start, MAX_BOOK_MOVES, 1).is_some());
        assert!(book_move(&start, 0, 1).is_none());
        let late = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 13");
        assert!(book_move(&late.unwrap(), MAX_BOOK_MOVES, 1).is_none());
    }

    #[test]
    fn different_seeds_give_different_moves() {
        let start = Position::start();
        let moves: HashSet<String> = (1..50)
            .map(|seed| {
                book_move(&start, MAX_BOOK_MOVES, seed * 7919)
                    .unwrap()
                    .to_string()
            })
            .collect();
        assert!(moves.len() > 1, "{moves:?}");
    }

    #[test]
    fn every_book_move_is_legal() {
        for (pos_key, moves) in BOOK.iter() {
            assert!(!moves.is_empty(), "{pos_key}");
        }
        let text = include_str!("../book/book.txt");
        for line in text.lines().filter(|l| !l.starts_with('#')) {
            let (epd, moves) = line.split_once(';').unwrap();
            let pos = Position::from_fen(&format!("{epd} 0 1")).unwrap();
            let legal: Vec<String> = legal_moves(&pos).iter().map(|m| m.to_string()).collect();
            for mv in moves.split_whitespace() {
                assert!(legal.iter().any(|l| l == mv), "{line}");
            }
        }
    }
}

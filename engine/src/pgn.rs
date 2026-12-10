//! Games as PGN text, the usual file format for chess games. Moves are
//! written in standard notation (SAN), e.g. "Nf3" or "exd5".

use crate::movegen::legal_moves;
use crate::position::Position;
use crate::types::*;
use std::time::{SystemTime, UNIX_EPOCH};

/// Everything that goes into a PGN file.
pub struct Record {
    /// Moves in UCI notation (e2e4), from the start position.
    pub moves: Vec<String>,
    pub white: String,
    pub black: String,
    /// "1-0", "0-1", "1/2-1/2", or "*" while the game is not finished.
    pub result: String,
    /// Start of the game.
    pub started: SystemTime,
    /// Thinking time per side in seconds.
    pub seconds: u64,
    /// Strength level of the engine; None is full strength.
    pub engine_elo: Option<u32>,
    /// A short text about the end, e.g. "Checkmate. White wins."
    pub comment: Option<String>,
}

/// Longest line of the move text, as the PGN standard asks.
const LINE_LENGTH: usize = 79;

pub fn to_pgn(record: &Record) -> String {
    let (date, time) = utc_date_time(record.started);
    let level = record
        .engine_elo
        .map_or("full strength".to_string(), |e| e.to_string());
    let tags = [
        ("Event", "Game against the engine".to_string()),
        ("Site", crate::FULL_NAME.to_string()),
        ("Date", date.clone()),
        ("Round", "-".to_string()),
        ("White", record.white.clone()),
        ("Black", record.black.clone()),
        ("Result", record.result.clone()),
        ("UTCDate", date),
        ("UTCTime", time),
        ("TimeControl", record.seconds.to_string()),
        ("EngineLevel", level),
    ];
    let mut text = String::new();
    for (name, value) in tags {
        let value = value.replace('\\', "\\\\").replace('"', "\\\"");
        text += &format!("[{name} \"{value}\"]\n");
    }
    text.push('\n');

    let mut words = Vec::new();
    let mut pos = Position::start();
    for (i, uci) in record.moves.iter().enumerate() {
        let Some(mv) = legal_moves(&pos)
            .into_iter()
            .find(|m| m.to_string() == *uci)
        else {
            break;
        };
        if i % 2 == 0 {
            words.push(format!("{}.", i / 2 + 1));
        }
        words.push(san(&pos, mv));
        pos = pos.make_move(mv).expect("legal move");
    }
    if let Some(comment) = &record.comment {
        words.push(format!("{{{}}}", comment.replace('}', ")")));
    }
    words.push(record.result.clone());

    let mut line = String::new();
    for word in words {
        if !line.is_empty() && line.len() + 1 + word.len() > LINE_LENGTH {
            text += &line;
            text.push('\n');
            line.clear();
        }
        if !line.is_empty() {
            line.push(' ');
        }
        line += &word;
    }
    text + &line + "\n"
}

/// The move in standard notation. `mv` must be legal in `pos`.
pub fn san(pos: &Position, mv: Move) -> String {
    let mut text = match mv.kind {
        MoveKind::CastleKing => "O-O".to_string(),
        MoveKind::CastleQueen => "O-O-O".to_string(),
        _ => {
            let (_, piece) = pos.piece_at(mv.from).expect("a piece moves");
            let capture = matches!(
                mv.kind,
                MoveKind::Capture | MoveKind::EnPassant | MoveKind::PromotionCapture(_)
            );
            let from = square_name(mv.from);
            let mut text = String::new();
            if piece == Piece::Pawn {
                if capture {
                    text.push_str(&from[..1]);
                }
            } else {
                text.push(piece.to_char(Color::White));
                text += &disambiguation(pos, mv, piece);
            }
            if capture {
                text.push('x');
            }
            text += &square_name(mv.to);
            if let MoveKind::Promotion(p) | MoveKind::PromotionCapture(p) = mv.kind {
                text.push('=');
                text.push(p.to_char(Color::White));
            }
            text
        }
    };
    let next = pos.make_move(mv).expect("legal move");
    if next.in_check(next.side) {
        text.push(if legal_moves(&next).is_empty() {
            '#'
        } else {
            '+'
        });
    }
    text
}

/// File, rank or both of the starting square, if another piece of the same
/// kind could go to the same square.
fn disambiguation(pos: &Position, mv: Move, piece: Piece) -> String {
    let others: Vec<Move> = legal_moves(pos)
        .into_iter()
        .filter(|m| {
            m.to == mv.to
                && m.from != mv.from
                && pos.piece_at(m.from).map(|(_, p)| p) == Some(piece)
        })
        .collect();
    if others.is_empty() {
        return String::new();
    }
    let from = square_name(mv.from);
    let same_file = others.iter().any(|m| m.from % 8 == mv.from % 8);
    let same_rank = others.iter().any(|m| m.from / 8 == mv.from / 8);
    match (same_file, same_rank) {
        (false, _) => from[..1].to_string(),
        (true, false) => from[1..].to_string(),
        (true, true) => from,
    }
}

/// A file name for a game started at `started`, e.g.
/// "partie-2026-11-26_14-03-12.pgn" (UTC).
pub fn file_name(started: SystemTime) -> String {
    let (date, time) = utc_date_time(started);
    format!(
        "partie-{}_{}.pgn",
        date.replace('.', "-"),
        time.replace(':', "-")
    )
}

/// "YYYY.MM.DD" and "HH:MM:SS" in UTC.
pub fn utc_date_time(time: SystemTime) -> (String, String) {
    let seconds = time.duration_since(UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let (days, rest) = (seconds / 86_400, seconds % 86_400);
    let (year, month, day) = civil_date(days as i64);
    (
        format!("{year:04}.{month:02}.{day:02}"),
        format!(
            "{:02}:{:02}:{:02}",
            rest / 3600,
            rest % 3600 / 60,
            rest % 60
        ),
    )
}

/// Year, month and day of a day number counted from 1970-01-01
/// (the well-known algorithm by Howard Hinnant).
fn civil_date(days: i64) -> (i64, u32, u32) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * mp + 2) / 5 + 1) as u32;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::book::parse_san;
    use std::time::Duration;

    fn record(moves: &[&str], result: &str) -> Record {
        Record {
            moves: moves.iter().map(|m| m.to_string()).collect(),
            white: "Spieler".into(),
            black: "Oxigem".into(),
            result: result.into(),
            started: UNIX_EPOCH + Duration::from_secs(1_764_158_400),
            seconds: 600,
            engine_elo: Some(1200),
            comment: Some("Checkmate. Black wins.".into()),
        }
    }

    #[test]
    fn writes_a_whole_game() {
        // Fool's mate.
        let pgn = to_pgn(&record(&["f2f3", "e7e5", "g2g4", "d8h4"], "0-1"));
        assert!(pgn.contains("[Date \"2025.11.26\"]\n"), "{pgn}");
        assert!(pgn.contains("[UTCTime \"12:00:00\"]\n"));
        let started = UNIX_EPOCH + Duration::from_secs(1_764_158_400);
        assert_eq!(file_name(started), "partie-2025-11-26_12-00-00.pgn");
        assert!(pgn.contains("[TimeControl \"600\"]\n[EngineLevel \"1200\"]\n\n"));
        assert!(
            pgn.ends_with("1. f3 e5 2. g4 Qh4# {Checkmate. Black wins.} 0-1\n"),
            "{pgn}"
        );
    }

    #[test]
    fn long_games_are_wrapped() {
        let moves = ["g1f3", "g8f6", "f3g1", "f6g8"].repeat(10);
        let pgn = to_pgn(&record(&moves, "1/2-1/2"));
        assert!(pgn.lines().all(|l| l.len() <= LINE_LENGTH));
    }

    #[test]
    fn special_moves_in_standard_notation() {
        let cases = [
            // Castling, with check.
            ("5k2/8/8/8/8/8/8/4K2R w K - 0 1", "e1g1", "O-O+"),
            ("r3k3/8/8/8/8/8/8/4K3 b q - 0 1", "e8c8", "O-O-O"),
            // Two knights can reach d2.
            ("4k3/8/8/8/8/5N2/8/1N2K3 w - - 0 1", "b1d2", "Nbd2"),
            // Two rooks on the same file.
            ("4k3/8/8/R7/8/8/8/R3K3 w - - 0 1", "a1a3", "R1a3"),
            // En passant and promotion with capture.
            ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6", "exd6"),
            ("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7b8q", "axb8=Q+"),
        ];
        for (fen, uci, expected) in cases {
            let pos = Position::from_fen(fen).unwrap();
            let mv = legal_moves(&pos)
                .into_iter()
                .find(|m| m.to_string() == uci)
                .unwrap();
            let text = san(&pos, mv);
            assert_eq!(text, expected, "{fen}");
            // Reading it back gives the same move.
            assert_eq!(parse_san(&pos, &text), Some(mv));
        }
    }

    #[test]
    fn dates() {
        assert_eq!(civil_date(0), (1970, 1, 1));
        assert_eq!(civil_date(11_016), (2000, 2, 29));
        assert_eq!(civil_date(20_418), (2025, 11, 26));
    }
}

//! Self-check of the tables without any other program: the result of a
//! position must follow from the results after its moves.

use super::{DRAW, LOSS, Tablebases, WIN};
use crate::movegen::legal_moves;
use crate::position::Position;
use crate::types::{Color, Piece, next_random};

/// Result of `Tablebases::self_check`.
#[derive(Default, Debug)]
pub struct CheckReport {
    /// Positions whose result could be checked against all their moves.
    pub checked: u64,
    /// Positions where a move led to an unknown result (not checked).
    pub skipped: u64,
    /// FENs whose result does not fit their moves.
    pub errors: Vec<String>,
    /// How often each result came up: loss, draw, win (signs only).
    pub results: [u64; 3],
}

fn sign(wdl: i32) -> i32 {
    wdl.signum()
}

impl Tablebases {
    /// Checks `samples` random legal positions of the tables found. Only the
    /// sign is compared (win, draw, loss), because whether a win is
    /// "cursed" depends on distances that WDL does not store.
    pub fn self_check(&self, samples: u64, seed: u64) -> CheckReport {
        let mut report = CheckReport::default();
        let tables: Vec<usize> = (0..self.entries.len())
            .filter(|&i| self.entries[i].wdl.is_some())
            .collect();
        if tables.is_empty() {
            return report;
        }
        let mut seed = seed.max(1);
        let mut done = 0;
        let mut attempts = 0u64;
        while done < samples && attempts < samples * 100 {
            attempts += 1;
            let entry = &self.entries[tables[(next_random(&mut seed) % tables.len() as u64) as usize]];
            let swap = next_random(&mut seed) % 2 == 1;
            let Some(pos) = random_position(&entry.material.counts, swap, &mut seed) else {
                continue;
            };
            done += 1;
            let Some(wdl) = self.probe_wdl(&pos) else {
                report.skipped += 1;
                continue;
            };
            let moves = legal_moves(&pos);
            let expected = if moves.is_empty() {
                Some(if pos.in_check(pos.side) { LOSS } else { DRAW })
            } else {
                let mut best = Some(-WIN);
                for mv in moves {
                    let next = pos.make_move(mv).and_then(|n| self.probe_wdl(&n));
                    best = match (best, next) {
                        (Some(b), Some(v)) => Some(b.max(-sign(v) * WIN)),
                        _ => None,
                    };
                }
                best
            };
            let Some(expected) = expected else {
                report.skipped += 1;
                continue;
            };
            report.checked += 1;
            report.results[(sign(wdl) + 1) as usize] += 1;
            if sign(wdl) != sign(expected) {
                report.errors.push(format!(
                    "{}: table {wdl}, moves give {}",
                    pos.to_fen(),
                    sign(expected)
                ));
            }
        }
        report
    }
}

/// A random legal position with this material (colors swapped if `swap`),
/// or `None` if the random placement was not legal.
fn random_position(counts: &[[u8; 6]; 2], swap: bool, seed: &mut u64) -> Option<Position> {
    let mut board = [' '; 64];
    for (c, side) in counts.iter().enumerate() {
        let color = if (c == 1) != swap { Color::Black } else { Color::White };
        for piece in Piece::ALL {
            for _ in 0..side[piece as usize] {
                let mut sq;
                loop {
                    sq = (next_random(seed) % 64) as usize;
                    let edge = !(8..56).contains(&sq);
                    if board[sq] == ' ' && !(piece == Piece::Pawn && edge) {
                        break;
                    }
                }
                board[sq] = piece.to_char(color);
            }
        }
    }
    let side = if next_random(seed).is_multiple_of(2) { 'w' } else { 'b' };
    let mut fen = String::new();
    for rank in (0..8).rev() {
        let mut empty = 0;
        for file in 0..8 {
            match board[rank * 8 + file] {
                ' ' => empty += 1,
                ch => {
                    if empty > 0 {
                        fen.push_str(&empty.to_string());
                        empty = 0;
                    }
                    fen.push(ch);
                }
            }
        }
        if empty > 0 {
            fen.push_str(&empty.to_string());
        }
        if rank > 0 {
            fen.push('/');
        }
    }
    fen.push_str(&format!(" {side} - - 0 1"));
    let pos = Position::from_fen(&fen).ok()?;
    // The side that just moved must not be in check (also: kings apart).
    if pos.in_check(pos.side.opposite()) {
        return None;
    }
    Some(pos)
}

//! The evaluation of the early engine versions, kept unchanged for the baseline search.

use crate::position::Position;
use crate::types::*;

/// Score in centipawns from the point of view of the side to move.
pub fn evaluate(pos: &Position) -> i32 {
    let score = side_score(pos, Color::White) - side_score(pos, Color::Black);
    match pos.side {
        Color::White => score,
        Color::Black => -score,
    }
}

fn side_score(pos: &Position, color: Color) -> i32 {
    let endgame = is_endgame(pos);
    let mut score = 0;
    for piece in Piece::ALL {
        for sq in squares(pos.pieces(color, piece)) {
            score += PIECE_VALUES[piece as usize] + placement_bonus(piece, color, sq, endgame);
        }
    }
    score
}

/// True when no queens are left or little material remains.
fn is_endgame(pos: &Position) -> bool {
    let mut heavy = 0;
    for color in [Color::White, Color::Black] {
        for piece in [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen] {
            heavy += pos.pieces(color, piece).count_ones() as i32 * PIECE_VALUES[piece as usize];
        }
    }
    heavy <= 2600
}

fn placement_bonus(piece: Piece, color: Color, sq: Square, endgame: bool) -> i32 {
    let file = (sq % 8) as i32;
    // Rank as seen by the owner: 0 is the own back rank.
    let rank = match color {
        Color::White => (sq / 8) as i32,
        Color::Black => 7 - (sq / 8) as i32,
    };
    // 0 on the edge up to 3 in the center.
    let center_file = file.min(7 - file);
    let center_rank = rank.min(7 - rank);
    let center = center_file + center_rank;

    match piece {
        Piece::Pawn if endgame => rank * rank * 2,
        Piece::Pawn => rank * rank + if center_file == 3 { rank * 6 } else { 0 },
        Piece::Knight => center * 10 - 30,
        Piece::Bishop => center * 5 - 10 + if rank == 0 { -10 } else { 0 },
        Piece::Rook => center_file * 2 + if rank == 6 { 20 } else { 0 },
        Piece::Queen => center * 2,
        Piece::King if endgame => center * 8,
        // In the middlegame the king belongs to the edge of its back rank.
        Piece::King => -15 * rank + if center_file <= 1 { 25 } else { 0 },
    }
}

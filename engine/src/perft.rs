//! Perft counts all move sequences of a fixed number of half moves.
//! Comparing with published numbers checks that move generation is correct.

use crate::movegen::{legal_moves, pseudo_legal_moves};
use crate::position::{Position, START_FEN};
use crate::types::Move;

/// (name, FEN, expected counts for depth 1, 2, 3, ...)
pub const CASES: [(&str, &str, &[u64]); 6] = [
    (
        "Start position",
        START_FEN,
        &[20, 400, 8902, 197281, 4865609, 119060324],
    ),
    (
        "Kiwipete",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        &[48, 2039, 97862, 4085603, 193690690],
    ),
    (
        "Rook endgame",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        &[14, 191, 2812, 43238, 674624, 11030083],
    ),
    (
        "Promotions",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        &[6, 264, 9467, 422333, 15833292],
    ),
    (
        "Promotion capture",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        &[44, 1486, 62379, 2103487, 89941194],
    ),
    (
        "Middlegame",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        &[46, 2079, 89890, 3894594, 164075551],
    ),
];

/// Positions aimed at one tricky rule each: (name, FEN, depth, count).
/// Not part of `CASES`, because `engine bench` searches those positions.
/// Numbers from the Chessprogramming wiki (colors swapped) and the perft
/// suite of Martin Sedlak (TalkChess).
pub const EDGE_CASES: [(&str, &str, u32, u64); 15] = [
    (
        "Promotions, colors swapped",
        "r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1",
        5,
        15833292,
    ),
    ("Illegal en passant 1", "3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 6, 1134888),
    ("Illegal en passant 2", "8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", 6, 1015133),
    ("En passant gives check", "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 6, 1440467),
    ("Short castling gives check", "5k2/8/8/8/8/8/8/4K2R w K - 0 1", 6, 661072),
    ("Long castling gives check", "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", 6, 803711),
    ("Castling rights", "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 4, 1274206),
    ("Castling prevented", "r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", 4, 1720476),
    ("Promotion out of check", "2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", 6, 3821001),
    ("Discovered check", "8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", 5, 1004658),
    ("Promotion gives check", "4k3/1P6/8/8/8/8/K7/8 w - - 0 1", 6, 217342),
    ("Underpromotion gives check", "8/P1k5/K7/8/8/8/8/8 w - - 0 1", 6, 92683),
    ("Self stalemate", "K1k5/8/P7/8/8/8/8/8 w - - 0 1", 6, 2217),
    ("Stalemate and mate 1", "8/k1P5/8/1K6/8/8/8/8 w - - 0 1", 7, 567584),
    ("Stalemate and mate 2", "8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", 4, 23527),
];

pub fn perft(pos: &Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    pseudo_legal_moves(pos)
        .into_iter()
        .filter_map(|mv| pos.make_move(mv))
        .map(|next| perft(&next, depth - 1))
        .sum()
}

/// Perft split by first move. Helps to locate move generation bugs.
pub fn divide(pos: &Position, depth: u32) -> Vec<(Move, u64)> {
    legal_moves(pos)
        .into_iter()
        .filter_map(|mv| {
            let next = pos.make_move(mv)?;
            Some((mv, perft(&next, depth.saturating_sub(1))))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Skips only the very large counts; `engine perfttest` runs those too.
    #[test]
    fn perft_matches_published_numbers() {
        for (name, fen, expected) in CASES {
            let pos = Position::from_fen(fen).unwrap();
            for (i, &count) in expected.iter().enumerate() {
                if count < 20_000_000 {
                    let depth = i as u32 + 1;
                    assert_eq!(perft(&pos, depth), count, "{name}, depth {depth}");
                }
            }
        }
    }

    #[test]
    fn perft_handles_the_tricky_rules() {
        for (name, fen, depth, count) in EDGE_CASES {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(perft(&pos, depth), count, "{name}, depth {depth}");
        }
    }
}

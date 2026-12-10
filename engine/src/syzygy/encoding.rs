//! Fixed tables for turning a position into an index of a Syzygy table.
//!
//! The Syzygy format was designed by Ronald de Man. This is an own Rust
//! version; the layout follows the public reference code (Fathom, MIT
//! license, and the description in its comments).

use crate::types::Square;
use std::sync::LazyLock;

/// Marks a square that a map does not cover (never used for legal input).
pub(super) const NONE: u16 = u16::MAX;

pub(super) struct Maps {
    /// binomial[k][n]: ways to choose k of n squares.
    pub binomial: [[u64; 64]; 7],
    /// Squares of the a1-d1-d4 triangle to 0..9 (diagonal last).
    pub a1d1d4: [u16; 64],
    /// Squares below the a1-h8 diagonal to 0..27.
    pub b1h1h7: [u16; 64],
    /// The 462 legal king pairs: [a1d1d4 of the first][square of the second].
    pub kk: [[u16; 64]; 10],
    /// Pawn squares a2-h7 to 0..47; the lead pawn has the highest value.
    pub pawns: [u16; 64],
    /// [number of lead pawns][square of the first]: start index.
    pub lead_pawn_idx: [[u64; 64]; 7],
    /// [number of lead pawns][file a-d]: size of the index range.
    pub lead_pawns_size: [[u64; 4]; 7],
}

pub(super) static MAPS: LazyLock<Maps> = LazyLock::new(build);

/// Rank minus file: 0 on the a1-h8 diagonal, negative below it.
pub(super) fn off_diagonal(sq: Square) -> i32 {
    i32::from(sq / 8) - i32::from(sq % 8)
}

fn kings_touch(a: Square, b: Square) -> bool {
    let (fa, ra) = (i32::from(a % 8), i32::from(a / 8));
    let (fb, rb) = (i32::from(b % 8), i32::from(b / 8));
    (fa - fb).abs() <= 1 && (ra - rb).abs() <= 1
}

fn build() -> Maps {
    let mut m = Maps {
        binomial: [[0; 64]; 7],
        a1d1d4: [NONE; 64],
        b1h1h7: [NONE; 64],
        kk: [[NONE; 64]; 10],
        pawns: [NONE; 64],
        lead_pawn_idx: [[0; 64]; 7],
        lead_pawns_size: [[0; 4]; 7],
    };

    let mut code = 0;
    for sq in 0..64u8 {
        if off_diagonal(sq) < 0 {
            m.b1h1h7[sq as usize] = code;
            code += 1;
        }
    }

    code = 0;
    let mut diagonal = Vec::new();
    for sq in 0..=27u8 {
        // a1 .. d4
        if sq % 8 > 3 {
            continue;
        }
        if off_diagonal(sq) < 0 {
            m.a1d1d4[sq as usize] = code;
            code += 1;
        } else if off_diagonal(sq) == 0 {
            diagonal.push(sq);
        }
    }
    for sq in diagonal {
        m.a1d1d4[sq as usize] = code;
        code += 1;
    }

    code = 0;
    let mut both_on_diagonal = Vec::new();
    for idx in 0..10u16 {
        for s1 in 0..=27u8 {
            // b1 is mapped to 0, a1 never comes first (it is on the diagonal).
            if m.a1d1d4[s1 as usize] != idx || (idx == 0 && s1 != 1) {
                continue;
            }
            for s2 in 0..64u8 {
                if kings_touch(s1, s2) {
                    continue;
                }
                if off_diagonal(s1) == 0 && off_diagonal(s2) > 0 {
                    continue;
                }
                if off_diagonal(s1) == 0 && off_diagonal(s2) == 0 {
                    both_on_diagonal.push((idx, s2));
                } else {
                    m.kk[idx as usize][s2 as usize] = code;
                    code += 1;
                }
            }
        }
    }
    for (idx, s2) in both_on_diagonal {
        m.kk[idx as usize][s2 as usize] = code;
        code += 1;
    }

    m.binomial[0][0] = 1;
    for n in 1..64 {
        for k in 0..7.min(n + 1) {
            let with = if k > 0 { m.binomial[k - 1][n - 1] } else { 0 };
            let without = if k < n { m.binomial[k][n - 1] } else { 0 };
            m.binomial[k][n] = with + without;
        }
    }

    let mut available = 47;
    for lead in 1..7 {
        for file in 0..4u8 {
            let mut idx = 0;
            for rank in 1..7u8 {
                let sq = rank * 8 + file;
                if lead == 1 {
                    m.pawns[sq as usize] = available;
                    m.pawns[(sq ^ 7) as usize] = available - 1;
                    available = available.saturating_sub(2);
                }
                m.lead_pawn_idx[lead][sq as usize] = idx;
                idx += m.binomial[lead - 1][m.pawns[sq as usize] as usize];
            }
            m.lead_pawns_size[lead][file as usize] = idx;
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn king_pairs_are_462() {
        let codes: Vec<u16> = MAPS.kk.iter().flatten().copied().filter(|&c| c != NONE).collect();
        assert_eq!(codes.len(), 462);
        let mut sorted = codes.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted, (0..462).collect::<Vec<u16>>());
    }

    #[test]
    fn maps_cover_their_areas() {
        let tri: Vec<u16> = MAPS.a1d1d4.iter().copied().filter(|&c| c != NONE).collect();
        assert_eq!(tri.len(), 10);
        assert_eq!(MAPS.a1d1d4[1], 0); // b1
        assert_eq!(MAPS.a1d1d4[0], 6); // a1, first on the diagonal
        assert_eq!(MAPS.b1h1h7.iter().filter(|&&c| c != NONE).count(), 28);
        // Pawns: a2 is the most "leading" square, every a2-h7 square once.
        assert_eq!(MAPS.pawns[8], 47);
        assert_eq!(MAPS.pawns[15], 46);
        let mut pawns: Vec<u16> = MAPS.pawns.iter().copied().filter(|&c| c != NONE).collect();
        pawns.sort();
        assert_eq!(pawns, (0..48).collect::<Vec<u16>>());
    }

    #[test]
    fn binomials() {
        assert_eq!(MAPS.binomial[2][62], 62 * 61 / 2);
        assert_eq!(MAPS.binomial[3][10], 120);
        assert_eq!(MAPS.binomial[0][5], 1);
        // One lead pawn: six ranks per file.
        assert_eq!(MAPS.lead_pawns_size[1], [6, 6, 6, 6]);
    }
}

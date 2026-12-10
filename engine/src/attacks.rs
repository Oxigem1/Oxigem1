//! Attack tables. Sliding pieces use magic bitboards, built once on first use.

use crate::types::{Bitboard, Color, Square, next_random};
use std::sync::LazyLock;

const ROOK_DIRS: [(i8, i8); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];
const KNIGHT_STEPS: [(i8, i8); 8] = [
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
];
const KING_STEPS: [(i8, i8); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

struct Magic {
    mask: Bitboard,
    magic: u64,
    shift: u32,
    table: Vec<Bitboard>,
}

impl Magic {
    #[inline]
    fn attacks(&self, occupied: Bitboard) -> Bitboard {
        let index = (occupied & self.mask).wrapping_mul(self.magic) >> self.shift;
        self.table[index as usize]
    }
}

struct Tables {
    pawn: [[Bitboard; 64]; 2],
    knight: [Bitboard; 64],
    king: [Bitboard; 64],
    bishop: Vec<Magic>,
    rook: Vec<Magic>,
}

static TABLES: LazyLock<Tables> = LazyLock::new(|| {
    let per_square = |steps: &[(i8, i8)]| -> [Bitboard; 64] {
        std::array::from_fn(|sq| leaper(sq as Square, steps))
    };
    let mut seed = 0x9E37_79B9_7F4A_7C15;
    Tables {
        pawn: [
            per_square(&[(-1, 1), (1, 1)]),
            per_square(&[(-1, -1), (1, -1)]),
        ],
        knight: per_square(&KNIGHT_STEPS),
        king: per_square(&KING_STEPS),
        bishop: (0..64)
            .map(|sq| find_magic(sq, &BISHOP_DIRS, &mut seed))
            .collect(),
        rook: (0..64)
            .map(|sq| find_magic(sq, &ROOK_DIRS, &mut seed))
            .collect(),
    }
});

/// The square reached by a (file, rank) step, or None if it leaves the board.
fn step(sq: Square, (df, dr): (i8, i8)) -> Option<Square> {
    let file = (sq % 8) as i8 + df;
    let rank = (sq / 8) as i8 + dr;
    ((0..8).contains(&file) && (0..8).contains(&rank)).then(|| (rank * 8 + file) as Square)
}

fn leaper(sq: Square, steps: &[(i8, i8)]) -> Bitboard {
    steps
        .iter()
        .filter_map(|&s| step(sq, s))
        .fold(0, |bb, to| bb | 1 << to)
}

/// Slow reference: walks each ray until it hits a piece.
fn slide(sq: Square, dirs: &[(i8, i8)], occupied: Bitboard) -> Bitboard {
    let mut result = 0;
    for &dir in dirs {
        let mut current = sq;
        while let Some(next) = step(current, dir) {
            result |= 1 << next;
            if occupied & (1 << next) != 0 {
                break;
            }
            current = next;
        }
    }
    result
}

/// Squares whose occupancy matters: every ray without its last square.
fn relevant_mask(sq: Square, dirs: &[(i8, i8)]) -> Bitboard {
    let mut mask = 0;
    for &dir in dirs {
        let mut current = sq;
        while let Some(next) = step(current, dir) {
            if step(next, dir).is_some() {
                mask |= 1 << next;
            }
            current = next;
        }
    }
    mask
}

/// Searches a multiplier that maps every blocker pattern to a valid table slot.
/// The seed is fixed, so the result is the same on every run.
fn find_magic(sq: Square, dirs: &[(i8, i8)], seed: &mut u64) -> Magic {
    let mask = relevant_mask(sq, dirs);
    let shift = 64 - mask.count_ones();

    // Enumerate all subsets of the mask.
    let mut patterns = Vec::new();
    let mut subset: Bitboard = 0;
    loop {
        patterns.push((subset, slide(sq, dirs, subset)));
        subset = subset.wrapping_sub(mask) & mask;
        if subset == 0 {
            break;
        }
    }

    // `used` remembers which attempt wrote a slot, so nothing must be cleared.
    let mut table = vec![0; patterns.len()];
    let mut used = vec![0u32; patterns.len()];
    let mut attempt = 0;
    loop {
        attempt += 1;
        let magic = next_random(seed) & next_random(seed) & next_random(seed);
        let fits = patterns.iter().all(|&(blockers, attacks)| {
            let index = (blockers.wrapping_mul(magic) >> shift) as usize;
            if used[index] != attempt {
                used[index] = attempt;
                table[index] = attacks;
            }
            table[index] == attacks
        });
        if fits {
            return Magic {
                mask,
                magic,
                shift,
                table,
            };
        }
    }
}

/// Squares attacked by a pawn of the given color.
#[inline]
pub fn pawn(color: Color, sq: Square) -> Bitboard {
    TABLES.pawn[color as usize][sq as usize]
}

#[inline]
pub fn knight(sq: Square) -> Bitboard {
    TABLES.knight[sq as usize]
}

#[inline]
pub fn king(sq: Square) -> Bitboard {
    TABLES.king[sq as usize]
}

#[inline]
pub fn bishop(sq: Square, occupied: Bitboard) -> Bitboard {
    TABLES.bishop[sq as usize].attacks(occupied)
}

#[inline]
pub fn rook(sq: Square, occupied: Bitboard) -> Bitboard {
    TABLES.rook[sq as usize].attacks(occupied)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn magic_lookup_matches_ray_walking() {
        let mut seed = 12345;
        for _ in 0..2000 {
            let occupied = next_random(&mut seed) & next_random(&mut seed);
            for sq in 0..64 {
                assert_eq!(bishop(sq, occupied), slide(sq, &BISHOP_DIRS, occupied));
                assert_eq!(rook(sq, occupied), slide(sq, &ROOK_DIRS, occupied));
            }
        }
    }
}

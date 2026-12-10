//! Basic types: colors, pieces, squares, bitboards and moves.

use std::fmt;

/// One bit per square. a1 = bit 0, b1 = bit 1, ..., h8 = bit 63.
pub type Bitboard = u64;

/// Square index 0..64, in the same order as the bitboard bits.
pub type Square = u8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Color {
    White,
    Black,
}

impl Color {
    pub fn opposite(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Piece {
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
}

impl Piece {
    pub const ALL: [Piece; 6] = [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
        Piece::King,
    ];

    pub fn from_char(c: char) -> Option<Piece> {
        "pnbrqk".find(c.to_ascii_lowercase()).map(|i| Piece::ALL[i])
    }

    pub fn to_char(self, color: Color) -> char {
        let c = ['p', 'n', 'b', 'r', 'q', 'k'][self as usize];
        match color {
            Color::White => c.to_ascii_uppercase(),
            Color::Black => c,
        }
    }
}

/// Rough centipawn values, indexed by `Piece`. The king is never captured.
/// Used to sort captures, and as material in the frozen evaluations of the
/// levels and the baseline: changing them would change those as well.
pub const PIECE_VALUES: [i32; 6] = [100, 320, 330, 500, 900, 0];

pub fn square_name(sq: Square) -> String {
    format!("{}{}", (b'a' + sq % 8) as char, (b'1' + sq / 8) as char)
}

pub fn parse_square(s: &str) -> Option<Square> {
    match s.as_bytes() {
        [f @ b'a'..=b'h', r @ b'1'..=b'8'] => Some((r - b'1') * 8 + (f - b'a')),
        _ => None,
    }
}

/// Simple random numbers (xorshift). The seed must not be 0.
pub fn next_random(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}

/// Removes the lowest set bit and returns its square. `bb` must not be empty.
pub fn pop_lsb(bb: &mut Bitboard) -> Square {
    debug_assert!(*bb != 0);
    let sq = bb.trailing_zeros() as Square;
    *bb &= *bb - 1;
    sq
}

pub fn squares(mut bb: Bitboard) -> impl Iterator<Item = Square> {
    std::iter::from_fn(move || (bb != 0).then(|| pop_lsb(&mut bb)))
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MoveKind {
    Quiet,
    DoublePush,
    CastleKing,
    CastleQueen,
    Capture,
    EnPassant,
    Promotion(Piece),
    PromotionCapture(Piece),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Move {
    pub from: Square,
    pub to: Square,
    pub kind: MoveKind,
}

/// Formats the move in UCI notation, e.g. "e2e4" or "a7a8q".
impl fmt::Display for Move {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        write!(f, "{}{}", square_name(self.from), square_name(self.to))?;
        match self.kind {
            MoveKind::Promotion(p) | MoveKind::PromotionCapture(p) => {
                write!(f, "{}", p.to_char(Color::Black))
            }
            _ => Ok(()),
        }
    }
}

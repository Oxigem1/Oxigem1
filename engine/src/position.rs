//! The board: piece placement, FEN reading/writing and making moves.

use crate::attacks;
use crate::types::*;
use std::fmt;

pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

// Castling right bits.
pub const WHITE_KING_SIDE: u8 = 1;
pub const WHITE_QUEEN_SIDE: u8 = 2;
pub const BLACK_KING_SIDE: u8 = 4;
pub const BLACK_QUEEN_SIDE: u8 = 8;

/// (right, FEN letter, king home, rook home, color)
const CASTLING: [(u8, char, Square, Square, Color); 4] = [
    (WHITE_KING_SIDE, 'K', 4, 7, Color::White),
    (WHITE_QUEEN_SIDE, 'Q', 4, 0, Color::White),
    (BLACK_KING_SIDE, 'k', 60, 63, Color::Black),
    (BLACK_QUEEN_SIDE, 'q', 60, 56, Color::Black),
];

/// Random number n, the same in every run (splitmix64).
const fn random(n: u64) -> u64 {
    let mut z = (n + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

// Zobrist keys: one random number per feature of a position. The hash of a
// position is the combination (xor) of all its features.
const PIECE_KEYS: [[[u64; 64]; 6]; 2] = {
    let mut keys = [[[0; 64]; 6]; 2];
    let mut i = 0;
    while i < 768 {
        keys[i / 384][i / 64 % 6][i % 64] = random(i as u64);
        i += 1;
    }
    keys
};
const CASTLING_KEYS: [u64; 16] = {
    let mut keys = [0; 16];
    let mut i = 0;
    while i < 16 {
        keys[i] = random(768 + i as u64);
        i += 1;
    }
    keys
};
const EN_PASSANT_KEYS: [u64; 8] = {
    let mut keys = [0; 8];
    let mut i = 0;
    while i < 8 {
        keys[i] = random(784 + i as u64);
        i += 1;
    }
    keys
};
const BLACK_KEY: u64 = random(792);

/// Cheap to copy: to try a move, copy the position and make the move on the copy.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Position {
    pieces: [[Bitboard; 6]; 2],
    occupied: [Bitboard; 2],
    board: [Option<(Color, Piece)>; 64],
    /// Hash of everything except the clocks.
    hash: u64,
    pub side: Color,
    pub castling: u8,
    /// Square behind a pawn that just moved two squares.
    pub en_passant: Option<Square>,
    /// Half moves since the last capture or pawn move (50-move rule).
    pub halfmove_clock: u32,
    pub fullmove_number: u32,
}

impl Position {
    fn empty() -> Position {
        Position {
            pieces: [[0; 6]; 2],
            occupied: [0; 2],
            board: [None; 64],
            hash: CASTLING_KEYS[0],
            side: Color::White,
            castling: 0,
            en_passant: None,
            halfmove_clock: 0,
            fullmove_number: 1,
        }
    }

    pub fn start() -> Position {
        Position::from_fen(START_FEN).expect("start FEN is valid")
    }

    #[inline]
    pub fn pieces(&self, color: Color, piece: Piece) -> Bitboard {
        self.pieces[color as usize][piece as usize]
    }

    #[inline]
    pub fn color(&self, color: Color) -> Bitboard {
        self.occupied[color as usize]
    }

    #[inline]
    pub fn all(&self) -> Bitboard {
        self.occupied[0] | self.occupied[1]
    }

    #[inline]
    pub fn piece_at(&self, sq: Square) -> Option<(Color, Piece)> {
        self.board[sq as usize]
    }

    /// Equal for positions that count as the same for the repetition rule.
    #[inline]
    pub fn hash(&self) -> u64 {
        self.hash
    }

    /// Key of the en passant square. Only counts if an enemy pawn is in place
    /// to capture.
    fn en_passant_key(&self) -> u64 {
        match self.en_passant {
            Some(sq)
                if attacks::pawn(self.side.opposite(), sq)
                    & self.pieces(self.side, Piece::Pawn)
                    != 0 =>
            {
                EN_PASSANT_KEYS[sq as usize % 8]
            }
            _ => 0,
        }
    }

    /// The position as if en passant was not possible.
    pub fn without_en_passant(&self) -> Position {
        let mut pos = *self;
        pos.hash ^= pos.en_passant_key();
        pos.en_passant = None;
        pos
    }

    /// Does the side have anything besides king and pawns?
    pub fn has_pieces(&self, color: Color) -> bool {
        self.color(color) != self.pieces(color, Piece::Pawn) | self.pieces(color, Piece::King)
    }

    /// The same position with the other side to move.
    pub fn make_null_move(&self) -> Position {
        let mut next = self.without_en_passant();
        next.side = self.side.opposite();
        next.hash ^= BLACK_KEY;
        next.halfmove_clock += 1;
        next
    }

    pub fn king_square(&self, color: Color) -> Square {
        self.pieces(color, Piece::King).trailing_zeros() as Square
    }

    fn put(&mut self, color: Color, piece: Piece, sq: Square) {
        debug_assert!(self.piece_at(sq).is_none());
        self.pieces[color as usize][piece as usize] |= 1 << sq;
        self.occupied[color as usize] |= 1 << sq;
        self.board[sq as usize] = Some((color, piece));
        self.hash ^= PIECE_KEYS[color as usize][piece as usize][sq as usize];
    }

    fn remove(&mut self, sq: Square) -> (Color, Piece) {
        let (color, piece) = self.board[sq as usize].take().expect("piece on square");
        self.pieces[color as usize][piece as usize] &= !(1 << sq);
        self.occupied[color as usize] &= !(1 << sq);
        self.hash ^= PIECE_KEYS[color as usize][piece as usize][sq as usize];
        (color, piece)
    }

    /// Is the square attacked by any piece of the given color?
    pub fn is_attacked(&self, sq: Square, by: Color) -> bool {
        let queens = self.pieces(by, Piece::Queen);
        let all = self.all();
        attacks::pawn(by.opposite(), sq) & self.pieces(by, Piece::Pawn) != 0
            || attacks::knight(sq) & self.pieces(by, Piece::Knight) != 0
            || attacks::king(sq) & self.pieces(by, Piece::King) != 0
            || attacks::bishop(sq, all) & (self.pieces(by, Piece::Bishop) | queens) != 0
            || attacks::rook(sq, all) & (self.pieces(by, Piece::Rook) | queens) != 0
    }

    pub fn in_check(&self, color: Color) -> bool {
        self.is_attacked(self.king_square(color), color.opposite())
    }

    /// Plays a pseudo-legal move. Returns None if it leaves the own king in check.
    pub fn make_move(&self, mv: Move) -> Option<Position> {
        let mut next = *self;
        let us = self.side;

        match mv.kind {
            MoveKind::Capture | MoveKind::PromotionCapture(_) => {
                next.remove(mv.to);
            }
            MoveKind::EnPassant => {
                // Flipping bit 3 moves one rank: the captured pawn's square.
                next.remove(mv.to ^ 8);
            }
            MoveKind::CastleKing => {
                next.remove(mv.to + 1);
                next.put(us, Piece::Rook, mv.to - 1);
            }
            MoveKind::CastleQueen => {
                next.remove(mv.to - 2);
                next.put(us, Piece::Rook, mv.to + 1);
            }
            _ => {}
        }

        let (_, piece) = next.remove(mv.from);
        let placed = match mv.kind {
            MoveKind::Promotion(p) | MoveKind::PromotionCapture(p) => p,
            _ => piece,
        };
        next.put(us, placed, mv.to);

        if next.in_check(us) {
            return None;
        }

        // Moving from, or capturing on, a king or rook home square loses the right.
        for (right, _, king, rook, _) in CASTLING {
            if [mv.from, mv.to].iter().any(|&sq| sq == king || sq == rook) {
                next.castling &= !right;
            }
        }
        next.en_passant = (mv.kind == MoveKind::DoublePush).then_some((mv.from + mv.to) / 2);
        next.hash ^= CASTLING_KEYS[self.castling as usize] ^ CASTLING_KEYS[next.castling as usize];
        let capture = matches!(mv.kind, MoveKind::Capture | MoveKind::PromotionCapture(_));
        next.halfmove_clock = if piece == Piece::Pawn || capture {
            0
        } else {
            self.halfmove_clock + 1
        };
        if us == Color::Black {
            next.fullmove_number += 1;
        }
        next.side = us.opposite();
        next.hash ^= BLACK_KEY ^ self.en_passant_key() ^ next.en_passant_key();
        Some(next)
    }

    /// Reads a position from FEN (the standard text format for chess positions).
    pub fn from_fen(fen: &str) -> Result<Position, String> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if !(4..=6).contains(&fields.len()) {
            return Err(format!("FEN needs 4 to 6 fields, found {}", fields.len()));
        }
        let mut pos = Position::empty();

        let ranks: Vec<&str> = fields[0].split('/').collect();
        if ranks.len() != 8 {
            return Err("FEN board needs 8 ranks".into());
        }
        for (i, rank) in ranks.iter().enumerate() {
            let mut file = 0u32;
            for c in rank.chars() {
                if let Some(n @ 1..=8) = c.to_digit(10) {
                    file += n;
                } else {
                    let piece =
                        Piece::from_char(c).ok_or_else(|| format!("unknown piece '{c}'"))?;
                    let color = if c.is_ascii_uppercase() {
                        Color::White
                    } else {
                        Color::Black
                    };
                    if file >= 8 {
                        return Err(format!("rank '{rank}' is too long"));
                    }
                    pos.put(color, piece, ((7 - i as u32) * 8 + file) as Square);
                    file += 1;
                }
            }
            if file != 8 {
                return Err(format!("rank '{rank}' does not have 8 squares"));
            }
        }

        pos.side = match fields[1] {
            "w" => Color::White,
            "b" => Color::Black,
            other => return Err(format!("unknown side to move '{other}'")),
        };

        if fields[2] != "-" {
            for c in fields[2].chars() {
                let (right, _, king, rook, color) = CASTLING
                    .into_iter()
                    .find(|entry| entry.1 == c)
                    .ok_or_else(|| format!("unknown castling right '{c}'"))?;
                if pos.piece_at(king) != Some((color, Piece::King))
                    || pos.piece_at(rook) != Some((color, Piece::Rook))
                {
                    return Err(format!("castling right '{c}' does not match the board"));
                }
                pos.hash ^= CASTLING_KEYS[pos.castling as usize];
                pos.castling |= right;
                pos.hash ^= CASTLING_KEYS[pos.castling as usize];
            }
        }
        if pos.side == Color::Black {
            pos.hash ^= BLACK_KEY;
        }

        if fields[3] != "-" {
            let sq = parse_square(fields[3])
                .ok_or_else(|| format!("bad en passant square '{}'", fields[3]))?;
            let them = pos.side.opposite();
            let rank = if pos.side == Color::White { 5 } else { 2 };
            if sq / 8 != rank
                || pos.piece_at(sq).is_some()
                || pos.piece_at(sq ^ 8) != Some((them, Piece::Pawn))
            {
                return Err(format!("impossible en passant square '{}'", fields[3]));
            }
            pos.en_passant = Some(sq);
            pos.hash ^= pos.en_passant_key();
        }

        let number = |index: usize, default: u32| match fields.get(index) {
            Some(s) => s
                .parse::<u16>()
                .map(u32::from)
                .map_err(|_| format!("bad number '{s}'")),
            None => Ok(default),
        };
        pos.halfmove_clock = number(4, 0)?;
        pos.fullmove_number = number(5, 1)?;

        for color in [Color::White, Color::Black] {
            if pos.pieces(color, Piece::King).count_ones() != 1 {
                return Err("each side needs exactly one king".into());
            }
            if pos.pieces(color, Piece::Pawn) & 0xFF00_0000_0000_00FF != 0 {
                return Err("pawns cannot stand on the first or last rank".into());
            }
        }
        if pos.in_check(pos.side.opposite()) {
            return Err("the side that just moved is still in check".into());
        }
        Ok(pos)
    }

    pub fn to_fen(&self) -> String {
        let mut fen = String::new();
        for rank in (0..8).rev() {
            let mut empty = 0;
            for file in 0..8 {
                match self.piece_at(rank * 8 + file) {
                    None => empty += 1,
                    Some((color, piece)) => {
                        if empty > 0 {
                            fen += &empty.to_string();
                            empty = 0;
                        }
                        fen.push(piece.to_char(color));
                    }
                }
            }
            if empty > 0 {
                fen += &empty.to_string();
            }
            if rank > 0 {
                fen.push('/');
            }
        }
        let side = if self.side == Color::White { 'w' } else { 'b' };
        let mut castling: String = CASTLING
            .iter()
            .filter(|c| self.castling & c.0 != 0)
            .map(|c| c.1)
            .collect();
        if castling.is_empty() {
            castling.push('-');
        }
        let en_passant = self.en_passant.map_or("-".to_string(), square_name);
        format!(
            "{fen} {side} {castling} {en_passant} {} {}",
            self.halfmove_clock, self.fullmove_number
        )
    }
}

/// Prints the board. White pieces are upper case, black pieces lower case.
impl fmt::Display for Position {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        for rank in (0..8).rev() {
            write!(f, "{} ", rank + 1)?;
            for file in 0..8 {
                let c = self
                    .piece_at(rank * 8 + file)
                    .map_or('.', |(c, p)| p.to_char(c));
                write!(f, " {c}")?;
            }
            writeln!(f)?;
        }
        writeln!(f, "\n   a b c d e f g h")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Compares the updated hash with the one of a freshly read position.
    fn check_hashes(pos: &Position, depth: u32) {
        let fresh = Position::from_fen(&pos.to_fen()).unwrap();
        assert_eq!(pos.hash(), fresh.hash(), "{}", pos.to_fen());
        if depth > 0 {
            for mv in crate::movegen::legal_moves(pos) {
                check_hashes(&pos.make_move(mv).unwrap(), depth - 1);
            }
        }
    }

    #[test]
    fn hash_stays_correct_through_all_kinds_of_moves() {
        for (_, fen, _) in crate::perft::CASES {
            check_hashes(&Position::from_fen(fen).unwrap(), 2);
        }
        check_hashes(&Position::start().make_null_move(), 1);
    }

    #[test]
    fn fen_round_trip() {
        for fen in [
            START_FEN,
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 12 40",
        ] {
            assert_eq!(Position::from_fen(fen).unwrap().to_fen(), fen);
        }
    }

    #[test]
    fn invalid_fens_are_rejected() {
        for fen in [
            "",
            "8/8/8/8/8/8/8/8 w - - 0 1",
            "rnbqkbnr/ppppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w K - 0 1",
            "4k3/8/8/8/8/8/8/4K3 w - e6 0 1",
            "4k3/4R3/8/8/8/8/8/4K3 w - - 0 1",
            "4k2P/8/8/8/8/8/8/4K3 w - - 0 1",
        ] {
            assert!(Position::from_fen(fen).is_err(), "accepted: {fen}");
        }
    }
}

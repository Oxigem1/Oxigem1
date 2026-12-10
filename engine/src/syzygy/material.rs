//! Material of a table ("KRvK") and the matching key of a position.

use crate::position::Position;
use crate::types::{Color, Piece};

/// Piece counts: [color][pawn, knight, bishop, rook, queen, king].
pub(super) type Counts = [[u8; 6]; 2];

/// One number for a piece distribution, 4 bits per color and piece.
pub(super) fn key(counts: &Counts) -> u64 {
    let mut key = 0;
    for (c, side) in counts.iter().enumerate() {
        for (p, &n) in side.iter().enumerate() {
            key |= u64::from(n & 0xF) << (4 * (c * 6 + p));
        }
    }
    key
}

pub(super) fn position_counts(pos: &Position) -> Counts {
    let mut counts = [[0; 6]; 2];
    for (c, color) in [Color::White, Color::Black].into_iter().enumerate() {
        for piece in Piece::ALL {
            counts[c][piece as usize] = pos.pieces(color, piece).count_ones() as u8;
        }
    }
    counts
}

/// Piece code as in the files: 1-6 white pawn..king, 9-14 black.
pub(super) fn code(color: Color, piece: Piece) -> u8 {
    piece as u8 + 1 + if color == Color::Black { 8 } else { 0 }
}

/// What a table file holds. "White" is the first side of the name.
#[derive(Clone, Debug)]
pub(super) struct Material {
    pub name: String,
    pub counts: Counts,
    /// Key with the first side as white; `key2` with the colors swapped.
    pub key: u64,
    pub key2: u64,
    pub piece_count: usize,
    pub has_pawns: bool,
    /// Some side has exactly one piece of a kind other than the king.
    pub has_unique_pieces: bool,
    /// Pawns of the leading color, then of the other color.
    pub pawn_count: [u8; 2],
}

impl Material {
    /// Reads a name like "KRPvKN". `None` if it is not a valid table name.
    pub fn from_name(name: &str) -> Option<Material> {
        let (white, black) = name.split_once('v')?;
        let mut counts: Counts = [[0; 6]; 2];
        for (c, side) in [white, black].into_iter().enumerate() {
            for ch in side.chars() {
                let piece = match ch {
                    'P' => Piece::Pawn,
                    'N' => Piece::Knight,
                    'B' => Piece::Bishop,
                    'R' => Piece::Rook,
                    'Q' => Piece::Queen,
                    'K' => Piece::King,
                    _ => return None,
                };
                counts[c][piece as usize] += 1;
            }
            if counts[c][Piece::King as usize] != 1 {
                return None;
            }
        }
        let piece_count: usize = counts.iter().flatten().map(|&n| usize::from(n)).sum();
        if piece_count > 7 {
            return None;
        }
        let pawns = [counts[0][0], counts[1][0]];
        let has_unique_pieces = counts.iter().any(|side| side[..5].contains(&1));
        // The leading color has fewer pawns (but at least one), white on a tie.
        let white_leads = pawns[1] == 0 || (pawns[0] > 0 && pawns[1] >= pawns[0]);
        let pawn_count = if white_leads { pawns } else { [pawns[1], pawns[0]] };
        Some(Material {
            name: name.to_string(),
            counts,
            key: key(&counts),
            key2: key(&[counts[1], counts[0]]),
            piece_count,
            has_pawns: pawns[0] + pawns[1] > 0,
            has_unique_pieces,
            pawn_count,
        })
    }

    /// The piece list of a sub-table holds exactly this material.
    pub fn matches_pieces(&self, pieces: &[u8]) -> bool {
        let mut counts: Counts = [[0; 6]; 2];
        for &code in pieces {
            let (c, p) = (usize::from(code >> 3), usize::from(code & 7));
            if c > 1 || !(1..=6).contains(&p) {
                return false;
            }
            counts[c][p - 1] += 1;
        }
        counts == self.counts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_table_names() {
        let m = Material::from_name("KRvK").unwrap();
        assert_eq!(m.piece_count, 3);
        assert!(!m.has_pawns && m.has_unique_pieces);
        assert_ne!(m.key, m.key2);
        let pos = Position::from_fen("8/8/8/4k3/8/8/8/R3K3 w - - 0 1").unwrap();
        assert_eq!(key(&position_counts(&pos)), m.key);
        let flipped = Position::from_fen("8/8/8/4K3/8/8/8/r3k3 w - - 0 1").unwrap();
        assert_eq!(key(&position_counts(&flipped)), m.key2);

        let nn = Material::from_name("KNNvK").unwrap();
        assert!(!nn.has_unique_pieces);
        let sym = Material::from_name("KPvKP").unwrap();
        assert_eq!(sym.key, sym.key2);
        assert_eq!(sym.pawn_count, [1, 1]);
        let lead_black = Material::from_name("KPPvKP").unwrap();
        assert_eq!(lead_black.pawn_count, [1, 2]);

        for bad in ["KRK", "KKvK", "RvK", "KXvK", "KQQQQQvKQ"] {
            assert!(Material::from_name(bad).is_none(), "{bad}");
        }
        assert!(m.matches_pieces(&[6, 4, 14]));
        assert!(!m.matches_pieces(&[6, 4, 6]));
    }
}

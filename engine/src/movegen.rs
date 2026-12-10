//! Move generation.

use crate::attacks;
use crate::position::*;
use crate::types::*;

const PROMOTIONS: [Piece; 4] = [Piece::Queen, Piece::Rook, Piece::Bishop, Piece::Knight];

pub fn legal_moves(pos: &Position) -> Vec<Move> {
    let mut moves = pseudo_legal_moves(pos);
    moves.retain(|&mv| pos.make_move(mv).is_some());
    moves
}

/// Moves that follow the piece rules but may leave the own king in check.
/// `Position::make_move` filters those out.
pub fn pseudo_legal_moves(pos: &Position) -> Vec<Move> {
    let mut moves = Vec::with_capacity(64);
    pawn_moves(pos, &mut moves);
    piece_moves(pos, &mut moves);
    castling_moves(pos, &mut moves);
    moves
}

fn pawn_moves(pos: &Position, moves: &mut Vec<Move>) {
    let us = pos.side;
    let enemies = pos.color(us.opposite());
    let (forward, start_rank, last_rank) = match us {
        Color::White => (8i8, 1, 7),
        Color::Black => (-8, 6, 0),
    };
    let ahead = |sq: Square| (sq as i8 + forward) as Square;
    let is_empty = |sq: Square| pos.all() & (1 << sq) == 0;

    for from in squares(pos.pieces(us, Piece::Pawn)) {
        let mut add = |to: Square, kind: MoveKind| moves.push(Move { from, to, kind });

        let one = ahead(from);
        if is_empty(one) {
            if one / 8 == last_rank {
                for p in PROMOTIONS {
                    add(one, MoveKind::Promotion(p));
                }
            } else {
                add(one, MoveKind::Quiet);
                if from / 8 == start_rank && is_empty(ahead(one)) {
                    add(ahead(one), MoveKind::DoublePush);
                }
            }
        }

        let targets = attacks::pawn(us, from);
        for to in squares(targets & enemies) {
            if to / 8 == last_rank {
                for p in PROMOTIONS {
                    add(to, MoveKind::PromotionCapture(p));
                }
            } else {
                add(to, MoveKind::Capture);
            }
        }
        if let Some(to) = pos.en_passant
            && targets & (1 << to) != 0
        {
            add(to, MoveKind::EnPassant);
        }
    }
}

fn piece_moves(pos: &Position, moves: &mut Vec<Move>) {
    let us = pos.side;
    let own = pos.color(us);
    let all = pos.all();

    for piece in [
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
        Piece::King,
    ] {
        for from in squares(pos.pieces(us, piece)) {
            let targets = match piece {
                Piece::Knight => attacks::knight(from),
                Piece::Bishop => attacks::bishop(from, all),
                Piece::Rook => attacks::rook(from, all),
                Piece::Queen => attacks::bishop(from, all) | attacks::rook(from, all),
                _ => attacks::king(from),
            };
            for to in squares(targets & !own) {
                let kind = if all & (1 << to) != 0 {
                    MoveKind::Capture
                } else {
                    MoveKind::Quiet
                };
                moves.push(Move { from, to, kind });
            }
        }
    }
}

/// The king may not castle out of, through, or into check. The target square
/// is checked by `make_move` like for any other move.
fn castling_moves(pos: &Position, moves: &mut Vec<Move>) {
    let us = pos.side;
    let them = us.opposite();
    let (king_side, queen_side, home): (u8, u8, Square) = match us {
        Color::White => (WHITE_KING_SIDE, WHITE_QUEEN_SIDE, 4),
        Color::Black => (BLACK_KING_SIDE, BLACK_QUEEN_SIDE, 60),
    };
    if pos.castling & (king_side | queen_side) == 0 || pos.in_check(us) {
        return;
    }
    let all = pos.all();
    // Squares f,g and b,c,d on the king's home rank.
    let king_path: Bitboard = 0b11 << (home + 1);
    let queen_path: Bitboard = 0b111 << (home - 3);

    if pos.castling & king_side != 0 && all & king_path == 0 && !pos.is_attacked(home + 1, them) {
        moves.push(Move {
            from: home,
            to: home + 2,
            kind: MoveKind::CastleKing,
        });
    }
    if pos.castling & queen_side != 0 && all & queen_path == 0 && !pos.is_attacked(home - 1, them) {
        moves.push(Move {
            from: home,
            to: home - 2,
            kind: MoveKind::CastleQueen,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn legal_count(fen: &str) -> usize {
        legal_moves(&Position::from_fen(fen).unwrap()).len()
    }

    #[test]
    fn checkmate_has_no_moves() {
        let fen = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3";
        assert_eq!(legal_count(fen), 0);
        assert!(Position::from_fen(fen).unwrap().in_check(Color::White));
    }

    #[test]
    fn stalemate_has_no_moves() {
        let fen = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1";
        assert_eq!(legal_count(fen), 0);
        assert!(!Position::from_fen(fen).unwrap().in_check(Color::Black));
    }
}

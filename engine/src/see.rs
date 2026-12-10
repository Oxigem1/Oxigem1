//! Static exchange evaluation (SEE): plays out all captures on one square,
//! cheapest attacker first, and tells whether a move wins or loses material.
//! Pins are ignored, which is rarely wrong and keeps it fast.

use crate::attacks;
use crate::position::Position;
use crate::types::*;

/// Values for exchanges. The king can not be taken, so it only captures last.
const VALUES: [i32; 6] = [100, 320, 330, 500, 900, 20_000];

fn value(piece: Piece) -> i32 {
    VALUES[piece as usize]
}

/// All pieces of both colors that attack `sq`, with `occupied` as the board.
fn attackers(pos: &Position, sq: Square, occupied: Bitboard) -> Bitboard {
    let both = |p| pos.pieces(Color::White, p) | pos.pieces(Color::Black, p);
    let diagonal = both(Piece::Bishop) | both(Piece::Queen);
    let straight = both(Piece::Rook) | both(Piece::Queen);
    (attacks::pawn(Color::Black, sq) & pos.pieces(Color::White, Piece::Pawn))
        | (attacks::pawn(Color::White, sq) & pos.pieces(Color::Black, Piece::Pawn))
        | (attacks::knight(sq) & both(Piece::Knight))
        | (attacks::king(sq) & both(Piece::King))
        | (attacks::bishop(sq, occupied) & diagonal)
        | (attacks::rook(sq, occupied) & straight)
}

/// Does `mv` win at least `threshold` centipawns in the exchange it starts?
/// For quiet moves the exchange is what the opponent can take on the target.
pub fn see_ge(pos: &Position, mv: Move, threshold: i32) -> bool {
    // Castling can not lose material in an exchange.
    if matches!(mv.kind, MoveKind::CastleKing | MoveKind::CastleQueen) {
        return threshold <= 0;
    }
    let (from, to) = (mv.from, mv.to);
    let Some((_, mut moving)) = pos.piece_at(from) else {
        return false;
    };
    let mut captured = match mv.kind {
        MoveKind::EnPassant => value(Piece::Pawn),
        _ => pos.piece_at(to).map_or(0, |(_, p)| value(p)),
    };
    if let MoveKind::Promotion(p) | MoveKind::PromotionCapture(p) = mv.kind {
        captured += value(p) - value(Piece::Pawn);
        moving = p;
    }

    // `swap` is what the side to move in the exchange must at least keep.
    let mut swap = captured - threshold;
    if swap < 0 {
        return false;
    }
    swap = value(moving) - swap;
    if swap <= 0 {
        return true;
    }

    let mut occupied = pos.all() ^ (1 << from) ^ (1 << to);
    if mv.kind == MoveKind::EnPassant {
        let behind = if pos.side == Color::White { to - 8 } else { to + 8 };
        occupied ^= 1 << behind;
    }
    let mut all_attackers = attackers(pos, to, occupied);
    let diagonal = |p: &Position| {
        p.pieces(Color::White, Piece::Bishop)
            | p.pieces(Color::Black, Piece::Bishop)
            | p.pieces(Color::White, Piece::Queen)
            | p.pieces(Color::Black, Piece::Queen)
    };
    let straight = |p: &Position| {
        p.pieces(Color::White, Piece::Rook)
            | p.pieces(Color::Black, Piece::Rook)
            | p.pieces(Color::White, Piece::Queen)
            | p.pieces(Color::Black, Piece::Queen)
    };

    let mut side = pos.side;
    let mut result = true;
    loop {
        side = side.opposite();
        all_attackers &= occupied;
        let own = all_attackers & pos.color(side);
        if own == 0 {
            break;
        }
        result = !result;
        // The cheapest attacker takes.
        let Some(piece) = Piece::ALL
            .into_iter()
            .find(|&p| own & pos.pieces(side, p) != 0)
        else {
            break;
        };
        if piece == Piece::King {
            // The king may only take if nothing defends the square anymore.
            if all_attackers & pos.color(side.opposite()) != 0 {
                result = !result;
            }
            break;
        }
        swap = value(piece) - swap;
        if swap < i32::from(result) {
            break;
        }
        let attacker = own & pos.pieces(side, piece);
        occupied ^= attacker.isolate_lowest_one();
        // Pieces behind the one that took can now join in.
        if matches!(piece, Piece::Pawn | Piece::Bishop | Piece::Queen) {
            all_attackers |= attacks::bishop(to, occupied) & diagonal(pos);
        }
        if matches!(piece, Piece::Rook | Piece::Queen) {
            all_attackers |= attacks::rook(to, occupied) & straight(pos);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;

    fn see(fen: &str, uci: &str, threshold: i32) -> bool {
        let pos = Position::from_fen(fen).unwrap();
        let mv = legal_moves(&pos)
            .into_iter()
            .find(|m| m.to_string() == uci)
            .unwrap();
        see_ge(&pos, mv, threshold)
    }

    #[test]
    fn free_and_defended_pieces() {
        // Rook takes an undefended pawn: +100.
        let fen = "1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1";
        assert!(see(fen, "e1e5", 100));
        assert!(!see(fen, "e1e5", 101));
        // Queen takes a pawn defended by a pawn: loses 800.
        let fen = "4k3/8/4p3/3p4/8/8/8/3QK3 w - - 0 1";
        assert!(see(fen, "d1d5", -800));
        assert!(!see(fen, "d1d5", -799));
        assert!(!see(fen, "d1d5", 0));
    }

    #[test]
    fn exchanges_with_x_rays() {
        // Nxe5 Nxe5: Rxe5 would lose the rook to Bxe5 (the queen behind the
        // bishop counts), so white stops after Nxe5 and loses 320 - 100.
        let fen = "1k1r3q/1ppn3p/p4b2/4p3/8/P2N2P1/1PP1R1BP/2K1Q3 w - - 0 1";
        assert!(see(fen, "d3e5", -220));
        assert!(!see(fen, "d3e5", -219));
        // A pawn takes a knight defended by a pawn: +320 - 100 = +220.
        let fen = "4k3/8/2p5/3n4/4P3/8/8/4K3 w - - 0 1";
        assert!(see(fen, "e4d5", 220));
        assert!(!see(fen, "e4d5", 221));
    }

    #[test]
    fn quiet_moves_to_attacked_squares() {
        // Queen steps to a square a pawn can take on.
        let fen = "4k3/8/8/5p2/8/8/8/3QK3 w - - 0 1";
        assert!(!see(fen, "d1g4", 0));
        assert!(see(fen, "d1d2", 0));
    }
}

//! Evaluation: how good is a position for the side to move?
//!
//! Every feature has two values, one for the middlegame and one for the
//! endgame. The less material is left, the more the endgame value counts.

use crate::attacks;
use crate::position::Position;
use crate::types::*;

/// (middlegame, endgame) values of the pieces.
const MATERIAL: [Score; 6] = [
    Score(85, 105),
    Score(335, 300),
    Score(360, 320),
    Score(480, 540),
    Score(1000, 960),
    Score(0, 0),
];
/// Contribution of each piece type to the game phase; 24 at the start.
const PHASE: [i32; 6] = [0, 1, 1, 2, 4, 0];
const MAX_PHASE: i32 = 24;

const TEMPO: Score = Score(12, 6);
const BISHOP_PAIR: Score = Score(30, 55);
const DOUBLED_PAWN: Score = Score(-10, -20);
const ISOLATED_PAWN: Score = Score(-12, -14);
/// Passed pawns by rank, seen from the owner.
const PASSED_PAWN: [Score; 8] = [
    Score(0, 0),
    Score(2, 8),
    Score(5, 14),
    Score(12, 28),
    Score(25, 50),
    Score(45, 85),
    Score(70, 130),
    Score(0, 0),
];
const ROOK_OPEN_FILE: Score = Score(25, 10);
const ROOK_HALF_OPEN_FILE: Score = Score(12, 6);
const ROOK_ON_SEVENTH: Score = Score(15, 25);
/// Per pawn in front of the castled king.
const PAWN_SHIELD: i32 = 12;
/// A bishop that took the pawn on a7/h7 (a2/h2 for Black) and is shut in by
/// the pawn on b6/g6: it can rarely get out and is often lost. Weaker if
/// that pawn is not protected by another pawn, or one rank further out.
const TRAPPED_BISHOP: Score = Score(-150, -120);
const TRAPPED_BISHOP_UNPROTECTED: Score = Score(-50, -40);
const TRAPPED_BISHOP_SIXTH: Score = Score(-60, -50);
/// (bishop square, blocking pawn square) from White's point of view.
const TRAPS: [(Square, Square, bool); 4] = [
    (48, 41, true),  // a7, b6
    (55, 46, true),  // h7, g6
    (40, 33, false), // a6, b5
    (47, 38, false), // h6, g5
];
/// Mobility per reachable square, compared to an average number of squares.
const MOBILITY: [(Score, i32); 4] = [
    (Score(4, 4), 4),  // knight
    (Score(5, 5), 7),  // bishop
    (Score(2, 4), 7),  // rook
    (Score(1, 2), 14), // queen
];
/// Weight of an attack on the squares around the enemy king.
const KING_ATTACK_WEIGHT: [i32; 6] = [0, 2, 2, 3, 5, 0];

const FILE_A: Bitboard = 0x0101_0101_0101_0101;

/// A value for the middlegame and one for the endgame.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
struct Score(i32, i32);

impl std::ops::Add for Score {
    type Output = Score;
    fn add(self, other: Score) -> Score {
        Score(self.0 + other.0, self.1 + other.1)
    }
}

impl std::ops::AddAssign for Score {
    fn add_assign(&mut self, other: Score) {
        *self = *self + other;
    }
}

impl std::ops::Sub for Score {
    type Output = Score;
    fn sub(self, other: Score) -> Score {
        Score(self.0 - other.0, self.1 - other.1)
    }
}

impl std::ops::Mul<i32> for Score {
    type Output = Score;
    fn mul(self, factor: i32) -> Score {
        Score(self.0 * factor, self.1 * factor)
    }
}

/// Score in centipawns from the point of view of the side to move.
pub fn evaluate(pos: &Position) -> i32 {
    let us = pos.side;
    let score = side_score(pos, us) - side_score(pos, us.opposite()) + TEMPO;

    let phase: i32 = Piece::ALL
        .iter()
        .map(|&p| {
            PHASE[p as usize]
                * (pos.pieces(Color::White, p) | pos.pieces(Color::Black, p)).count_ones() as i32
        })
        .sum::<i32>()
        .min(MAX_PHASE);
    let blended = (score.0 * phase + score.1 * (MAX_PHASE - phase)) / MAX_PHASE;

    // Without pawns, a small material advantage is usually not enough to win.
    let leader = if blended > 0 { us } else { us.opposite() };
    if pos.pieces(leader, Piece::Pawn) == 0
        && material(pos, leader) - material(pos, leader.opposite()) <= 400
    {
        return blended / 8;
    }
    blended
}

fn material(pos: &Position, color: Color) -> i32 {
    Piece::ALL
        .iter()
        .map(|&p| PIECE_VALUES[p as usize] * pos.pieces(color, p).count_ones() as i32)
        .sum()
}

fn side_score(pos: &Position, us: Color) -> Score {
    let them = us.opposite();
    let all = pos.all();
    let own_pawns = pos.pieces(us, Piece::Pawn);
    let enemy_pawns = pos.pieces(them, Piece::Pawn);
    let enemy_pawn_attacks = squares(enemy_pawns).fold(0, |bb, sq| bb | attacks::pawn(them, sq));
    let enemy_king_zone = {
        let king = pos.king_square(them);
        attacks::king(king) | 1 << king
    };
    let mut score = Score::default();
    let mut attack_units = 0;
    let mut attackers = 0;

    for piece in Piece::ALL {
        for sq in squares(pos.pieces(us, piece)) {
            score += MATERIAL[piece as usize] + placement(piece, relative_rank(us, sq), sq % 8);
            let reach = match piece {
                Piece::Knight => attacks::knight(sq),
                Piece::Bishop => attacks::bishop(sq, all),
                Piece::Rook => attacks::rook(sq, all),
                Piece::Queen => attacks::bishop(sq, all) | attacks::rook(sq, all),
                _ => continue,
            };
            let (per_square, average) = MOBILITY[piece as usize - 1];
            let safe = reach & !pos.color(us) & !enemy_pawn_attacks;
            score += per_square * (safe.count_ones() as i32 - average);
            let king_attacks = (reach & enemy_king_zone).count_ones() as i32;
            if king_attacks > 0 {
                attackers += 1;
                attack_units += king_attacks * KING_ATTACK_WEIGHT[piece as usize];
            }
            if piece == Piece::Rook {
                let file = FILE_A << (sq % 8);
                if file & own_pawns == 0 {
                    score += if file & enemy_pawns == 0 {
                        ROOK_OPEN_FILE
                    } else {
                        ROOK_HALF_OPEN_FILE
                    };
                }
                if relative_rank(us, sq) == 6 {
                    score += ROOK_ON_SEVENTH;
                }
            }
            if piece == Piece::Bishop {
                score += trapped_bishop(us, sq, enemy_pawns, enemy_pawn_attacks);
            }
        }
    }

    // An attack on the king needs several pieces; it grows faster than linear.
    if attackers >= 2 && pos.pieces(us, Piece::Queen) != 0 {
        score += Score((attack_units * attack_units).min(500), 0);
    }
    if pos.pieces(us, Piece::Bishop).count_ones() >= 2 {
        score += BISHOP_PAIR;
    }
    score + pawn_structure(pos, us) + Score(king_shelter(pos, us), 0)
}

/// Penalty for a bishop shut in behind an enemy pawn near the corner.
fn trapped_bishop(us: Color, sq: Square, enemy_pawns: Bitboard, protected: Bitboard) -> Score {
    // Mirror the squares for Black.
    let relative = |s: Square| if us == Color::White { s } else { s ^ 56 };
    for (bishop, pawn, deep) in TRAPS {
        if sq != relative(bishop) || enemy_pawns & 1 << relative(pawn) == 0 {
            continue;
        }
        let pawn_protected = protected & 1 << relative(pawn) != 0;
        return match (deep, pawn_protected) {
            (true, true) => TRAPPED_BISHOP,
            (true, false) => TRAPPED_BISHOP_UNPROTECTED,
            (false, true) => TRAPPED_BISHOP_SIXTH,
            (false, false) => Score::default(),
        };
    }
    Score::default()
}

/// Rank 0 is the own back rank.
fn relative_rank(color: Color, sq: Square) -> i32 {
    match color {
        Color::White => (sq / 8) as i32,
        Color::Black => 7 - (sq / 8) as i32,
    }
}

/// Bonus for the square a piece stands on.
fn placement(piece: Piece, rank: i32, file: u8) -> Score {
    let file = i32::from(file);
    // 0 on the edge, 3 in the middle.
    let center_file = file.min(7 - file);
    let center_rank = rank.min(7 - rank);
    let center = center_file + center_rank;
    match piece {
        Piece::Pawn => {
            let central = if center_file >= 2 { rank * 5 } else { 0 };
            Score(rank * 2 + central - 10, rank * 6 - 10)
        }
        Piece::Knight => Score(center * 9 - 25, center * 7 - 20),
        Piece::Bishop => Score(
            center * 4 - 10 - if rank == 0 { 10 } else { 0 },
            center * 4 - 10,
        ),
        Piece::Rook => Score(center_file * 3 - 4, 0),
        Piece::Queen => Score(center * 2 - 6, center * 4 - 12),
        // In the middlegame the king hides near a corner, in the endgame it
        // joins the fight.
        Piece::King => Score(
            -20 * rank + if center_file <= 1 { 25 } else { -10 },
            center * 10 - 30,
        ),
    }
}

fn pawn_structure(pos: &Position, us: Color) -> Score {
    let them = us.opposite();
    let own = pos.pieces(us, Piece::Pawn);
    let enemy = pos.pieces(them, Piece::Pawn);
    let mut score = Score::default();
    for sq in squares(own) {
        let file = sq % 8;
        let file_mask = FILE_A << file;
        let neighbors = (if file > 0 { FILE_A << (file - 1) } else { 0 })
            | (if file < 7 { FILE_A << (file + 1) } else { 0 });
        if (own & file_mask).count_ones() > 1 {
            // Counted for each pawn, so a doubled pair pays twice half.
            score += Score(DOUBLED_PAWN.0 / 2, DOUBLED_PAWN.1 / 2);
        }
        if own & neighbors == 0 {
            score += ISOLATED_PAWN;
        }
        let ahead = squares_ahead(us, sq) & (file_mask | neighbors);
        if enemy & ahead == 0 && own & ahead & file_mask == 0 {
            score += PASSED_PAWN[relative_rank(us, sq) as usize];
        }
    }
    score
}

/// All squares on ranks in front of `sq`, seen from `color`.
fn squares_ahead(color: Color, sq: Square) -> Bitboard {
    let rank = sq / 8;
    match color {
        Color::White if rank < 7 => !0u64 << ((rank + 1) * 8),
        Color::Black if rank > 0 => !0u64 >> ((8 - rank) * 8),
        _ => 0,
    }
}

/// Pawns directly in front of a king on its back rank's wings.
fn king_shelter(pos: &Position, us: Color) -> i32 {
    let king = pos.king_square(us);
    if relative_rank(us, king) > 1 || (2..=5).contains(&(king % 8)) {
        return 0;
    }
    let file = i32::from(king % 8);
    let mut shield = 0;
    for f in (file - 1).max(0)..=(file + 1).min(7) {
        let pawns = pos.pieces(us, Piece::Pawn) & (FILE_A << f) & squares_ahead(us, king);
        let near = pawns
            & (squares_ahead(us, king) & !squares_ahead(us, step_ahead(us, step_ahead(us, king))));
        shield += if near != 0 {
            2
        } else if pawns != 0 {
            1
        } else {
            0
        };
    }
    shield * PAWN_SHIELD / 2
}

fn step_ahead(color: Color, sq: Square) -> Square {
    match color {
        Color::White => (sq + 8).min(63),
        Color::Black => sq.saturating_sub(8),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The same position with colors swapped and the board mirrored.
    fn mirrored(fen: &str) -> Position {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        let swap = |c: char| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c.to_ascii_uppercase()
            }
        };
        let board: Vec<String> = fields[0]
            .split('/')
            .rev()
            .map(|r| r.chars().map(swap).collect())
            .collect();
        let side = if fields[1] == "w" { "b" } else { "w" };
        let castling: String = fields[2].chars().map(swap).collect();
        let ep = match fields[3] {
            "-" => "-".to_string(),
            s => format!("{}{}", &s[..1], if &s[1..] == "3" { 6 } else { 3 }),
        };
        Position::from_fen(&format!("{} {side} {castling} {ep} 0 1", board.join("/"))).unwrap()
    }

    #[test]
    fn evaluation_is_symmetric() {
        for (_, fen, _) in crate::perft::CASES {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(evaluate(&pos), evaluate(&mirrored(fen)), "{fen}");
        }
        assert_eq!(evaluate(&Position::start()), (TEMPO.0 * 24) / 24);
    }

    #[test]
    fn extra_material_and_passed_pawns_count() {
        let queen = Position::from_fen("4k3/8/8/8/8/8/8/Q3K3 w - - 0 1").unwrap();
        assert!(evaluate(&queen) > 800);
        let passed = Position::from_fen("4k3/8/1P6/8/8/8/p7/4K3 w - - 0 1").unwrap();
        let blocked = Position::from_fen("4k3/1p6/1P6/8/8/8/p7/4K3 w - - 0 1").unwrap();
        assert!(evaluate(&passed) > evaluate(&blocked));
    }

    #[test]
    fn bare_minor_piece_is_almost_a_draw() {
        let knight = Position::from_fen("4k3/8/8/8/8/8/8/3NK3 w - - 0 1").unwrap();
        assert!(evaluate(&knight).abs() < 60);
    }

    #[test]
    fn trapped_bishop_is_penalized() {
        // White bishop on h7 behind g6 (protected by f7), and the same
        // position with the bishop on d3.
        let trapped = Position::from_fen("2r1k3/p4p1B/1p4p1/8/8/8/5PPP/6K1 w - - 0 1").unwrap();
        let free = Position::from_fen("2r1k3/p4p2/1p4p1/8/8/3B4/5PPP/6K1 w - - 0 1").unwrap();
        assert!(evaluate(&trapped) < evaluate(&free) - 100);
        // The same for Black on a2 behind b3, mirrored.
        let fen = "6k1/5ppp/8/8/8/1P4P1/b4P2/2R1K3 b - - 0 1";
        assert_eq!(evaluate(&Position::from_fen(fen).unwrap()), {
            let pos = mirrored(fen);
            evaluate(&pos)
        });
        assert!(trapped_bishop(Color::Black, 8, 1 << 17, 1 << 17) == TRAPPED_BISHOP);
    }

    #[test]
    fn king_shelter_counts_pawns() {
        let sheltered = Position::from_fen("4k3/8/8/8/8/8/5PPP/6K1 w - - 0 1").unwrap();
        let open = Position::from_fen("4k3/8/8/8/5PPP/8/8/6K1 w - - 0 1").unwrap();
        assert!(king_shelter(&sheltered, Color::White) > king_shelter(&open, Color::White));
    }
}

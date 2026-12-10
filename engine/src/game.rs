//! A whole game: current position, history and the rules that end a game.

use crate::movegen::legal_moves;
use crate::position::Position;
use crate::types::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Status {
    Running,
    /// The given color has won.
    Checkmate(Color),
    Stalemate,
    ThreefoldRepetition,
    FiftyMoves,
    InsufficientMaterial,
}

#[derive(Clone)]
pub struct Game {
    position: Position,
    /// Repetition keys of all positions so far, including the current one.
    history: Vec<Position>,
}

impl Game {
    pub fn new(position: Position) -> Game {
        Game {
            position,
            history: vec![repetition_key(&position)],
        }
    }

    pub fn position(&self) -> &Position {
        &self.position
    }

    /// All positions so far, with move counters removed. The last one is current.
    pub fn history(&self) -> &[Position] {
        &self.history
    }

    /// Plays a legal move. Returns false and changes nothing if it is illegal.
    pub fn play(&mut self, mv: Move) -> bool {
        if !legal_moves(&self.position).contains(&mv) {
            return false;
        }
        let Some(next) = self.position.make_move(mv) else {
            return false;
        };
        self.position = next;
        self.history.push(repetition_key(&next));
        true
    }

    pub fn status(&self) -> Status {
        let pos = &self.position;
        // Checkmate on the board counts before any draw rule.
        if legal_moves(pos).is_empty() {
            return if pos.in_check(pos.side) {
                Status::Checkmate(pos.side.opposite())
            } else {
                Status::Stalemate
            };
        }
        if insufficient_material(pos) {
            return Status::InsufficientMaterial;
        }
        if pos.halfmove_clock >= 100 {
            return Status::FiftyMoves;
        }
        let key = repetition_key(pos);
        if self.history.iter().filter(|&h| *h == key).count() >= 3 {
            return Status::ThreefoldRepetition;
        }
        Status::Running
    }
}

/// The position without its move counters. The en passant square only counts
/// if the capture is really possible, as the rules demand.
fn repetition_key(pos: &Position) -> Position {
    let mut key = *pos;
    key.halfmove_clock = 0;
    key.fullmove_number = 0;
    let can_capture = || {
        legal_moves(pos)
            .iter()
            .any(|mv| mv.kind == MoveKind::EnPassant)
    };
    if key.en_passant.is_some() && !can_capture() {
        key = key.without_en_passant();
    }
    key
}

/// Neither side can ever give mate: bare kings, a single minor piece, or only
/// bishops that all stand on squares of the same color.
pub fn insufficient_material(pos: &Position) -> bool {
    const LIGHT_SQUARES: Bitboard = 0x55AA_55AA_55AA_55AA;
    let both = |piece| pos.pieces(Color::White, piece) | pos.pieces(Color::Black, piece);

    if both(Piece::Pawn) | both(Piece::Rook) | both(Piece::Queen) != 0 {
        return false;
    }
    let knights = both(Piece::Knight);
    let bishops = both(Piece::Bishop);
    (knights | bishops).count_ones() <= 1
        || (knights == 0 && (bishops & LIGHT_SQUARES == 0 || bishops & !LIGHT_SQUARES == 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn game(fen: &str) -> Game {
        Game::new(Position::from_fen(fen).unwrap())
    }

    fn play(game: &mut Game, moves: &str) {
        for text in moves.split_whitespace() {
            let mv = legal_moves(game.position())
                .into_iter()
                .find(|m| m.to_string() == text)
                .unwrap();
            assert!(game.play(mv));
        }
    }

    #[test]
    fn detects_mate_and_stalemate() {
        let mut g = Game::new(Position::start());
        play(&mut g, "f2f3 e7e5 g2g4 d8h4");
        assert_eq!(g.status(), Status::Checkmate(Color::Black));
        assert_eq!(
            game("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1").status(),
            Status::Stalemate
        );
    }

    #[test]
    fn detects_threefold_repetition() {
        let mut g = Game::new(Position::start());
        play(&mut g, "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1");
        assert_eq!(g.status(), Status::Running);
        play(&mut g, "f6g8");
        assert_eq!(g.status(), Status::ThreefoldRepetition);
    }

    #[test]
    fn unusable_en_passant_square_does_not_prevent_repetition() {
        let mut g = Game::new(Position::start());
        play(&mut g, "e2e4 g8f6 g1f3 f6g8 f3g1 g8f6 g1f3 f6g8 f3g1");
        assert_eq!(g.status(), Status::ThreefoldRepetition);
    }

    #[test]
    fn detects_fifty_moves() {
        let mut g = game("4k3/8/8/8/8/8/8/R3K3 w - - 99 80");
        assert_eq!(g.status(), Status::Running);
        play(&mut g, "a1a2");
        assert_eq!(g.status(), Status::FiftyMoves);
    }

    #[test]
    fn mate_counts_before_fifty_moves() {
        let mut g = game("6k1/5ppp/8/8/8/8/8/R3K3 w - - 99 80");
        play(&mut g, "a1a8");
        assert_eq!(g.status(), Status::Checkmate(Color::White));
    }

    #[test]
    fn detects_insufficient_material() {
        for (fen, expected) in [
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", true),
            ("4k3/8/8/8/8/8/8/4KN2 w - - 0 1", true),
            ("4k3/8/8/8/8/8/8/4KB2 w - - 0 1", true),
            ("2b1k3/8/8/8/8/8/8/4KB2 w - - 0 1", true), // same square color
            ("4kb2/8/8/8/8/8/8/4KB2 w - - 0 1", false), // different colors
            ("4k3/8/8/8/8/8/8/3NKN2 w - - 0 1", false),
            ("4k3/8/8/8/8/8/P7/4K3 w - - 0 1", false),
        ] {
            let result = insufficient_material(&Position::from_fen(fen).unwrap());
            assert_eq!(result, expected, "{fen}");
        }
    }
}

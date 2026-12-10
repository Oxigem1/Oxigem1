//! When the engine accepts a draw offer in the terminal mode (`engine play`).
//!
//! The engine accepts only if it stands worse, and in addition only if
//! 1. both sides have played at least 6 moves, or
//! 2. the player has a mate in 1 (levels from 900 Elo on see that), or
//! 3. the player has a forced mate in 2 (levels from 1600 Elo on).

use crate::movegen::legal_moves;
use crate::position::Position;

/// Moves per side before a draw can be accepted for a worse position.
pub const MIN_MOVES_FOR_DRAW: usize = 6;
/// From this level on the engine sees a mate in 1 against it.
pub const SEES_MATE_IN_ONE: u32 = 900;
/// From this level on the engine sees a forced mate in 2 against it.
pub const SEES_MATE_IN_TWO: u32 = 1600;

/// What the engine knows when the player offers a draw.
pub struct Offer<'a> {
    /// The position, with the player to move.
    pub position: &'a Position,
    /// Half moves played in the game so far.
    pub plies: usize,
    /// The engine's own score after its last move, from its point of view.
    pub engine_score: Option<i32>,
    /// The engine's level; None is full strength.
    pub engine_elo: Option<u32>,
}

/// Why the engine accepts the offer, or None if it declines.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Reason {
    WorseAfterEnoughMoves,
    MateInOne,
    MateInTwo,
}

pub fn accepts(offer: &Offer) -> Option<Reason> {
    let sees = |elo: u32| offer.engine_elo.is_none_or(|e| e >= elo);
    // A mate against the engine means it stands worse, whatever it thought.
    if sees(SEES_MATE_IN_ONE) && has_mate_in(offer.position, 1) {
        return Some(Reason::MateInOne);
    }
    if sees(SEES_MATE_IN_TWO) && has_mate_in(offer.position, 2) {
        return Some(Reason::MateInTwo);
    }
    let worse = offer.engine_score.is_some_and(|s| s < 0);
    let enough_moves = offer.plies >= 2 * MIN_MOVES_FOR_DRAW;
    (worse && enough_moves).then_some(Reason::WorseAfterEnoughMoves)
}

/// Whether the side to move can force mate in at most `moves` moves.
pub fn has_mate_in(pos: &Position, moves: u32) -> bool {
    if moves == 0 {
        return false;
    }
    legal_moves(pos).into_iter().any(|mv| {
        let Some(next) = pos.make_move(mv) else {
            return false;
        };
        let replies = legal_moves(&next);
        if replies.is_empty() {
            // Mate, or stalemate, which is no win.
            return next.in_check(next.side);
        }
        // Every defence must run into a mate.
        moves > 1
            && replies.into_iter().all(|reply| {
                next.make_move(reply)
                    .is_some_and(|after| has_mate_in(&after, moves - 1))
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pos(fen: &str) -> Position {
        Position::from_fen(fen).unwrap()
    }

    fn offer(position: &Position, plies: usize, score: i32, elo: Option<u32>) -> Option<Reason> {
        accepts(&Offer {
            position,
            plies,
            engine_score: Some(score),
            engine_elo: elo,
        })
    }

    // White (the player) to move mates with Ra8.
    const MATE_IN_ONE: &str = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1";
    // Two rooks: Rb7, then Ra8 mate.
    const MATE_IN_TWO: &str = "7k/8/8/8/8/8/R7/1R2K3 w - - 0 1";

    #[test]
    fn finds_mates() {
        assert!(has_mate_in(&pos(MATE_IN_ONE), 1));
        assert!(!has_mate_in(&pos(MATE_IN_TWO), 1));
        assert!(has_mate_in(&pos(MATE_IN_TWO), 2));
        assert!(!has_mate_in(&Position::start(), 2));
        // The queen can give check, but the king always escapes.
        let no_mate = pos("k7/8/8/1K6/8/8/8/6Q1 w - - 0 1");
        assert!(!has_mate_in(&no_mate, 1));
    }

    #[test]
    fn follows_the_rules() {
        let start = Position::start();
        // Worse, but too early; better and late enough: both declined.
        assert_eq!(offer(&start, 11, -50, None), None);
        assert_eq!(offer(&start, 12, 30, None), None);
        assert_eq!(
            offer(&start, 12, -1, None),
            Some(Reason::WorseAfterEnoughMoves)
        );
        assert_eq!(offer(&start, 12, 0, None), None);

        // Mate in 1 against the engine: only from 900 Elo on.
        let one = pos(MATE_IN_ONE);
        assert_eq!(offer(&one, 2, 500, Some(800)), None);
        assert_eq!(offer(&one, 2, 500, Some(900)), Some(Reason::MateInOne));
        assert_eq!(offer(&one, 2, 500, None), Some(Reason::MateInOne));

        // Mate in 2 against the engine: only from 1600 Elo on.
        let two = pos(MATE_IN_TWO);
        assert_eq!(offer(&two, 2, 500, Some(1500)), None);
        assert_eq!(offer(&two, 2, 500, Some(1600)), Some(Reason::MateInTwo));
    }
}

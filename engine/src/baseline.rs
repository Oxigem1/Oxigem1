//! The plain search of the first engine version: looks at every move sequence up to a
//! fixed depth. Kept unchanged as a reference opponent for `engine match`.

use crate::baseline_eval::evaluate;
use crate::game::{Game, Status, insufficient_material};
use crate::movegen::{legal_moves, pseudo_legal_moves};
use crate::position::Position;
use crate::search::MATE;
use crate::types::Move;

/// Returns all best moves (several if they score the same) and their score.
/// The list is only empty if there are no legal moves.
pub fn best_moves(game: &Game, depth: u32) -> (Vec<Move>, i32) {
    let mut best = Vec::new();
    let mut best_score = -MATE;
    for mv in legal_moves(game.position()) {
        let mut next = game.clone();
        next.play(mv);
        let score = match next.status() {
            Status::Checkmate(_) => MATE - 1,
            Status::Running => -negamax(next.position(), depth.saturating_sub(1), 1),
            _ => 0, // all other endings are draws
        };
        if best.is_empty() || score > best_score {
            best_score = score;
            best.clear();
        }
        if score == best_score {
            best.push(mv);
        }
    }
    (best, best_score)
}

/// Score from the point of view of the side to move. `ply` is the distance
/// from the root in half moves.
fn negamax(pos: &Position, depth: u32, ply: i32) -> i32 {
    if depth == 0 {
        // A position in check may already be mate, so look for an escape.
        if legal_moves(pos).is_empty() {
            return no_moves_score(pos, ply);
        }
        return if is_draw(pos) { 0 } else { evaluate(pos) };
    }
    let mut best = None;
    for mv in pseudo_legal_moves(pos) {
        if let Some(next) = pos.make_move(mv) {
            let score = if is_draw(pos) {
                0
            } else {
                -negamax(&next, depth - 1, ply + 1)
            };
            best = best.max(Some(score));
        }
    }
    best.unwrap_or_else(|| no_moves_score(pos, ply))
}

fn no_moves_score(pos: &Position, ply: i32) -> i32 {
    if pos.in_check(pos.side) {
        ply - MATE
    } else {
        0
    }
}

fn is_draw(pos: &Position) -> bool {
    pos.halfmove_clock >= 100 || insufficient_material(pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn search(fen: &str, depth: u32) -> (Vec<String>, i32) {
        let game = Game::new(Position::from_fen(fen).unwrap());
        let (moves, score) = best_moves(&game, depth);
        (moves.iter().map(|m| m.to_string()).collect(), score)
    }

    #[test]
    fn finds_mate_in_one() {
        let (moves, score) = search("6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1", 3);
        assert_eq!(moves, ["a1a8"]);
        assert_eq!(score, MATE - 1);
    }

    #[test]
    fn finds_mate_in_two() {
        // Two rooks: cut off the king, then mate on the back rank.
        let (_, score) = search("7k/8/8/8/8/8/R7/1R2K3 w - - 0 1", 3);
        assert_eq!(score, MATE - 3);
    }

    #[test]
    fn takes_a_free_queen() {
        let (moves, _) = search("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1", 3);
        assert_eq!(moves, ["d1d5"]);
    }
}

//! Playing strength levels (UCI_LimitStrength and UCI_Elo).
//!
//! A level plays weaker than the engine can in three ways:
//! - it looks only a few moves ahead (limited search depth),
//! - it sometimes picks a worse move: the more a move loses, the less likely
//!   it is chosen, so big blunders are rare at higher levels,
//! - it knows fewer book moves; low levels know none.
//!
//! The numbers in `LEVELS` were set by test games between the levels and,
//! for 1500 to 2000, against Stockfish with the same UCI_Elo.

use crate::game::Game;
use crate::search::{Limits, MATE_THRESHOLD, SearchResult, score_root_moves};
use crate::table::Table;
use crate::types::*;

pub const MIN_ELO: u32 = 200;
pub const MAX_ELO: u32 = 2000;
pub const ELO_STEP: u32 = 100;

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Level {
    pub elo: u32,
    /// Depth of the search after each of its own moves.
    pub depth: u32,
    /// How many positions the search may look at. Finer than the depth.
    pub nodes: u64,
    /// How much worse moves are tolerated, in centipawns. A move that loses
    /// this much is chosen e times less often than the best one.
    pub tolerance: f64,
    /// Last move number that may come from the opening book; 0 = no book.
    pub book_moves: u32,
}

/// Practically no node limit: the depth decides.
const ANY: u64 = 1_000_000;

/// (elo, depth, nodes, tolerance, book moves), one row per level.
const LEVELS: [(u32, u32, u64, f64, u32); 19] = [
    (200, 1, ANY, 1400.0, 0),
    (300, 1, ANY, 570.0, 0),
    (400, 1, ANY, 360.0, 0),
    (500, 1, ANY, 270.0, 0),
    (600, 1, ANY, 205.0, 0),
    (700, 1, ANY, 165.0, 0),
    (800, 1, ANY, 130.0, 2),
    (900, 1, ANY, 105.0, 3),
    (1000, 1, ANY, 75.0, 4),
    (1100, 1, ANY, 58.0, 5),
    (1200, 1, ANY, 40.0, 6),
    (1300, 1, ANY, 27.0, 7),
    (1400, 1, ANY, 13.0, 8),
    (1500, 20, 1200, 5.0, 9),
    (1600, 20, 5000, 5.0, 10),
    (1700, 20, 10000, 5.0, 11),
    (1800, 20, 13000, 5.0, 12),
    (1900, 20, 25000, 5.0, 12),
    (2000, 20, 32000, 5.0, 12),
];

/// Scores are capped so that mates do not dwarf everything else.
const SCORE_CAP: i32 = 3000;

/// The level for `elo`, which is rounded to the next step and kept in range.
pub fn level(elo: u32) -> Level {
    let elo = elo.clamp(MIN_ELO, MAX_ELO);
    let index = (elo - MIN_ELO + ELO_STEP / 2) / ELO_STEP;
    let (elo, depth, nodes, tolerance, book_moves) = LEVELS[index as usize];
    Level {
        elo,
        depth,
        nodes,
        tolerance,
        book_moves,
    }
}

/// A level given as "depth,nodes,tolerance,book moves", for calibration.
pub fn parse_level(text: &str) -> Option<Level> {
    let parts: Vec<&str> = text.split(',').collect();
    let [depth, nodes, tolerance, book_moves] = parts[..] else {
        return None;
    };
    Some(Level {
        elo: 0,
        depth: depth.parse().ok().filter(|&d| d >= 1)?,
        nodes: nodes.parse().ok().filter(|&n| n >= 1)?,
        tolerance: tolerance.parse().ok().filter(|&t: &f64| t > 0.0)?,
        book_moves: book_moves.parse().ok()?,
    })
}

/// Chooses a move like a player of the given level. `limits` gives the time
/// and the stop flag; its depth is ignored. `seed` must not be 0.
pub fn choose(
    game: &Game,
    level: &Level,
    limits: &Limits,
    table: &mut Table,
    seed: u64,
) -> SearchResult {
    // One more than the level's depth: the level's depth counts after the move.
    let limits = Limits {
        depth: Some(level.depth + 1),
        nodes: Some(level.nodes),
        soft_time: None,
        seed: 0,
        // Levels always use one thread, so that they stay reproducible.
        threads: 1,
        // Levels keep the evaluation they were measured with.
        level_eval: true,
        // Levels keep treating a draw as exactly 0.
        contempt: 0,
        ..limits.clone()
    };
    // Moves this much worse than the best are practically never chosen.
    let margin = ((level.tolerance * 7.0) as i32).clamp(50, SCORE_CAP);
    let (mut result, scores) = score_root_moves(game, &limits, table, margin);
    if scores.len() <= 1 {
        return result;
    }
    let capped: Vec<(Move, i32)> = scores
        .into_iter()
        .map(|(m, s)| (m, s.clamp(-SCORE_CAP, SCORE_CAP)))
        .collect();
    let (mv, score) = pick(&capped, level.tolerance, seed);
    if Some(mv) != result.best_move {
        result.best_move = Some(mv);
        result.score = score;
        result.line = vec![mv];
    }
    result
}

/// Picks a move at random. A move that is `loss` centipawns worse than the
/// best has the weight e^(-loss / tolerance).
fn pick(scored: &[(Move, i32)], tolerance: f64, seed: u64) -> (Move, i32) {
    let best = scored.iter().map(|&(_, s)| s).max().unwrap_or(0);
    let weights: Vec<f64> = scored
        .iter()
        .map(|&(_, s)| (-f64::from(best - s) / tolerance.max(0.1)).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    // Multiplying spreads small seeds over all bits.
    let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    next_random(&mut state);
    // 53 random bits give a number from 0 up to (not including) 1.
    let random = (next_random(&mut state) >> 11) as f64 / (1u64 << 53) as f64;
    let mut target = random * total;
    for (&entry, weight) in scored.iter().zip(&weights) {
        if target < *weight {
            return entry;
        }
        target -= weight;
    }
    *scored.last().expect("at least one move")
}

/// Whether a score stands for a forced mate.
pub fn is_mate_score(score: i32) -> bool {
    score.abs() > MATE_THRESHOLD
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;
    use crate::position::Position;

    #[test]
    fn levels_get_stronger() {
        let mut previous = level(MIN_ELO);
        for elo in (MIN_ELO + ELO_STEP..=MAX_ELO).step_by(ELO_STEP as usize) {
            let next = level(elo);
            assert_eq!(next.elo, elo);
            assert!(next.depth >= previous.depth && next.tolerance <= previous.tolerance);
            let deeper = next.depth > previous.depth || next.nodes > previous.nodes;
            assert!(deeper || next.tolerance < previous.tolerance, "{elo}");
            assert!(next.book_moves >= previous.book_moves);
            previous = next;
        }
        assert_eq!(level(0).elo, MIN_ELO);
        assert_eq!(level(5000).elo, MAX_ELO);
        assert_eq!(level(1349).elo, 1300);
        assert_eq!(level(200).book_moves, 0);
    }

    #[test]
    fn picks_mostly_good_moves() {
        let moves = legal_moves(&Position::start());
        // One good move, the others lose a queen.
        let scored: Vec<(Move, i32)> = moves
            .iter()
            .enumerate()
            .map(|(i, &m)| (m, if i == 3 { 50 } else { -850 }))
            .collect();
        let good = (1..=1000u64)
            .filter(|&seed| pick(&scored, 100.0, seed * 7919).0 == moves[3])
            .count();
        assert!(good > 990, "{good}");
        // With equal scores every move gets chosen sometimes.
        let equal: Vec<(Move, i32)> = moves.iter().map(|&m| (m, 0)).collect();
        let chosen: std::collections::HashSet<String> = (1..=1000u64)
            .map(|seed| pick(&equal, 10.0, seed * 7919).0.to_string())
            .collect();
        assert_eq!(chosen.len(), moves.len());
    }

    #[test]
    fn strong_level_takes_a_free_queen() {
        let game = Game::new(Position::from_fen("4k3/8/8/3q4/8/8/8/3RK3 w - - 0 1").unwrap());
        let mut table = Table::new(1);
        for seed in 1..20 {
            let result = choose(
                &game,
                &level(1600),
                &Limits::default(),
                &mut table,
                seed * 31,
            );
            assert_eq!(result.best_move.unwrap().to_string(), "d1d5");
        }
    }
}

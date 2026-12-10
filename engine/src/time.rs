//! Time management: how much of the remaining time to spend on one move.

use std::time::Duration;

/// Allowed thinking time per side for a whole game.
pub const MIN_MINUTES: u64 = 1;
pub const MAX_MINUTES: u64 = 180;

/// Kept in reserve for the communication with the GUI when a clock runs.
/// UCI option "Move Overhead" (milliseconds); this is its default.
pub const DEFAULT_OVERHEAD: Duration = Duration::from_millis(50);
pub const MAX_OVERHEAD_MS: u64 = 5_000;
const MOVE_TIME_OVERHEAD: Duration = Duration::from_millis(10);
const SHORTEST: Duration = Duration::from_millis(1);
/// Never planned for: a fixed reserve on top of the overhead, so that a
/// slow move or a slow connection does not lose on time. Small clocks keep
/// a tenth instead.
const RESERVE: Duration = Duration::from_secs(1);
/// How many more moves to plan for if the GUI does not tell. With an
/// increment the clock refills after every move, so the plan can be bolder.
const EXPECTED_MOVES: u32 = 40;
const EXPECTED_MOVES_WITH_INCREMENT: u32 = 20;
/// Planned time without increment, in percent of the share per move.
const SOFT_PERCENT: u32 = 70;
const SOFT_PERCENT_WITH_INCREMENT: u32 = 100;
/// Hard limit per move: this many times the share, and never more than this
/// part of the clock.
const HARD_SHARE_PERCENT: u32 = 250;
const MOST_DIVISOR: u32 = 5;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Budget {
    /// Do not start another iteration after this time.
    pub soft: Duration,
    /// Stop the search even in the middle of an iteration.
    pub hard: Duration,
}

/// Plans one move. `moves_to_go` is the number of moves until the next time
/// control, if there is one.
pub fn plan_move(remaining: Duration, increment: Duration, moves_to_go: Option<u32>) -> Budget {
    plan_move_with(remaining, increment, moves_to_go, DEFAULT_OVERHEAD)
}

/// Like `plan_move`, keeping `overhead` back for the GUI (UCI "Move Overhead").
pub fn plan_move_with(
    remaining: Duration,
    increment: Duration,
    moves_to_go: Option<u32>,
    overhead: Duration,
) -> Budget {
    let usable = remaining.saturating_sub(overhead);
    let available = usable - RESERVE.min(usable / 10);
    let (expected, soft_percent) = if increment.is_zero() {
        (EXPECTED_MOVES, SOFT_PERCENT)
    } else {
        (EXPECTED_MOVES_WITH_INCREMENT, SOFT_PERCENT_WITH_INCREMENT)
    };
    let moves = moves_to_go.unwrap_or(expected).clamp(1, 40);
    let share = available / moves + increment;
    // Never risk much of the clock on one move, unless it is the last one
    // before new time is added.
    let most = if moves == 1 {
        available * 4 / 5
    } else {
        available / MOST_DIVISOR
    };
    Budget {
        soft: (share * soft_percent / 100).min(most).max(SHORTEST),
        hard: (share * HARD_SHARE_PERCENT / 100).min(most).max(SHORTEST),
    }
}

/// The planning of version V1, kept for the strength levels, so that they
/// stay exactly as they were measured.
pub fn plan_level_move(
    remaining: Duration,
    increment: Duration,
    moves_to_go: Option<u32>,
) -> Budget {
    plan_level_move_with(remaining, increment, moves_to_go, DEFAULT_OVERHEAD)
}

/// Like `plan_level_move`, keeping `overhead` back for the GUI.
pub fn plan_level_move_with(
    remaining: Duration,
    increment: Duration,
    moves_to_go: Option<u32>,
    overhead: Duration,
) -> Budget {
    let available = remaining.saturating_sub(overhead);
    let moves = moves_to_go.unwrap_or(EXPECTED_MOVES).clamp(1, 40);
    let share = available / moves + increment * 3 / 4;
    let most = if moves == 1 {
        available * 4 / 5
    } else {
        available / 4
    };
    Budget {
        soft: (share * 6 / 10).min(most).max(SHORTEST),
        hard: (share * 3).min(most).max(SHORTEST),
    }
}

/// How the search is going. Decides how much of the budget is really used.
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    /// For how many iterations in a row the best move has stayed the same.
    pub stable: u32,
    /// Change of the score since the previous iteration, in centipawns.
    pub score_change: i32,
    /// All other moves are clearly worse.
    pub clear: bool,
}

/// Adapts the planned budget: less time for clear moves, more time when the
/// best move or the score keeps changing. The plan's hard limit is the upper
/// bound for every move.
pub fn adapt(plan: Budget, progress: Progress) -> Budget {
    let percent = if progress.clear {
        8
    } else {
        let percent = match progress.stable {
            0 => 220,
            1 => 180,
            2 => 140,
            3 => 110,
            4 => 90,
            5 => 75,
            6 => 60,
            7 => 50,
            8 => 40,
            _ => 30,
        };
        // A falling score means danger: think longer. A rising score is
        // less urgent.
        match progress.score_change {
            ..=-60 => percent * 8 / 5,
            -59..=-30 => percent * 6 / 5,
            60.. => percent * 6 / 5,
            _ => percent,
        }
    };
    let soft = (plan.soft * percent / 100).min(plan.hard).max(SHORTEST);
    Budget {
        soft,
        // An iteration that was already started may finish a bit later.
        hard: (soft * 4).min(plan.hard),
    }
}

/// Time to search if exactly `time` per move is allowed.
pub fn fixed_move_time(time: Duration) -> Duration {
    time.saturating_sub(MOVE_TIME_OVERHEAD).max(SHORTEST)
}

/// Thinking time per side in minutes, checked against the allowed range.
pub fn game_time(minutes: u64) -> Result<Duration, String> {
    if (MIN_MINUTES..=MAX_MINUTES).contains(&minutes) {
        Ok(Duration::from_secs(minutes * 60))
    } else {
        Err(format!(
            "minutes must be between {MIN_MINUTES} and {MAX_MINUTES}"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_long_game_never_runs_out_of_time() {
        for minutes in [1, 5, 60, 180] {
            // Worst case: 150 moves that all use up the hard limit.
            let mut clock = game_time(minutes).unwrap();
            for _ in 0..150 {
                let budget = plan_move(clock, Duration::ZERO, None);
                assert!(budget.soft <= budget.hard && budget.hard < clock);
                clock -= budget.hard;
            }
            // Normal case: 300 moves that end at the soft limit.
            let mut clock = game_time(minutes).unwrap();
            for _ in 0..300 {
                clock -= plan_move(clock, Duration::ZERO, None).soft;
            }
            assert!(clock > Duration::from_millis(200));
        }
    }

    #[test]
    fn longer_games_get_more_time_per_move() {
        let soft = |minutes| plan_move(game_time(minutes).unwrap(), Duration::ZERO, None).soft;
        assert!(soft(180) > soft(10) && soft(10) > soft(1));
    }

    #[test]
    fn increment_never_exceeds_the_clock() {
        let clock = Duration::from_millis(200);
        let budget = plan_move(clock, Duration::from_secs(60), None);
        assert!(budget.hard < clock);
    }

    #[test]
    fn empty_clock_still_allows_a_tiny_search() {
        let budget = plan_move(Duration::ZERO, Duration::ZERO, Some(0));
        assert_eq!(budget.hard, SHORTEST);
    }

    #[test]
    fn clear_moves_are_fast_and_difficult_ones_slow() {
        let plan = plan_move(Duration::from_secs(600), Duration::ZERO, None);
        let soft = |stable, score_change, clear| {
            let progress = Progress {
                stable,
                score_change,
                clear,
            };
            let budget = adapt(plan, progress);
            assert!(budget.soft <= budget.hard && budget.hard <= plan.hard);
            budget.soft
        };
        assert!(soft(5, 0, true) < Duration::from_secs(1));
        assert!(soft(5, 0, false) < soft(2, 0, false));
        assert!(soft(2, 0, false) < soft(0, 0, false));
        assert!(soft(0, 0, false) < soft(0, -100, false));
    }

    #[test]
    fn increment_games_keep_a_reserve() {
        // 5+3 and 1+1, every move at the hard limit: the clock never drops
        // below the reserve part that is never planned.
        for (seconds, increment) in [(300, 3000), (60, 1000)] {
            let increment = Duration::from_millis(increment);
            let mut clock = Duration::from_secs(seconds);
            for _ in 0..200 {
                let budget = plan_move(clock, increment, None);
                assert!(budget.soft <= budget.hard && budget.hard < clock);
                clock = clock - budget.hard + increment;
                assert!(clock > increment);
            }
        }
    }

    #[test]
    fn uses_more_time_than_version_one_with_an_increment() {
        let (clock, increment) = (Duration::from_secs(300), Duration::from_secs(3));
        let new = plan_move(clock, increment, None);
        let old = plan_level_move(clock, increment, None);
        assert!(new.soft > old.soft * 3 / 2);
        // But at most a fifth of the clock on one move.
        assert!(new.hard <= clock / 5);
    }

    #[test]
    fn levels_keep_the_planning_of_version_one() {
        let budget = plan_level_move(Duration::from_millis(40_050), Duration::ZERO, None);
        assert_eq!(budget.soft, Duration::from_millis(600));
        assert_eq!(budget.hard, Duration::from_millis(3000));
    }

    #[test]
    fn minutes_are_limited() {
        assert!(game_time(0).is_err() && game_time(181).is_err());
        assert!(game_time(1).is_ok() && game_time(180).is_ok());
    }
}

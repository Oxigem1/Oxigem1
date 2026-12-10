//! SPRT (sequential probability ratio test): the current version plays
//! against an earlier one until it is clear which of two ideas is true:
//! "the current version is elo0 better" or "it is elo1 better".
//!
//! Games come in pairs: both play the same book opening, once with each color.
//! After every pair the test computes the log-likelihood ratio (LLR) of the two
//! ideas. It stops when the LLR leaves the range given by the error rates
//! alpha and beta, or when the game limit is reached.

use crate::arena::{MatchSettings, Outcome, Usage, find_opponent, options_text, play_game};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

pub struct SprtSettings {
    /// A release, a git commit (e.g. HEAD) or the path of a UCI program.
    pub opponent: String,
    /// Thinking time per move, the same for both.
    pub ms: u64,
    /// Plays with a clock instead: seconds per side, and the increment per
    /// move in milliseconds.
    pub clock: Option<u64>,
    pub increment_ms: u64,
    /// No decision before this many games.
    pub min_games: u32,
    /// Elo difference of the two ideas, in logistic Elo.
    pub elo0: f64,
    pub elo1: f64,
    /// Chance to accept elo1 although elo0 is true, and the other way round.
    pub alpha: f64,
    pub beta: f64,
    pub max_games: u32,
    /// Games played at the same time.
    pub concurrency: usize,
    /// Book moves at the start of each game.
    pub opening_plies: u32,
    /// Search threads of the current version and of the opponent.
    pub threads: usize,
    pub opponent_threads: usize,
    /// More UCI options of the current version and of the opponent, e.g.
    /// UseNNUE and EvalFile for a network test against "self".
    pub options: Vec<(String, String)>,
    pub opponent_options: Vec<(String, String)>,
}

/// Default number of games at the same time: all logical cores but two, so
/// that the system stays responsive and timing stays reliable.
pub fn default_concurrency() -> usize {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    cores.saturating_sub(2).max(1)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    /// The LLR reached the upper bound: elo1 is accepted.
    Better,
    /// The LLR reached the lower bound: elo0 is accepted.
    Worse,
    /// The game limit came first.
    Undecided,
}

/// Results of the game pairs: `pairs[k]` counts the pairs in which the
/// current version scored k half points (0 to 4) out of the two games.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Pentanomial {
    pub pairs: [u32; 5],
}

impl Pentanomial {
    fn count(&self) -> u32 {
        self.pairs.iter().sum()
    }

    /// Mean score per game (0 to 1) and the variance of the pair scores.
    fn mean_and_variance(&self) -> (f64, f64) {
        let n = f64::from(self.count());
        let score = |k: usize| k as f64 / 4.0;
        let mean = (0..5)
            .map(|k| f64::from(self.pairs[k]) * score(k))
            .sum::<f64>()
            / n;
        let variance = (0..5)
            .map(|k| f64::from(self.pairs[k]) * (score(k) - mean).powi(2))
            .sum::<f64>()
            / n;
        (mean, variance)
    }

    /// Log-likelihood ratio of elo1 against elo0 (normal approximation, as
    /// used by Fishtest and OpenBench).
    pub fn llr(&self, elo0: f64, elo1: f64) -> f64 {
        if self.count() < 2 {
            return 0.0;
        }
        let (mean, variance) = self.mean_and_variance();
        if variance <= 0.0 {
            return 0.0;
        }
        let (s0, s1) = (expected_score(elo0), expected_score(elo1));
        f64::from(self.count()) * (s1 - s0) * (2.0 * mean - s0 - s1) / (2.0 * variance)
    }

    /// Elo difference and its 95 % range.
    pub fn elo(&self) -> (f64, f64, f64) {
        let n = self.count();
        if n == 0 {
            return (0.0, f64::NEG_INFINITY, f64::INFINITY);
        }
        let (mean, variance) = self.mean_and_variance();
        let margin = 1.96 * (variance / f64::from(n)).sqrt();
        (
            score_to_elo(mean),
            score_to_elo(mean - margin),
            score_to_elo(mean + margin),
        )
    }
}

/// Expected score of a player that is `elo` stronger.
fn expected_score(elo: f64) -> f64 {
    1.0 / (1.0 + 10f64.powf(-elo / 400.0))
}

fn score_to_elo(score: f64) -> f64 {
    let s = score.clamp(0.001, 0.999);
    -400.0 * (1.0 / s - 1.0).log10()
}

/// Bounds of the LLR: below the first elo0 is accepted, above the second elo1.
pub fn bounds(alpha: f64, beta: f64) -> (f64, f64) {
    ((beta / (1.0 - alpha)).ln(), ((1.0 - beta) / alpha).ln())
}

#[derive(Default)]
struct State {
    pentanomial: Pentanomial,
    wins: u32,
    draws: u32,
    losses: u32,
    verdict: Option<Verdict>,
    error: Option<String>,
    new_time_losses: u32,
    old_time_losses: u32,
    new: Usage,
    old: Usage,
}

pub fn run_sprt(s: &SprtSettings) -> Result<Verdict, String> {
    let opponent = find_opponent(&s.opponent)?;
    let settings = MatchSettings {
        opponent: s.opponent.clone(),
        games: s.max_games,
        new_ms: s.ms,
        opponent_ms: s.ms,
        clock: s.clock,
        increment_ms: s.increment_ms,
        opening_plies: s.opening_plies,
        book_openings: true,
        no_book: true,
        new_elo: None,
        opponent_elo: None,
        new_threads: s.threads,
        opponent_threads: s.opponent_threads,
        concurrency: s.concurrency,
        new_options: s.options.clone(),
        opponent_options: s.opponent_options.clone(),
    };
    let (lower, upper) = bounds(s.alpha, s.beta);
    let time = match s.clock {
        Some(seconds) => format!("{seconds} s + {} ms per move", s.increment_ms),
        None => format!("{} ms per move", s.ms),
    };
    println!(
        "SPRT: current version against {} at {time}, elo0 {} elo1 {}, \
         alpha {} beta {}, at most {} games, {} at the same time",
        s.opponent, s.elo0, s.elo1, s.alpha, s.beta, s.max_games, s.concurrency
    );
    if s.threads > 1 || s.opponent_threads > 1 {
        println!(
            "Threads: current version {}, opponent {}",
            s.threads, s.opponent_threads
        );
    }
    if !s.options.is_empty() || !s.opponent_options.is_empty() {
        println!(
            "Options: current version [{}], opponent [{}]",
            options_text(&s.options),
            options_text(&s.opponent_options)
        );
    }
    println!("LLR bounds: {lower:.2} (worse) and {upper:.2} (better)");

    let state = Mutex::new(State::default());
    let next_pair = AtomicU32::new(0);
    let stop = AtomicBool::new(false);
    let pairs_wanted = s.max_games.div_ceil(2);

    std::thread::scope(|scope| {
        for _ in 0..s.concurrency.max(1) {
            scope.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    let pair = next_pair.fetch_add(1, Ordering::Relaxed);
                    if pair >= pairs_wanted {
                        break;
                    }
                    let mut points = 0;
                    let mut games = Vec::new();
                    let mut results = Vec::new();
                    for index in [2 * pair, 2 * pair + 1] {
                        match play_game(index, &settings, &opponent) {
                            Ok(result) => {
                                points += (result.outcome.points() * 2.0) as usize;
                                games.push(result.outcome);
                                results.push(result);
                            }
                            Err(e) => {
                                let mut st = state.lock().unwrap();
                                st.error = Some(format!("game {}: {e}", index + 1));
                                stop.store(true, Ordering::Relaxed);
                                return;
                            }
                        }
                    }
                    let mut st = state.lock().unwrap();
                    // Pairs still running at the decision do not count, so
                    // that the shown numbers are the ones that decided.
                    if st.verdict.is_some() {
                        return;
                    }
                    st.pentanomial.pairs[points] += 1;
                    for result in &results {
                        st.new.add(result.new);
                        st.old.add(result.old);
                        match result.time_loss {
                            Some(Outcome::Loss) => st.new_time_losses += 1,
                            Some(_) => st.old_time_losses += 1,
                            None => {}
                        }
                    }
                    for outcome in games {
                        match outcome {
                            Outcome::Win => st.wins += 1,
                            Outcome::Draw => st.draws += 1,
                            Outcome::Loss => st.losses += 1,
                        }
                    }
                    let llr = st.pentanomial.llr(s.elo0, s.elo1);
                    let (elo, low, high) = st.pentanomial.elo();
                    println!(
                        "Games {:5}: +{} ={} -{}  Elo {elo:+.1} ({low:+.1} to {high:+.1})  LLR {llr:+.2}",
                        st.wins + st.draws + st.losses,
                        st.wins,
                        st.draws,
                        st.losses
                    );
                    let played = st.wins + st.draws + st.losses;
                    if st.verdict.is_none() && played >= s.min_games {
                        if llr >= upper {
                            st.verdict = Some(Verdict::Better);
                        } else if llr <= lower {
                            st.verdict = Some(Verdict::Worse);
                        }
                    }
                    if st.verdict.is_some() {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
            });
        }
    });

    let st = state.into_inner().unwrap();
    if let Some(error) = st.error {
        return Err(error);
    }
    let verdict = st.verdict.unwrap_or(Verdict::Undecided);
    let (elo, low, high) = st.pentanomial.elo();
    let p = st.pentanomial.pairs;
    println!(
        "\nResult: {}",
        match verdict {
            Verdict::Better => format!("better (H1 accepted: at least about {} Elo)", s.elo1),
            Verdict::Worse => format!("worse (H0 accepted: not {} Elo better)", s.elo1),
            Verdict::Undecided => "undecided, game limit reached".into(),
        }
    );
    println!(
        "Games: {} (+{} ={} -{}), pairs {}-{}-{}-{}-{} (0 to 2 points)",
        st.wins + st.draws + st.losses,
        st.wins,
        st.draws,
        st.losses,
        p[0],
        p[1],
        p[2],
        p[3],
        p[4]
    );
    println!("Elo difference: {elo:+.1} (95 % range {low:+.1} to {high:+.1})");
    if s.clock.is_some() {
        println!(
            "Lost on time: current {}, {} {}",
            st.new_time_losses, s.opponent, st.old_time_losses
        );
        println!("Time current: {}", st.new.clock_text());
        println!("Time {}: {}", s.opponent, st.old.clock_text());
    }
    println!(
        "LLR: {:+.2} (bounds {lower:.2} and {upper:.2})",
        st.pentanomial.llr(s.elo0, s.elo1)
    );
    Ok(verdict)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounds_for_five_percent_errors() {
        let (lower, upper) = bounds(0.05, 0.05);
        assert!((lower + 2.944).abs() < 0.01 && (upper - 2.944).abs() < 0.01);
    }

    #[test]
    fn llr_follows_the_results() {
        let even = Pentanomial {
            pairs: [10, 100, 200, 100, 10],
        };
        let strong = Pentanomial {
            pairs: [5, 60, 200, 140, 20],
        };
        let weak = Pentanomial {
            pairs: [20, 140, 200, 60, 5],
        };
        // Equal results speak for elo0 = 0, against elo1 = 10.
        assert!(even.llr(0.0, 10.0) < 0.0);
        assert!(strong.llr(0.0, 10.0) > 2.95);
        assert!(weak.llr(0.0, 10.0) < -2.95);
        assert!(even.elo().0.abs() < 0.01);
        let (elo, low, high) = strong.elo();
        assert!(low < elo && elo < high && elo > 30.0, "{elo}");
    }

    #[test]
    fn book_openings_differ_and_are_legal() {
        use crate::arena::book_opening;
        let lines: std::collections::HashSet<Vec<String>> =
            (1..=50).map(|seed| book_opening(seed, 8).1).collect();
        assert!(lines.len() >= 48, "{}", lines.len());
        assert!(lines.iter().all(|l| l.len() >= 2));
    }
}

//! Alpha-beta search with iterative deepening, move ordering and quiescence.

use crate::eval;
use crate::level_eval;
use crate::game::{Game, insufficient_material};
use crate::movegen::{legal_moves, pseudo_legal_moves};
use crate::nnue::{Accumulator, Network};
use crate::position::Position;
use crate::see::see_ge;
use crate::syzygy::Tablebases;
use crate::table::{Bound, DEFAULT_MEGABYTES, Table};
use crate::time::{Budget, Progress, adapt};
use crate::types::*;
use std::sync::{Arc, LazyLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Score for giving mate. Quicker mates score higher.
pub const MATE: i32 = 100_000;
/// Scores at least this far from 0 mean a mate was found (shown as mate in N).
/// Pruning uses the lower DECISIVE, which also covers table wins.
pub const MATE_THRESHOLD: i32 = MATE - 1000;
const INFINITY: i32 = 200_000;
const MAX_DEPTH: u32 = 64;
pub const MAX_PLY: usize = 128;
/// Score of a win the endgame tables prove, minus the ply where it is found.
/// Below every mate, so that a real mate is always preferred.
pub const TB_WIN: i32 = MATE - 2000;
/// Scores beyond this are proven results (mate or table win), not estimates.
/// Without tables no score lies between this and the mates.
pub const DECISIVE: i32 = TB_WIN - MAX_PLY as i32;
/// The clock is only read every this many nodes, because reading it is slow.
const CHECK_INTERVAL: u64 = 1024;
/// A move is clear if all others are worse by at least this much.
const CLEAR_MARGIN: i32 = 60;
/// A score change that makes a move doubtful.
const SCORE_JUMP: i32 = 40;
/// Table entries are not used from this many half moves without capture or
/// pawn move on: so close to the fifty-move rule, the same position can be
/// worth less than when it was stored.
const FIFTY_MOVE_TABLE_LIMIT: u32 = 80;
/// Network evaluations are kept within this, far from the mate scores.
const NNUE_LIMIT: i32 = 30_000;
/// Sort key base of captures that lose material: below all quiet moves,
/// whose history is at least -MAX_HISTORY.
const BAD_CAPTURE: i32 = -100_000;
/// Reverse futility pruning: up to this depth, margin per depth step.
const RFP_MAX_DEPTH: u32 = 7;
const RFP_MARGIN: i32 = 80;
/// Futility pruning: up to this depth, base plus margin per depth step.
const FUTILITY_MAX_DEPTH: u32 = 4;
const FUTILITY_BASE: i32 = 100;
const FUTILITY_MARGIN: i32 = 90;
/// Late move pruning up to this depth.
const LMP_MAX_DEPTH: u32 = 3;
/// Late move reductions: from this move number on, base + ln(depth) *
/// ln(move number) / divisor.
const LMR_FIRST_MOVE: usize = 3;
const LMR_BASE: f64 = 0.75;
const LMR_DIVISOR: f64 = 2.25;
/// Aspiration windows from this depth on: first +-ASPIRATION_WINDOW around
/// the previous score, doubled on every miss, full window beyond the limit.
const ASPIRATION_DEPTH: u32 = 5;
const ASPIRATION_WINDOW: i32 = 25;
const ASPIRATION_LIMIT: i32 = 800;

/// When to stop searching. Whatever happens first ends the search, but the
/// first iteration always completes so that there is a move to play.
#[derive(Clone, Default)]
pub struct Limits {
    pub depth: Option<u32>,
    pub time: Option<Duration>,
    /// Planned time for an average move. Clear moves take less, difficult ones
    /// more, but never more than `time`.
    pub soft_time: Option<Duration>,
    pub nodes: Option<u64>,
    /// Lets another thread stop the search (needed for UCI and the app).
    pub stop: Option<Arc<AtomicBool>>,
    /// Varies the choice between equally good moves. 0 is deterministic.
    pub seed: u64,
    /// Search threads (Lazy SMP); 0 counts as 1. With a node limit the
    /// search always uses one thread, so that the levels stay reproducible.
    pub threads: usize,
    /// Set while the engine thinks in the opponent's time (UCI "go ponder").
    pub ponder: Option<Arc<Ponder>>,
    /// The strength levels use the frozen evaluation of version 1.1.2.
    pub level_eval: bool,
    /// Contempt in centipawns: a draw counts this much as a loss for the side
    /// to move at the root, so the engine avoids draws unless it stands
    /// worse than that. 0 = a draw is worth exactly 0 (the default).
    pub contempt: i32,
    /// The neural network evaluation (UCI UseNNUE with EvalFile). Ignored
    /// when `level_eval` is set: the levels always keep their evaluation.
    pub nnue: Option<Arc<Network>>,
    /// Syzygy endgame tables (UCI SyzygyPath). Ignored when `level_eval` is
    /// set: the levels never use them.
    pub syzygy: Option<Syzygy>,
}

/// The endgame tables and how the search uses them.
#[derive(Clone)]
pub struct Syzygy {
    pub tables: Arc<Tablebases>,
    /// In the tree only from this remaining depth on (UCI SyzygyProbeDepth).
    pub probe_depth: u32,
    /// A win the fifty-move rule spoils counts as a draw (UCI Syzygy50MoveRule).
    pub rule50: bool,
    /// At most this many pieces are looked up (UCI SyzygyProbeLimit).
    pub probe_limit: u32,
}

impl Syzygy {
    pub const DEFAULT_PROBE_DEPTH: u32 = 1;
    pub const MAX_PROBE_DEPTH: u32 = 100;
    pub const DEFAULT_PROBE_LIMIT: u32 = 7;

    /// Most pieces that are looked up: the probe limit or the largest table.
    pub fn cardinality(&self) -> u32 {
        self.probe_limit.min(self.tables.largest())
    }
}

/// Pondering: the engine searches the position after the expected opponent
/// move while the opponent still thinks. Until the opponent plays that move
/// ("ponderhit") there is no time limit. From then on the normal limits
/// count, measured from the ponderhit, so the clock rules stay the same.
pub struct Ponder {
    started: Instant,
    /// Microseconds from `started` to the ponderhit; NOT_HIT while pondering.
    hit: AtomicU64,
}

const NOT_HIT: u64 = u64::MAX;

impl Default for Ponder {
    fn default() -> Ponder {
        Ponder::new()
    }
}

impl Ponder {
    pub fn new() -> Ponder {
        Ponder {
            started: Instant::now(),
            hit: AtomicU64::new(NOT_HIT),
        }
    }

    /// The opponent played the expected move. Only the first call counts.
    pub fn hit(&self) {
        let now = (self.started.elapsed().as_micros() as u64).min(NOT_HIT - 1);
        let _ = self
            .hit
            .compare_exchange(NOT_HIT, now, Ordering::Relaxed, Ordering::Relaxed);
    }

    pub fn is_pondering(&self) -> bool {
        self.hit.load(Ordering::Relaxed) == NOT_HIT
    }

    /// Time since the ponderhit; None while still pondering.
    fn since_hit(&self) -> Option<Duration> {
        let hit = self.hit.load(Ordering::Relaxed);
        (hit != NOT_HIT).then(|| self.started.elapsed().saturating_sub(Duration::from_micros(hit)))
    }
}

#[derive(Clone, Debug)]
pub struct SearchResult {
    /// None only if there is no legal move.
    pub best_move: Option<Move>,
    /// Centipawns from the point of view of the side to move.
    pub score: i32,
    /// Depth of the last iteration that produced a result.
    pub depth: u32,
    pub nodes: u64,
    /// Expected line of play, starting with `best_move`.
    pub line: Vec<Move>,
    /// Positions looked up in the endgame tables (all threads).
    pub tb_hits: u64,
}

pub fn search(game: &Game, limits: &Limits) -> SearchResult {
    let table = Table::new(DEFAULT_MEGABYTES);
    search_with(game, limits, &table, &mut |_| {})
}

/// Like `search`, but keeps what it learns in `table` for the next move and
/// reports the result of every iteration of the main thread.
///
/// With several threads (Lazy SMP) helper threads search the same position
/// at the same time and share the table, so that the main thread finds more
/// results there. Every other helper searches one depth further, so that the
/// threads do not all do the same work. The main thread alone decides the
/// move and the time; when it is done, the helpers stop.
pub fn search_with(
    game: &Game,
    limits: &Limits,
    table: &Table,
    report: &mut dyn FnMut(&SearchResult),
) -> SearchResult {
    table.start_search();
    let threads = if limits.nodes.is_some() {
        1
    } else {
        limits.threads.max(1)
    };
    if threads == 1 {
        return Searcher::new(game, limits, table).run(report);
    }
    let helper_stop = Arc::new(AtomicBool::new(false));
    let helper_limits: Vec<Limits> = (1..threads)
        .map(|id| Limits {
            time: None,
            soft_time: None,
            stop: Some(helper_stop.clone()),
            seed: limits.seed ^ (id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
            threads: 1,
            ..limits.clone()
        })
        .collect();
    std::thread::scope(|scope| {
        let helpers: Vec<_> = helper_limits
            .iter()
            .enumerate()
            .map(|(i, helper)| {
                scope.spawn(move || {
                    let mut searcher = Searcher::new(game, helper, table);
                    searcher.depth_offset = (i as u32 + 1) % 2;
                    let result = searcher.run_mut(&mut |_| {});
                    (result.nodes, result.tb_hits)
                })
            })
            .collect();
        let mut result = Searcher::new(game, limits, table).run(report);
        helper_stop.store(true, Ordering::Relaxed);
        for helper in helpers {
            let (nodes, tb_hits) = helper.join().unwrap_or((0, 0));
            result.nodes += nodes;
            result.tb_hits += tb_hits;
        }
        result
    })
}

/// Searches like `search_with` and then scores every root move. Scores of
/// moves more than `margin` worse than the best are only upper bounds, which
/// is enough to know that they are bad. Used by the strength levels.
pub fn score_root_moves(
    game: &Game,
    limits: &Limits,
    table: &Table,
    margin: i32,
) -> (SearchResult, Vec<(Move, i32)>) {
    table.start_search();
    let mut searcher = Searcher::new(game, limits, table);
    let result = searcher.run_mut(&mut |_| {});
    let Some(best_move) = result.best_move else {
        return (result, Vec::new());
    };
    // The node limit is for the search only: every move must get its score.
    // Time and the stop flag still count.
    let main_nodes = searcher.nodes;
    searcher.nodes = 0;
    searcher.node_limit = None;
    searcher.stopped = searcher.should_stop();
    let mut scores = vec![(best_move, result.score)];
    let depth = result.depth.max(1);
    let (low, high) = (result.score.saturating_sub(margin), result.score + 1);
    let root = searcher.root;
    for mv in searcher.root_moves.clone() {
        if mv == best_move {
            continue;
        }
        let Some(next) = root.make_move(mv) else {
            continue;
        };
        searcher.path.push(root.hash());
        let score = -searcher.alpha_beta(&next, depth - 1, 1, -high, -low, true);
        searcher.path.pop();
        if searcher.stopped {
            break;
        }
        scores.push((mv, score.min(result.score)));
    }
    let nodes = main_nodes + searcher.nodes;
    (SearchResult { nodes, ..result }, scores)
}

struct Searcher<'a> {
    limits: &'a Limits,
    table: &'a Table,
    start: Instant,
    root: Position,
    root_moves: Vec<Move>,
    /// Hashes of the positions before the current one: the game, then the
    /// searched line.
    path: Vec<u64>,
    nodes: u64,
    /// Usually `limits.nodes`.
    node_limit: Option<u64>,
    iteration: u32,
    stopped: bool,
    /// Time at which the current iteration is interrupted.
    deadline: Option<Duration>,
    previous_score: i32,
    /// `lines[ply]` is the best line found from that ply on.
    lines: Vec<Vec<Move>>,
    /// Best line of the previous iteration, searched first.
    previous_line: Vec<Move>,
    /// Quiet moves that recently caused a cutoff at the same ply.
    killers: [[Option<Move>; 2]; MAX_PLY],
    /// How often a quiet move caused a cutoff: [color][from][to].
    history: Box<[[[i32; 64]; 64]; 2]>,
    /// Reverse futility and futility pruning. Off only in the test that
    /// compares the search with plain minimax.
    forward_pruning: bool,
    /// Helper threads of Lazy SMP search this much deeper in every iteration.
    depth_offset: u32,
    /// The evaluation: the current one, or the frozen one of the levels.
    evaluate: fn(&Position) -> i32,
    /// With a network: its accumulators along the searched line. Then the
    /// network evaluates instead of `evaluate`.
    nnue: Option<NnueStack<'a>>,
    /// Endgame tables, if set and not a level.
    syzygy: Option<&'a Syzygy>,
    /// Positions with at most this many pieces are looked up in the tree;
    /// 0 = never (no tables, or the root result is already known).
    tb_cardinality: u32,
    tb_hits: u64,
    /// The table result of the root, shown instead of the search score.
    root_tb_score: Option<i32>,
}

/// The network's first layer for every ply of the searched line. A ply's
/// accumulator is computed only when its position is evaluated ("lazy"),
/// from the nearest computed ply before it, by the pieces that differ. The
/// root's accumulator is computed from scratch at the start. Every search
/// thread has its own stack.
struct NnueStack<'a> {
    net: &'a Network,
    positions: Vec<Position>,
    accumulators: Vec<Accumulator>,
    /// The accumulator of this ply belongs to its current position.
    ready: Vec<bool>,
}

impl<'a> NnueStack<'a> {
    fn new(net: &'a Network, root: &Position) -> NnueStack<'a> {
        let mut ready = vec![false; MAX_PLY + 1];
        ready[0] = true;
        NnueStack {
            net,
            positions: vec![*root; MAX_PLY + 1],
            accumulators: vec![net.refresh(root); MAX_PLY + 1],
            ready,
        }
    }

    /// The search reached `pos` at `ply` (the root stays as it is).
    fn enter(&mut self, pos: &Position, ply: usize) {
        if ply > 0 {
            self.positions[ply] = *pos;
            self.ready[ply] = false;
        }
    }

    fn evaluate(&mut self, ply: usize) -> i32 {
        let mut from = ply;
        while !self.ready[from] {
            from -= 1; // ply 0 is always ready
        }
        for p in from + 1..=ply {
            let (done, rest) = self.accumulators.split_at_mut(p);
            let acc = &mut rest[0];
            acc.copy_from(&done[p - 1]);
            acc.update(self.net, &self.positions[p - 1], &self.positions[p]);
            self.ready[p] = true;
        }
        let pos = &self.positions[ply];
        // In the tests: the updated accumulator is exactly the full one.
        debug_assert_eq!(self.accumulators[ply], self.net.refresh(pos));
        let cp = self
            .net
            .evaluate_with(&self.accumulators[ply], pos.side, pos.all().count_ones());
        cp.clamp(-NNUE_LIMIT, NNUE_LIMIT)
    }
}

impl<'a> Searcher<'a> {
    fn new(game: &Game, limits: &'a Limits, table: &'a Table) -> Searcher<'a> {
        let mut root_moves = legal_moves(game.position());
        shuffle(&mut root_moves, limits.seed);
        let syzygy = limits.syzygy.as_ref().filter(|_| !limits.level_eval);
        let mut tb_cardinality = syzygy.map_or(0, Syzygy::cardinality);
        let mut root_tb_score = None;
        if let Some(tb) = syzygy {
            if let Some((moves, score)) = rank_root_dtz(game, &root_moves, tb) {
                // DTZ keeps only moves that win in time (or hold the draw):
                // the search just picks among them, no probing in the tree.
                root_moves = moves;
                root_tb_score = Some(score);
                tb_cardinality = 0;
            } else if let Some((moves, score, winning)) =
                rank_root_moves(game.position(), &root_moves, tb)
            {
                // Only WDL: probing in the tree helps to find the way to win.
                root_moves = moves;
                root_tb_score = Some(score);
                if !winning {
                    tb_cardinality = 0;
                }
            }
        }
        // The last history entry is the current position itself.
        let earlier = &game.history()[..game.history().len() - 1];
        let path = earlier.iter().map(Position::hash).collect();
        Searcher {
            limits,
            table,
            start: Instant::now(),
            root: *game.position(),
            root_moves,
            path,
            nodes: 0,
            node_limit: limits.nodes,
            iteration: 0,
            stopped: false,
            deadline: limits.time,
            previous_score: 0,
            lines: vec![Vec::new(); MAX_PLY + 1],
            previous_line: Vec::new(),
            killers: [[None; 2]; MAX_PLY],
            history: Box::new([[[0; 64]; 64]; 2]),
            forward_pruning: true,
            depth_offset: 0,
            nnue: limits
                .nnue
                .as_deref()
                .filter(|_| !limits.level_eval)
                .map(|net| NnueStack::new(net, game.position())),
            evaluate: if limits.level_eval {
                level_eval::evaluate
            } else {
                eval::evaluate
            },
            syzygy,
            tb_cardinality,
            tb_hits: 0,
            root_tb_score,
        }
    }

    /// Iterative deepening: search depth 1, 2, 3, ... until a limit is hit.
    fn run(mut self, report: &mut dyn FnMut(&SearchResult)) -> SearchResult {
        self.run_mut(report)
    }

    fn run_mut(&mut self, report: &mut dyn FnMut(&SearchResult)) -> SearchResult {
        let mut result = SearchResult {
            best_move: None,
            score: 0,
            depth: 0,
            nodes: 0,
            line: Vec::new(),
            tb_hits: 0,
        };
        if self.root_moves.is_empty() {
            if self.root.in_check(self.root.side) {
                result.score = -MATE;
            }
            return result;
        }

        let max_depth = self.limits.depth.unwrap_or(MAX_DEPTH).clamp(1, MAX_DEPTH);
        let mut stable = 0;
        for depth in 1..=max_depth {
            self.iteration = depth;
            let previous_move = result.best_move;
            let score = self.aspiration((depth + self.depth_offset).min(MAX_DEPTH));
            // An interrupted iteration is usable once its first move, the
            // previous best move, has been searched completely.
            if !self.lines[0].is_empty() {
                result.line = self.lines[0].clone();
                result.best_move = result.line.first().copied();
                result.score = self.shown_score(score);
                result.depth = depth;
                result.nodes = self.nodes;
                result.tb_hits = self.tb_hits;
                self.previous_line = result.line.clone();
                report(&result);
            }
            // Searching deeper cannot improve on a mate within this depth.
            let mate_found = MATE - score.abs() <= depth as i32;
            if self.stopped || mate_found || self.should_stop() {
                break;
            }
            stable = if result.best_move == previous_move {
                stable + 1
            } else {
                0
            };
            if self.enough_time_used(depth, stable, score) {
                break;
            }
            self.previous_score = score;
        }
        result.nodes = self.nodes;
        result.tb_hits = self.tb_hits;
        result
    }

    /// With the root in the endgame tables the table result is shown,
    /// unless the search found a mate.
    fn shown_score(&self, score: i32) -> i32 {
        match self.root_tb_score {
            Some(tb) if score.abs() < MATE - MAX_PLY as i32 => tb,
            _ => score,
        }
    }

    /// Searches the root in a narrow window around the previous score, which
    /// is faster. If the score falls outside, the window grows and the
    /// search is repeated.
    fn aspiration(&mut self, depth: u32) -> i32 {
        let center = self.previous_score;
        if depth < ASPIRATION_DEPTH || center.abs() >= DECISIVE {
            self.lines[0].clear();
            return self.search_root(depth, -INFINITY, INFINITY);
        }
        let mut delta = ASPIRATION_WINDOW;
        let (mut alpha, mut beta) = (center - delta, center + delta);
        loop {
            self.lines[0].clear();
            let score = self.search_root(depth, alpha, beta);
            if self.stopped {
                return score;
            }
            delta *= 2;
            if score <= alpha {
                alpha = (score - delta).max(-INFINITY);
            } else if score >= beta {
                beta = (score + delta).min(INFINITY);
            } else {
                return score;
            }
            if delta > ASPIRATION_LIMIT {
                (alpha, beta) = (-INFINITY, INFINITY);
            }
        }
    }

    /// Searches all root moves within alpha..beta. Outside of it the score
    /// is only a bound, and the best line is set only for moves above alpha.
    fn search_root(&mut self, depth: u32, mut alpha: i32, beta: i32) -> i32 {
        let root = self.root;
        let mut moves = self.root_moves.clone();
        let first = self.previous_line.first().copied();
        self.order_moves(&root, &mut moves, 0, first);
        let mut best = -INFINITY;
        for mv in moves {
            let Some(next) = root.make_move(mv) else {
                continue;
            };
            self.path.push(root.hash());
            // The first move is searched fully. For the others it is enough to
            // prove that they are not better, unless that fails.
            let is_first = best == -INFINITY;
            let mut score = -INFINITY;
            if !is_first {
                score = -self.alpha_beta(&next, depth - 1, 1, -alpha - 1, -alpha, true);
            }
            if is_first || (score > alpha && score < beta) {
                score = -self.alpha_beta(&next, depth - 1, 1, -beta, -alpha, true);
            }
            self.path.pop();
            if self.stopped {
                break;
            }
            let changed = !is_first && score > alpha;
            best = best.max(score);
            if score > alpha {
                alpha = score;
                self.update_line(0, mv);
            }
            // The decision is difficult after all: allow the full time.
            if changed || best < self.previous_score - SCORE_JUMP {
                self.deadline = self.limits.time;
            }
            if score >= beta {
                break;
            }
        }
        best
    }

    /// Looks whether every other move is clearly worse than the best one. A
    /// search of half the depth is enough for that.
    fn is_clear(&mut self, depth: u32, score: i32) -> bool {
        let root = self.root;
        let limit = score - CLEAR_MARGIN;
        for mv in self.root_moves.clone() {
            if self.previous_line.first() == Some(&mv) {
                continue;
            }
            let Some(next) = root.make_move(mv) else {
                continue;
            };
            self.path.push(root.hash());
            let other = -self.alpha_beta(&next, depth / 2, 1, -limit, 1 - limit, true);
            self.path.pop();
            if self.stopped || other >= limit {
                return false;
            }
        }
        true
    }

    /// Best reachable score for the side to move. Scores outside of
    /// alpha..beta are only bounds: the line is not going to be played.
    fn alpha_beta(
        &mut self,
        pos: &Position,
        mut depth: u32,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        allow_null: bool,
    ) -> i32 {
        self.lines[ply].clear();
        if let Some(stack) = self.nnue.as_mut() {
            stack.enter(pos, ply);
        }
        // Only here the exact score matters, elsewhere a comparison is enough.
        let is_main_line = beta - alpha > 1;
        let in_check = pos.in_check(pos.side);
        if in_check {
            depth += 1; // checks are forcing, look one step further
        }
        if depth == 0 || ply >= MAX_PLY - 1 {
            return self.quiescence(pos, ply, alpha, beta);
        }
        if self.count_node() {
            return 0;
        }
        if self.is_draw(pos) {
            return self.draw_score(pos);
        }

        let entry = self.table.get(pos.hash());
        let usable_entry = entry.filter(|e| {
            !is_main_line
                && u32::from(e.depth) >= depth
                && pos.halfmove_clock < FIFTY_MOVE_TABLE_LIMIT
        });
        if let Some(entry) = usable_entry {
            let score = entry.score(ply);
            let usable = match entry.bound {
                Bound::Exact => true,
                Bound::Lower => score >= beta,
                Bound::Upper => score <= alpha,
            };
            if usable {
                return score;
            }
        }

        // Endgame tables: the exact result right after a capture or pawn move.
        let mut tb_floor = -INFINITY;
        let mut tb_cap = INFINITY;
        if let Some((score, bound)) = self.probe_tree(pos, depth, ply) {
            let cutoff = match bound {
                Bound::Exact => true,
                Bound::Lower => score >= beta,
                Bound::Upper => score <= alpha,
            };
            if cutoff {
                self.table.put(pos.hash(), None, score, bound, depth + 6, ply);
                return score;
            }
            if is_main_line {
                if bound == Bound::Lower {
                    tb_floor = score;
                    alpha = alpha.max(score);
                } else {
                    tb_cap = score;
                }
            }
        }

        let static_eval = if in_check { -INFINITY } else { self.eval(pos, ply) };
        let prune = self.forward_pruning && !is_main_line && !in_check;

        // Reverse futility pruning: so far above beta that a few moves more
        // will hardly bring the score below it.
        if prune
            && depth <= RFP_MAX_DEPTH
            && beta.abs() < DECISIVE
            && static_eval - RFP_MARGIN * depth as i32 >= beta
        {
            return static_eval;
        }

        // Null move: if the opponent may move twice and we are still better
        // than beta, a real move will be too. Not valid in pawn endgames, where
        // having to move can be a disadvantage.
        if allow_null
            && !is_main_line
            && !in_check
            && depth >= 3
            && beta.abs() < DECISIVE
            && pos.has_pieces(pos.side)
            && static_eval >= beta
        {
            // The reply after the null move gets less depth: 2 plus a quarter
            // of the depth. It only has to show that we stay above beta, and
            // the reduction makes this check cheap; growing with the depth,
            // it saves the most where the subtrees are largest.
            let reduced = (depth - 1).saturating_sub(2 + depth / 4);
            self.path.push(pos.hash());
            let next = pos.make_null_move();
            let score = -self.alpha_beta(&next, reduced, ply + 1, -beta, 1 - beta, false);
            self.path.pop();
            if self.stopped {
                return 0;
            }
            if score >= beta {
                // Mates found this way are not proven.
                return if score > DECISIVE { beta } else { score };
            }
        }

        let mut moves = pseudo_legal_moves(pos);
        self.order_moves(pos, &mut moves, ply, entry.and_then(|e| e.best_move));
        let old_alpha = alpha;
        let mut best = -INFINITY;
        let mut best_move = None;
        let mut count = 0;
        // Futility pruning: near the end of the search a quiet move can not
        // lift a position that is this far below alpha.
        let futile = prune
            && depth <= FUTILITY_MAX_DEPTH
            && alpha.abs() < DECISIVE
            && static_eval + FUTILITY_BASE + FUTILITY_MARGIN * depth as i32 <= alpha;
        let mut quiets_searched = 0;
        // Quiet moves searched so far, to lower their history at a cutoff.
        let mut quiets = [None; MAX_QUIETS];
        let mut quiet_count = 0;
        for mv in moves {
            let Some(next) = pos.make_move(mv) else {
                continue;
            };
            let quiet = !is_tactical(mv) && !next.in_check(next.side);
            // At least one move is always searched, so that mates are seen.
            if quiet && count > 0 && futile {
                continue;
            }
            // Late move pruning: near the end of the search, after many quiet
            // moves the rest of them are practically never better.
            if quiet && prune && depth <= LMP_MAX_DEPTH && quiets_searched >= lmp_limit(depth) {
                continue;
            }
            quiets_searched += u32::from(quiet);
            self.path.push(pos.hash());
            count += 1;
            let first = count == 1;
            let mut score = -INFINITY;
            if !first {
                // Late moves are rarely good: look at them less deeply first.
                let killer = self.killers[ply].contains(&Some(mv));
                let reduction =
                    if depth < 3 || in_check || is_tactical(mv) || next.in_check(next.side) {
                        0
                    } else {
                        let base = reduction(depth, count);
                        base.saturating_sub(u32::from(is_main_line) + u32::from(killer))
                            .min(depth - 2)
                    };
                score = -self.alpha_beta(
                    &next,
                    depth - 1 - reduction,
                    ply + 1,
                    -alpha - 1,
                    -alpha,
                    true,
                );
                if reduction > 0 && score > alpha && !self.stopped {
                    score = -self.alpha_beta(&next, depth - 1, ply + 1, -alpha - 1, -alpha, true);
                }
            }
            if first || (score > alpha && score < beta) {
                score = -self.alpha_beta(&next, depth - 1, ply + 1, -beta, -alpha, true);
            }
            self.path.pop();
            if self.stopped {
                return 0;
            }
            best = best.max(score);
            if score > alpha {
                alpha = score;
                best_move = Some(mv);
                self.update_line(ply, mv);
            }
            if alpha >= beta {
                if !is_tactical(mv) {
                    self.remember_cutoff(pos.side, mv, ply, depth, &quiets[..quiet_count]);
                }
                break;
            }
            if !is_tactical(mv) && quiet_count < MAX_QUIETS {
                quiets[quiet_count] = Some(mv);
                quiet_count += 1;
            }
        }
        if best == -INFINITY {
            return no_moves_score(in_check, ply);
        }
        let mut bound = if best >= beta {
            Bound::Lower
        } else if best > old_alpha {
            Bound::Exact
        } else {
            Bound::Upper
        };
        // The table result limits what the moves found.
        if best < tb_floor {
            best = tb_floor;
            bound = Bound::Lower;
        }
        if best > tb_cap {
            best = tb_cap;
            bound = Bound::Upper;
        }
        self.table
            .put(pos.hash(), best_move, best, bound, depth, ply);
        best
    }

    /// Plays out captures and promotions until the position is quiet, so that
    /// the evaluation never happens in the middle of an exchange.
    fn quiescence(&mut self, pos: &Position, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        self.lines[ply].clear();
        if let Some(stack) = self.nnue.as_mut() {
            stack.enter(pos, ply);
        }
        if self.count_node() {
            return 0;
        }
        if self.is_draw(pos) {
            return self.draw_score(pos);
        }
        if ply >= MAX_PLY - 1 {
            return self.eval(pos, ply);
        }

        // In check every move must be tried; otherwise not capturing is fine.
        let in_check = pos.in_check(pos.side);
        let mut best = -INFINITY;
        if !in_check {
            best = self.eval(pos, ply);
            if best >= beta {
                return best;
            }
            alpha = alpha.max(best);
        }

        let mut moves = pseudo_legal_moves(pos);
        if !in_check {
            // Captures that lose material in the exchange are not worth it.
            moves.retain(|&mv| is_tactical(mv) && see_ge(pos, mv, 0));
        }
        self.order_moves(pos, &mut moves, ply, None);
        for mv in moves {
            let Some(next) = pos.make_move(mv) else {
                continue;
            };
            self.path.push(pos.hash());
            let score = -self.quiescence(&next, ply + 1, -beta, -alpha);
            self.path.pop();
            if self.stopped {
                return 0;
            }
            best = best.max(score);
            if score > alpha {
                alpha = score;
                self.update_line(ply, mv);
            }
            if alpha >= beta {
                break;
            }
        }
        if best == -INFINITY {
            return no_moves_score(in_check, ply);
        }
        best
    }

    /// Good moves first: the sooner a strong move is found, the more of the
    /// others alpha-beta can skip.
    fn order_moves(&self, pos: &Position, moves: &mut [Move], ply: usize, first: Option<Move>) {
        moves.sort_by_cached_key(|mv| {
            let score = if first == Some(*mv) {
                4_000_000
            } else if is_tactical(*mv) {
                // Captures that lose material come after the quiet moves.
                let base = if see_ge(pos, *mv, 0) {
                    3_000_000
                } else {
                    BAD_CAPTURE
                };
                base + tactical_score(pos, *mv)
            } else if let Some(slot) = self.killers[ply].iter().position(|k| *k == Some(*mv)) {
                2_000_000 - slot as i32
            } else {
                self.history[pos.side as usize][mv.from as usize][mv.to as usize]
            };
            -score
        });
    }

    /// A quiet move caused a cutoff: it becomes a killer and its history
    /// rises; the quiet moves tried before it (`failed`) lose history.
    fn remember_cutoff(&mut self, side: Color, mv: Move, ply: usize, depth: u32, failed: &[Option<Move>]) {
        if self.killers[ply][0] != Some(mv) {
            self.killers[ply][1] = self.killers[ply][0];
            self.killers[ply][0] = Some(mv);
        }
        let bonus = ((depth * depth) as i32).min(MAX_HISTORY_BONUS);
        let history = &mut self.history[side as usize];
        update_history(&mut history[mv.from as usize][mv.to as usize], bonus);
        for other in failed.iter().flatten() {
            update_history(&mut history[other.from as usize][other.to as usize], -bonus);
        }
    }

    /// The best line at `ply` is `mv` followed by the best line after it.
    fn update_line(&mut self, ply: usize, mv: Move) {
        let (head, tail) = self.lines.split_at_mut(ply + 1);
        head[ply].clear();
        head[ply].push(mv);
        head[ply].extend_from_slice(&tail[0]);
    }

    /// Score of a draw for the side to move: below 0 for the engine's own
    /// side (the side to move at the root), above 0 for the opponent.
    /// Looks the position up in the endgame tables, if that is worth it:
    /// few pieces, right after a capture or pawn move (only then the
    /// fifty-move rule cannot spoil the result), no castling rights.
    fn probe_tree(&mut self, pos: &Position, depth: u32, ply: usize) -> Option<(i32, Bound)> {
        if self.tb_cardinality == 0 {
            return None;
        }
        let syzygy = self.syzygy?;
        let pieces = pos.all().count_ones();
        if pieces > self.tb_cardinality
            || (pieces == self.tb_cardinality && depth < syzygy.probe_depth)
            || pos.halfmove_clock != 0
            || pos.castling != 0
        {
            return None;
        }
        let wdl = syzygy.tables.probe_wdl(pos)?;
        self.tb_hits += 1;
        // With the fifty-move rule, cursed wins and blessed losses are draws.
        let margin = i32::from(syzygy.rule50);
        Some(if wdl > margin {
            (TB_WIN - ply as i32, Bound::Lower)
        } else if wdl < -margin {
            (ply as i32 - TB_WIN, Bound::Upper)
        } else {
            (self.draw_score(pos) + 2 * wdl, Bound::Exact)
        })
    }

    fn draw_score(&self, pos: &Position) -> i32 {
        if pos.side == self.root.side {
            -self.limits.contempt
        } else {
            self.limits.contempt
        }
    }

    /// Draw by fifty moves, material or repetition. A single repetition is
    /// enough here: what was played once can be played again.
    fn is_draw(&self, pos: &Position) -> bool {
        if insufficient_material(pos) {
            return true;
        }
        if pos.halfmove_clock >= 100 {
            // Checkmate counts before the fifty-move rule.
            return !pos.in_check(pos.side) || !legal_moves(pos).is_empty();
        }
        // Same side to move: 2, 4, 6, ... half moves ago. Captures and pawn
        // moves can not be undone, so nothing before them can repeat.
        self.path
            .iter()
            .rev()
            .take(pos.halfmove_clock as usize)
            .skip(1)
            .step_by(2)
            .any(|&old| old == pos.hash())
    }

    /// Static evaluation of `pos`, the position at `ply` of the line: the
    /// network if there is one, otherwise the hand-written evaluation.
    fn eval(&mut self, pos: &Position, ply: usize) -> i32 {
        match self.nnue.as_mut() {
            Some(stack) => {
                debug_assert!(stack.positions[ply] == *pos || ply == 0);
                stack.evaluate(ply)
            }
            None => (self.evaluate)(pos),
        }
    }

    /// Counts a node and tells whether the search has to stop.
    fn count_node(&mut self) -> bool {
        self.nodes += 1;
        if self.iteration > 1
            && (self.nodes.is_multiple_of(CHECK_INTERVAL) && self.should_stop()
                || self.out_of_nodes())
        {
            self.stopped = true;
        }
        self.stopped
    }

    fn out_of_nodes(&self) -> bool {
        self.node_limit.is_some_and(|n| self.nodes >= n)
    }

    /// Decides after an iteration whether to play the move. Only with a game
    /// clock: otherwise the whole time is meant to be used.
    fn enough_time_used(&mut self, depth: u32, stable: u32, score: i32) -> bool {
        let (Some(soft), Some(hard)) = (self.limits.soft_time, self.limits.time) else {
            return false;
        };
        if self.root_moves.len() == 1 {
            return true;
        }
        let score_change = score - self.previous_score;
        let settled = depth >= 6 && stable >= 3 && score_change.abs() < SCORE_JUMP;
        let progress = Progress {
            stable,
            score_change,
            clear: settled && self.is_clear(depth, score),
        };
        let budget = adapt(Budget { soft, hard }, progress);
        self.deadline = Some(budget.hard);
        self.stopped || self.elapsed().is_some_and(|t| t >= budget.soft)
    }

    /// Thinking time so far; None while pondering, when no time limit counts.
    fn elapsed(&self) -> Option<Duration> {
        match &self.limits.ponder {
            Some(ponder) => ponder.since_hit(),
            None => Some(self.start.elapsed()),
        }
    }

    fn should_stop(&self) -> bool {
        if self.out_of_nodes() {
            return true;
        }
        let stop = self.limits.stop.as_ref();
        stop.is_some_and(|s| s.load(Ordering::Relaxed))
            || self
                .deadline
                .is_some_and(|t| self.elapsed().is_some_and(|e| e >= t))
    }
}

/// Quiet moves per node whose history can be lowered.
const MAX_QUIETS: usize = 64;
/// History values stay between -MAX_HISTORY and MAX_HISTORY.
const MAX_HISTORY: i32 = 16_384;
const MAX_HISTORY_BONUS: i32 = 1_200;

/// Moves the value towards the bonus's sign: the closer it already is to the
/// limit, the less it changes. So old experience fades and new one counts.
/// The root moves the endgame tables keep (by DTZ, else by WDL) and the
/// score shown for them, as the search uses them. For tests and tools.
pub fn table_root_moves(game: &Game, tb: &Syzygy) -> Option<(Vec<Move>, i32)> {
    let moves = legal_moves(game.position());
    rank_root_dtz(game, &moves, tb)
        .or_else(|| rank_root_moves(game.position(), &moves, tb).map(|(m, s, _)| (m, s)))
}

/// Rank of a sure win (or loss) in `rank_root_dtz`; worse ranks count down.
const MAX_DTZ: i32 = 1 << 18;

/// Root moves by DTZ (as Stockfish ranks them): wins that come in time
/// for the fifty-move rule rank highest and equally, so the search picks
/// among them; after a repetition, or close to the fifty-move limit, the
/// quickest way to the next capture or pawn move ranks highest. Losses are
/// ranked so that a fifty-move draw is kept in sight. Only the moves with
/// the best rank remain. `None` if a DTZ value is missing.
fn rank_root_dtz(game: &Game, moves: &[Move], tb: &Syzygy) -> Option<(Vec<Move>, i32)> {
    let root = game.position();
    if root.castling != 0 || root.all().count_ones() > tb.cardinality() || moves.is_empty() {
        return None;
    }
    let counter = root.halfmove_clock as i32;
    let hashes: Vec<u64> = game.history().iter().map(Position::hash).collect();
    // Did a position repeat since the last capture or pawn move?
    let recent = &hashes[hashes.len().saturating_sub(root.halfmove_clock as usize + 1)..];
    let repeated = recent.iter().enumerate().any(|(i, h)| recent[i + 1..].contains(h));
    let mut ranked = Vec::with_capacity(moves.len());
    for &mv in moves {
        let next = root.make_move(mv)?;
        let mated = || next.in_check(next.side) && legal_moves(&next).is_empty();
        let mut dtz = if next.halfmove_clock == 0 {
            match -tb.tables.probe_wdl(&next)? {
                2 => 1,
                1 => 101,
                -1 => -101,
                -2 => -1,
                _ => 0,
            }
        } else if (next.halfmove_clock >= 100 && !mated())
            || hashes.iter().filter(|&&h| h == next.hash()).count() >= 2
        {
            0 // a draw by the fifty-move rule or a third repetition
        } else {
            let d = -tb.tables.probe_dtz(&next)?;
            d + d.signum()
        };
        if dtz == 2 && mated() {
            dtz = 1;
        }
        let rank = if dtz > 0 {
            if dtz + counter <= 99 && !repeated { MAX_DTZ } else { MAX_DTZ - (dtz + counter) }
        } else if dtz < 0 {
            if -dtz * 2 + counter < 100 { -MAX_DTZ } else { -MAX_DTZ + (-dtz + counter) }
        } else {
            0
        };
        ranked.push((mv, rank));
    }
    let best = ranked.iter().map(|&(_, rank)| rank).max()?;
    let kept = ranked.into_iter().filter(|&(_, r)| r == best).map(|(mv, _)| mv).collect();
    // Shown score: a sure win, a small plus for a win the fifty-move rule
    // may spoil, 0 for a draw (and the same for losses).
    let bound = if tb.rule50 { MAX_DTZ - 100 } else { 1 };
    let score = if best >= bound {
        TB_WIN - 1
    } else if best > 0 {
        (best - (MAX_DTZ - 200)).max(3) / 2
    } else if best == 0 {
        0
    } else if best > -bound {
        (best + (MAX_DTZ - 200)).min(-3) / 2
    } else {
        1 - TB_WIN
    };
    Some((kept, score))
}

/// Root moves by the endgame tables: only the moves with the best result
/// remain. Also gives the score to show and whether the root is won.
/// `None` if the tables do not know the root or a move.
fn rank_root_moves(root: &Position, moves: &[Move], tb: &Syzygy) -> Option<(Vec<Move>, i32, bool)> {
    if root.castling != 0 || root.all().count_ones() > tb.cardinality() || moves.is_empty() {
        return None;
    }
    let mut ranked = Vec::with_capacity(moves.len());
    for &mv in moves {
        let next = root.make_move(mv)?;
        let mut wdl = -tb.tables.probe_wdl(&next)?;
        if !tb.rule50 {
            wdl = wdl.signum() * 2;
        }
        ranked.push((mv, wdl));
    }
    let best = ranked.iter().map(|&(_, wdl)| wdl).max()?;
    let kept = ranked.into_iter().filter(|&(_, wdl)| wdl == best).map(|(mv, _)| mv).collect();
    let score = match best {
        2 => TB_WIN - 1,
        -2 => 1 - TB_WIN,
        // Cursed win or blessed loss: a draw, but a little better or worse.
        w => w,
    };
    Some((kept, score, best > 0))
}

fn update_history(entry: &mut i32, bonus: i32) {
    *entry += bonus - *entry * bonus.abs() / MAX_HISTORY;
}

/// How much less deeply to search the move number `count` in the move order.
/// The first moves are searched fully, later ones the less deeply the later
/// they come and the more depth is left. Computed once, as a table.
fn reduction(depth: u32, count: u32) -> u32 {
    static TABLE: LazyLock<[[u8; 64]; 64]> = LazyLock::new(|| {
        let mut table = [[0; 64]; 64];
        for (depth, row) in table.iter_mut().enumerate().skip(1) {
            for (count, cell) in row.iter_mut().enumerate().skip(LMR_FIRST_MOVE) {
                let r = LMR_BASE + (depth as f64).ln() * (count as f64).ln() / LMR_DIVISOR;
                *cell = r as u8;
            }
        }
        table
    });
    u32::from(TABLE[depth.min(63) as usize][count.min(63) as usize])
}

/// Quiet moves searched before late move pruning starts at this depth.
fn lmp_limit(depth: u32) -> u32 {
    3 + depth * depth
}

fn no_moves_score(in_check: bool, ply: usize) -> i32 {
    if in_check { ply as i32 - MATE } else { 0 }
}

/// Captures and promotions to a queen.
fn is_tactical(mv: Move) -> bool {
    matches!(
        mv.kind,
        MoveKind::Capture
            | MoveKind::EnPassant
            | MoveKind::PromotionCapture(_)
            | MoveKind::Promotion(Piece::Queen)
    )
}

/// Valuable victims first, and among those the cheapest attacker first.
fn tactical_score(pos: &Position, mv: Move) -> i32 {
    let value = |sq| {
        pos.piece_at(sq)
            .map_or(0, |(_, p)| PIECE_VALUES[p as usize])
    };
    let victim = match mv.kind {
        MoveKind::EnPassant => PIECE_VALUES[Piece::Pawn as usize],
        _ => value(mv.to),
    };
    let promotion = match mv.kind {
        MoveKind::Promotion(p) | MoveKind::PromotionCapture(p) => PIECE_VALUES[p as usize],
        _ => 0,
    };
    (victim + promotion) * 16 - value(mv.from)
}

fn shuffle(moves: &mut [Move], seed: u64) {
    if seed == 0 {
        return;
    }
    let mut state = seed;
    for i in (1..moves.len()).rev() {
        let j = next_random(&mut state) % (i as u64 + 1);
        moves.swap(i, j as usize);
    }
}

#[cfg(test)]
mod tests;

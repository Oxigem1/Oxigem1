# Changelog

Versions are `generation.feature.fix`: the first number counts the
generation of the evaluation network. This repository starts with 3.1.2;
the history before that is summarized here.

## 3.2.1 (2026-12-09)

- Syzygy endgame tablebases (WDL and DTZ), read by Oxigem's own Rust code.
  New UCI options `SyzygyPath`, `SyzygyProbeDepth`, `Syzygy50MoveRule`,
  `SyzygyProbeLimit`; new commands `tbprobe` and `tbcheck`.
  - WDL probes in the search after captures and pawn moves; DTZ at the root
    keeps only moves that win within the fifty-move rule.
  - Checked with the 3-4-5 set: WDL against Stockfish (1000 positions) and
    DTZ against python-chess (1500 positions) without a difference; won
    30 of 30 hard endgames (KBN vs K, KQ vs KR, KR vs K) against Stockfish
    with tables, within the fifty-move rule.
  - SPRT at 10+0.1 s against 3.1.2 (tables only for 3.2.1): +14.8 Elo
    (95 %: +4.2 to +25.4), 1622 games.
- Without `SyzygyPath` the play is unchanged: bench signature 1315585.
- Code cleanup without behavior change: named constants for mate scores,
  duplicate constants merged, more perft test positions, clippy clean.
- `engine match` accepts `--options` and `--opponent-options`.
- Crate version in `engine/Cargo.toml` now matches `VERSION` (checked by a
  test).

## 3.1.2 (2026-12-08)

First public release. Playing strength unchanged from 3.1.1 (same `bench`
node count).

- License: GPL-3.0-only.
- `bench` measures the built-in network by default (`--classic` for the
  hand-written evaluation, `--evalfile FILE` for another network) and ends
  with `Nodes searched` and `Nodes/second`. Signature at depth 10: 1315585.
- New UCI option `Move Overhead` (0–5000 ms, default 50).
- `Hash` up to 65536 MB, `Threads` up to 1024. If the memory is not
  available, Oxigem reports an error and keeps 32 MB instead of crashing.
- UCI `info string` messages are in English.
- Own opening book off by default at full strength (`BookMoves` default 0);
  the strength levels keep their measured book depth.
- UCI author: "Oxigem developers".

## 3.1.1 (2026-12-07)

- Built-in network `g2-384b8-full`: 768 → 384 × 2 → 8 output buckets,
  SCReLU, trained on about 492 million positions from Oxigem's own self-play
  (second data generation, produced with the 2.1.1 network).
- SPRT at 60+1 against 2.1.1: +150 Elo (95 %: +106 to +199), 130 games.

## 2.1.1 (2026-12-01)

- First NNUE: network `t100m-256b8` built in and on by default at full
  strength, trained only on Oxigem's own self-play data (made with the
  hand-written evaluation). UCI options `UseNNUE` and `EvalFile`; a broken
  `EvalFile` falls back to the hand-written evaluation with a message.
- AVX2 code path with a plain fallback that gives identical results.
- Against 1.1.6, 40 games at 100 ms per move: +319 Elo (+199 to +583).

## 1.1.6 (2026-12-01)

- Crash-safe training data generator (`engine datagen`, `engine datacheck`).
  Playing strength unchanged.

## 1.1.5 (2026-11-29)

- UCI option `Contempt` (0–100, default 20 cp): at full strength a draw
  counts against Oxigem, so it only repeats when it would otherwise be worse.

## 1.1.4 (2026-11-28)

- UCI options `OpeningBrakeMoves` and `OpeningBrakeMs` (off by default) to
  cap the thinking time in the first moves.

## 1.1.3 (2026-11-28)

- Penalty for a trapped bishop (a7/h7 behind b6/g6, a6/h6 behind b5/g5),
  full strength only. The strength levels keep the frozen evaluation of
  1.1.2.

## 1.1.2 (2026-11-28)

- Time management for real clocks: more time per move with an increment,
  a hard limit per move, a fixed reserve; more time when the evaluation
  drops.

## 1.0 and earlier (2026-11)

- Own move generation (checked with perft), alpha-beta search with
  iterative deepening, transposition table, null-move pruning, late move
  reductions, quiescence search, Lazy SMP threads and pondering.
- UCI protocol with clock handling.
- Small own opening book (up to 12 moves per side).
- Strength levels `UCI_Elo` 200–2000, tuned in test games against Stockfish
  with `UCI_LimitStrength`.

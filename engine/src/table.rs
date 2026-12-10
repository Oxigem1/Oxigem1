//! Transposition table: remembers searched positions, because the same
//! position is often reached through different move orders. All search
//! threads share one table, without locks.

use crate::search::{MAX_PLY, TB_WIN};
use crate::types::{Move, MoveKind, Piece};
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

pub const DEFAULT_MEGABYTES: usize = 32;
/// Mates and table wins are stored relative to the position (see `Entry::score`).
const MATE_BOUND: i32 = TB_WIN - 2 * MAX_PLY as i32;
/// The generation is stored in 6 bits.
const GENERATION_MASK: u8 = 63;

/// How a stored score relates to the true one.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Bound {
    Exact,
    /// The true score is at least this.
    Lower,
    /// The true score is at most this.
    Upper,
}

#[derive(Clone, Copy, Debug)]
pub struct Entry {
    pub best_move: Option<Move>,
    score: i32,
    pub depth: u8,
    pub bound: Bound,
    /// The search that wrote it. Entries of older searches are replaced first.
    generation: u8,
}

impl Entry {
    /// Mates are stored as distance from the position itself, because it can
    /// be reached at different distances from the root.
    pub fn score(&self, ply: usize) -> i32 {
        match self.score {
            s if s > MATE_BOUND => s - ply as i32,
            s if s < -MATE_BOUND => s + ply as i32,
            s => s,
        }
    }

    /// 64 bits: score 32, move 16, depth 8, bound 2, generation 6.
    fn pack(&self) -> u64 {
        let bound = match self.bound {
            Bound::Exact => 0,
            Bound::Lower => 1,
            Bound::Upper => 2,
        };
        u64::from(self.score as u32)
            | u64::from(encode_move(self.best_move)) << 32
            | u64::from(self.depth) << 48
            | bound << 56
            | u64::from(self.generation & GENERATION_MASK) << 58
    }

    fn unpack(data: u64) -> Entry {
        Entry {
            score: data as u32 as i32,
            best_move: decode_move((data >> 32) as u16),
            depth: (data >> 48) as u8,
            bound: match (data >> 56) & 3 {
                0 => Bound::Exact,
                1 => Bound::Lower,
                _ => Bound::Upper,
            },
            generation: (data >> 58) as u8 & GENERATION_MASK,
        }
    }
}

/// Move kinds as 4-bit numbers.
fn kind_code(kind: MoveKind) -> u16 {
    let promotion = |p: Piece| p as u16 - Piece::Knight as u16;
    match kind {
        MoveKind::Quiet => 0,
        MoveKind::DoublePush => 1,
        MoveKind::CastleKing => 2,
        MoveKind::CastleQueen => 3,
        MoveKind::Capture => 4,
        MoveKind::EnPassant => 5,
        MoveKind::Promotion(p) => 6 + promotion(p),
        MoveKind::PromotionCapture(p) => 10 + promotion(p),
    }
}

fn kind_from_code(code: u16) -> MoveKind {
    let promotion = |c: u16| Piece::ALL[(Piece::Knight as u16 + c.min(3)) as usize];
    match code {
        0 => MoveKind::Quiet,
        1 => MoveKind::DoublePush,
        2 => MoveKind::CastleKing,
        3 => MoveKind::CastleQueen,
        4 => MoveKind::Capture,
        5 => MoveKind::EnPassant,
        6..=9 => MoveKind::Promotion(promotion(code - 6)),
        _ => MoveKind::PromotionCapture(promotion(code.saturating_sub(10))),
    }
}

/// 16 bits: from 6, to 6, kind 4. 0 (a1 to a1) means no move.
fn encode_move(mv: Option<Move>) -> u16 {
    mv.map_or(0, |m| {
        u16::from(m.from) | u16::from(m.to) << 6 | kind_code(m.kind) << 12
    })
}

fn decode_move(code: u16) -> Option<Move> {
    let (from, to) = ((code & 63) as u8, (code >> 6 & 63) as u8);
    (from != to).then(|| Move {
        from,
        to,
        kind: kind_from_code(code >> 12),
    })
}

/// One entry, shared by all search threads without locks. `check` is the
/// position's key XOR the data. If two threads write at the same time and
/// the two halves do not fit together, the entry matches no key and is
/// ignored. A move from the table is only used to sort the generated moves,
/// so even a wrong entry can never lead to an illegal move.
#[derive(Default)]
struct Slot {
    check: AtomicU64,
    data: AtomicU64,
}

pub struct Table {
    slots: Vec<Slot>,
    generation: AtomicU8,
}

impl Table {
    pub fn new(megabytes: usize) -> Table {
        Table::try_new(megabytes).expect("memory for the transposition table")
    }

    /// Like `new`, but an error instead of a crash when the memory cannot
    /// be had (large UCI Hash values).
    pub fn try_new(megabytes: usize) -> Result<Table, String> {
        let wanted = megabytes.max(1).saturating_mul(1024 * 1024) / size_of::<Slot>();
        // The largest power of two that fits makes the index a simple mask.
        let count = 1 << wanted.ilog2();
        let mut slots = Vec::new();
        slots
            .try_reserve_exact(count)
            .map_err(|_| format!("not enough memory for {megabytes} MB"))?;
        slots.resize_with(count, Slot::default);
        Ok(Table {
            slots,
            generation: AtomicU8::new(0),
        })
    }

    pub fn clear(&self) {
        for slot in &self.slots {
            slot.check.store(0, Ordering::Relaxed);
            slot.data.store(0, Ordering::Relaxed);
        }
    }

    /// Called once per move, not once per thread.
    pub fn start_search(&self) {
        let next = (self.generation() + 1) & GENERATION_MASK;
        self.generation.store(next, Ordering::Relaxed);
    }

    fn generation(&self) -> u8 {
        self.generation.load(Ordering::Relaxed)
    }

    fn index(&self, key: u64) -> usize {
        key as usize & (self.slots.len() - 1)
    }

    /// The key and the entry stored in a slot, if it is not empty.
    fn read(&self, index: usize) -> Option<(u64, Entry)> {
        let slot = &self.slots[index];
        let data = slot.data.load(Ordering::Relaxed);
        let check = slot.check.load(Ordering::Relaxed);
        (data != 0 || check != 0).then(|| (check ^ data, Entry::unpack(data)))
    }

    #[inline]
    pub fn get(&self, key: u64) -> Option<Entry> {
        self.read(self.index(key))
            .filter(|(k, _)| *k == key)
            .map(|(_, e)| e)
    }

    pub fn put(
        &self,
        key: u64,
        best_move: Option<Move>,
        score: i32,
        bound: Bound,
        depth: u32,
        ply: usize,
    ) {
        let index = self.index(key);
        let depth = depth.min(255) as u8;
        let generation = self.generation();
        let mut best_move = best_move;
        if let Some((old_key, old)) = self.read(index) {
            let valuable = old.generation == generation && old.depth > depth;
            if valuable && (old_key != key || bound != Bound::Exact) {
                return;
            }
            if old_key == key {
                best_move = best_move.or(old.best_move);
            }
        }
        let score = match score {
            s if s > MATE_BOUND => s + ply as i32,
            s if s < -MATE_BOUND => s - ply as i32,
            s => s,
        };
        let data = Entry {
            best_move,
            score,
            depth,
            bound,
            generation,
        }
        .pack();
        let slot = &self.slots[index];
        slot.check.store(key ^ data, Ordering::Relaxed);
        slot.data.store(data, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::MATE;

    #[test]
    fn too_much_memory_is_an_error_not_a_crash() {
        assert!(Table::try_new(usize::MAX).is_err());
        assert!(Table::try_new(2).is_ok());
    }

    #[test]
    fn mate_distance_depends_on_the_ply() {
        let table = Table::new(1);
        // Mate 7 half moves from the root, found at ply 4: 3 from here.
        table.put(42, None, MATE - 7, Bound::Exact, 5, 4);
        assert_eq!(table.get(42).unwrap().score(2), MATE - 5);
        table.put(43, None, 7 - MATE, Bound::Exact, 5, 4);
        assert_eq!(table.get(43).unwrap().score(2), 5 - MATE);
        // Table wins are stored the same way.
        let tb = crate::search::TB_WIN;
        table.put(50, None, tb - 7, Bound::Exact, 5, 4);
        assert_eq!(table.get(50).unwrap().score(2), tb - 5);
        table.put(51, None, 7 - tb, Bound::Exact, 5, 4);
        assert_eq!(table.get(51).unwrap().score(2), 5 - tb);
        assert!(table.get(44).is_none());
    }

    #[test]
    fn deep_results_are_kept_until_the_next_search() {
        let table = Table::new(1);
        table.put(42, None, 10, Bound::Exact, 8, 0);
        table.put(42, None, 20, Bound::Lower, 3, 0);
        assert_eq!(table.get(42).unwrap().depth, 8);
        table.start_search();
        table.put(42, None, 20, Bound::Lower, 3, 0);
        assert_eq!(table.get(42).unwrap().depth, 3);
    }

    #[test]
    fn moves_and_entries_survive_packing() {
        use crate::movegen::legal_moves;
        use crate::position::Position;
        let fens = [
            crate::position::START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        ];
        for fen in fens {
            for mv in legal_moves(&Position::from_fen(fen).unwrap()) {
                assert_eq!(decode_move(encode_move(Some(mv))), Some(mv));
            }
        }
        assert_eq!(decode_move(encode_move(None)), None);
        let entry = Entry {
            best_move: None,
            score: -MATE + 3,
            depth: 200,
            bound: Bound::Upper,
            generation: 63,
        };
        let back = Entry::unpack(entry.pack());
        assert_eq!(
            (back.score, back.depth, back.bound, back.generation),
            (-MATE + 3, 200, Bound::Upper, 63)
        );
    }

    #[test]
    fn threads_can_share_the_table() {
        let table = Table::new(1);
        std::thread::scope(|scope| {
            for t in 0..4u64 {
                let table = &table;
                scope.spawn(move || {
                    for i in 0..100_000u64 {
                        let key = (i * 7919 + t).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let score = (key % 1000) as i32;
                        table.put(key, None, score, Bound::Exact, 5, 0);
                        // Whatever is found for a key was written for that key.
                        if let Some(e) = table.get(key) {
                            assert_eq!(e.score(0), score);
                        }
                    }
                });
            }
        });
    }
}

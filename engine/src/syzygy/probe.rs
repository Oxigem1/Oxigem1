//! Turning a position into an index of a table and reading its value.

use super::encoding::{MAPS, NONE, off_diagonal};
use super::material::{Material, code, key, position_counts};
use super::table::{FLAG_LOSS_PLIES, FLAG_MAPPED, FLAG_STM, FLAG_WIN_PLIES, Kind, Table};
use crate::position::Position;
use crate::types::{Color, Piece, Square, squares};

/// Why a table gave no value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Miss {
    /// Table missing, broken or position not representable.
    Fail,
    /// DTZ: the file only stores the other side to move.
    OtherSide,
}

/// The value stored for `pos` (WDL: -2..2; DTZ: plies, sign not included).
/// `wdl` is only used for DTZ.
pub(super) fn read(pos: &Position, mat: &Material, table: &Table, wdl: i32) -> Result<i32, Miss> {
    let pos_key = key(&position_counts(pos));
    let symmetric_black = mat.key == mat.key2 && pos.side == Color::Black;
    let flip = symmetric_black || pos_key != mat.key;
    let flip_color = if flip { 8 } else { 0 };
    let flip_squares = if flip { 56 } else { 0 };
    let stm = usize::from(flip) ^ usize::from(pos.side == Color::Black);

    let mut sq = [0 as Square; 8];
    let mut pieces = [0u8; 8];
    let mut size = 0;
    let mut lead_count = 0;
    let mut lead_pawns = 0;
    let mut file = 0;

    if mat.has_pawns {
        let first = table.pairs(0, 0).ok_or(Miss::Fail)?.pieces[0] ^ flip_color;
        if first & 7 != 1 {
            return Err(Miss::Fail);
        }
        let color = if first & 8 != 0 { Color::Black } else { Color::White };
        lead_pawns = pos.pieces(color, Piece::Pawn);
        for s in squares(lead_pawns) {
            *sq.get_mut(size).ok_or(Miss::Fail)? = s ^ flip_squares;
            size += 1;
        }
        lead_count = size;
        if sq[..lead_count].iter().any(|&s| MAPS.pawns[s as usize] == NONE) {
            return Err(Miss::Fail);
        }
        // The lead pawn: nearest to the edge, then lowest rank.
        let best = (0..lead_count)
            .max_by_key(|&i| MAPS.pawns[sq[i] as usize])
            .ok_or(Miss::Fail)?;
        sq.swap(0, best);
        file = usize::from((sq[0] % 8).min(7 - sq[0] % 8));
    }

    if table.kind == Kind::Dtz {
        let flags = table.pairs(stm, file).ok_or(Miss::Fail)?.flags;
        let same = usize::from(flags & FLAG_STM) == stm;
        if !same && !(mat.key == mat.key2 && !mat.has_pawns) {
            return Err(Miss::OtherSide);
        }
    }

    for s in squares(pos.all() ^ lead_pawns) {
        let (c, p) = pos.piece_at(s).ok_or(Miss::Fail)?;
        *sq.get_mut(size).ok_or(Miss::Fail)? = s ^ flip_squares;
        pieces[size] = code(c, p) ^ flip_color;
        size += 1;
    }
    if size != mat.piece_count || size < 2 {
        return Err(Miss::Fail);
    }

    let d = table.pairs(stm, file).ok_or(Miss::Fail)?;
    // The same piece order as in the table.
    for (i, &wanted) in d.pieces.iter().enumerate().take(size - 1).skip(lead_count) {
        for j in i + 1..size {
            if wanted == pieces[j] {
                pieces.swap(i, j);
                sq.swap(i, j);
                break;
            }
        }
    }
    // The lead piece goes to files a-d.
    if sq[0] % 8 > 3 {
        for s in &mut sq[..size] {
            *s ^= 7;
        }
    }

    let mut idx: u64;
    if mat.has_pawns {
        idx = *MAPS
            .lead_pawn_idx
            .get(lead_count)
            .ok_or(Miss::Fail)?
            .get(sq[0] as usize)
            .ok_or(Miss::Fail)?;
        sq[1..lead_count].sort_by_key(|&s| MAPS.pawns[s as usize]);
        for i in 1..lead_count {
            idx += MAPS.binomial[i][MAPS.pawns[sq[i] as usize] as usize];
        }
    } else {
        // Without pawns: the lead piece goes to ranks 1-4 ...
        if sq[0] / 8 > 3 {
            for s in &mut sq[..size] {
                *s ^= 56;
            }
        }
        // ... and the first piece off the a1-h8 diagonal below it.
        for i in 0..usize::from(d.group_len[0]) {
            let off = off_diagonal(sq[i]);
            if off == 0 {
                continue;
            }
            if off > 0 {
                for s in &mut sq[i..size] {
                    *s = ((*s >> 3) | (*s << 3)) & 63;
                }
            }
            break;
        }
        idx = if mat.has_unique_pieces {
            unique_index(sq[0], sq[1], sq[2])?
        } else {
            let tri = MAPS.a1d1d4[sq[0] as usize];
            let kk = *MAPS
                .kk
                .get(usize::from(tri))
                .and_then(|row| row.get(sq[1] as usize))
                .ok_or(Miss::Fail)?;
            if kk == NONE {
                return Err(Miss::Fail);
            }
            u64::from(kk)
        };
    }

    // The remaining groups, each sorted by square.
    idx = idx.checked_mul(d.group_idx[0]).ok_or(Miss::Fail)?;
    let mut start = usize::from(d.group_len[0]);
    let mut remaining_pawns = mat.has_pawns && mat.pawn_count[1] > 0;
    let mut next = 1;
    while next < d.group_len.len() && d.group_len[next] != 0 {
        let len = usize::from(d.group_len[next]);
        let end = start + len;
        if end > size {
            return Err(Miss::Fail);
        }
        sq[start..end].sort_unstable();
        let mut n: u64 = 0;
        for i in 0..len {
            let s = sq[start + i];
            let adjust = sq[..start].iter().filter(|&&o| s > o).count();
            let place = usize::from(s)
                .checked_sub(adjust + 8 * usize::from(remaining_pawns))
                .ok_or(Miss::Fail)?;
            n += MAPS.binomial[i + 1][place];
        }
        remaining_pawns = false;
        idx = n
            .checked_mul(d.group_idx[next])
            .and_then(|v| v.checked_add(idx))
            .ok_or(Miss::Fail)?;
        start = end;
        next += 1;
    }

    let value = table.value(d, idx).ok_or(Miss::Fail)?;
    match table.kind {
        Kind::Wdl => Ok(value as i32 - 2),
        Kind::Dtz => dtz_value(table, file, value, wdl),
    }
}

/// Index of the first three pieces when one of them is unique.
fn unique_index(s0: Square, s1: Square, s2: Square) -> Result<u64, Miss> {
    let adjust1 = u64::from(s1 > s0);
    let adjust2 = u64::from(s2 > s0) + u64::from(s2 > s1);
    let (s1u, s2u) = (u64::from(s1), u64::from(s2));
    let rank = |s: Square| u64::from(s / 8);
    let map = |m: u16| if m == NONE { Err(Miss::Fail) } else { Ok(u64::from(m)) };
    let fail = |v: Option<u64>| v.ok_or(Miss::Fail);
    if off_diagonal(s0) != 0 {
        let tri = map(MAPS.a1d1d4[s0 as usize])?;
        fail((tri * 63 + s1u - adjust1).checked_mul(62).and_then(|v| (v + s2u).checked_sub(adjust2)))
    } else if off_diagonal(s1) != 0 {
        let below = map(MAPS.b1h1h7[s1 as usize])?;
        fail(((6 * 63 + rank(s0) * 28 + below) * 62 + s2u).checked_sub(adjust2))
    } else if off_diagonal(s2) != 0 {
        let below = map(MAPS.b1h1h7[s2 as usize])?;
        fail(
            (6 * 63 * 62 + 4 * 28 * 62 + rank(s0) * 7 * 28 + rank(s1) * 28 + below)
                .checked_sub(adjust1 * 28),
        )
    } else {
        fail(
            (6 * 63 * 62 + 4 * 28 * 62 + 4 * 7 * 28 + rank(s0) * 7 * 6 + rank(s1) * 6 + rank(s2))
                .checked_sub(adjust1 * 6 + adjust2),
        )
    }
}

/// DTZ in plies from the stored value.
fn dtz_value(table: &Table, file: usize, value: u32, wdl: i32) -> Result<i32, Miss> {
    const WDL_MAP: [usize; 5] = [1, 3, 0, 2, 0];
    let d = table.pairs(0, file).ok_or(Miss::Fail)?;
    let mut v = value;
    if d.flags & FLAG_MAPPED != 0 {
        let map = WDL_MAP[(wdl + 2).clamp(0, 4) as usize];
        v = table.mapped(d, map, v).ok_or(Miss::Fail)?;
    }
    let in_moves = (wdl == 2 && d.flags & FLAG_WIN_PLIES == 0)
        || (wdl == -2 && d.flags & FLAG_LOSS_PLIES == 0)
        || wdl == 1
        || wdl == -1;
    if in_moves {
        v *= 2;
    }
    Ok(v as i32 + 1)
}

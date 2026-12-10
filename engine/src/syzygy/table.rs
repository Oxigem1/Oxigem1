//! Reading one Syzygy file (WDL `.rtbw` or DTZ `.rtbz`) and decompressing
//! single values from it.
//!
//! Every read from the file is checked. A broken file gives `None`, never a
//! panic: the release build aborts on a panic, which would lose the game.

use super::encoding::MAPS;
use super::material::Material;

pub(super) const WDL_MAGIC: [u8; 4] = [0x71, 0xE8, 0x23, 0x5D];
pub(super) const DTZ_MAGIC: [u8; 4] = [0xD7, 0x66, 0x0C, 0xA5];

/// Flags of one sub-table.
pub(super) const FLAG_STM: u8 = 1;
pub(super) const FLAG_MAPPED: u8 = 2;
pub(super) const FLAG_WIN_PLIES: u8 = 4;
pub(super) const FLAG_LOSS_PLIES: u8 = 8;
pub(super) const FLAG_WIDE: u8 = 16;
const FLAG_SINGLE_VALUE: u8 = 128;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Kind {
    Wdl,
    Dtz,
}

/// One compressed sub-table: one side to move and (with pawns) one file of
/// the lead pawn.
#[derive(Default)]
pub(super) struct Pairs {
    pub flags: u8,
    /// Piece codes (1-6 white pawn..king, 9-14 black) in encoding order.
    pub pieces: [u8; 8],
    /// Group sizes, terminated by 0.
    pub group_len: [u8; 8],
    /// Multiplier of every group; after the last group: the table size.
    pub group_idx: [u64; 8],
    /// DTZ: start of the four value maps (index into the map area).
    pub map_idx: [usize; 4],
    single_value: u8,
    block_size: u64,
    span: u64,
    sparse_size: u64,
    block_length_size: u64,
    blocks: u64,
    min_sym_len: u32,
    /// Offset of the lowest symbol of every code length.
    lowest_sym: usize,
    /// Canonical Huffman bases per code length, left-aligned to 64 bits.
    base64: Vec<u64>,
    /// Number of values (minus 1) every symbol stands for.
    symlen: Vec<u8>,
    /// Offset of the pair tree (3 bytes per symbol).
    btree: usize,
    sparse_index: usize,
    block_length: usize,
    data: usize,
}

/// A loaded file.
pub(super) struct Table {
    pub kind: Kind,
    bytes: Vec<u8>,
    /// [side][file]; one side for DTZ and symmetric tables, one file
    /// without pawns.
    pairs: Vec<Vec<Pairs>>,
    /// DTZ: offset of the value maps.
    map: usize,
}

/// Bounds-checked little/big endian reads.
struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn u8(&self, at: usize) -> Option<u8> {
        self.0.get(at).copied()
    }
    fn u16le(&self, at: usize) -> Option<u16> {
        let b = self.0.get(at..at.checked_add(2)?)?;
        Some(u16::from_le_bytes([b[0], b[1]]))
    }
    fn u32le(&self, at: usize) -> Option<u32> {
        let b = self.0.get(at..at.checked_add(4)?)?;
        Some(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u32be(&self, at: usize) -> Option<u32> {
        let b = self.0.get(at..at.checked_add(4)?)?;
        Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn u64be(&self, at: usize) -> Option<u64> {
        let b = self.0.get(at..at.checked_add(8)?)?;
        Some(u64::from_be_bytes(b.try_into().ok()?))
    }
}

impl Table {
    /// Parses a whole file. `None` if anything does not fit.
    pub fn parse(bytes: Vec<u8>, kind: Kind, mat: &Material) -> Option<Table> {
        let magic = if kind == Kind::Wdl { WDL_MAGIC } else { DTZ_MAGIC };
        if bytes.get(..4)? != magic {
            return None;
        }
        let r = Reader(&bytes);
        let mut p = 4;
        let header = r.u8(p)?;
        let split = mat.key != mat.key2;
        if (header & 2 != 0) != mat.has_pawns || (header & 1 != 0) != split {
            return None;
        }
        p += 1;

        let sides = if kind == Kind::Wdl && split { 2 } else { 1 };
        let files = if mat.has_pawns { 4 } else { 1 };
        let both_pawns = mat.has_pawns && mat.pawn_count[1] > 0;
        let n = mat.piece_count;
        let mut pairs: Vec<Vec<Pairs>> = (0..sides)
            .map(|_| (0..files).map(|_| Pairs::default()).collect())
            .collect();

        for f in 0..files {
            let b0 = r.u8(p)?;
            let b1 = if both_pawns { r.u8(p + 1)? } else { 0xFF };
            let order = [[b0 & 0xF, b1 & 0xF], [b0 >> 4, b1 >> 4]];
            p += 1 + usize::from(both_pawns);
            for k in 0..n {
                let b = r.u8(p)?;
                for (i, side) in pairs.iter_mut().enumerate() {
                    side[f].pieces[k] = if i == 1 { b >> 4 } else { b & 0xF };
                }
                p += 1;
            }
            for (i, side) in pairs.iter_mut().enumerate() {
                if !mat.matches_pieces(&side[f].pieces[..n]) {
                    return None;
                }
                set_groups(&mut side[f], mat, order[i], f)?;
            }
        }
        p += p & 1;

        for f in 0..files {
            for side in pairs.iter_mut() {
                p = set_sizes(&mut side[f], &r, p)?;
            }
        }

        let mut map = 0;
        if kind == Kind::Dtz {
            map = p;
            for d in pairs[0].iter_mut().take(files) {
                if d.flags & FLAG_MAPPED == 0 {
                    continue;
                }
                if d.flags & FLAG_WIDE != 0 {
                    p += p & 1;
                    for slot in &mut d.map_idx {
                        *slot = (p - map) / 2 + 1;
                        p = p.checked_add(2 * usize::from(r.u16le(p)?) + 2)?;
                    }
                } else {
                    for slot in &mut d.map_idx {
                        *slot = p - map + 1;
                        p = p.checked_add(usize::from(r.u8(p)?) + 1)?;
                    }
                }
            }
            p += p & 1;
        }

        for f in 0..files {
            for side in pairs.iter_mut() {
                side[f].sparse_index = p;
                p = p.checked_add(usize::try_from(side[f].sparse_size.checked_mul(6)?).ok()?)?;
            }
        }
        for f in 0..files {
            for side in pairs.iter_mut() {
                side[f].block_length = p;
                p = p.checked_add(usize::try_from(side[f].block_length_size.checked_mul(2)?).ok()?)?;
            }
        }
        for f in 0..files {
            for side in pairs.iter_mut() {
                p = p.checked_add(63)? & !63;
                side[f].data = p;
                let size = side[f].blocks.checked_mul(side[f].block_size)?;
                p = p.checked_add(usize::try_from(size).ok()?)?;
            }
        }
        if p > bytes.len() {
            return None;
        }
        Some(Table { kind, bytes, pairs, map })
    }

    pub fn pairs(&self, side: usize, file: usize) -> Option<&Pairs> {
        let side = self.pairs.get(side % self.pairs.len())?;
        side.get(file % side.len())
    }

    /// The stored value at `idx`.
    pub fn value(&self, d: &Pairs, idx: u64) -> Option<u32> {
        decompress(d, &Reader(&self.bytes), idx)
    }

    /// DTZ: the value from a map, if the sub-table uses maps.
    pub fn mapped(&self, d: &Pairs, map: usize, value: u32) -> Option<u32> {
        let r = Reader(&self.bytes);
        let start = *d.map_idx.get(map)?;
        let at = start.checked_add(usize::try_from(value).ok()?)?;
        if d.flags & FLAG_WIDE != 0 {
            r.u16le(self.map.checked_add(at.checked_mul(2)?)?).map(u32::from)
        } else {
            r.u8(self.map.checked_add(at)?).map(u32::from)
        }
    }
}

/// Splits the pieces into groups that are encoded together and computes the
/// multiplier of every group.
fn set_groups(d: &mut Pairs, mat: &Material, order: [u8; 2], file: usize) -> Option<()> {
    let n = mat.piece_count;
    let mut first_len: i32 = if mat.has_pawns {
        0
    } else if mat.has_unique_pieces {
        3
    } else {
        2
    };
    let mut groups = 0;
    d.group_len[0] = 1;
    for i in 1..n {
        first_len -= 1;
        if first_len > 0 || d.pieces[i] == d.pieces[i - 1] {
            d.group_len[groups] += 1;
        } else {
            groups += 1;
            d.group_len[groups] = 1;
        }
    }
    groups += 1;
    if groups >= d.group_len.len() {
        return None;
    }
    d.group_len[groups] = 0;

    let both_pawns = mat.has_pawns && mat.pawn_count[1] > 0;
    let mut next = if both_pawns { 2 } else { 1 };
    let mut free = 64 - usize::from(d.group_len[0])
        - if both_pawns { usize::from(d.group_len[1]) } else { 0 };
    let mut idx: u64 = 1;
    let (o0, o1) = (usize::from(order[0]), usize::from(order[1]));
    let mut k = 0;
    while next < groups || k == o0 || k == o1 {
        if k > 16 {
            return None;
        }
        if k == o0 {
            d.group_idx[0] = idx;
            let size = if mat.has_pawns {
                *MAPS
                    .lead_pawns_size
                    .get(usize::from(d.group_len[0]))?
                    .get(file)?
            } else if mat.has_unique_pieces {
                31332
            } else {
                462
            };
            idx = idx.checked_mul(size)?;
        } else if k == o1 {
            d.group_idx[1] = idx;
            let free_pawns = 48usize.checked_sub(usize::from(d.group_len[0]))?;
            idx = idx.checked_mul(binomial(d.group_len[1], free_pawns)?)?;
        } else {
            let len = *d.group_len.get(next)?;
            *d.group_idx.get_mut(next)? = idx;
            idx = idx.checked_mul(binomial(len, free)?)?;
            free = free.checked_sub(usize::from(len))?;
            next += 1;
        }
        k += 1;
    }
    d.group_idx[groups] = idx;
    Some(())
}

fn binomial(k: u8, n: usize) -> Option<u64> {
    MAPS.binomial.get(usize::from(k))?.get(n).copied()
}

/// Reads the sizes and the Huffman code of a sub-table.
fn set_sizes(d: &mut Pairs, r: &Reader, mut p: usize) -> Option<usize> {
    d.flags = r.u8(p)?;
    p += 1;
    if d.flags & FLAG_SINGLE_VALUE != 0 {
        d.single_value = r.u8(p)?;
        return Some(p + 1);
    }
    let end = d.group_len.iter().position(|&g| g == 0)?;
    let size = d.group_idx[end];

    d.block_size = 1u64.checked_shl(u32::from(r.u8(p)?)).filter(|&s| s <= 1 << 30)?;
    d.span = 1u64.checked_shl(u32::from(r.u8(p + 1)?)).filter(|&s| s <= 1 << 30)?;
    p += 2;
    d.sparse_size = size.div_ceil(d.span);
    let padding = u64::from(r.u8(p)?);
    d.blocks = u64::from(r.u32le(p + 1)?);
    d.block_length_size = d.blocks + padding;
    p += 5;
    let max_sym_len = u32::from(r.u8(p)?);
    let min_sym_len = u32::from(r.u8(p + 1)?);
    p += 2;
    if min_sym_len == 0 || max_sym_len < min_sym_len || max_sym_len > 32 {
        return None;
    }
    d.min_sym_len = min_sym_len;
    d.lowest_sym = p;
    let lengths = (max_sym_len - min_sym_len + 1) as usize;
    let mut base64 = vec![0u64; lengths];
    for i in (0..lengths - 1).rev() {
        let low = u64::from(r.u16le(p + 2 * i)?);
        let low_next = u64::from(r.u16le(p + 2 * (i + 1))?);
        base64[i] = base64[i + 1].wrapping_add(low).wrapping_sub(low_next) / 2;
    }
    for (i, base) in base64.iter_mut().enumerate() {
        // i + min_sym_len <= 32, so the shift is 32..63.
        *base <<= 64 - i as u32 - min_sym_len;
    }
    d.base64 = base64;
    p += lengths * 2;

    let symbols = usize::from(r.u16le(p)?);
    p += 2;
    d.btree = p;
    if r.0.len() < p.checked_add(symbols * 3)? {
        return None;
    }
    d.symlen = symbol_lengths(r, d.btree, symbols)?;
    Some(p + symbols * 3 + (symbols & 1))
}

/// Left and right child of a pair symbol (12 bits each).
fn children(r: &Reader, btree: usize, sym: usize) -> Option<(usize, usize)> {
    let at = btree.checked_add(sym.checked_mul(3)?)?;
    let (a, b, c) = (r.u8(at)?, r.u8(at + 1)?, r.u8(at + 2)?);
    let left = (usize::from(b & 0xF) << 8) | usize::from(a);
    let right = (usize::from(c) << 4) | usize::from(b >> 4);
    Some((left, right))
}

/// How many values (minus 1) every symbol expands to. Iterative, so that a
/// broken file cannot overflow the stack; a cycle makes the file invalid.
fn symbol_lengths(r: &Reader, btree: usize, symbols: usize) -> Option<Vec<u8>> {
    // 0 = not seen, 1 = in progress (on the stack), 2 = done
    let mut state = vec![0u8; symbols];
    let mut len = vec![0u32; symbols];
    for start in 0..symbols {
        if state[start] == 2 {
            continue;
        }
        let mut stack = vec![start];
        while let Some(&sym) = stack.last() {
            let (left, right) = children(r, btree, sym)?;
            if right == 0xFFF {
                state[sym] = 2;
                len[sym] = 0;
                stack.pop();
                continue;
            }
            if left >= symbols || right >= symbols {
                return None;
            }
            state[sym] = 1;
            if let Some(child) = [left, right].into_iter().find(|&c| state[c] != 2) {
                if state[child] == 1 {
                    return None; // a cycle: not a valid file
                }
                stack.push(child);
                continue;
            }
            len[sym] = len[left] + len[right] + 1;
            if len[sym] > 255 {
                return None;
            }
            state[sym] = 2;
            stack.pop();
        }
    }
    Some(len.into_iter().map(|l| l as u8).collect())
}

/// The value at index `idx` of a sub-table.
fn decompress(d: &Pairs, r: &Reader, idx: u64) -> Option<u32> {
    if d.flags & FLAG_SINGLE_VALUE != 0 {
        return Some(u32::from(d.single_value));
    }
    let k = idx / d.span;
    if k >= d.sparse_size {
        return None;
    }
    let entry = d.sparse_index.checked_add(usize::try_from(k).ok()? * 6)?;
    let mut block = u64::from(r.u32le(entry)?);
    let mut offset = i64::from(r.u16le(entry + 4)?);
    offset += (idx % d.span) as i64 - (d.span / 2) as i64;

    let block_len = |b: u64| -> Option<i64> {
        if b >= d.block_length_size {
            return None;
        }
        let at = d.block_length.checked_add(usize::try_from(b).ok()? * 2)?;
        r.u16le(at).map(i64::from)
    };
    while offset < 0 {
        block = block.checked_sub(1)?;
        offset += block_len(block)? + 1;
    }
    while offset > block_len(block)? {
        offset -= block_len(block)? + 1;
        block += 1;
    }
    if block >= d.blocks {
        return None;
    }

    let mut ptr = d
        .data
        .checked_add(usize::try_from(block.checked_mul(d.block_size)?).ok()?)?;
    let mut buf = r.u64be(ptr)?;
    ptr += 8;
    let mut buf_bits = 64;
    let lowest = |len: usize| r.u16le(d.lowest_sym + 2 * len).map(usize::from);

    let mut sym;
    loop {
        let mut len = 0;
        while buf < *d.base64.get(len)? {
            len += 1;
        }
        let shift = 64 - len as u32 - d.min_sym_len;
        sym = usize::try_from((buf - d.base64[len]) >> shift).ok()? + lowest(len)?;
        let count = i64::from(*d.symlen.get(sym)?) + 1;
        if offset < count {
            break;
        }
        offset -= count;
        let bits = len as u32 + d.min_sym_len;
        buf <<= bits;
        buf_bits -= bits;
        if buf_bits <= 32 {
            buf_bits += 32;
            // At the very end of the file the reference code reads padding.
            buf |= u64::from(r.u32be(ptr).unwrap_or(0)) << (64 - buf_bits);
            ptr += 4;
        }
    }

    let (btree, symbols) = (d.btree, d.symlen.len());
    let mut steps = 0;
    while d.symlen[sym] != 0 {
        steps += 1;
        if steps > 300 {
            return None;
        }
        let (left, right) = children(r, btree, sym)?;
        if left >= symbols || right >= symbols {
            return None;
        }
        let left_count = i64::from(d.symlen[left]) + 1;
        if offset < left_count {
            sym = left;
        } else {
            offset -= left_count;
            sym = right;
        }
    }
    children(r, btree, sym).map(|(left, _)| left as u32)
}

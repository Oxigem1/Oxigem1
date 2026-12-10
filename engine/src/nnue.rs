//! Oxigem's own neural network evaluation. The search uses it
//! at full strength when the UCI option `UseNNUE` is on (the default): the
//! built-in network, or the file named by `EvalFile`. This module holds
//! what the trainer (nnue/) and the engine must share, so that both always
//! compute the same thing:
//!
//! - the input numbering (`feature`) and the choice of the output bucket
//!   (`output_bucket`): one place for both;
//! - the engine file format `OXQNN002` (whole numbers), which stores the
//!   width of the hidden layer and the number of output buckets;
//! - an accumulator of any width, updated from the difference of two
//!   positions, and the whole-number evaluation.
//!
//! Speed: the row additions and the output sum have an AVX2 version, chosen
//! at run time if the processor has AVX2; otherwise plain loops (which the
//! compiler turns into SSE2). Both give exactly the same numbers.
//!
//! Network: 768 inputs -> HIDDEN neurons per side (one shared first layer)
//! -> BUCKETS outputs; the bucket is chosen by the number of pieces. SCReLU.
//!
//! Format OXQNN002 (little endian):
//!   magic "OXQNN002" (8 bytes), then u32: version (2), inputs (768), hidden,
//!   buckets, QA (255), QB (16 to 1024, default 256), eval scale (cp for
//!   output 1.0), correction factor in permille (1000 = none), then u64 checksum
//!   (FNV-1a over everything after the header), then
//!   first layer weights i16 [768 x hidden], first layer biases i16 [hidden],
//!   output weights i16 [buckets x 2 x hidden] (per bucket: side to move,
//!   then the other side), output biases i32 [buckets].

use crate::position::Position;
use crate::types::{Color, Piece, Square, squares};

pub const INPUTS: usize = 768;
pub const MAGIC: &[u8; 8] = b"OXQNN002";
pub const VERSION: u32 = 2;
/// Header: magic, 8 numbers, checksum.
pub const HEADER_BYTES: usize = 8 + 8 * 4 + 8;
/// Quantization of the first layer (fixed) and of the output weights. QB is
/// stored in the file: 256 by default (rounding of a trained 256 net about
/// 3 cp instead of up to 24 cp with 64; 64 would keep v * w within 16 bits).
/// Allowed: 16 to 1024.
pub const QA: i32 = 255;
pub const QB_DEFAULT: i32 = 256;
pub const QB_RANGE: std::ops::RangeInclusive<i32> = 16..=1024;
/// At most this many pieces stand on the board.
pub const MAX_PIECES: u32 = 32;
/// Widths and bucket counts a file may have (sanity limits).
pub const MAX_HIDDEN: usize = 4096;
pub const MAX_BUCKETS: usize = 32;

/// Name of the network built into the engine. It is used at full strength
/// unless UCI EvalFile names another file.
pub const BUILTIN_NAME: &str = "g2-384b8-full";
/// The file of the built-in network, byte for byte (for its checksum).
pub const BUILTIN_BYTES: &[u8] = include_bytes!("../nets/g2-384b8-full.onn");

/// The built-in network, read and checked once per process. An error
/// (it should never happen) means the engine evaluates without a network.
pub fn builtin() -> Result<std::sync::Arc<Network>, String> {
    static NET: std::sync::OnceLock<Result<std::sync::Arc<Network>, String>> =
        std::sync::OnceLock::new();
    NET.get_or_init(|| Network::from_bytes(BUILTIN_BYTES).map(std::sync::Arc::new))
        .clone()
}

/// Index of the input for a piece, seen from `perspective`: "own" pieces are
/// those of that side, and for Black the board is mirrored (a1 <-> a8).
#[inline]
pub fn feature(perspective: Color, color: Color, piece: Piece, square: usize) -> usize {
    let (own, square) = match perspective {
        Color::White => (color == Color::White, square),
        Color::Black => (color == Color::Black, square ^ 56),
    };
    let side = if own { 0 } else { 1 };
    (side * 6 + piece as usize) * 64 + square
}

/// The output bucket for a position with `pieces` pieces on the board (both
/// sides, kings included, 2 to 32), with `buckets` buckets: equal groups,
/// (pieces - 2) * buckets / 32, at most buckets - 1. With 8 buckets this is
/// (pieces - 2) / 4: 2 to 5 pieces -> 0, ..., 30 to 32 pieces -> 7. With
/// 1 bucket always 0. Trainer and engine both use this function.
#[inline]
pub fn output_bucket(pieces: u32, buckets: usize) -> usize {
    let groups = buckets.max(1);
    let index = pieces.saturating_sub(2) as usize * groups / MAX_PIECES as usize;
    index.min(groups - 1)
}

/// FNV-1a over the bytes (checksum of the file contents).
pub fn checksum(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    hash
}

/// A network in whole numbers, as the engine uses it.
#[derive(Clone, Debug)]
pub struct Network {
    pub hidden: usize,
    pub buckets: usize,
    /// Quantization of the output weights (see QB_DEFAULT).
    pub qb: i32,
    /// Centipawns for output 1.0, and the correction factor in permille.
    pub eval_scale: i32,
    pub scale_permille: i32,
    w1: Vec<i16>,
    b1: Vec<i16>,
    w2: Vec<i16>,
    b2: Vec<i32>,
}

fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().expect("4 bytes"))
}

impl Network {
    /// Reads and checks an OXQNN002 file: magic, version, inputs, QA, QB,
    /// sizes within the limits, exact length, checksum.
    pub fn from_bytes(bytes: &[u8]) -> Result<Network, String> {
        if bytes.len() < HEADER_BYTES || &bytes[..8] != MAGIC {
            return Err("not a network in the format OXQNN002".into());
        }
        let number = |i: usize| read_u32(bytes, 8 + 4 * i);
        let (version, inputs, hidden, buckets) = (
            number(0),
            number(1) as usize,
            number(2) as usize,
            number(3) as usize,
        );
        let (qa, qb, eval_scale, permille) = (
            number(4) as i32,
            number(5) as i32,
            number(6) as i32,
            number(7) as i32,
        );
        if version != VERSION {
            return Err(format!("network version {version}, expected {VERSION}"));
        }
        if inputs != INPUTS || qa != QA || !QB_RANGE.contains(&qb) {
            return Err(format!(
                "network does not fit: inputs {inputs}, QA {qa}, QB {qb}"
            ));
        }
        if !(1..=MAX_HIDDEN).contains(&hidden) || !(1..=MAX_BUCKETS).contains(&buckets) {
            return Err(format!(
                "network does not fit: width {hidden}, buckets {buckets}"
            ));
        }
        if eval_scale <= 0 || permille <= 0 {
            return Err("network does not fit: scale".into());
        }
        let expected =
            HEADER_BYTES + 2 * (INPUTS * hidden + hidden + buckets * 2 * hidden) + 4 * buckets;
        if bytes.len() != expected {
            return Err(format!(
                "network has {} bytes, expected {expected}",
                bytes.len()
            ));
        }
        let stored = u64::from_le_bytes(
            bytes[HEADER_BYTES - 8..HEADER_BYTES]
                .try_into()
                .expect("8 bytes"),
        );
        if checksum(&bytes[HEADER_BYTES..]) != stored {
            return Err("network checksum does not match (damaged file?)".into());
        }
        let mut at = HEADER_BYTES;
        let mut i16s = |count: usize| {
            let values: Vec<i16> = bytes[at..at + 2 * count]
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&c| i16::from_le_bytes(c))
                .collect();
            at += 2 * count;
            values
        };
        let w1 = i16s(INPUTS * hidden);
        let b1 = i16s(hidden);
        let w2 = i16s(buckets * 2 * hidden);
        let b2 = bytes[at..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| i32::from_le_bytes(c))
            .collect();
        Ok(Network {
            hidden,
            buckets,
            qb,
            eval_scale,
            scale_permille: permille,
            w1,
            b1,
            w2,
            b2,
        })
    }

    /// Writes the network as OXQNN002 (used by `nnue export` and the tests).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut body = Vec::new();
        for v in self.w1.iter().chain(&self.b1).chain(&self.w2) {
            body.extend_from_slice(&v.to_le_bytes());
        }
        for v in &self.b2 {
            body.extend_from_slice(&v.to_le_bytes());
        }
        let mut bytes = Vec::with_capacity(HEADER_BYTES + body.len());
        bytes.extend_from_slice(MAGIC);
        for n in [
            VERSION,
            INPUTS as u32,
            self.hidden as u32,
            self.buckets as u32,
            QA as u32,
            self.qb as u32,
            self.eval_scale as u32,
            self.scale_permille as u32,
        ] {
            bytes.extend_from_slice(&n.to_le_bytes());
        }
        bytes.extend_from_slice(&checksum(&body).to_le_bytes());
        bytes.extend_from_slice(&body);
        bytes
    }

    /// Builds a network from whole-number parts (for `nnue export`): the
    /// lengths must fit `hidden` and `buckets`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        hidden: usize,
        buckets: usize,
        qb: i32,
        eval_scale: i32,
        scale_permille: i32,
        w1: Vec<i16>,
        b1: Vec<i16>,
        w2: Vec<i16>,
        b2: Vec<i32>,
    ) -> Result<Network, String> {
        let fits = w1.len() == INPUTS * hidden
            && b1.len() == hidden
            && w2.len() == buckets * 2 * hidden
            && b2.len() == buckets;
        if !fits || hidden == 0 || buckets == 0 || !QB_RANGE.contains(&qb) {
            return Err("parts do not fit the width, buckets and QB".into());
        }
        Ok(Network {
            hidden,
            buckets,
            qb,
            eval_scale,
            scale_permille,
            w1,
            b1,
            w2,
            b2,
        })
    }

    /// The whole-number parts: first layer weights and biases, output
    /// weights and biases (for checks against the trainer).
    pub fn parts(&self) -> (&[i16], &[i16], &[i16], &[i32]) {
        (&self.w1, &self.b1, &self.w2, &self.b2)
    }

    /// The accumulator of a position computed from scratch: for White's and
    /// Black's view, the first layer before the activation.
    pub fn refresh(&self, pos: &Position) -> Accumulator {
        let mut acc = Accumulator {
            white: self.b1.clone(),
            black: self.b1.clone(),
        };
        for sq in 0..64usize {
            if let Some((color, piece)) = pos.piece_at(sq as Square) {
                acc.add(
                    self,
                    feature(Color::White, color, piece, sq),
                    feature(Color::Black, color, piece, sq),
                );
            }
        }
        acc
    }

    /// The evaluation in centipawns from the side to move, from an
    /// accumulator of `pos` (whole numbers; see the module documentation).
    pub fn evaluate_with(&self, acc: &Accumulator, side: Color, pieces: u32) -> i32 {
        let (stm, other) = match side {
            Color::White => (&acc.white, &acc.black),
            Color::Black => (&acc.black, &acc.white),
        };
        let bucket = output_bucket(pieces, self.buckets);
        let weights = &self.w2[bucket * 2 * self.hidden..][..2 * self.hidden];
        let (w_stm, w_other) = weights.split_at(self.hidden);
        let sum = simd::screlu_dot(stm, w_stm) + simd::screlu_dot(other, w_other);
        // output = (sum / QA + b2) / (QA * qb); cp = output * scale.
        let raw = sum / i64::from(QA) + i64::from(self.b2[bucket]);
        let cp = raw * i64::from(self.eval_scale) * i64::from(self.scale_permille)
            / (i64::from(QA * self.qb) * 1000);
        cp as i32
    }

    /// The evaluation of a position (accumulator from scratch).
    pub fn evaluate(&self, pos: &Position) -> i32 {
        let acc = self.refresh(pos);
        self.evaluate_with(&acc, pos.side, pos.all().count_ones())
    }

    /// Warnings about a network that loads but does not look like a chess
    /// evaluation: the start position should be close to 0, and the start
    /// position without White's queen clearly worse for White.
    pub fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        let start = self.evaluate(&Position::start());
        if start.abs() > 100 {
            warnings.push(format!("start position {start:+} cp (expected at most ±100)"));
        }
        let no_queen = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1";
        let without = Position::from_fen(no_queen).map_or(0, |p| self.evaluate(&p));
        if without >= -200 {
            warnings.push(format!(
                "start position without the white queen {without:+} cp (expected clearly below 0)"
            ));
        }
        warnings
    }

    /// The first layer weights of one input.
    fn row(&self, feature: usize) -> &[i16] {
        &self.w1[feature * self.hidden..][..self.hidden]
    }
}

/// The first layer of a position, for White's and Black's view; any width.
#[derive(Clone, Debug, PartialEq)]
pub struct Accumulator {
    pub white: Vec<i16>,
    pub black: Vec<i16>,
}

impl Accumulator {
    /// Adds the rows of one piece (its input seen by White and by Black).
    pub fn add(&mut self, net: &Network, white_feature: usize, black_feature: usize) {
        simd::add(&mut self.white, net.row(white_feature));
        simd::add(&mut self.black, net.row(black_feature));
    }

    /// Removes the rows of one piece.
    pub fn remove(&mut self, net: &Network, white_feature: usize, black_feature: usize) {
        simd::sub(&mut self.white, net.row(white_feature));
        simd::sub(&mut self.black, net.row(black_feature));
    }

    /// Makes this the accumulator of `to`, given that it is the accumulator
    /// of `from`: only the pieces that differ are removed and added. This
    /// covers every kind of move (captures, castling, en passant,
    /// promotions) and the null move (nothing differs).
    pub fn update(&mut self, net: &Network, from: &Position, to: &Position) {
        for color in [Color::White, Color::Black] {
            for piece in Piece::ALL {
                let (before, after) = (from.pieces(color, piece), to.pieces(color, piece));
                for sq in squares(before & !after) {
                    let sq = sq as usize;
                    self.remove(
                        net,
                        feature(Color::White, color, piece, sq),
                        feature(Color::Black, color, piece, sq),
                    );
                }
                for sq in squares(after & !before) {
                    let sq = sq as usize;
                    self.add(
                        net,
                        feature(Color::White, color, piece, sq),
                        feature(Color::Black, color, piece, sq),
                    );
                }
            }
        }
    }

    /// Copies another accumulator of the same width (no new memory).
    pub fn copy_from(&mut self, other: &Accumulator) {
        self.white.copy_from_slice(&other.white);
        self.black.copy_from_slice(&other.black);
    }
}

/// The two hot loops: adding a row to an accumulator, and the output sum
/// with SCReLU. AVX2 when the processor has it, plain loops otherwise; the
/// results are exactly the same (16-bit additions wrap around in both).
pub mod simd {
    use super::QA;

    /// Setting this environment variable (to anything) turns AVX2 off, to
    /// measure the plain loops: `$env:OXIGEM_NO_AVX2 = '1'`.
    pub const NO_AVX2_VARIABLE: &str = "OXIGEM_NO_AVX2";

    /// Whether the fast loops are used: the processor has AVX2 and it is not
    /// turned off (checked once per program run).
    pub fn uses_avx2() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            has_avx2()
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn has_avx2() -> bool {
        static AVX2: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
            std::arch::is_x86_feature_detected!("avx2")
                && std::env::var_os(NO_AVX2_VARIABLE).is_none()
        });
        *AVX2
    }

    pub fn add(acc: &mut [i16], row: &[i16]) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: the processor has AVX2 (checked above).
            return unsafe { avx2::add(acc, row) };
        }
        scalar::add(acc, row);
    }

    pub fn sub(acc: &mut [i16], row: &[i16]) {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: the processor has AVX2 (checked above).
            return unsafe { avx2::sub(acc, row) };
        }
        scalar::sub(acc, row);
    }

    /// Sum of clamp(a, 0, QA)^2 * w over an accumulator half and its output
    /// weights.
    pub fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
        #[cfg(target_arch = "x86_64")]
        if has_avx2() {
            // SAFETY: the processor has AVX2 (checked above).
            return unsafe { avx2::screlu_dot(acc, weights) };
        }
        scalar::screlu_dot(acc, weights)
    }

    /// The plain loops: the fallback, and the reference for the tests.
    pub mod scalar {
        use super::QA;

        pub fn add(acc: &mut [i16], row: &[i16]) {
            for (a, w) in acc.iter_mut().zip(row) {
                *a = a.wrapping_add(*w);
            }
        }

        pub fn sub(acc: &mut [i16], row: &[i16]) {
            for (a, w) in acc.iter_mut().zip(row) {
                *a = a.wrapping_sub(*w);
            }
        }

        pub fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
            acc.iter()
                .zip(weights)
                .map(|(a, w)| {
                    let v = i64::from((*a).clamp(0, QA as i16));
                    v * v * i64::from(*w)
                })
                .sum()
        }
    }

    /// AVX2: 16 numbers per step for the rows, 8 for the output sum. Every
    /// product v * v * w fits into 32 bits (at most 255^2 * 32767), and the
    /// products are summed in 64 bits, so nothing can overflow.
    #[cfg(target_arch = "x86_64")]
    pub mod avx2 {
        use super::{QA, scalar};
        use std::arch::x86_64::*;

        /// # Safety
        /// The processor must have AVX2.
        #[target_feature(enable = "avx2")]
        pub unsafe fn add(acc: &mut [i16], row: &[i16]) {
            let n = acc.len().min(row.len());
            let whole = n / 16 * 16;
            for i in (0..whole).step_by(16) {
                // SAFETY: i + 16 <= n; unaligned loads and stores.
                unsafe {
                    let a = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
                    let w = _mm256_loadu_si256(row.as_ptr().add(i).cast());
                    _mm256_storeu_si256(acc.as_mut_ptr().add(i).cast(), _mm256_add_epi16(a, w));
                }
            }
            scalar::add(&mut acc[whole..n], &row[whole..n]);
        }

        /// # Safety
        /// The processor must have AVX2.
        #[target_feature(enable = "avx2")]
        pub unsafe fn sub(acc: &mut [i16], row: &[i16]) {
            let n = acc.len().min(row.len());
            let whole = n / 16 * 16;
            for i in (0..whole).step_by(16) {
                // SAFETY: i + 16 <= n; unaligned loads and stores.
                unsafe {
                    let a = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
                    let w = _mm256_loadu_si256(row.as_ptr().add(i).cast());
                    _mm256_storeu_si256(acc.as_mut_ptr().add(i).cast(), _mm256_sub_epi16(a, w));
                }
            }
            scalar::sub(&mut acc[whole..n], &row[whole..n]);
        }

        /// # Safety
        /// The processor must have AVX2.
        #[target_feature(enable = "avx2")]
        pub unsafe fn screlu_dot(acc: &[i16], weights: &[i16]) -> i64 {
            let n = acc.len().min(weights.len());
            let whole = n / 8 * 8;
            let zero = _mm256_setzero_si256();
            let qa = _mm256_set1_epi32(QA);
            let mut sum = _mm256_setzero_si256();
            for i in (0..whole).step_by(8) {
                // SAFETY: i + 8 <= n; unaligned loads of 8 numbers.
                let (a, w) = unsafe {
                    (
                        _mm_loadu_si128(acc.as_ptr().add(i).cast()),
                        _mm_loadu_si128(weights.as_ptr().add(i).cast()),
                    )
                };
                let v = _mm256_min_epi32(_mm256_max_epi32(_mm256_cvtepi16_epi32(a), zero), qa);
                let product =
                    _mm256_mullo_epi32(_mm256_mullo_epi32(v, v), _mm256_cvtepi16_epi32(w));
                let low = _mm256_cvtepi32_epi64(_mm256_castsi256_si128(product));
                let high = _mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(product));
                sum = _mm256_add_epi64(sum, _mm256_add_epi64(low, high));
            }
            let mut lanes = [0i64; 4];
            // SAFETY: lanes has room for four 64-bit numbers.
            unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum) };
            lanes.iter().sum::<i64>() + scalar::screlu_dot(&acc[whole..n], &weights[whole..n])
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::movegen::legal_moves;
    use crate::types::next_random;

    /// The built-in network loads, has the expected shape and looks like a
    /// chess evaluation.
    #[test]
    fn builtin_network_loads() {
        let net = builtin().expect("built-in network");
        assert_eq!((net.hidden, net.buckets, net.qb), (384, 8, QB_DEFAULT));
        assert!(net.warnings().is_empty(), "{:?}", net.warnings());
    }

    fn tiny(hidden: usize, buckets: usize) -> Network {
        let mut state = 12345u64;
        let mut value = |limit: i32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % (2 * limit as u64 + 1)) as i32 - limit
        };
        let w1 = (0..INPUTS * hidden).map(|_| value(40) as i16).collect();
        let b1 = (0..hidden).map(|_| value(60) as i16).collect();
        let w2 = (0..buckets * 2 * hidden)
            .map(|_| value(120) as i16)
            .collect();
        let b2 = (0..buckets).map(|_| value(2000)).collect();
        Network::from_parts(hidden, buckets, QB_DEFAULT, 400, 1000, w1, b1, w2, b2).unwrap()
    }

    #[test]
    fn buckets_at_the_edges() {
        assert_eq!(output_bucket(2, 8), 0);
        assert_eq!(output_bucket(5, 8), 0);
        assert_eq!(output_bucket(6, 8), 1);
        assert_eq!(output_bucket(29, 8), 6);
        assert_eq!(output_bucket(30, 8), 7);
        assert_eq!(output_bucket(32, 8), 7);
        for pieces in 2..=32 {
            assert_eq!(output_bucket(pieces, 1), 0);
            assert_eq!(output_bucket(pieces, 8), ((pieces - 2) / 4).min(7) as usize);
        }
    }

    #[test]
    fn file_round_trip_and_checks() {
        let net = tiny(16, 8);
        let bytes = net.to_bytes();
        let back = Network::from_bytes(&bytes).unwrap();
        assert_eq!((back.hidden, back.buckets), (16, 8));
        assert_eq!(back.to_bytes(), bytes);
        let pos = Position::start();
        assert_eq!(back.evaluate(&pos), net.evaluate(&pos));
        // A changed byte, a short file, another magic: refused.
        let mut broken = bytes.clone();
        *broken.last_mut().unwrap() ^= 1;
        assert!(
            Network::from_bytes(&broken)
                .unwrap_err()
                .contains("checksum")
        );
        assert!(Network::from_bytes(&bytes[..bytes.len() - 2]).is_err());
        let mut other = bytes.clone();
        other[7] = b'1';
        assert!(Network::from_bytes(&other).is_err());
    }

    #[test]
    fn mirrored_position_gives_the_same_value() {
        let net = tiny(8, 8);
        let a =
            Position::from_fen("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3")
                .unwrap();
        let b =
            Position::from_fen("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/2N5/PPPP1PPP/R1BQKBNR b KQkq - 2 3")
                .unwrap();
        assert_eq!(net.evaluate(&a), net.evaluate(&b));
    }

    #[test]
    fn remove_undoes_add() {
        let net = tiny(8, 1);
        let pos = Position::start();
        let before = net.refresh(&pos);
        let mut acc = before.clone();
        let (w, b) = (
            feature(Color::White, Color::White, Piece::Queen, 27),
            feature(Color::Black, Color::White, Piece::Queen, 27),
        );
        acc.add(&net, w, b);
        assert_ne!(acc, before);
        acc.remove(&net, w, b);
        assert_eq!(acc, before);
    }

    #[test]
    fn avx2_gives_exactly_the_plain_numbers() {
        let mut state = 777u64;
        let mut value = || (next_random(&mut state) % 65536) as u16 as i16;
        // Odd lengths check the rest after the 16 and 8 wide steps.
        for len in [1usize, 7, 8, 15, 16, 31, 256, 512, 515] {
            let acc: Vec<i16> = (0..len).map(|_| value()).collect();
            let row: Vec<i16> = (0..len).map(|_| value()).collect();
            let mut plain = acc.clone();
            simd::scalar::add(&mut plain, &row);
            let mut fast = acc.clone();
            simd::add(&mut fast, &row);
            assert_eq!(fast, plain);
            simd::scalar::sub(&mut plain, &row);
            simd::sub(&mut fast, &row);
            assert_eq!((&fast, &plain), (&acc, &acc));
            // Extreme weights; accumulators far outside 0..QA.
            let mut weights = row.clone();
            weights[0] = i16::MAX;
            let mut big = acc.clone();
            big[0] = QA as i16;
            assert_eq!(
                simd::screlu_dot(&big, &weights),
                simd::scalar::screlu_dot(&big, &weights)
            );
        }
    }

    /// The built-in network on many real positions (random games from all
    /// perft positions): AVX2 and the plain loops give exactly the same
    /// accumulators and evaluations, also after incremental updates.
    #[test]
    fn avx2_equals_plain_with_the_builtin_network() {
        let net = builtin().unwrap();
        let plain_refresh = |pos: &Position| {
            let mut white = net.b1.clone();
            let mut black = net.b1.clone();
            for sq in 0..64usize {
                if let Some((color, piece)) = pos.piece_at(sq as Square) {
                    simd::scalar::add(&mut white, net.row(feature(Color::White, color, piece, sq)));
                    simd::scalar::add(&mut black, net.row(feature(Color::Black, color, piece, sq)));
                }
            }
            Accumulator { white, black }
        };
        let plain_evaluate = |acc: &Accumulator, pos: &Position| {
            let (stm, other) = match pos.side {
                Color::White => (&acc.white, &acc.black),
                Color::Black => (&acc.black, &acc.white),
            };
            let bucket = output_bucket(pos.all().count_ones(), net.buckets);
            let weights = &net.w2[bucket * 2 * net.hidden..][..2 * net.hidden];
            let (w_stm, w_other) = weights.split_at(net.hidden);
            let sum = simd::scalar::screlu_dot(stm, w_stm) + simd::scalar::screlu_dot(other, w_other);
            let raw = sum / i64::from(QA) + i64::from(net.b2[bucket]);
            (raw * i64::from(net.eval_scale) * i64::from(net.scale_permille)
                / (i64::from(QA * net.qb) * 1000)) as i32
        };
        let mut state = 99u64;
        let mut checked = 0;
        for (_, fen, _) in crate::perft::CASES {
            for _ in 0..20 {
                let mut pos = Position::from_fen(fen).unwrap();
                let mut acc = net.refresh(&pos);
                for _ in 0..80 {
                    let plain = plain_refresh(&pos);
                    assert_eq!(acc, plain, "{}", pos.to_fen());
                    assert_eq!(
                        net.evaluate_with(&acc, pos.side, pos.all().count_ones()),
                        plain_evaluate(&plain, &pos),
                        "{}",
                        pos.to_fen()
                    );
                    checked += 1;
                    let moves = legal_moves(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    let mv = moves[(next_random(&mut state) % moves.len() as u64) as usize];
                    let next = pos.make_move(mv).unwrap();
                    acc.update(&net, &pos, &next);
                    pos = next;
                }
            }
        }
        assert!(checked > 5000, "{checked}");
    }

    /// Random games from the perft positions (castling, en passant,
    /// promotions) with null moves in between: the updated accumulator is
    /// always exactly the one computed from scratch.
    #[test]
    fn update_equals_refresh() {
        let net = tiny(24, 8);
        let mut state = 4242u64;
        for (_, fen, _) in crate::perft::CASES {
            for _ in 0..4 {
                let mut pos = Position::from_fen(fen).unwrap();
                let mut acc = net.refresh(&pos);
                for step in 0..60 {
                    let next = if step % 9 == 8 && !pos.in_check(pos.side) {
                        pos.make_null_move()
                    } else {
                        let moves = legal_moves(&pos);
                        if moves.is_empty() {
                            break;
                        }
                        let mv = moves[(next_random(&mut state) % moves.len() as u64) as usize];
                        pos.make_move(mv).unwrap()
                    };
                    acc.update(&net, &pos, &next);
                    assert_eq!(acc, net.refresh(&next), "{}", next.to_fen());
                    pos = next;
                }
            }
        }
    }
}

//! The network: 768 inputs -> `hidden` neurons for each side -> `buckets`
//! outputs; the output bucket is chosen by the number of pieces on the board.
//!
//! Inputs: one per (piece, color, square), seen from one side: "own" pieces
//! are those of that side, and for Black the board is mirrored (a1 <-> a8),
//! so that both sides look at the board the same way. The same first layer
//! (feature transformer) is used for both sides; the output layer sees the
//! side to move first, then the other side. The input numbering and the
//! bucket rule are those of the engine (`engine::nnue`), so trainer and
//! engine can never differ there.
//!
//! Activation: SCReLU, clamp(x, 0, 1)^2. Output: one number; the evaluation
//! in centipawns is output * EVAL_SCALE.

use engine::nnue::{self as shared, output_bucket};
use engine::types::{Color, Piece};
use std::fs;
use std::io::Write;
use std::path::Path;

pub const INPUTS: usize = shared::INPUTS;
/// Width of the hidden layer and number of output buckets by default.
pub const DEFAULT_HIDDEN: usize = 256;
pub const DEFAULT_BUCKETS: usize = 1;
/// Output 1.0 means this many centipawns.
pub const EVAL_SCALE: f32 = 400.0;
/// At most 32 pieces, so at most 32 active inputs per side.
pub const MAX_ACTIVE: usize = 32;
/// Float file formats: 01 (width in the header, always 1 output, e.g. the
/// net probe18m) and 02 (width and number of buckets in the header).
const MAGIC_V1: &[u8; 8] = b"OXNNUE01";
const MAGIC_V2: &[u8; 8] = b"OXNNUE02";

pub use shared::feature;

/// The active inputs of a position, for the side to move and the other side.
#[derive(Clone, Copy)]
pub struct Features {
    pub stm: [u16; MAX_ACTIVE],
    pub other: [u16; MAX_ACTIVE],
    /// Number of pieces on the board (= active inputs per side).
    pub count: usize,
}

impl Features {
    /// `pieces`: (square, color, piece) of every piece on the board.
    pub fn new(side: Color, pieces: impl Iterator<Item = (usize, Color, Piece)>) -> Features {
        let mut features = Features {
            stm: [0; MAX_ACTIVE],
            other: [0; MAX_ACTIVE],
            count: 0,
        };
        let other = match side {
            Color::White => Color::Black,
            Color::Black => Color::White,
        };
        for (square, color, piece) in pieces.take(MAX_ACTIVE) {
            features.stm[features.count] = feature(side, color, piece, square) as u16;
            features.other[features.count] = feature(other, color, piece, square) as u16;
            features.count += 1;
        }
        features
    }
}

#[inline]
fn screlu(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    c * c
}

/// All weights as floats, in one vector so that the optimizer can treat
/// them alike: first layer weights (INPUTS x hidden, row per input), first
/// layer biases (hidden), output weights (buckets x 2 x hidden: per bucket
/// side to move, then the other side), output biases (buckets).
#[derive(Clone)]
pub struct Network {
    pub hidden: usize,
    pub buckets: usize,
    pub params: Vec<f32>,
}

/// What the forward pass keeps for the backward pass; reused from position
/// to position (no allocation per position while training).
pub struct Activations {
    pub stm: Vec<f32>,
    pub other: Vec<f32>,
    pub output: f32,
    pub bucket: usize,
    d_stm: Vec<f32>,
    d_other: Vec<f32>,
}

impl Activations {
    pub fn new(hidden: usize) -> Activations {
        Activations {
            stm: vec![0.0; hidden],
            other: vec![0.0; hidden],
            output: 0.0,
            bucket: 0,
            d_stm: vec![0.0; hidden],
            d_other: vec![0.0; hidden],
        }
    }
}

impl Network {
    /// Offsets of the parts in `params` (the first layer weights start at 0).
    pub fn b1(&self) -> usize {
        INPUTS * self.hidden
    }
    pub fn w2(&self) -> usize {
        self.b1() + self.hidden
    }
    pub fn b2(&self) -> usize {
        self.w2() + self.buckets * 2 * self.hidden
    }
    pub fn param_count(hidden: usize, buckets: usize) -> usize {
        INPUTS * hidden + hidden + buckets * 2 * hidden + buckets
    }

    /// Small random start weights (fixed seed: training is repeatable).
    pub fn random(seed: u64, hidden: usize, buckets: usize) -> Network {
        let mut state = seed | 1;
        let mut uniform = |limit: f32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 11) as f32 / (1u64 << 53) as f32 * 2.0 - 1.0) * limit
        };
        let mut net = Network {
            hidden,
            buckets,
            params: vec![0.0; Network::param_count(hidden, buckets)],
        };
        let (b1, w2, b2) = (net.b1(), net.w2(), net.b2());
        // About 30 inputs are active: their sum should start small.
        for w in &mut net.params[..b1] {
            *w = uniform(0.15);
        }
        let output_limit = 1.0 / (2.0 * hidden as f32).sqrt();
        for w in &mut net.params[w2..b2] {
            *w = uniform(output_limit);
        }
        net
    }

    /// The bucket of a position with these inputs (`engine::nnue` rule).
    pub fn bucket(&self, f: &Features) -> usize {
        output_bucket(f.count as u32, self.buckets)
    }

    pub fn forward_into(&self, f: &Features, act: &mut Activations) {
        let p = &self.params;
        let h = self.hidden;
        let b1 = &p[self.b1()..self.b1() + h];
        act.stm.copy_from_slice(b1);
        act.other.copy_from_slice(b1);
        for i in 0..f.count {
            let row = &p[f.stm[i] as usize * h..][..h];
            for (a, w) in act.stm.iter_mut().zip(row) {
                *a += w;
            }
            let row = &p[f.other[i] as usize * h..][..h];
            for (a, w) in act.other.iter_mut().zip(row) {
                *a += w;
            }
        }
        act.bucket = self.bucket(f);
        let weights = &p[self.w2() + act.bucket * 2 * h..][..2 * h];
        let (w_stm, w_other) = weights.split_at(h);
        let mut output = p[self.b2() + act.bucket];
        for j in 0..h {
            output += screlu(act.stm[j]) * w_stm[j] + screlu(act.other[j]) * w_other[j];
        }
        act.output = output;
    }

    pub fn forward(&self, f: &Features) -> Activations {
        let mut act = Activations::new(self.hidden);
        self.forward_into(f, &mut act);
        act
    }

    /// Evaluation in centipawns from the side to move.
    pub fn eval_cp(&self, f: &Features) -> f32 {
        self.forward(f).output * EVAL_SCALE
    }

    /// Adds the gradient of the loss to `grad`, given d(loss)/d(output).
    /// Only the output weights and bias of the position's bucket change.
    pub fn backward(&self, f: &Features, act: &mut Activations, d_out: f32, grad: &mut [f32]) {
        let p = &self.params;
        let h = self.hidden;
        let out = self.w2() + act.bucket * 2 * h;
        grad[self.b2() + act.bucket] += d_out;
        let (w_stm, w_other) = p[out..out + 2 * h].split_at(h);
        {
            let (g_stm, g_other) = grad[out..out + 2 * h].split_at_mut(h);
            for j in 0..h {
                let (s, o) = (act.stm[j], act.other[j]);
                g_stm[j] += d_out * screlu(s);
                g_other[j] += d_out * screlu(o);
                // d/dx clamp(x,0,1)^2 = 2x inside (0, 1), else 0.
                act.d_stm[j] = if s > 0.0 && s < 1.0 {
                    d_out * w_stm[j] * 2.0 * s
                } else {
                    0.0
                };
                act.d_other[j] = if o > 0.0 && o < 1.0 {
                    d_out * w_other[j] * 2.0 * o
                } else {
                    0.0
                };
            }
        }
        let b1 = self.b1();
        for (g, (a, b)) in grad[b1..b1 + h]
            .iter_mut()
            .zip(act.d_stm.iter().zip(&act.d_other))
        {
            *g += a + b;
        }
        for i in 0..f.count {
            let row = &mut grad[f.stm[i] as usize * h..][..h];
            for (g, d) in row.iter_mut().zip(&act.d_stm) {
                *g += d;
            }
            let row = &mut grad[f.other[i] as usize * h..][..h];
            for (g, d) in row.iter_mut().zip(&act.d_other) {
                *g += d;
            }
        }
    }

    /// Saves the float network as OXNNUE02: magic, hidden, inputs, buckets
    /// (u32 each), then all parameters (little endian f32) in the order
    /// described at `Network`.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        if let Some(dir) = path.parent() {
            fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let mut bytes = Vec::with_capacity(20 + self.params.len() * 4);
        bytes.extend_from_slice(MAGIC_V2);
        for n in [self.hidden, INPUTS, self.buckets] {
            bytes.extend_from_slice(&(n as u32).to_le_bytes());
        }
        for p in &self.params {
            bytes.extend_from_slice(&p.to_le_bytes());
        }
        let mut file = fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        file.write_all(&bytes).map_err(|e| e.to_string())
    }

    /// Loads OXNNUE02, or the older OXNNUE01 (width from the header, one
    /// output), e.g. the probe network probe18m.
    pub fn load(path: &Path) -> Result<Network, String> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Network::from_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Network, String> {
        let number = |at: usize| {
            bytes
                .get(at..at + 4)
                .map(|b| u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
        };
        let (hidden, inputs, buckets, header) = match bytes.get(..8) {
            Some(m) if m == MAGIC_V1 => (number(8), number(12), Some(1), 16),
            Some(m) if m == MAGIC_V2 => (number(8), number(12), number(16), 20),
            _ => return Err("not a trainer network file".into()),
        };
        let (Some(hidden), Some(inputs), Some(buckets)) = (hidden, inputs, buckets) else {
            return Err("network file too short".into());
        };
        if inputs != INPUTS
            || !(1..=shared::MAX_HIDDEN).contains(&hidden)
            || !(1..=shared::MAX_BUCKETS).contains(&buckets)
        {
            return Err(format!(
                "network does not fit: inputs {inputs}, width {hidden}, buckets {buckets}"
            ));
        }
        if bytes.len() != header + Network::param_count(hidden, buckets) * 4 {
            return Err("network file has the wrong length".into());
        }
        let params = bytes[header..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        Ok(Network {
            hidden,
            buckets,
            params,
        })
    }

    /// The float network with exactly the weights of an engine network
    /// (to tell rounding of the weights from errors in the computation).
    pub fn from_quantized(engine_net: &shared::Network) -> Network {
        let (qa, qb) = (shared::QA as f32, engine_net.qb as f32);
        let (w1, b1, w2, b2) = engine_net.parts();
        let mut params: Vec<f32> = w1.iter().chain(b1).map(|&w| f32::from(w) / qa).collect();
        params.extend(w2.iter().map(|&w| f32::from(w) / qb));
        params.extend(b2.iter().map(|&b| b as f32 / (qa * qb)));
        Network {
            hidden: engine_net.hidden,
            buckets: engine_net.buckets,
            params,
        }
    }

    /// The network in whole numbers for the engine (format OXQNN002):
    /// first layer x QA, output weights x `qb`, output biases x QA x `qb`.
    /// `scale_permille` corrects the evaluation scale (1000 = none).
    pub fn quantize(&self, qb: i32, scale_permille: i32) -> Result<shared::Network, String> {
        let qa = shared::QA as f32;
        let q = qb as f32;
        let to_i16 = |x: f32| (x.round().clamp(i16::MIN as f32, i16::MAX as f32)) as i16;
        let p = &self.params;
        let w1 = p[..self.b1()].iter().map(|&w| to_i16(w * qa)).collect();
        let b1 = p[self.b1()..self.w2()]
            .iter()
            .map(|&w| to_i16(w * qa))
            .collect();
        let w2 = p[self.w2()..self.b2()]
            .iter()
            .map(|&w| to_i16(w * q))
            .collect();
        let b2 = p[self.b2()..]
            .iter()
            .map(|&b| (b * qa * q).round() as i32)
            .collect();
        shared::Network::from_parts(
            self.hidden,
            self.buckets,
            qb,
            EVAL_SCALE as i32,
            scale_permille,
            w1,
            b1,
            w2,
            b2,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::position::Position;

    fn sample() -> Features {
        Features::new(
            Color::White,
            [
                (4, Color::White, Piece::King),
                (12, Color::White, Piece::Pawn),
                (60, Color::Black, Piece::King),
                (27, Color::Black, Piece::Queen),
            ]
            .into_iter(),
        )
    }

    pub fn features_of(pos: &Position) -> Features {
        let pieces = (0..64usize).filter_map(|sq| pos.piece_at(sq as _).map(|(c, p)| (sq, c, p)));
        Features::new(pos.side, pieces)
    }

    #[test]
    fn mirrored_positions_get_the_same_inputs() {
        // White king e1 seen by White = black king e8 seen by Black.
        assert_eq!(
            feature(Color::White, Color::White, Piece::King, 4),
            feature(Color::Black, Color::Black, Piece::King, 60)
        );
        assert_ne!(
            feature(Color::White, Color::White, Piece::King, 4),
            feature(Color::White, Color::Black, Piece::King, 4)
        );
    }

    /// The backward pass must agree with small changes of the weights, for
    /// several widths and bucket counts.
    #[test]
    fn gradient_matches_numbers() {
        for (hidden, buckets) in [(256, 1), (16, 8), (8, 8)] {
            let mut net = Network::random(7, hidden, buckets);
            // Move the first layer into the region where SCReLU is not flat.
            let b1 = net.b1();
            for b in &mut net.params[b1..b1 + hidden] {
                *b = 0.4;
            }
            let f = sample();
            let mut act = net.forward(&f);
            let bucket = act.bucket;
            assert_eq!(bucket, output_bucket(4, buckets));
            let mut grad = vec![0.0; net.params.len()];
            net.backward(&f, &mut act, 1.0, &mut grad);
            let out = net.w2() + bucket * 2 * hidden;
            let index = [
                f.stm[1] as usize * hidden + 3,
                b1 + 5,
                out + 7,
                out + hidden + 2,
                net.b2() + bucket,
            ];
            for &i in &index {
                let h = 1e-3;
                let mut plus = net.clone();
                plus.params[i] += h;
                let mut minus = net.clone();
                minus.params[i] -= h;
                let numeric = (plus.forward(&f).output - minus.forward(&f).output) / (2.0 * h);
                assert!(
                    (numeric - grad[i]).abs() < 1e-2 * (1.0 + numeric.abs()),
                    "{hidden}/{buckets} {i}: {numeric} vs {}",
                    grad[i]
                );
            }
            // Other buckets' outputs get no gradient.
            if buckets > 1 {
                let other = (bucket + 1) % buckets;
                assert_eq!(grad[net.b2() + other], 0.0);
            }
        }
    }

    #[test]
    fn saves_and_loads_all_sizes() {
        for (hidden, buckets) in [(256, 1), (512, 8), (16, 8)] {
            let net = Network::random(3, hidden, buckets);
            let path = std::env::temp_dir().join(format!(
                "oxigem-net-{}-{hidden}-{buckets}.nnue",
                std::process::id()
            ));
            net.save(&path).unwrap();
            let back = Network::load(&path).unwrap();
            assert_eq!((back.hidden, back.buckets), (hidden, buckets));
            assert_eq!(back.params, net.params);
            fs::remove_file(&path).unwrap();
        }
    }

    /// An old OXNNUE01 file (width 256, one output, like probe18m) loads.
    #[test]
    fn old_format_loads() {
        let net = Network::random(5, 256, 1);
        let mut bytes = Vec::new();
        bytes.extend_from_slice(MAGIC_V1);
        bytes.extend_from_slice(&256u32.to_le_bytes());
        bytes.extend_from_slice(&(INPUTS as u32).to_le_bytes());
        for p in &net.params {
            bytes.extend_from_slice(&p.to_le_bytes());
        }
        let back = Network::from_bytes(&bytes).unwrap();
        assert_eq!((back.hidden, back.buckets), (256, 1));
        assert_eq!(back.params, net.params);
    }

    /// The probe network probe18m (OXNNUE01, width 256, one output) still
    /// loads, gives the values of its probe run, and after the export the
    /// engine gives the same within a few cp. It is not in Git: the test
    /// looks for it in nnue/netze (also of the main folder) and is skipped
    /// with a note if it is missing.
    #[test]
    fn probe18m_still_loads() {
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        let places = [
            here.join("netze/probe18m.nnue"),
            here.join("../../../../nnue/netze/probe18m.nnue"),
        ];
        let Some(path) = places.iter().find(|p| p.exists()) else {
            println!("probe18m.nnue not found: test skipped");
            return;
        };
        let net = Network::load(path).unwrap();
        assert_eq!((net.hidden, net.buckets), (256, 1));
        let engine_net = engine::nnue::Network::from_bytes(
            &net.quantize(engine::nnue::QB_DEFAULT, 1000)
                .unwrap()
                .to_bytes(),
        )
        .unwrap();
        // Values measured with `nnue eval` when the probe network was trained.
        for (fen, expected) in [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                32.0,
            ),
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
                -1180.0,
            ),
            (
                "r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                436.0,
            ),
        ] {
            let pos = Position::from_fen(fen).unwrap();
            let float = net.eval_cp(&features_of(&pos));
            assert!((float - expected).abs() < 0.5, "{fen}: {float}");
            assert!(
                (engine_net.evaluate(&pos) as f32 - float).abs() <= 4.0,
                "{fen}"
            );
        }
    }

    /// Trainer and engine on real positions: the trained
    /// probe network on 20,000 positions behind its training range
    /// (`--skip 18000000`), trainer (floats) against the engine (export,
    /// whole numbers, AVX2 if there). Skipped if the network or the data
    /// are missing (neither is in Git).
    ///
    /// With the engine's rounded weights the trainer computes the same up
    /// to 1 cp (only the whole-number division): the engine computes
    /// exactly. The rest is the rounding of the weights. Measured: QB 64
    /// mean 12.0 / at most 58.9 cp, QB 256 2.7 / 16.0, QB 1024 2.2 / 10.5;
    /// the bounds below guard against getting worse.
    #[test]
    fn trained_network_agrees_with_the_engine_on_real_positions() {
        let here = Path::new(env!("CARGO_MANIFEST_DIR"));
        let (net_path, data) = (here.join("netze/probe18m.nnue"), here.join("../daten"));
        if !net_path.exists() || !data.exists() {
            println!("probe18m.nnue or daten missing: test skipped");
            return;
        }
        agreement(&net_path, &data, 18_000_000, true);
    }

    /// The same measurement for any trained network, on request:
    ///   $env:OXIGEM_NET = "PATH\NET.nnue"; $env:OXIGEM_SKIP = "100000000"
    ///   cargo test --release -- --ignored --nocapture measure_agreement
    /// Only the exactness is required here; the rounding is reported.
    #[test]
    #[ignore = "measurement on request (OXIGEM_NET, OXIGEM_SKIP)"]
    fn measure_agreement() {
        let net = std::env::var("OXIGEM_NET").expect("OXIGEM_NET: path of a .nnue file");
        let skip = std::env::var("OXIGEM_SKIP").map_or(0, |s| s.parse().expect("OXIGEM_SKIP"));
        let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("../daten");
        agreement(Path::new(&net), &data, skip, false);
    }

    /// Trainer (floats) against the engine (export with QB 64, 256 and 1024)
    /// on 20,000 positions behind the first `skip` of `data`. Always checks
    /// that the engine computes exactly (with the rounded weights at most
    /// 1.5 cp apart); `bounds` also checks the rounding for probe18m.
    fn agreement(net_path: &Path, data: &Path, skip: u64, bounds: bool) {
        let net = Network::load(net_path).unwrap();
        println!(
            "{}: width {}, buckets {}, positions after the first {skip}",
            net_path.display(),
            net.hidden,
            net.buckets
        );
        let records = crate::data::load(&[data.to_path_buf()], skip, Some(20_000)).unwrap();
        let positions: Vec<Position> = records
            .iter()
            .map(|raw| {
                let record = engine::datagen::Record::from_bytes(raw).unwrap();
                Position::from_fen(&record.fen()).unwrap()
            })
            .collect();
        for qb in [64, 256, 1024] {
            let engine_net = engine::nnue::Network::from_bytes(
                &net.quantize(qb, 1000).unwrap().to_bytes(),
            )
            .unwrap();
            let same = Network::from_quantized(&engine_net);
            let (mut sum, mut worst, mut exact) = (0.0f64, 0.0f32, 0.0f32);
            for pos in &positions {
                let whole = engine_net.evaluate(pos) as f32;
                let difference = (whole - net.eval_cp(&features_of(pos))).abs();
                sum += f64::from(difference);
                worst = worst.max(difference);
                exact = exact.max((whole - same.eval_cp(&features_of(pos))).abs());
            }
            let mean = sum / positions.len() as f64;
            println!(
                "QB {qb}: {} positions, mean difference {mean:.2} cp, at most {worst:.1} cp; \
                 with the rounded weights at most {exact:.2} cp",
                positions.len()
            );
            assert_eq!(positions.len(), 20_000);
            // Cutting off in the whole-number division, plus float noise.
            assert!(exact < 1.5, "QB {qb}: {exact}");
            if bounds && qb == engine::nnue::QB_DEFAULT {
                assert!(mean <= 3.0 && worst <= 20.0, "QB {qb}: {mean} {worst}");
            }
        }
    }

    /// Trainer (floats) and engine (whole numbers, after export) give the
    /// same evaluation: exactly the same way of computing (with the engine's
    /// rounded weights, below 1 cp: only the whole-number division), and
    /// close with the original weights (rounding of the weights).
    #[test]
    fn trainer_and_engine_agree() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 3 3",
            "r3k2r/pp1q1ppp/2n1bn2/2bpp3/4P3/2NP1N2/PPPQBPPP/R3K2R w KQkq - 0 9",
            "8/5k2/8/3p4/8/2P5/1P3K2/8 w - - 0 1",
            "4k3/8/8/8/8/8/8/3QK3 b - - 0 1",
            "8/8/4k3/8/8/4K3/8/8 w - - 0 1",
        ];
        for (hidden, buckets) in [(8, 8), (16, 8), (16, 1)] {
            let mut net = Network::random(11, hidden, buckets);
            // Biases in the useful range of SCReLU, and output biases.
            let (b1, b2) = (net.b1(), net.b2());
            for (i, b) in net.params[b1..b1 + hidden].iter_mut().enumerate() {
                *b = 0.2 + 0.03 * i as f32;
            }
            for (i, b) in net.params[b2..].iter_mut().enumerate() {
                *b = 0.05 * i as f32 - 0.1;
            }
            let engine_net = engine::nnue::Network::from_bytes(
                &net.quantize(engine::nnue::QB_DEFAULT, 1000)
                    .unwrap()
                    .to_bytes(),
            )
            .unwrap();
            let same = Network::from_quantized(&engine_net);
            let (mut exact, mut rounding) = (0.0f32, 0.0f32);
            for fen in fens {
                let pos = Position::from_fen(fen).unwrap();
                let whole = engine_net.evaluate(&pos) as f32;
                exact = exact.max((same.eval_cp(&features_of(&pos)) - whole).abs());
                rounding = rounding.max((net.eval_cp(&features_of(&pos)) - whole).abs());
            }
            println!(
                "width {hidden}, buckets {buckets}: same weights {exact:.2} cp, original weights {rounding:.2} cp"
            );
            assert!(exact < 1.0, "{hidden}/{buckets}: {exact}");
            // Random nets have unusually large output weights; for trained
            // nets the rounding is measured with `nnue compare` (plan: mean
            // at most 2 cp).
            assert!(rounding < 20.0, "{hidden}/{buckets}: {rounding}");
        }
    }
}

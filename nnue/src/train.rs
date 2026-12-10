//! Training on the processor: mini batches split over threads, Adam.
//!
//! Loss: squared difference after the sigmoid, between the network's
//! prediction sigmoid(output) and the target
//!   (1 - wdl) * sigmoid(score / EVAL_SCALE) + wdl * result
//! where score is Oxigem's search score and result the game result, both
//! from the side to move.

use crate::data::{RawRecord, false_draw, sample};
use crate::net::{Activations, DEFAULT_BUCKETS, DEFAULT_HIDDEN, EVAL_SCALE, Network};
use crate::stream::Stream;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Clone, Debug)]
pub struct TrainSettings {
    pub epochs: u32,
    pub batch: usize,
    pub learning_rate: f32,
    pub threads: usize,
    /// Share of the game result in the target (the rest is Oxigem's score).
    pub wdl: f32,
    /// The network is saved here after every epoch.
    pub out: PathBuf,
    pub seed: u64,
    /// Width of the hidden layer and number of output buckets.
    pub hidden: usize,
    pub buckets: usize,
    /// Leave out drawn positions with a large score in small endgames
    /// (data::false_draw); the data files stay unchanged.
    pub skip_false_draws: bool,
}

impl Default for TrainSettings {
    fn default() -> TrainSettings {
        TrainSettings {
            epochs: 10,
            batch: 16384,
            learning_rate: 0.001,
            threads: 2,
            wdl: 0.25,
            out: PathBuf::from("netze/oxigem.nnue"),
            seed: 1,
            hidden: DEFAULT_HIDDEN,
            buckets: DEFAULT_BUCKETS,
            skip_false_draws: false,
        }
    }
}

/// What is reported after every epoch.
#[derive(Clone, Debug)]
pub struct Progress {
    pub epoch: u32,
    pub train_loss: f64,
    pub validation_loss: f64,
    pub positions_per_second: f64,
    pub seconds: f64,
    pub learning_rate: f32,
    /// Positions of the epoch left out (filter, broken records).
    pub skipped: u64,
}

/// The weights stay within this range, so that the network can later be
/// stored with small whole numbers for the engine.
const WEIGHT_LIMIT: f32 = 1.98;

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn target(score: f32, result: f32, wdl: f32) -> f32 {
    (1.0 - wdl) * sigmoid(score / EVAL_SCALE) + wdl * result
}

/// Mean loss of the network on some positions (no learning).
pub fn loss(net: &Network, records: &[RawRecord], wdl: f32) -> f64 {
    loss_filtered(net, records, wdl, false)
}

/// Like `loss`; with `skip_false_draws` those positions do not count.
pub fn loss_filtered(net: &Network, records: &[RawRecord], wdl: f32, skip_false_draws: bool) -> f64 {
    let mut sum = 0.0f64;
    let mut count = 0usize;
    let mut act = Activations::new(net.hidden);
    for raw in records {
        if skip_false_draws && false_draw(raw) {
            continue;
        }
        if let Ok(s) = sample(raw) {
            net.forward_into(&s.features, &mut act);
            let p = sigmoid(act.output);
            let e = p - target(s.score, s.result, wdl);
            sum += f64::from(e * e);
            count += 1;
        }
    }
    sum / count.max(1) as f64
}

/// Adds the gradient of one batch part to `grad`; returns the summed loss
/// and the number of positions used (broken and filtered ones are left out).
fn batch_gradient(
    net: &Network,
    records: &[RawRecord],
    wdl: f32,
    skip_false_draws: bool,
    grad: &mut [f32],
) -> (f64, usize) {
    let mut sum = 0.0f64;
    let mut used = 0usize;
    let mut act = Activations::new(net.hidden);
    for raw in records {
        if skip_false_draws && false_draw(raw) {
            continue;
        }
        let Ok(s) = sample(raw) else {
            continue;
        };
        used += 1;
        net.forward_into(&s.features, &mut act);
        let p = sigmoid(act.output);
        let e = p - target(s.score, s.result, wdl);
        sum += f64::from(e * e);
        // d/d(output) of (p - t)^2 with p = sigmoid(output).
        let d_out = 2.0 * e * p * (1.0 - p);
        net.backward(&s.features, &mut act, d_out, grad);
    }
    (sum, used)
}

struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
    step: i32,
    /// The weights (not the biases) that are limited: first and output layer.
    limited: [std::ops::Range<usize>; 2],
}

impl Adam {
    fn new(net: &Network) -> Adam {
        Adam {
            m: vec![0.0; net.params.len()],
            v: vec![0.0; net.params.len()],
            step: 0,
            limited: [0..net.b1(), net.w2()..net.b2()],
        }
    }

    fn update(&mut self, params: &mut [f32], grad: &[f32], lr: f32) {
        const BETA1: f32 = 0.9;
        const BETA2: f32 = 0.999;
        const EPSILON: f32 = 1e-8;
        self.step += 1;
        let c1 = 1.0 - BETA1.powi(self.step);
        let c2 = 1.0 - BETA2.powi(self.step);
        for i in 0..params.len() {
            let g = grad[i];
            self.m[i] = BETA1 * self.m[i] + (1.0 - BETA1) * g;
            self.v[i] = BETA2 * self.v[i] + (1.0 - BETA2) * g * g;
            let step = lr * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + EPSILON);
            params[i] -= step;
        }
        // Only the weights are limited, not the biases.
        for range in self.limited.clone() {
            for w in &mut params[range] {
                *w = w.clamp(-WEIGHT_LIMIT, WEIGHT_LIMIT);
            }
        }
    }
}

/// Learning rate of an epoch: full at first, a tenth for the last third,
/// a hundredth for the last tenth.
fn learning_rate(settings: &TrainSettings, epoch: u32) -> f32 {
    let share = epoch as f32 / settings.epochs.max(1) as f32;
    if share >= 0.9 {
        settings.learning_rate * 0.01
    } else if share >= 2.0 / 3.0 {
        settings.learning_rate * 0.1
    } else {
        settings.learning_rate
    }
}

/// Where the training positions come from.
pub enum Data<'a> {
    /// All in memory, shuffled once beforehand; every epoch in the same order.
    Memory(&'a [RawRecord]),
    /// From the disk, window by window, in a new order every epoch.
    Stream(&'a Stream),
}

impl Data<'_> {
    fn positions(&self) -> u64 {
        match self {
            Data::Memory(records) => records.len() as u64,
            Data::Stream(stream) => stream.positions,
        }
    }

    fn epoch(&self, epoch: u32, seed: u64, train: &mut dyn FnMut(&[RawRecord])) -> Result<(), String> {
        match self {
            Data::Memory(records) => {
                train(records);
                Ok(())
            }
            Data::Stream(stream) => stream.epoch(epoch, seed, train),
        }
    }
}

/// Trains on `data` and measures on `validation`; saves after every epoch.
pub fn train(
    settings: &TrainSettings,
    data: &Data,
    validation: &[RawRecord],
    report: &mut dyn FnMut(&Progress),
) -> Result<Network, String> {
    let mut net = Network::random(settings.seed, settings.hidden, settings.buckets);
    let mut adam = Adam::new(&net);
    let threads = settings.threads.max(1);
    let mut grads = vec![vec![0.0f32; net.params.len()]; threads];
    let started = Instant::now();
    for epoch in 0..settings.epochs {
        let lr = learning_rate(settings, epoch);
        let epoch_started = Instant::now();
        let mut loss_sum = 0.0f64;
        let mut seen = 0u64;
        let mut learned = 0u64;
        data.epoch(epoch, settings.seed, &mut |window| {
            seen += window.len() as u64;
            for batch in window.chunks(settings.batch) {
                let part = batch.len().div_ceil(threads);
                let losses: Vec<(f64, usize)> = std::thread::scope(|scope| {
                    let net = &net;
                    let handles: Vec<_> = grads
                        .iter_mut()
                        .zip(batch.chunks(part))
                        .map(|(grad, records)| {
                            scope.spawn(move || {
                                grad.fill(0.0);
                                batch_gradient(net, records, settings.wdl, settings.skip_false_draws, grad)
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| h.join().unwrap_or((0.0, 0)))
                        .collect()
                });
                let batch_used: usize = losses.iter().map(|(_, n)| n).sum();
                loss_sum += losses.iter().map(|(l, _)| l).sum::<f64>();
                learned += batch_used as u64;
                if batch_used == 0 {
                    continue;
                }
                // Sum the threads' gradients into the first and take the mean.
                let used = batch.chunks(part).count();
                let (first, rest) = grads.split_at_mut(1);
                for other in &rest[..used - 1] {
                    for (a, b) in first[0].iter_mut().zip(other.iter()) {
                        *a += b;
                    }
                }
                // Mean over the positions really used (without filter all).
                let scale = 1.0 / batch_used as f32;
                for g in first[0].iter_mut() {
                    *g *= scale;
                }
                adam.update(&mut net.params, &first[0], lr);
            }
        })?;
        if seen != data.positions() {
            return Err(format!(
                "epoch {}: learned {seen} instead of {} positions",
                epoch + 1,
                data.positions()
            ));
        }
        net.save(&settings.out)?;
        report(&Progress {
            epoch: epoch + 1,
            train_loss: loss_sum / learned.max(1) as f64,
            validation_loss: loss_filtered(&net, validation, settings.wdl, settings.skip_false_draws),
            skipped: seen - learned,
            positions_per_second: seen as f64 / epoch_started.elapsed().as_secs_f64(),
            seconds: started.elapsed().as_secs_f64(),
            learning_rate: lr,
        });
    }
    Ok(net)
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine::datagen::Record;
    use engine::position::Position;

    /// A tiny made-up task: the side with the extra queen wins. The network
    /// must learn it (the loss falls clearly).
    #[test]
    fn learns_that_a_queen_is_worth_a_lot() {
        let fens = [
            ("4k3/8/8/8/8/8/8/3QK3 w - - 0 1", 900, 2),
            ("3qk3/8/8/8/8/8/8/4K3 w - - 0 1", -900, 0),
            ("4k3/8/8/8/8/8/8/3QK3 b - - 0 1", 900, 2),
            ("3qk3/8/8/8/8/8/8/4K3 b - - 0 1", -900, 0),
            ("4k3/8/8/8/8/8/8/4K3 w - - 0 1", 0, 1),
            ("4k3/8/8/8/8/8/8/4K3 b - - 0 1", 0, 1),
        ];
        let records: Vec<RawRecord> = fens
            .iter()
            .map(|&(fen, score, result)| {
                let mut r = Record::from_position(&Position::from_fen(fen).unwrap(), score, 20);
                r.result = result;
                r.to_bytes()
            })
            .collect();
        let settings = TrainSettings {
            epochs: 300,
            batch: 6,
            learning_rate: 0.01,
            threads: 2,
            out: std::env::temp_dir().join(format!("oxigem-train-{}.nnue", std::process::id())),
            ..TrainSettings::default()
        };
        for (hidden, buckets) in [(256, 1), (16, 8)] {
            let settings = TrainSettings {
                hidden,
                buckets,
                ..settings.clone()
            };
            let before = loss(
                &Network::random(settings.seed, hidden, buckets),
                &records,
                settings.wdl,
            );
            let net = train(&settings, &Data::Memory(&records), &records, &mut |_| {}).unwrap();
            let after = loss(&net, &records, settings.wdl);
            assert!(
                after < before / 10.0,
                "{hidden}/{buckets}: {before} -> {after}"
            );
        }

        // The same from the disk: the positions in two folders, read as a
        // stream with small windows (several per epoch).
        let folders: Vec<std::path::PathBuf> = ["a", "b"]
            .iter()
            .map(|n| std::env::temp_dir().join(format!("oxigem-learn-{n}-{}", std::process::id())))
            .collect();
        for (dir, part) in folders.iter().zip(records.chunks(3)) {
            std::fs::create_dir_all(dir).unwrap();
            let bytes: Vec<u8> = part.iter().flatten().copied().collect();
            std::fs::write(dir.join("oxigem-00.bin"), bytes).unwrap();
        }
        let (stream, checks) = Stream::open(&folders, 0, None, 0, 4).unwrap();
        assert!(checks.is_empty());
        assert_eq!(stream.positions, 6);
        let settings = TrainSettings {
            hidden: 16,
            buckets: 8,
            ..settings.clone()
        };
        let before = loss(&Network::random(settings.seed, 16, 8), &records, settings.wdl);
        let net = train(&settings, &Data::Stream(&stream), &records, &mut |_| {}).unwrap();
        let after = loss(&net, &records, settings.wdl);
        assert!(after < before / 10.0, "stream: {before} -> {after}");
        for dir in &folders {
            std::fs::remove_dir_all(dir).unwrap();
        }
        let _ = std::fs::remove_file(&settings.out);
    }
}

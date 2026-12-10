//! Trainer for Oxigem's own neural network evaluation.
//! Runs on the processor, only with the Rust standard library.

mod data;
mod net;
mod stream;
mod train;

use data::{load, sample, shuffle};
use engine::position::Position;
use net::{Features, Network};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;
use stream::{DEFAULT_WINDOW, Stream};
use train::{Data, TrainSettings, loss, loss_filtered};

const USAGE: &str = "Usage:
  nnue train [--dir FOLDER]... [--limit N] [--skip N] [--epochs N] [--threads N] [--batch N]
             [--lr X] [--wdl X] [--hidden N] [--buckets B] [--name NAME]
             [--buffer M] [--memory] [--skip-false-draws]
      trains a network on the positions of `engine datagen`. --dir can be
      given several times (e.g. daten_gen2 and a USB stick); --skip and
      --limit count over all files of all folders.
      Reads the data from the disk while training (streaming): blocks of
      4096 positions in a new random order every epoch, shuffled in windows
      of M million positions (--buffer, default 8.4 = 8 Mi; two windows in
      memory, about 2 x M x 32 MB). --memory loads everything into memory
      instead (32 bytes per position).
      --skip-false-draws leaves out positions recorded as a draw with a
      score beyond +-500 cp and at most 6 pieces (kings included): there
      Oxigem often failed to mate while generating the data. Only skipped
      while reading; the files stay unchanged. Default off.
      Default: folder daten (next to nnue/), all positions, 10 epochs,
      2 threads, batch 16384, learning rate 0.001, wdl 0.25 (share of the
      game result in the target), hidden 256, buckets 1 (output buckets by
      the number of pieces, rule in engine/src/nnue.rs). Saved as
      nnue\\netze\\NAME.nnue (format OXNNUE02) after every epoch, with a
      log NAME.txt next to it.
  nnue export --net FILE --out FILE [--qb N] [--scale-permille N]
      writes the network in whole numbers for the engine (format OXQNN002);
      --qb: quantization of the output weights (default 256, 64 for a
      later fast AVX2 version); --scale-permille corrects the evaluation
      scale (1000 = none)
  nnue compare --net FILE [--qb N] [FEN ...]
      exports in memory and shows trainer and engine evaluation side by side
  nnue eval --net FILE [FEN ...]
      shows the network's evaluation (centipawns, side to move)
  nnue check --net FILE [--dir FOLDER]... [--skip N] [--limit N] [--wdl X]
      compares the network with Oxigem's scores on positions (and shows the
      training loss on them, wdl as in train) and shows the
      scale factor for export --scale-permille (default the
      first 200000; --skip N starts behind the first N, the ones that
      `train --limit N` used, split evenly over the files the same way)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("train") => run_train(&args[1..]),
        Some("eval") => run_eval(&args[1..]),
        Some("check") => run_check(&args[1..]),
        Some("export") => run_export(&args[1..]),
        Some("compare") => run_compare(&args[1..]),
        _ => Err(USAGE.into()),
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

fn project_dir() -> PathBuf {
    let nnue = Path::new(env!("CARGO_MANIFEST_DIR"));
    nnue.parent().unwrap_or(nnue).to_path_buf()
}

/// Flags without a value.
const SWITCHES: [&str; 2] = ["--memory", "--skip-false-draws"];

/// "--flag value" pairs; a switch (see SWITCHES) gets the value "".
fn options(args: &[String]) -> Result<Vec<(&str, &str)>, String> {
    let mut pairs = Vec::new();
    let mut rest = args.iter();
    while let Some(flag) = rest.next() {
        if SWITCHES.contains(&flag.as_str()) {
            pairs.push((flag.as_str(), ""));
            continue;
        }
        let value = rest.next().ok_or(USAGE)?;
        pairs.push((flag.as_str(), value.as_str()));
    }
    Ok(pairs)
}

fn number<T: std::str::FromStr>(value: &str) -> Result<T, String> {
    value.parse().map_err(|_| format!("expected a number: {value}"))
}

fn run_train(args: &[String]) -> Result<(), String> {
    let mut dirs: Vec<PathBuf> = Vec::new();
    let (mut in_memory, mut window) = (false, DEFAULT_WINDOW);
    let mut limit = None;
    let mut skip = 0;
    let mut name = "oxigem".to_string();
    let mut settings = TrainSettings::default();
    for (flag, value) in options(args)? {
        match flag {
            "--dir" => dirs.push(value.into()),
            "--memory" => in_memory = true,
            "--skip-false-draws" => settings.skip_false_draws = true,
            "--buffer" => window = (number::<f64>(value)? * 1e6) as usize,
            "--limit" => limit = Some(number(value)?),
            "--skip" => skip = number(value)?,
            "--epochs" => settings.epochs = number(value)?,
            "--threads" => settings.threads = number(value)?,
            "--batch" => settings.batch = number(value)?,
            "--lr" => settings.learning_rate = number(value)?,
            "--wdl" => settings.wdl = number(value)?,
            "--hidden" => settings.hidden = number(value)?,
            "--buckets" => settings.buckets = number(value)?,
            "--name" => name = value.into(),
            _ => return Err(USAGE.into()),
        }
    }
    if !(1..=engine::nnue::MAX_HIDDEN).contains(&settings.hidden)
        || !(1..=engine::nnue::MAX_BUCKETS).contains(&settings.buckets)
    {
        return Err(format!(
            "--hidden must be 1 to {}, --buckets 1 to {}",
            engine::nnue::MAX_HIDDEN,
            engine::nnue::MAX_BUCKETS
        ));
    }
    let nets = project_dir().join("nnue").join("netze");
    settings.out = nets.join(format!("{name}.nnue"));
    let log_path = nets.join(format!("{name}.txt"));
    std::fs::create_dir_all(&nets).map_err(|e| e.to_string())?;
    let mut log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .map_err(|e| e.to_string())?;
    let mut say = |line: String| {
        println!("{line}");
        let _ = writeln!(log, "{line}");
    };

    if dirs.is_empty() {
        dirs.push(project_dir().join("daten"));
    }
    let loading = Instant::now();
    // A small part is never trained on: it shows whether the network learns
    // chess or only remembers positions (1 %, at most 500,000).
    let validation_share = |total: u64| (total / 100).clamp(1, 500_000);
    let mut records = Vec::new();
    let stream;
    let (data, validation) = if in_memory {
        records = load(&dirs, skip, limit)?;
        shuffle(&mut records, settings.seed);
        let size = validation_share(records.len() as u64) as usize;
        let (train, validation) = records.split_at(records.len() - size);
        (Data::Memory(train), validation.to_vec())
    } else {
        let total: u64 = data::ranges(&dirs, skip, limit)?.iter().map(|r| r.len).sum();
        let (opened, validation) =
            Stream::open(&dirs, skip, limit, validation_share(total), window)?;
        stream = opened;
        (Data::Stream(&stream), validation)
    };
    let folders: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
    say(format!(
        "Training {name}: {} positions to learn, {} to validate (prepared in {:.0} s), folders {}",
        match &data {
            Data::Memory(train) => train.len() as u64,
            Data::Stream(stream) => stream.positions,
        },
        validation.len(),
        loading.elapsed().as_secs_f64(),
        folders.join(", ")
    ));
    match &data {
        Data::Memory(_) => say(format!(
            "Everything in memory (--memory): about {:.0} MB for the positions",
            (records.len() * 32) as f64 / 1e6
        )),
        Data::Stream(stream) => say(format!(
            "Streaming: {} files, {} blocks of {} positions, window {} positions (two in memory, about {:.0} MB), validation {:.0} MB",
            stream.files(),
            stream.blocks(),
            stream::BLOCK,
            stream.window,
            stream.window_bytes() as f64 / 1e6,
            (validation.len() * 32) as f64 / 1e6
        )),
    }
    say(format!(
        "Network 768 -> {} x 2 -> {} (buckets by piece count), {} epochs, {} threads, batch {}, learning rate {}, result share {}",
        settings.hidden,
        settings.buckets,
        settings.epochs,
        settings.threads,
        settings.batch,
        settings.learning_rate,
        settings.wdl
    ));
    if settings.skip_false_draws {
        let skipped = validation.iter().filter(|r| data::false_draw(r)).count();
        say(format!(
            "Filter --skip-false-draws on: draws scored beyond +-{} cp with at most {} pieces are left out ({skipped} of {} validation positions)",
            data::FALSE_DRAW_SCORE,
            data::FALSE_DRAW_PIECES,
            validation.len()
        ));
    }
    say(format!(
        "Loss before training (random network): {:.5}",
        loss_filtered(
            &Network::random(settings.seed, settings.hidden, settings.buckets),
            &validation,
            settings.wdl,
            settings.skip_false_draws
        )
    ));
    train::train(&settings, &data, &validation, &mut |p| {
        say(format!(
            "Epoch {:>3}: loss train {:.5}, validation {:.5}, {:.0} positions/s, learning rate {}, {:.0} min{}",
            p.epoch,
            p.train_loss,
            p.validation_loss,
            p.positions_per_second,
            p.learning_rate,
            p.seconds / 60.0,
            if p.skipped > 0 {
                format!(", skipped {}", p.skipped)
            } else {
                String::new()
            }
        ));
    })?;
    say(format!("Saved: {}", settings.out.display()));
    Ok(())
}

/// Positions with a known character, to see whether the network makes sense.
const EXAMPLES: [(&str, &str); 6] = [
    (
        "Start position",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ),
    (
        "Start position, Black to move",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
    ),
    (
        "White without queen",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1",
    ),
    (
        "Black without queen",
        "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ),
    (
        "White a knight up",
        "r1bqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ),
    (
        "Pawn endgame, passed pawn",
        "8/5k2/8/8/8/8/1P3K2/8 w - - 0 1",
    ),
];

fn features_of(pos: &Position) -> Features {
    let pieces = (0..64usize).filter_map(|sq| pos.piece_at(sq as _).map(|(c, p)| (sq, c, p)));
    Features::new(pos.side, pieces)
}

fn run_eval(args: &[String]) -> Result<(), String> {
    let (net_path, fens) = match args {
        [flag, path, rest @ ..] if flag == "--net" => (path, rest),
        _ => return Err(USAGE.into()),
    };
    let net = Network::load(Path::new(net_path))?;
    let list: Vec<(String, String)> = if fens.is_empty() {
        EXAMPLES
            .iter()
            .map(|(n, f)| (n.to_string(), f.to_string()))
            .collect()
    } else {
        fens.iter().map(|f| (String::new(), f.clone())).collect()
    };
    for (name, fen) in list {
        let pos = Position::from_fen(&fen)?;
        println!(
            "{:>+6.0} cp  {name}  {fen}",
            net.eval_cp(&features_of(&pos))
        );
    }
    Ok(())
}

fn run_export(args: &[String]) -> Result<(), String> {
    let (mut net_path, mut out, mut permille, mut qb) =
        (None, None, 1000i32, engine::nnue::QB_DEFAULT);
    for (flag, value) in options(args)? {
        match flag {
            "--net" => net_path = Some(PathBuf::from(value)),
            "--out" => out = Some(PathBuf::from(value)),
            "--qb" => qb = number(value)?,
            "--scale-permille" => permille = number(value)?,
            _ => return Err(USAGE.into()),
        }
    }
    let (net_path, out) = (net_path.ok_or(USAGE)?, out.ok_or(USAGE)?);
    let net = Network::load(&net_path)?;
    let bytes = net.quantize(qb, permille)?.to_bytes();
    // Read back with the engine's own loader: it checks everything.
    let check = engine::nnue::Network::from_bytes(&bytes)?;
    std::fs::write(&out, &bytes).map_err(|e| format!("{}: {e}", out.display()))?;
    println!(
        "Exported: {} (width {}, buckets {}, QB {}, {} bytes, scale {} permille)",
        out.display(),
        check.hidden,
        check.buckets,
        check.qb,
        bytes.len(),
        permille
    );
    Ok(())
}

fn run_compare(args: &[String]) -> Result<(), String> {
    let (net_path, qb, fens) = match args {
        [flag, path, q, value, rest @ ..] if flag == "--net" && q == "--qb" => {
            (path, number(value)?, rest)
        }
        [flag, path, rest @ ..] if flag == "--net" => (path, engine::nnue::QB_DEFAULT, rest),
        _ => return Err(USAGE.into()),
    };
    let net = Network::load(Path::new(net_path))?;
    let engine_net = engine::nnue::Network::from_bytes(&net.quantize(qb, 1000)?.to_bytes())?;
    let list: Vec<(String, String)> = if fens.is_empty() {
        EXAMPLES
            .iter()
            .map(|(n, f)| (n.to_string(), f.to_string()))
            .collect()
    } else {
        fens.iter().map(|f| (String::new(), f.clone())).collect()
    };
    let same = Network::from_quantized(&engine_net);
    println!(
        "Network: width {}, buckets {}, QB {qb}",
        net.hidden, net.buckets
    );
    println!("Trainer  Trainer with engine weights     Engine  Position");
    for (name, fen) in list {
        let pos = Position::from_fen(&fen)?;
        let f = features_of(&pos);
        println!(
            "{:>+7.1}  {:>+29.1}  {:>+7}  {name}  {fen}",
            net.eval_cp(&f),
            same.eval_cp(&f),
            engine_net.evaluate(&pos)
        );
    }
    Ok(())
}

fn run_check(args: &[String]) -> Result<(), String> {
    let mut net_path = None;
    let mut dirs: Vec<PathBuf> = Vec::new();
    let mut limit = 200_000u64;
    let mut skip = 0u64;
    let mut wdl = TrainSettings::default().wdl;
    for (flag, value) in options(args)? {
        match flag {
            "--net" => net_path = Some(PathBuf::from(value)),
            "--dir" => dirs.push(value.into()),
            "--limit" => limit = number(value)?,
            "--skip" => skip = number(value)?,
            "--wdl" => wdl = number(value)?,
            _ => return Err(USAGE.into()),
        }
    }
    if dirs.is_empty() {
        dirs.push(project_dir().join("daten"));
    }
    let net = Network::load(&net_path.ok_or(USAGE)?)?;
    let records = load(&dirs, skip, Some(limit))?;
    let (mut n, mut abs_sum, mut same_sign) = (0f64, 0f64, 0f64);
    let (mut sx, mut sy, mut sxx, mut syy, mut sxy) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for raw in &records {
        let Ok(s) = sample(raw) else { continue };
        // x: the network, y: Oxigem's score (for the regression below).
        let x = f64::from(net.eval_cp(&s.features));
        let y = f64::from(s.score);
        n += 1.0;
        abs_sum += (x - y).abs();
        if (x >= 0.0) == (y >= 0.0) {
            same_sign += 1.0;
        }
        sx += x;
        sy += y;
        sxx += x * x;
        syy += y * y;
        sxy += x * y;
    }
    let correlation =
        (n * sxy - sx * sy) / ((n * sxx - sx * sx).sqrt() * (n * syy - sy * sy).sqrt());
    println!("Positions: {n} (after the first {skip})");
    println!(
        "Loss as in training (result share {wdl}): {:.5}",
        loss(&net, &records, wdl)
    );
    println!(
        "Mean difference to Oxigem's score: {:.0} cp",
        abs_sum / n
    );
    println!("Correlation with Oxigem's score: {correlation:.3}");
    // Least squares line "Oxigem = factor * network + offset": the factor
    // brings the network onto Oxigem's centipawn scale (export multiplies
    // the evaluation by permille / 1000).
    let factor = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    println!(
        "Scale factor (Oxigem ~ factor x network): {factor:.3}, for the export: --scale-permille {:.0}",
        1000.0 * factor
    );
    println!(
        "Same sign (who is better): {:.1} %",
        100.0 * same_sign / n
    );
    Ok(())
}

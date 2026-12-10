//! Training data for a neural network evaluation (NNUE): Oxigem plays games
//! against itself and keeps quiet positions with its own score and the final
//! result of the game. Only Oxigem's own games, no data from other engines.
//!
//! Every position is one record of RECORD_SIZE bytes (little endian):
//! - 8 bytes: occupied squares (bit 0 = a1 ... bit 63 = h8)
//! - 16 bytes: the pieces on these squares, lowest square first, 4 bits each
//!   (low half of a byte first): color * 8 + piece (pawn 0 ... king 5)
//! - 2 bytes: score in centipawns from White's point of view
//! - 1 byte: result of the game: 0 Black won, 1 draw, 2 White won
//! - 1 byte: side to move: 0 White, 1 Black
//! - 2 bytes: ply of the game (half moves played)
//! - 2 bytes: unused, 0
//!
//! Files: every game thread writes chunks of `chunk` positions, named
//! `oxigem-TT-NNNNN.part` while they grow (TT = thread, NNNNN = number). The
//! growing chunk is forced onto the disk every few seconds (SYNC_INTERVAL).
//! A full chunk is forced onto the disk, closed and renamed to `.bin`: only
//! `.bin` files are finished and safe to copy. The generator can be stopped
//! (or the power can fail) at any time: the next start cuts off a broken
//! end of every `.part` file and goes on writing it. Files of the older
//! layout (`oxigem-TT.bin`, one file per thread) are still read and counted.
//!
//! Evaluation: since the second generation (`daten_gen2`) Oxigem plays with
//! its neural network (the built-in one, or another file); the first
//! generation (`daten`) used the hand-written evaluation. One folder holds
//! data of one evaluation only: `info.txt` names it, and a run with another
//! evaluation into that folder is refused before anything is touched.

use crate::game::{Game, Status};
use crate::nnue::Network;
use crate::movegen::legal_moves;
use crate::position::Position;
use crate::search::{Limits, MATE_THRESHOLD, search, search_with};
use crate::table::Table;
use crate::types::{Color, MoveKind, Piece, next_random};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const RECORD_SIZE: usize = 32;
/// Nodes per move. About depth 7 to 8: good scores, many games per hour.
pub const DEFAULT_NODES: u64 = 5000;
/// Random moves at the start of every game, so that the games differ.
pub const RANDOM_PLIES: u32 = 8;
/// Openings more uneven than this (centipawns, short search) are not used.
const MAX_OPENING_SCORE: i32 = 300;
/// Depth of the search that checks an opening.
const OPENING_CHECK_DEPTH: u32 = 5;
/// Positions before this ply are not kept (still too close to the random moves).
const FIRST_KEPT_PLY: u32 = 16;
/// Positions with a larger score are not kept: the game is decided anyway.
const MAX_KEPT_SCORE: i32 = 3000;
/// A game is won when the score stays above this for WIN_PLIES half moves.
const WIN_SCORE: i32 = 2500;
const WIN_PLIES: u32 = 4;
/// A game is drawn when, after DRAW_FROM_PLY, the score stays within
/// DRAW_SCORE for DRAW_PLIES half moves.
const DRAW_FROM_PLY: u32 = 80;
const DRAW_SCORE: i32 = 10;
const DRAW_PLIES: u32 = 10;
/// Longer games count as drawn.
const MAX_PLIES: u32 = 400;
/// Hash table per game thread.
const TABLE_MEGABYTES: usize = 16;
/// Positions per chunk file (32 MB). With 8 threads one chunk takes about
/// 2 hours, so finished chunks can be backed up during the night.
pub const DEFAULT_CHUNK_POSITIONS: u64 = 1_000_000;
/// The growing chunk is forced onto the disk this often: a power failure
/// costs at most these last seconds.
const SYNC_INTERVAL: Duration = Duration::from_secs(5);
/// Extensions of finished and of growing chunk files.
const FINISHED: &str = "bin";
const GROWING: &str = "part";

#[derive(Clone, Debug)]
pub struct DatagenSettings {
    /// Stop when the folder holds this many positions.
    pub positions: u64,
    pub threads: usize,
    pub nodes: u64,
    pub dir: PathBuf,
    /// Positions per chunk file.
    pub chunk: u64,
    /// Which engine made the data, e.g. "Oxigem 1.1.5, Commit 770b2bc";
    /// goes into the metadata file.
    pub source: String,
    /// The network Oxigem evaluates with; None = hand-written evaluation.
    pub nnue: Option<Arc<Network>>,
    /// The evaluation as named in the metadata file, e.g. "NNUE t100m-256b8
    /// (eingebaut), SHA-256 ..."; CLASSIC_EVALUATION without a network. A
    /// folder only takes data of one evaluation.
    pub evaluation: String,
    /// Shown in the metadata of the run (the priority itself is set by the
    /// caller with `lower_priority`).
    pub low_priority: bool,
}

/// How the hand-written evaluation is named in the metadata file. Folders
/// whose metadata names no evaluation (the first generation) count as this.
pub const CLASSIC_EVALUATION: &str = "klassisch (Handbewertung, ohne Netz)";

/// The evaluation named in a folder's metadata file, if there is one.
pub fn folder_evaluation(dir: &Path) -> Option<String> {
    let text = fs::read_to_string(dir.join(INFO_FILE)).ok()?;
    Some(
        text.lines()
            .find_map(|l| l.strip_prefix("Bewertung: "))
            .unwrap_or(CLASSIC_EVALUATION)
            .to_string(),
    )
}

/// What must be equal for two runs into one folder: the network's SHA-256
/// (the same network built in or as a file counts as the same), else the
/// whole name.
fn evaluation_key(evaluation: &str) -> &str {
    evaluation
        .split_once("SHA-256 ")
        .map_or(evaluation, |(_, hash)| hash.split_whitespace().next().unwrap_or(hash))
}

/// Lowers the priority of this process to "low" (Windows: idle class): the
/// generator then only uses processor time that nothing else wants, so the
/// PC stays usable. Elsewhere it does nothing.
pub fn lower_priority() -> Result<(), String> {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn SetPriorityClass(process: *mut std::ffi::c_void, class: u32) -> i32;
        }
        const IDLE_PRIORITY_CLASS: u32 = 0x40;
        // SAFETY: GetCurrentProcess returns a pseudo handle that needs no
        // closing; SetPriorityClass only reads its arguments.
        let ok = unsafe { SetPriorityClass(GetCurrentProcess(), IDLE_PRIORITY_CLASS) };
        if ok == 0 {
            return Err(format!(
                "could not lower the process priority: {}",
                std::io::Error::last_os_error()
            ));
        }
    }
    Ok(())
}

/// Name of the metadata file next to the data. Its labels are German
/// ("Bewertung: ", "Lauf ", ...) and are read back by later runs, so they
/// stay as they are.
pub const INFO_FILE: &str = "info.txt";

/// One kept position.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Record {
    pub occupied: u64,
    /// The pieces in the order of the occupied squares, lowest square first.
    pub pieces: [(Color, Piece); 32],
    pub count: usize,
    /// Centipawns from White's point of view.
    pub score: i16,
    /// 0 Black won, 1 draw, 2 White won.
    pub result: u8,
    pub side: Color,
    pub ply: u16,
}

impl Record {
    pub fn from_position(pos: &Position, white_score: i32, ply: u32) -> Record {
        let occupied = pos.all();
        let mut pieces = [(Color::White, Piece::Pawn); 32];
        let mut count = 0;
        let mut rest = occupied;
        while rest != 0 && count < 32 {
            let sq = rest.trailing_zeros() as u8;
            rest &= rest - 1;
            if let Some(piece) = pos.piece_at(sq as _) {
                pieces[count] = piece;
                count += 1;
            }
        }
        Record {
            occupied,
            pieces,
            count,
            score: white_score.clamp(-32000, 32000) as i16,
            result: 1,
            side: pos.side,
            ply: ply.min(u16::MAX as u32) as u16,
        }
    }

    pub fn to_bytes(&self) -> [u8; RECORD_SIZE] {
        let mut bytes = [0u8; RECORD_SIZE];
        bytes[0..8].copy_from_slice(&self.occupied.to_le_bytes());
        for (i, &(color, piece)) in self.pieces[..self.count].iter().enumerate() {
            let nibble = (color as u8) * 8 + piece as u8;
            bytes[8 + i / 2] |= if i % 2 == 0 { nibble } else { nibble << 4 };
        }
        bytes[24..26].copy_from_slice(&self.score.to_le_bytes());
        bytes[26] = self.result;
        bytes[27] = self.side as u8;
        bytes[28..30].copy_from_slice(&self.ply.to_le_bytes());
        bytes
    }

    pub fn from_bytes(bytes: &[u8; RECORD_SIZE]) -> Result<Record, String> {
        let occupied = u64::from_le_bytes(bytes[0..8].try_into().expect("8 bytes"));
        let count = occupied.count_ones() as usize;
        if count > 32 {
            return Err("more than 32 pieces".into());
        }
        let mut pieces = [(Color::White, Piece::Pawn); 32];
        for (i, slot) in pieces.iter_mut().enumerate().take(count) {
            let byte = bytes[8 + i / 2];
            let nibble = if i % 2 == 0 { byte & 15 } else { byte >> 4 };
            let color = if nibble & 8 == 0 {
                Color::White
            } else {
                Color::Black
            };
            let piece = *Piece::ALL
                .get((nibble & 7) as usize)
                .ok_or("unknown piece")?;
            *slot = (color, piece);
        }
        let side = match bytes[27] {
            0 => Color::White,
            1 => Color::Black,
            _ => return Err("unknown side to move".into()),
        };
        if bytes[26] > 2 {
            return Err("unknown result".into());
        }
        // Every kept position has exactly one king per side. This also
        // rejects zeros, which a power failure can leave in a file.
        for color in [Color::White, Color::Black] {
            let kings = pieces[..count]
                .iter()
                .filter(|&&p| p == (color, Piece::King))
                .count();
            if kings != 1 {
                return Err("not exactly one king per side".into());
            }
        }
        Ok(Record {
            occupied,
            pieces,
            count,
            score: i16::from_le_bytes([bytes[24], bytes[25]]),
            result: bytes[26],
            side,
            ply: u16::from_le_bytes([bytes[28], bytes[29]]),
        })
    }

    /// The position as FEN (without castling and en passant), for checks.
    pub fn fen(&self) -> String {
        let mut board = [None; 64];
        let mut rest = self.occupied;
        for &piece in &self.pieces[..self.count] {
            let sq = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            board[sq] = Some(piece);
        }
        let mut rows = Vec::new();
        for rank in (0..8).rev() {
            let mut row = String::new();
            let mut empty = 0;
            for file in 0..8 {
                match board[rank * 8 + file] {
                    Some((color, piece)) => {
                        if empty > 0 {
                            row += &empty.to_string();
                            empty = 0;
                        }
                        row.push(piece.to_char(color));
                    }
                    None => empty += 1,
                }
            }
            if empty > 0 {
                row += &empty.to_string();
            }
            rows.push(row);
        }
        let side = if self.side == Color::White { "w" } else { "b" };
        format!("{} {side} - - 0 1", rows.join("/"))
    }
}

/// Plays games until the folder holds `settings.positions` positions.
/// `report` gets (positions in the folder, positions per second, games) about
/// every ten seconds.
pub fn run_datagen(
    settings: &DatagenSettings,
    report: &mut dyn FnMut(u64, f64, u64),
) -> Result<u64, String> {
    // Never mix evaluations in one folder; checked before anything changes.
    if let Some(existing) = folder_evaluation(&settings.dir)
        && evaluation_key(&existing) != evaluation_key(&settings.evaluation)
    {
        return Err(format!(
            "{}: the data there uses the evaluation \"{existing}\", this run uses \"{}\". Choose another folder (--dir).",
            settings.dir.display(),
            settings.evaluation
        ));
    }
    fs::create_dir_all(&settings.dir).map_err(|e| format!("{}: {e}", settings.dir.display()))?;
    let threads = settings.threads.max(1);
    let chunk = settings.chunk.max(1);
    let existing = prepare_folder(&settings.dir, threads)?;
    let total = Arc::new(AtomicU64::new(existing));
    let games = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(existing >= settings.positions));
    // A new seed for every start, so that a continued run plays new games.
    let base_seed = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(1, |d| d.as_nanos() as u64)
        | 1;
    let mut info = Info::start(settings, existing, base_seed)?;

    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for worker in 0..threads {
            let (total, games, stop) = (total.clone(), games.clone(), stop.clone());
            let target = settings.positions;
            let nodes = settings.nodes;
            let dir = &settings.dir;
            let nnue = settings.nnue.clone();
            let seed = base_seed ^ (worker as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            handles.push(scope.spawn(move || -> Result<(), String> {
                let mut out = ChunkWriter::resume(dir, worker, chunk)?;
                let table = Table::new(TABLE_MEGABYTES);
                let mut state = seed;
                while !stop.load(Ordering::Relaxed) {
                    let records = play_game(&mut state, nodes, &table, nnue.as_ref());
                    for record in &records {
                        out.write(record)?;
                    }
                    out.sync_now_and_then()?;
                    games.fetch_add(1, Ordering::Relaxed);
                    let now = total.fetch_add(records.len() as u64, Ordering::Relaxed)
                        + records.len() as u64;
                    if now >= target {
                        stop.store(true, Ordering::Relaxed);
                    }
                }
                // The goal is reached: the growing chunk counts as finished.
                out.finish()
            }));
        }

        let started = Instant::now();
        let mut last_report = Instant::now();
        while !stop.load(Ordering::Relaxed) && handles.iter().any(|h| !h.is_finished()) {
            std::thread::sleep(Duration::from_millis(200));
            if last_report.elapsed() >= Duration::from_secs(10) {
                last_report = Instant::now();
                let now = total.load(Ordering::Relaxed);
                let rate = (now - existing) as f64 / started.elapsed().as_secs_f64();
                report(now, rate, games.load(Ordering::Relaxed));
                info.update(now, games.load(Ordering::Relaxed));
            }
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| "a game thread failed".to_string())??;
        }
        let total = total.load(Ordering::Relaxed);
        info.update(total, games.load(Ordering::Relaxed));
        Ok(total)
    })
}

/// The metadata file: which engine and settings made the data, how many
/// positions there are, and every run (a run ends with Ctrl+C or at the goal).
struct Info {
    path: PathBuf,
    header: String,
    first_start: String,
    runs: Vec<String>,
    run_start: String,
    run_line: String,
    existing: u64,
}

impl Info {
    fn start(settings: &DatagenSettings, existing: u64, seed: u64) -> Result<Info, String> {
        let path = settings.dir.join(INFO_FILE);
        let now = now_text();
        // Earlier runs and the first start are kept.
        let old = fs::read_to_string(&path).unwrap_or_default();
        let first_start = old
            .lines()
            .find_map(|l| l.strip_prefix("Erster Start: "))
            .map_or(now.clone(), str::to_string);
        let runs = old
            .lines()
            .filter(|l| l.starts_with("Lauf "))
            .map(str::to_string)
            .collect();
        let header = format!(
            "Engine: {}\n\
             Bewertung: {}\n\
             Format: {RECORD_SIZE} Byte pro Stellung (Beschreibung oben in engine/src/datagen.rs)\n\
             Eröffnungen: {RANDOM_PLIES} zufällige Züge, nur Stellungen mit höchstens ±{MAX_OPENING_SCORE} cp (Tiefe {OPENING_CHECK_DEPTH})\n\
             Gespeichert: ab Halbzug {FIRST_KEPT_PLY}, nicht im Schach, bester Zug kein Schlagzug und keine Umwandlung, höchstens ±{MAX_KEPT_SCORE} cp\n\
             Abbruch: Gewinn ab ±{WIN_SCORE} cp über {WIN_PLIES} Halbzüge oder Matt; Remis ab Halbzug {DRAW_FROM_PLY} bei höchstens ±{DRAW_SCORE} cp über {DRAW_PLIES} Halbzüge; Remis nach {MAX_PLIES} Halbzügen\n\
             Ziel: {} Stellungen\n",
            settings.source, settings.evaluation, settings.positions
        );
        let run_line = format!(
            "{}, {} Threads, {} Knoten pro Zug, {} Stellungen pro Teilstück, Priorität {}, Startwert {seed:016x}",
            settings.source,
            settings.threads.max(1),
            settings.nodes,
            settings.chunk.max(1),
            if settings.low_priority { "niedrig" } else { "normal" }
        );
        let mut info = Info {
            path,
            header,
            first_start,
            runs,
            run_start: now,
            run_line,
            existing,
        };
        info.update(existing, 0);
        Ok(info)
    }

    /// Writes the file anew: first a temporary file, which then replaces
    /// the old one, so that a power failure never leaves half a file. A
    /// failure only costs the metadata, not the data.
    fn update(&mut self, total: u64, games: u64) {
        let number = self.runs.len() + 1;
        let current = format!(
            "Lauf {number}: Start {}, {}, bis {}: +{} Stellungen, {games} Partien",
            self.run_start,
            self.run_line,
            now_text(),
            total - self.existing
        );
        let mut text = format!(
            "Oxigem Trainingsdaten (engine datagen)\n{}Erster Start: {}\nZuletzt aktualisiert: {}\nStellungen: {total}\n\nLäufe:\n",
            self.header,
            self.first_start,
            now_text()
        );
        for run in self.runs.iter().chain(std::iter::once(&current)) {
            text += run;
            text.push('\n');
        }
        let temporary = self.path.with_extension("tmp");
        if fs::write(&temporary, text).is_ok() {
            let _ = fs::rename(&temporary, &self.path);
        }
    }
}

/// "2026-11-29 14:02 UTC"
fn now_text() -> String {
    let (date, time) = crate::pgn::utc_date_time(SystemTime::now());
    format!("{} {} UTC", date.replace('.', "-"), &time[..5])
}

/// Finished chunks, growing chunks and files of the older layout.
fn is_data_file(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == FINISHED || e == GROWING)
}

fn is_growing(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == GROWING)
}

/// File name of a chunk: oxigem-TT-NNNNN.part or .bin.
fn chunk_path(dir: &Path, worker: usize, number: u32, extension: &str) -> PathBuf {
    dir.join(format!("oxigem-{worker:02}-{number:05}.{extension}"))
}

/// Thread and number of a chunk file; None for other files, for example the
/// older layout oxigem-TT.bin.
fn chunk_id(path: &Path) -> Option<(usize, u32)> {
    let stem = path.file_stem()?.to_str()?;
    let mut parts = stem.strip_prefix("oxigem-")?.split('-');
    let (worker, number) = (parts.next()?, parts.next()?);
    if parts.next().is_some() || worker.len() != 2 || number.len() != 5 {
        return None;
    }
    Some((worker.parse().ok()?, number.parse().ok()?))
}

fn data_files(dir: &Path) -> Result<Vec<PathBuf>, String> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .map(|e| e.path())
        .filter(|p| is_data_file(p))
        .collect();
    paths.sort();
    Ok(paths)
}

/// Before a run: repairs all files and counts their positions. Growing chunks
/// that no thread of this run continues (an earlier run had more threads)
/// are closed as finished, so that they get backed up.
fn prepare_folder(dir: &Path, threads: usize) -> Result<u64, String> {
    let mut existing = 0;
    for path in data_files(dir)? {
        existing += repair(&path)?;
        if is_growing(&path) {
            let continued = chunk_id(&path).is_some_and(|(worker, number)| {
                worker < threads && growing_chunk(dir, worker).ok().flatten() == Some(number)
            });
            if !continued {
                fs::rename(&path, path.with_extension(FINISHED)).map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(existing)
}

/// Number of the growing chunk of a thread (the newest one, if there are
/// several).
fn growing_chunk(dir: &Path, worker: usize) -> Result<Option<u32>, String> {
    Ok(data_files(dir)?
        .iter()
        .filter(|p| is_growing(p))
        .filter_map(|p| chunk_id(p))
        .filter(|&(w, _)| w == worker)
        .map(|(_, number)| number)
        .max())
}

/// Number for a new chunk of a thread: after all its earlier chunks.
fn next_chunk(dir: &Path, worker: usize) -> Result<u32, String> {
    Ok(data_files(dir)?
        .iter()
        .filter_map(|p| chunk_id(p))
        .filter(|&(w, _)| w == worker)
        .map(|(_, number)| number + 1)
        .max()
        .unwrap_or(0))
}

/// Positions in the file. A broken end is cut off: a part of a record
/// (stopped while writing) and records that are not valid, for example
/// zeros that a power failure left behind.
fn repair(path: &Path) -> Result<u64, String> {
    let Ok(meta) = fs::metadata(path) else {
        return Ok(0);
    };
    let size = RECORD_SIZE as u64;
    let mut whole = meta.len() / size * size;
    let mut file = OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mut bytes = [0u8; RECORD_SIZE];
    while whole > 0 {
        file.seek(SeekFrom::Start(whole - size)).map_err(|e| e.to_string())?;
        file.read_exact(&mut bytes).map_err(|e| e.to_string())?;
        if Record::from_bytes(&bytes).is_ok() {
            break;
        }
        whole -= size;
    }
    if whole != meta.len() {
        file.set_len(whole).map_err(|e| e.to_string())?;
        file.sync_all().map_err(|e| e.to_string())?;
    }
    Ok(whole / size)
}

/// Writes the positions of one game thread into chunk files.
struct ChunkWriter {
    dir: PathBuf,
    worker: usize,
    chunk: u64,
    number: u32,
    /// Opened at the first position, so that no empty files appear.
    out: Option<BufWriter<File>>,
    /// Positions in the growing chunk.
    written: u64,
    last_sync: Instant,
}

impl ChunkWriter {
    /// Goes on with the growing chunk of the thread, or starts a new one.
    /// `prepare_folder` has already repaired the files.
    fn resume(dir: &Path, worker: usize, chunk: u64) -> Result<ChunkWriter, String> {
        let mut writer = ChunkWriter {
            dir: dir.to_path_buf(),
            worker,
            chunk,
            number: 0,
            out: None,
            written: 0,
            last_sync: Instant::now(),
        };
        match growing_chunk(dir, worker)? {
            Some(number) => {
                writer.number = number;
                let path = writer.path(GROWING);
                let length = fs::metadata(&path).map_err(|e| e.to_string())?.len();
                writer.written = length / RECORD_SIZE as u64;
                writer.out = Some(BufWriter::new(open_append(&path)?));
                if writer.written >= chunk {
                    writer.close_chunk()?;
                }
            }
            None => writer.number = next_chunk(dir, worker)?,
        }
        Ok(writer)
    }

    fn path(&self, extension: &str) -> PathBuf {
        chunk_path(&self.dir, self.worker, self.number, extension)
    }

    fn write(&mut self, record: &Record) -> Result<(), String> {
        if self.out.is_none() {
            self.out = Some(BufWriter::new(open_append(&self.path(GROWING))?));
            self.written = 0;
            self.last_sync = Instant::now();
        }
        let out = self.out.as_mut().expect("opened above");
        out.write_all(&record.to_bytes()).map_err(|e| e.to_string())?;
        self.written += 1;
        if self.written >= self.chunk {
            self.close_chunk()?;
        }
        Ok(())
    }

    /// Forces the growing chunk onto the disk if the last time was more
    /// than SYNC_INTERVAL ago.
    fn sync_now_and_then(&mut self) -> Result<(), String> {
        if self.last_sync.elapsed() >= SYNC_INTERVAL {
            self.sync()?;
        }
        Ok(())
    }

    fn sync(&mut self) -> Result<(), String> {
        if let Some(out) = self.out.as_mut() {
            out.flush().map_err(|e| e.to_string())?;
            out.get_ref().sync_all().map_err(|e| e.to_string())?;
        }
        self.last_sync = Instant::now();
        Ok(())
    }

    /// The chunk is full (or the run is over): onto the disk, close it,
    /// rename it to .bin. The next position starts a new chunk.
    fn close_chunk(&mut self) -> Result<(), String> {
        if self.out.is_none() {
            return Ok(());
        }
        self.sync()?;
        drop(self.out.take());
        fs::rename(self.path(GROWING), self.path(FINISHED)).map_err(|e| e.to_string())?;
        self.number += 1;
        self.written = 0;
        Ok(())
    }

    fn finish(mut self) -> Result<(), String> {
        self.close_chunk()
    }
}

fn open_append(path: &Path) -> Result<File, String> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))
}

/// One game of Oxigem against itself; returns the kept positions with the result.
fn play_game(
    state: &mut u64,
    nodes: u64,
    table: &Table,
    nnue: Option<&Arc<Network>>,
) -> Vec<Record> {
    let mut game = random_opening(state, nnue);
    let mut ply = RANDOM_PLIES;
    table.clear();
    let limits = Limits {
        nodes: Some(nodes),
        nnue: nnue.cloned(),
        ..Limits::default()
    };
    let mut records = Vec::new();
    let (mut winning, mut drawish) = (0u32, 0u32);
    let result = loop {
        match game.status() {
            Status::Checkmate(Color::White) => break 2,
            Status::Checkmate(Color::Black) => break 0,
            Status::Running => {}
            _ => break 1,
        }
        if ply >= MAX_PLIES {
            break 1;
        }
        let found = search_with(&game, &limits, table, &mut |_| {});
        let Some(mv) = found.best_move else {
            break 1;
        };
        let pos = *game.position();
        let white_score = if pos.side == Color::White {
            found.score
        } else {
            -found.score
        };

        // Adjudication: clearly won, or clearly drawn for a long time.
        winning = if white_score.abs() >= WIN_SCORE {
            winning + 1
        } else {
            0
        };
        if winning >= WIN_PLIES || white_score.abs() >= MATE_THRESHOLD {
            break if white_score > 0 { 2 } else { 0 };
        }
        drawish = if ply >= DRAW_FROM_PLY && white_score.abs() <= DRAW_SCORE {
            drawish + 1
        } else {
            0
        };
        if drawish >= DRAW_PLIES {
            break 1;
        }

        // Only quiet positions teach the evaluation well.
        let noisy = matches!(
            mv.kind,
            MoveKind::Capture
                | MoveKind::EnPassant
                | MoveKind::Promotion(_)
                | MoveKind::PromotionCapture(_)
        );
        if ply >= FIRST_KEPT_PLY
            && !noisy
            && !pos.in_check(pos.side)
            && white_score.abs() <= MAX_KEPT_SCORE
        {
            records.push(Record::from_position(&pos, white_score, ply));
        }
        game.play(mv);
        ply += 1;
    };
    for record in &mut records {
        record.result = result;
    }
    records
}

/// RANDOM_PLIES random moves from the start; only fairly even openings.
fn random_opening(state: &mut u64, nnue: Option<&Arc<Network>>) -> Game {
    loop {
        let mut game = Game::new(Position::start());
        for _ in 0..RANDOM_PLIES {
            let moves = legal_moves(game.position());
            if moves.is_empty() {
                break;
            }
            game.play(moves[(next_random(state) % moves.len() as u64) as usize]);
        }
        if game.status() != Status::Running {
            continue;
        }
        let limits = Limits {
            depth: Some(OPENING_CHECK_DEPTH),
            nnue: nnue.cloned(),
            ..Limits::default()
        };
        if search(&game, &limits).score.abs() <= MAX_OPENING_SCORE {
            return game;
        }
    }
}

/// What `engine datacheck` shows about a data folder.
#[derive(Default, Debug)]
pub struct DataSummary {
    pub positions: u64,
    pub files: usize,
    /// Chunks that are still growing (.part); the trainer reads only .bin.
    pub growing: usize,
    /// Black won, draw, White won.
    pub results: [u64; 3],
    pub white_to_move: u64,
    pub mean_abs_score: f64,
    pub broken: u64,
    /// A few positions as FEN with score and result.
    pub samples: Vec<String>,
}

/// Reads all data files of the folder and checks every record.
pub fn summarize(dir: &Path, samples: usize) -> Result<DataSummary, String> {
    let mut summary = DataSummary::default();
    let mut score_sum = 0f64;
    for path in data_files(dir)? {
        summary.files += 1;
        summary.growing += usize::from(is_growing(&path));
        let mut file = File::open(&path).map_err(|e| e.to_string())?;
        let mut buffer = vec![0u8; RECORD_SIZE * 65536];
        loop {
            let read = read_full(&mut file, &mut buffer)?;
            for bytes in buffer[..read].as_chunks::<RECORD_SIZE>().0 {
                match Record::from_bytes(bytes) {
                    Ok(record) => {
                        summary.positions += 1;
                        summary.results[record.result as usize] += 1;
                        if record.side == Color::White {
                            summary.white_to_move += 1;
                        }
                        score_sum += f64::from(record.score).abs();
                        let wanted =
                            summary.samples.len() < samples && summary.positions % 99_991 == 1;
                        if wanted {
                            let result = ["0-1", "1/2", "1-0"][record.result as usize];
                            summary.samples.push(format!(
                                "{}  score {:+} cp  result {result}",
                                record.fen(),
                                record.score
                            ));
                        }
                    }
                    Err(_) => summary.broken += 1,
                }
            }
            if read < buffer.len() {
                break;
            }
        }
    }
    if summary.positions > 0 {
        summary.mean_abs_score = score_sum / summary.positions as f64;
    }
    Ok(summary)
}

fn read_full(file: &mut File, buffer: &mut [u8]) -> Result<usize, String> {
    let mut read = 0;
    while read < buffer.len() {
        match file.read(&mut buffer[read..]).map_err(|e| e.to_string())? {
            0 => break,
            n => read += n,
        }
    }
    Ok(read)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_keep_the_position() {
        let fen = "r3k2r/pp3ppp/2n1bn2/q1bpp3/4P3/2NP1N2/PPPBBPPP/R2QK2R b - - 0 1";
        let pos = Position::from_fen(fen).unwrap();
        let mut record = Record::from_position(&pos, -37, 21);
        record.result = 2;
        let back = Record::from_bytes(&record.to_bytes()).unwrap();
        assert_eq!(back, record);
        assert_eq!(back.fen(), fen);
        assert_eq!(
            (back.score, back.result, back.side, back.ply),
            (-37, 2, Color::Black, 21)
        );
        let start = Record::from_position(&Position::start(), 0, 0);
        assert_eq!(
            Record::from_bytes(&start.to_bytes()).unwrap().fen(),
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w - - 0 1"
        );
    }

    #[test]
    fn a_game_gives_quiet_positions_with_its_result() {
        let table = Table::new(1);
        let net = crate::nnue::builtin().unwrap();
        for nnue in [None, Some(&net)] {
            let mut state = 12345;
            check_game(&play_game(&mut state, 800, &table, nnue));
        }
    }

    /// A folder of the first generation names no evaluation: it counts as
    /// the hand-written one. No metadata file: no evaluation yet.
    #[test]
    fn folders_without_an_evaluation_line_are_classic() {
        let dir = std::env::temp_dir().join(format!("oxigem-eval-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        assert_eq!(folder_evaluation(&dir), None);
        fs::write(dir.join(INFO_FILE), "Engine: Oxigem 1.1.5\nStellungen: 5\n").unwrap();
        assert_eq!(folder_evaluation(&dir).as_deref(), Some(CLASSIC_EVALUATION));
        fs::write(dir.join(INFO_FILE), "Engine: x\nBewertung: NNUE a\n").unwrap();
        assert_eq!(folder_evaluation(&dir).as_deref(), Some("NNUE a"));
        fs::remove_dir_all(&dir).unwrap();
    }

    fn check_game(records: &[Record]) {
        assert!(!records.is_empty());
        let result = records[0].result;
        for record in records {
            assert_eq!(record.result, result);
            assert!(i32::from(record.score).abs() <= MAX_KEPT_SCORE);
            assert!(u32::from(record.ply) >= FIRST_KEPT_PLY);
            let pos = Position::from_fen(&record.fen()).unwrap();
            assert!(!pos.in_check(pos.side), "{}", record.fen());
        }
    }

    #[test]
    fn records_need_one_king_per_side() {
        assert!(Record::from_bytes(&[0; RECORD_SIZE]).is_err());
        let pos = Position::from_fen("8/8/8/8/8/8/8/K6k w - - 0 1").unwrap();
        let mut bytes = Record::from_position(&pos, 0, 20).to_bytes();
        assert!(Record::from_bytes(&bytes).is_ok());
        bytes[8] = 0x55; // two white kings
        assert!(Record::from_bytes(&bytes).is_err());
    }

    fn chunk_files(dir: &Path, extension: &str) -> Vec<PathBuf> {
        data_files(dir)
            .unwrap()
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == extension))
            .collect()
    }

    fn records(count: usize) -> Vec<u8> {
        let record = Record::from_position(&Position::start(), 0, 20);
        (0..count).flat_map(|_| record.to_bytes()).collect()
    }

    #[test]
    fn generator_writes_chunks_and_continues_after_a_crash() {
        let dir = std::env::temp_dir().join(format!("oxigem-datagen-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut settings = DatagenSettings {
            positions: 200,
            threads: 2,
            nodes: 400,
            dir: dir.clone(),
            chunk: 64,
            source: "Oxigem test".into(),
            nnue: Some(crate::nnue::builtin().unwrap()),
            evaluation: "NNUE test".into(),
            low_priority: false,
        };
        let first = run_datagen(&settings, &mut |_, _, _| {}).unwrap();
        assert!(first >= 200);
        // At the goal every chunk is finished, none is larger than a chunk.
        assert!(chunk_files(&dir, GROWING).is_empty());
        let finished = chunk_files(&dir, FINISHED);
        assert!(finished.len() >= 4, "{finished:?}");
        for path in &finished {
            assert!(chunk_id(path).is_some(), "{path:?}");
            assert!(fs::metadata(path).unwrap().len() <= 64 * RECORD_SIZE as u64);
        }

        // A crash: thread 0 was writing a chunk; the power failure left
        // zeros and a part of a record at its end.
        let number = next_chunk(&dir, 0).unwrap();
        let growing = chunk_path(&dir, 0, number, GROWING);
        let mut bytes = records(10);
        bytes.extend([0; RECORD_SIZE]);
        bytes.extend([1, 2, 3]);
        fs::write(&growing, bytes).unwrap();
        // A growing chunk of a thread that this run does not have.
        let orphan = chunk_path(&dir, 7, 0, GROWING);
        fs::write(&orphan, records(3)).unwrap();
        // A file of the older layout, with a broken end.
        let mut old = records(5);
        old.extend([9, 9]);
        fs::write(dir.join("oxigem-05.bin"), old).unwrap();

        settings.positions = first + 10 + 3 + 5 + 100;
        let second = run_datagen(&settings, &mut |_, _, _| {}).unwrap();
        assert!(second >= settings.positions);
        // The broken ends are gone, the interrupted chunk was continued.
        let continued = chunk_path(&dir, 0, number, FINISHED);
        let length = fs::metadata(&continued).unwrap().len();
        assert!(length > 10 * RECORD_SIZE as u64 && length <= 64 * RECORD_SIZE as u64);
        assert_eq!(&fs::read(&continued).unwrap()[..10 * RECORD_SIZE], &records(10)[..]);
        assert_eq!(fs::read(chunk_path(&dir, 7, 0, FINISHED)).unwrap(), records(3));
        assert_eq!(fs::read(dir.join("oxigem-05.bin")).unwrap(), records(5));
        assert!(chunk_files(&dir, GROWING).is_empty());

        let summary = summarize(&dir, 3).unwrap();
        assert_eq!((summary.positions, summary.broken), (second, 0));
        // The metadata file knows both runs, each with its own seed.
        let info = fs::read_to_string(dir.join(INFO_FILE)).unwrap();
        assert!(info.contains("Engine: Oxigem test"), "{info}");
        assert!(info.contains(&format!("Stellungen: {second}")), "{info}");
        let runs: Vec<&str> = info.lines().filter(|l| l.starts_with("Lauf ")).collect();
        assert_eq!(runs.len(), 2, "{info}");
        let seed = |line: &str| line.split("Startwert ").nth(1).unwrap()[..16].to_string();
        assert_ne!(seed(runs[0]), seed(runs[1]));
        assert_eq!(summary.results.iter().sum::<u64>(), second);
        assert!(info.contains("Bewertung: NNUE test"), "{info}");

        // Another evaluation into this folder is refused, nothing changes.
        let growing = chunk_path(&dir, 0, 99, GROWING);
        fs::write(&growing, records(3)).unwrap();
        let before = fs::read_to_string(dir.join(INFO_FILE)).unwrap();
        let classic = DatagenSettings {
            nnue: None,
            evaluation: CLASSIC_EVALUATION.into(),
            positions: second + 1000,
            ..settings.clone()
        };
        let refused = run_datagen(&classic, &mut |_, _, _| {}).unwrap_err();
        assert!(refused.contains("NNUE test"), "{refused}");
        assert_eq!(fs::read_to_string(dir.join(INFO_FILE)).unwrap(), before);
        assert!(growing.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn chunk_names() {
        let dir = Path::new("daten");
        let path = chunk_path(dir, 3, 12, GROWING);
        assert!(path.ends_with("oxigem-03-00012.part"));
        assert_eq!(chunk_id(&path), Some((3, 12)));
        assert_eq!(chunk_id(&dir.join("oxigem-03.bin")), None);
        assert_eq!(chunk_id(&dir.join("info.txt")), None);
    }
}

//! Training positions from `engine datagen` (format: engine/src/datagen.rs).

use crate::net::Features;
use engine::datagen::{RECORD_SIZE, Record};
use engine::types::Color;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

pub type RawRecord = [u8; RECORD_SIZE];

/// One position ready for training.
pub struct Sample {
    pub features: Features,
    /// Oxigem's score in centipawns, from the side to move.
    pub score: f32,
    /// Result of the game from the side to move: 1 won, 0.5 draw, 0 lost.
    pub result: f32,
}

/// Positions left out by `train --skip-false-draws`: a draw although
/// Oxigem's score is beyond this many centipawns...
pub const FALSE_DRAW_SCORE: i16 = 500;
/// ...with at most this many pieces (kings included) on the board. In such
/// endgames Oxigem often failed to mate during the data generation (e.g.
/// rook against a bare king), so the result "draw" is wrong.
pub const FALSE_DRAW_PIECES: u32 = 6;

/// Is this position a "false draw" (see FALSE_DRAW_SCORE)? Read straight from
/// the bytes, so it costs almost nothing.
pub fn false_draw(raw: &RawRecord) -> bool {
    let occupied = u64::from_le_bytes(raw[0..8].try_into().expect("8 bytes"));
    let score = i16::from_le_bytes([raw[24], raw[25]]);
    raw[26] == 1 && score.unsigned_abs() > FALSE_DRAW_SCORE as u16 && occupied.count_ones() <= FALSE_DRAW_PIECES
}

pub fn sample(raw: &RawRecord) -> Result<Sample, String> {
    let record = Record::from_bytes(raw)?;
    let mut rest = record.occupied;
    let pieces = record.pieces[..record.count]
        .iter()
        .map(move |&(color, piece)| {
            let square = rest.trailing_zeros() as usize;
            rest &= rest - 1;
            (square, color, piece)
        });
    let features = Features::new(record.side, pieces);
    let white_result = f32::from(record.result) / 2.0;
    let (score, result) = match record.side {
        Color::White => (f32::from(record.score), white_result),
        Color::Black => (-f32::from(record.score), 1.0 - white_result),
    };
    Ok(Sample {
        features,
        score,
        result,
    })
}

/// The finished data files (*.bin) of one or more folders: every folder
/// sorted, the folders in the given order. Growing chunks (.part) are left
/// out. Every folder must hold data.
pub fn data_files(dirs: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut all = Vec::new();
    for dir in dirs {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .map_err(|e| format!("{}: {e}", dir.display()))?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "bin"))
            .collect();
        files.sort();
        if files.is_empty() {
            return Err(format!("{}: keine Trainingsdaten (*.bin)", dir.display()));
        }
        all.extend(files);
    }
    if all.is_empty() {
        return Err("no folder with training data given".into());
    }
    Ok(all)
}

/// A part of one data file, counted in positions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FileRange {
    pub path: PathBuf,
    pub start: u64,
    pub len: u64,
}

/// Which positions `skip` and `limit` select, file by file.
///
/// Order: every file is read from its start. `skip` and `limit` count over
/// all files of all folders together and are split evenly: from each file
/// the first ceil(skip / files) positions are skipped, then up to
/// ceil(limit / files) are taken (the total is cut to `limit`, at the end of
/// the last files). So `train --limit N` and `check --skip N` never share a
/// position.
pub fn ranges(dirs: &[PathBuf], skip: u64, limit: Option<u64>) -> Result<Vec<FileRange>, String> {
    let files = data_files(dirs)?;
    let count = files.len() as u64;
    let skip_per_file = skip.div_ceil(count);
    let per_file = limit.map(|l| l.div_ceil(count));
    let mut left = limit.unwrap_or(u64::MAX);
    let mut ranges = Vec::new();
    for path in files {
        let size = fs::metadata(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .len()
            / RECORD_SIZE as u64;
        let available = size.saturating_sub(skip_per_file);
        let len = per_file.map_or(available, |p| p.min(available)).min(left);
        left -= len;
        ranges.push(FileRange {
            path,
            start: skip_per_file,
            len,
        });
    }
    Ok(ranges)
}

pub fn read_range(file: &mut File, path: &Path, start: u64, len: u64, out: &mut Vec<RawRecord>) -> Result<(), String> {
    let mut bytes = vec![0u8; len as usize * RECORD_SIZE];
    file.seek(SeekFrom::Start(start * RECORD_SIZE as u64))
        .and_then(|_| file.read_exact(&mut bytes))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    out.extend(bytes.as_chunks::<RECORD_SIZE>().0.iter().copied());
    Ok(())
}

/// Reads the selected positions into memory (see `ranges`).
pub fn load(dirs: &[PathBuf], skip: u64, limit: Option<u64>) -> Result<Vec<RawRecord>, String> {
    let ranges = ranges(dirs, skip, limit)?;
    // The list is made once in its full size: growing it step by step can
    // briefly need twice the memory.
    let mut records = Vec::with_capacity(ranges.iter().map(|r| r.len as usize).sum());
    for range in &ranges {
        let mut file =
            File::open(&range.path).map_err(|e| format!("{}: {e}", range.path.display()))?;
        read_range(&mut file, &range.path, range.start, range.len, &mut records)?;
    }
    Ok(records)
}

/// Shuffles in place (Fisher-Yates with a fixed seed: repeatable).
pub fn shuffle<T>(items: &mut [T], seed: u64) {
    let mut state = seed | 1;
    for i in (1..items.len()).rev() {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        items.swap(i, (state % (i as u64 + 1)) as usize);
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use engine::position::Position;

    /// A folder with files of the given lengths; every record carries its
    /// own number (file * 100 + index) in the ply field.
    pub(crate) fn numbered_folder(name: &str, files: &[(u16, u16)]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("oxigem-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let pos = Position::start();
        for &(file, length) in files {
            let bytes: Vec<u8> = (0..length)
                .flat_map(|i| Record::from_position(&pos, 0, u32::from(file * 100 + i)).to_bytes())
                .collect();
            fs::write(dir.join(format!("oxigem-{file:02}.bin")), bytes).unwrap();
        }
        dir
    }

    pub(crate) fn id(r: &RawRecord) -> u16 {
        Record::from_bytes(r).unwrap().ply
    }

    #[test]
    fn training_and_check_ranges_do_not_overlap() {
        let dir = numbered_folder("load", &[(0, 10), (1, 9), (2, 11)]);
        let dirs = [dir.clone()];
        let train: Vec<u16> = load(&dirs, 0, Some(14)).unwrap().iter().map(id).collect();
        let check: Vec<u16> = load(&dirs, 14, None).unwrap().iter().map(id).collect();
        assert_eq!(train.len(), 14);
        assert!(
            train.iter().all(|t| !check.contains(t)),
            "{train:?} {check:?}"
        );
        // Everything behind the first 5 of each file is checked.
        assert_eq!(
            check,
            [
                5, 6, 7, 8, 9, 105, 106, 107, 108, 205, 206, 207, 208, 209, 210
            ]
        );
        assert_eq!(load(&dirs, 14, Some(4)).unwrap().len(), 4);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn several_folders_count_together() {
        let a = numbered_folder("folder-a", &[(0, 10), (1, 10)]);
        let b = numbered_folder("folder-b", &[(5, 10)]);
        let dirs = [a.clone(), b.clone()];
        let all: Vec<u16> = load(&dirs, 0, None).unwrap().iter().map(id).collect();
        assert_eq!(all.len(), 30);
        assert!(all.contains(&9) && all.contains(&509));
        // Split evenly over all three files of both folders.
        let some: Vec<u16> = load(&dirs, 0, Some(6)).unwrap().iter().map(id).collect();
        assert_eq!(some, [0, 1, 100, 101, 500, 501]);
        // A folder without data is an error, not silently ignored.
        let empty = std::env::temp_dir().join(format!("oxigem-empty-{}", std::process::id()));
        fs::create_dir_all(&empty).unwrap();
        assert!(load(&[a.clone(), empty.clone()], 0, None).is_err());
        for dir in [a, b, empty] {
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[test]
    fn black_to_move_is_seen_from_black() {
        let pos = Position::from_fen("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1").unwrap();
        let mut record = Record::from_position(&pos, 120, 30);
        record.result = 2; // White won
        let s = sample(&record.to_bytes()).unwrap();
        assert_eq!((s.score, s.result, s.features.count), (-120.0, 0.0, 3));
    }

    #[test]
    fn false_draws_are_found() {
        let raw = |fen: &str, score: i32, result: u8| {
            let mut record = Record::from_position(&Position::from_fen(fen).unwrap(), score, 40);
            record.result = result;
            record.to_bytes()
        };
        let rook = "3R4/1k6/8/8/8/8/7K/8 b - - 0 1"; // 3 pieces
        let six = "3R4/1k6/8/8/8/1pp5/7K/1N6 b - - 0 1"; // 6 pieces
        let seven = "3R4/1k6/8/8/8/1pp5/6PK/1N6 b - - 0 1"; // 7 pieces
        // The position of the data check: rook against bare king, +702, draw.
        assert!(false_draw(&raw(rook, 702, 1)));
        assert!(false_draw(&raw(rook, -702, 1)));
        assert!(false_draw(&raw(six, 501, 1)));
        // Not left out: won, exactly 500, 7 pieces.
        assert!(!false_draw(&raw(rook, 702, 2)));
        assert!(!false_draw(&raw(rook, 500, 1)));
        assert!(!false_draw(&raw(rook, -500, 1)));
        assert!(!false_draw(&raw(seven, 900, 1)));
    }
}

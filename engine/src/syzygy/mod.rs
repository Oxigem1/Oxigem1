//! Syzygy endgame tables: the exact result of positions with few pieces.
//!
//! WDL files (`.rtbw`) give win, draw or loss; DTZ files (`.rtbz`) the
//! distance to the next capture or pawn move. Own Rust code; the file
//! format was designed by Ronald de Man, the reference for the layout was
//! Fathom (MIT license).
//!
//! Every lookup either gives an exact value or "unknown" (`None`). Missing or
//! broken files never stop the engine: the search then simply goes on
//! without the table.

mod check;
mod encoding;
mod material;
mod probe;
mod table;

pub use check::CheckReport;
use crate::movegen::legal_moves;
use crate::position::Position;
use crate::types::{Move, MoveKind, Piece};
use material::{Material, key, position_counts};
use probe::Miss;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use table::{DTZ_MAGIC, Kind, Table, WDL_MAGIC};

/// Win/draw/loss for the side to move.
pub const LOSS: i32 = -2;
/// Lost, but the fifty-move rule saves the draw.
pub const BLESSED_LOSS: i32 = -1;
pub const DRAW: i32 = 0;
/// Won, but the fifty-move rule makes it a draw.
pub const CURSED_WIN: i32 = 1;
pub const WIN: i32 = 2;

/// Files larger than this are not loaded (5-piece files are far smaller).
const MAX_FILE_BYTES: u64 = 2 << 30;

/// One file, loaded on its first use.
struct LazyFile {
    path: PathBuf,
    kind: Kind,
    table: OnceLock<Option<Table>>,
}

struct Entry {
    material: Material,
    wdl: Option<LazyFile>,
    dtz: Option<LazyFile>,
}

/// All tables found in the folders of `SyzygyPath`.
pub struct Tablebases {
    entries: Vec<Entry>,
    by_key: HashMap<u64, usize>,
    largest: u32,
    wdl_files: usize,
    dtz_files: usize,
    /// Problems found while opening or loading, for `info string`.
    problems: Mutex<Vec<String>>,
}

impl Tablebases {
    /// Finds the tables in the given folders (separated by `;` on Windows,
    /// by `:` elsewhere). Never fails: what is missing is reported in
    /// `take_problems` and simply not used.
    pub fn open(paths: &str) -> Tablebases {
        let mut tb = Tablebases {
            entries: Vec::new(),
            by_key: HashMap::new(),
            largest: 0,
            wdl_files: 0,
            dtz_files: 0,
            problems: Mutex::new(Vec::new()),
        };
        let separator = if cfg!(windows) { ';' } else { ':' };
        let mut problems = Vec::new();
        for folder in paths.split(separator).map(str::trim).filter(|p| !p.is_empty()) {
            let Ok(dir) = std::fs::read_dir(folder) else {
                problems.push(format!("folder {folder} not found"));
                continue;
            };
            let mut files: Vec<PathBuf> = dir.flatten().map(|e| e.path()).collect();
            files.sort();
            for path in files {
                tb.add_file(&path, &mut problems);
            }
        }
        tb.largest = tb
            .entries
            .iter()
            .filter(|e| e.wdl.is_some())
            .map(|e| e.material.piece_count as u32)
            .max()
            .unwrap_or(0);
        tb.problems = Mutex::new(problems);
        tb
    }

    fn add_file(&mut self, path: &Path, problems: &mut Vec<String>) {
        let (Some(stem), Some(ext)) = (path.file_stem(), path.extension()) else {
            return;
        };
        let kind = match ext.to_string_lossy().to_ascii_lowercase().as_str() {
            "rtbw" => Kind::Wdl,
            "rtbz" => Kind::Dtz,
            _ => return,
        };
        let name = stem.to_string_lossy();
        let Some(material) = Material::from_name(&name) else {
            problems.push(format!("{} is not a table name, skipped", path.display()));
            return;
        };
        if !has_magic(path, kind) {
            problems.push(format!("{} is not a valid table file, skipped", path.display()));
            return;
        }
        let index = match self.by_key.get(&material.key) {
            Some(&i) => i,
            None => {
                self.entries.push(Entry { material: material.clone(), wdl: None, dtz: None });
                let i = self.entries.len() - 1;
                self.by_key.insert(material.key, i);
                self.by_key.insert(material.key2, i);
                i
            }
        };
        let entry = &mut self.entries[index];
        let slot = if kind == Kind::Wdl { &mut entry.wdl } else { &mut entry.dtz };
        if slot.is_none() {
            *slot = Some(LazyFile { path: path.to_path_buf(), kind, table: OnceLock::new() });
            if kind == Kind::Wdl {
                self.wdl_files += 1;
            } else {
                self.dtz_files += 1;
            }
        }
    }

    /// Most pieces of a WDL table found; 0 = no tables.
    pub fn largest(&self) -> u32 {
        self.largest
    }

    /// Short report, e.g. "145 WDL and 145 DTZ files, up to 5 pieces".
    pub fn summary(&self) -> String {
        format!(
            "{} WDL and {} DTZ files, up to {} pieces",
            self.wdl_files, self.dtz_files, self.largest
        )
    }

    /// Name of the table for this material (e.g. "KRvK"), if there is one.
    pub fn table_name(&self, pos: &Position) -> Option<&str> {
        let i = *self.by_key.get(&key(&position_counts(pos)))?;
        Some(&self.entries[i].material.name)
    }

    /// Problems found since the last call (each reported once).
    pub fn take_problems(&self) -> Vec<String> {
        self.problems.lock().map(|mut p| std::mem::take(&mut *p)).unwrap_or_default()
    }

    fn report(&self, text: String) {
        if let Ok(mut p) = self.problems.lock() {
            p.push(text);
        }
    }

    /// The loaded table, or `None` if it is missing or broken.
    fn table<'a>(&self, entry: &'a Entry, kind: Kind) -> Option<&'a Table> {
        let file = if kind == Kind::Wdl { entry.wdl.as_ref() } else { entry.dtz.as_ref() }?;
        file.table
            .get_or_init(|| {
                let table = load(&file.path, file.kind, &entry.material);
                if table.is_none() {
                    self.report(format!("{} could not be read, not used", file.path.display()));
                }
                table
            })
            .as_ref()
    }

    /// Reads the table of `pos` directly (no captures considered).
    fn read(&self, pos: &Position, kind: Kind, wdl: i32) -> Result<i32, Miss> {
        let counts = position_counts(pos);
        if counts.iter().flatten().map(|&n| u32::from(n)).sum::<u32>() == 2 {
            return Ok(DRAW); // only the kings
        }
        let entry = self.by_key.get(&key(&counts)).map(|&i| &self.entries[i]);
        let entry = entry.ok_or(Miss::Fail)?;
        let table = self.table(entry, kind).ok_or(Miss::Fail)?;
        probe::read(pos, &entry.material, table, wdl)
    }

    /// Win/draw/loss (`LOSS`..`WIN`) for the side to move, or `None` if the
    /// tables do not know the position (too many pieces, castling rights,
    /// table missing or broken). The fifty-move counter is not considered:
    /// the result holds right after a capture or pawn move.
    pub fn probe_wdl(&self, pos: &Position) -> Option<i32> {
        if pos.castling != 0 || pos.all().count_ones() > self.largest {
            return None;
        }
        self.wdl_search(pos, false).ok().map(|(wdl, _)| wdl)
    }

    /// Distance to zeroing in plies for the side to move: positive = win,
    /// negative = loss, 0 = draw. A move that captures or moves a pawn
    /// resets the fifty-move counter ("zeroing"); with no such move left it
    /// is the distance to mate. 101 and more (or -101 and less): the win
    /// (loss) comes too late for the fifty-move rule. The value can be one
    /// ply too high (tables that store full moves), never too low.
    /// `None` if the tables do not know the position.
    pub fn probe_dtz(&self, pos: &Position) -> Option<i32> {
        if pos.castling != 0 || pos.all().count_ones() > self.largest {
            return None;
        }
        self.dtz(pos, 0).ok()
    }

    fn dtz(&self, pos: &Position, depth: u32) -> Result<i32, Miss> {
        let (wdl, zeroing_best) = self.wdl_search(pos, true)?;
        if wdl == DRAW {
            return Ok(0); // DTZ files do not store draws
        }
        if zeroing_best {
            return Ok(dtz_before_zeroing(wdl));
        }
        match self.read(pos, Kind::Dtz, wdl) {
            Ok(value) => {
                let cursed = wdl == CURSED_WIN || wdl == BLESSED_LOSS;
                Ok((value + if cursed { 100 } else { 0 }) * wdl.signum())
            }
            Err(Miss::OtherSide) if depth == 0 => {
                // The file stores the other side to move: one move deeper.
                let mut best = i32::MAX;
                for mv in legal_moves(pos) {
                    let zeroing = is_capture(mv) || is_pawn_move(pos, mv);
                    let next = pos.make_move(mv).ok_or(Miss::Fail)?;
                    let mut value = if zeroing {
                        -dtz_before_zeroing(self.wdl_search(&next, false)?.0)
                    } else {
                        -self.dtz(&next, depth + 1)?
                    };
                    if value == 1 && next.in_check(next.side) && legal_moves(&next).is_empty() {
                        best = 1; // this move mates
                    }
                    if !zeroing {
                        value += value.signum();
                    }
                    if value < best && value.signum() == wdl.signum() {
                        best = value;
                    }
                }
                Ok(if best == i32::MAX { -1 } else { best })
            }
            Err(_) => Err(Miss::Fail),
        }
    }

    /// The tables store nonsense where capturing is best and do not know en
    /// passant, so the captures (and with `zeroing` the pawn moves) are tried
    /// first. Also says whether the best result comes from such a move.
    fn wdl_search(&self, pos: &Position, zeroing: bool) -> Result<(i32, bool), Miss> {
        let moves = legal_moves(pos);
        let mut best = LOSS;
        let mut tried = 0;
        for &mv in &moves {
            if !is_capture(mv) && !(zeroing && is_pawn_move(pos, mv)) {
                continue;
            }
            tried += 1;
            let next = pos.make_move(mv).ok_or(Miss::Fail)?;
            let value = -self.wdl_search(&next, false)?.0;
            if value > best {
                best = value;
                if value >= WIN {
                    return Ok((value, true));
                }
            }
        }
        let all_tried = tried > 0 && tried == moves.len();
        let value = if all_tried { best } else { self.read(pos, Kind::Wdl, DRAW)? };
        if best >= value {
            return Ok((best, best > DRAW || all_tried));
        }
        Ok((value, false))
    }
}

/// DTZ of a position whose best move captures or moves a pawn.
fn dtz_before_zeroing(wdl: i32) -> i32 {
    match wdl {
        WIN => 1,
        CURSED_WIN => 101,
        BLESSED_LOSS => -101,
        LOSS => -1,
        _ => 0,
    }
}

/// True if `mv` captures or moves a pawn (resets the fifty-move counter).
pub fn is_zeroing(pos: &Position, mv: Move) -> bool {
    is_capture(mv) || is_pawn_move(pos, mv)
}

fn is_capture(mv: Move) -> bool {
    matches!(mv.kind, MoveKind::Capture | MoveKind::EnPassant | MoveKind::PromotionCapture(_))
}

fn is_pawn_move(pos: &Position, mv: Move) -> bool {
    matches!(pos.piece_at(mv.from), Some((_, Piece::Pawn)))
}

fn has_magic(path: &Path, kind: Kind) -> bool {
    use std::io::Read;
    let magic = if kind == Kind::Wdl { WDL_MAGIC } else { DTZ_MAGIC };
    let mut head = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut head))
        .is_ok_and(|_| head == magic)
}

fn load(path: &Path, kind: Kind, material: &Material) -> Option<Table> {
    let size = std::fs::metadata(path).ok()?.len();
    if size > MAX_FILE_BYTES {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    Table::parse(bytes, kind, material)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("oxigem-syzygy-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Small real tables (KPvK and what a promotion leads to), in git.
    fn real_tables() -> Tablebases {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/syzygy");
        let tb = Tablebases::open(dir);
        assert!(tb.take_problems().is_empty());
        tb
    }

    #[test]
    fn reads_real_tables() {
        let tb = real_tables();
        assert_eq!(tb.largest(), 3);
        assert_eq!(tb.summary(), "5 WDL and 1 DTZ files, up to 3 pieces");
        let cases = [
            // King in front of the pawn: won with either side to move.
            ("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", WIN),
            ("4k3/8/4K3/4P3/8/8/8/8 b - - 0 1", LOSS),
            // Pawn on the 7th: White to move wins (Kd6, Kd7), Black is stalemated.
            ("4k3/4P3/4K3/8/8/8/8/8 w - - 0 1", WIN),
            ("4k3/4P3/4K3/8/8/8/8/8 b - - 0 1", DRAW),
            // Rook pawn with the defending king in front: a draw.
            ("8/8/8/8/8/k7/P7/K7 w - - 0 1", DRAW),
            // The same with the colors swapped (table read from the other side).
            ("8/8/8/8/4p3/4k3/8/4K3 b - - 0 1", WIN),
            ("8/8/8/4k3/8/8/8/R3K3 w - - 0 1", WIN),
            ("8/8/8/8/8/2k5/8/K1Q5 b - - 0 1", LOSS),
            // The rook hangs: taking it leaves the kings alone.
            ("8/8/8/8/8/8/1k6/1R2K3 b - - 0 1", DRAW),
            ("8/8/8/4k3/8/8/8/2B1K3 w - - 0 1", DRAW),
            ("8/8/8/4k3/8/8/8/1N2K3 b - - 0 1", DRAW),
        ];
        for (fen, expected) in cases {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(tb.probe_wdl(&pos), Some(expected), "{fen}");
        }
        // DTZ in plies (values as python-chess gives them).
        let dtz_cases = [
            ("4k3/8/4K3/4P3/8/8/8/8 w - - 0 1", 3),
            ("4k3/8/4K3/4P3/8/8/8/8 b - - 0 1", -4),
            ("4k3/4P3/4K3/8/8/8/8/8 w - - 0 1", 5),
            ("8/8/8/8/8/k7/P7/K7 w - - 0 1", 0),
            ("8/8/8/8/4p3/4k3/8/4K3 b - - 0 1", 3),
            ("8/8/8/8/8/8/4P3/k3K3 w - - 0 1", 1),
            ("8/8/8/8/8/8/4P3/k3K3 b - - 0 1", -2),
        ];
        for (fen, expected) in dtz_cases {
            let pos = Position::from_fen(fen).unwrap();
            assert_eq!(tb.probe_dtz(&pos), Some(expected), "{fen}");
        }
        // No DTZ file for KRvK in the test set: unknown, not a guess.
        let krk = Position::from_fen("8/8/8/4k3/8/8/8/R3K3 w - - 0 1").unwrap();
        assert_eq!(tb.probe_dtz(&krk), None);
        // Too many pieces or castling rights: unknown.
        let four = Position::from_fen("8/8/8/4k3/8/8/8/1N2KN2 w - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&four), None);
        let castling = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&castling), None);
        assert!(tb.take_problems().is_empty());
    }

    #[test]
    fn real_tables_fit_their_moves() {
        let report = real_tables().self_check(3000, 12345);
        assert!(report.errors.is_empty(), "{:?}", report.errors);
        assert_eq!(report.skipped, 0);
        assert!(report.checked > 2000);
        assert!(report.results.iter().all(|&n| n > 0), "wins, draws and losses");
    }

    #[test]
    fn missing_folder_gives_no_tables() {
        let tb = Tablebases::open("C:\\no such folder\\syzygy");
        assert_eq!(tb.largest(), 0);
        assert_eq!(tb.take_problems().len(), 1);
        assert!(tb.take_problems().is_empty(), "reported only once");
        let pos = Position::from_fen("8/8/8/4k3/8/8/8/R3K3 w - - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&pos), None);
        assert_eq!(Tablebases::open("").largest(), 0);
    }

    #[test]
    fn broken_files_never_crash() {
        let dir = temp_dir("broken");
        // Wrong magic: skipped at once.
        std::fs::write(dir.join("KQvK.rtbw"), b"not a table").unwrap();
        // Right magic, then garbage of many kinds.
        let mut seed = 0x1234_5678_9abc_def1u64;
        let names = ["KRvK", "KBNvK", "KPvK", "KPvKP", "KRPvKR", "KNNvK"];
        let fens = [
            "8/8/8/4k3/8/8/8/R3K3 w - - 0 1",
            "8/8/8/4k3/8/8/8/2B1KN2 w - - 0 1",
            "8/8/8/4k3/8/8/4P3/4K3 b - - 0 1",
            "8/4p3/8/4k3/8/8/4P3/4K3 w - - 0 1",
            "8/8/8/3rk3/8/8/4P3/R3K3 b - - 0 1",
            "8/8/8/4k3/8/8/8/1N2KN2 w - - 0 1",
        ];
        for round in 0..300 {
            for (name, fen) in names.iter().zip(fens) {
                let len = (crate::types::next_random(&mut seed) % 600) as usize;
                let mut bytes = WDL_MAGIC.to_vec();
                for i in 0..len {
                    let r = crate::types::next_random(&mut seed);
                    // Mostly small numbers, so that the parser gets far.
                    bytes.push(if i % 3 == 0 { (r % 256) as u8 } else { (r % 8) as u8 });
                }
                if round % 2 == 0 && bytes.len() > 4 {
                    bytes[4] = if name.contains('P') { 2 } else { 0 } | u8::from(name != &"KPvKP");
                }
                std::fs::write(dir.join(format!("{name}.rtbw")), &bytes).unwrap();
                let tb = Tablebases::open(dir.to_str().unwrap());
                let pos = Position::from_fen(fen).unwrap();
                // Any answer is fine, as long as nothing crashes.
                let _ = tb.probe_wdl(&pos);
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn kings_alone_are_a_draw_and_castling_is_not_probed() {
        let dir = temp_dir("empty");
        std::fs::write(dir.join("KRvK.rtbw"), WDL_MAGIC).unwrap();
        let tb = Tablebases::open(dir.to_str().unwrap());
        assert_eq!(tb.largest(), 3);
        let castling = Position::from_fen("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1").unwrap();
        assert_eq!(tb.probe_wdl(&castling), None);
        // Rook can be taken: the capture leads to K vs K.
        let take = Position::from_fen("8/8/8/8/8/8/1k6/1R2K3 b - - 0 1").unwrap();
        // The table itself is broken, so the result is unknown or the draw.
        assert!(matches!(tb.probe_wdl(&take), None | Some(DRAW)));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

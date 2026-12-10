//! Training data straight from the disk, with little memory.
//!
//! The selected positions (one or more folders, `--skip` and `--limit` as in
//! `data::ranges`) are cut into blocks of BLOCK positions. A small part is
//! set aside for checking (the last positions of every file) and kept in
//! memory; it is never trained on.
//!
//! Every epoch puts all blocks of all files and folders into a new random
//! order and goes through them window by window: a window holds `window`
//! positions from many blocks all over the data (with the defaults about
//! 2,000 blocks of 4,096), which are read from the disk and shuffled. A
//! batch therefore mixes positions from all over the data, and the order
//! changes from epoch to epoch. One reader thread reads the next window
//! while the current one is trained on, so at most two windows are in
//! memory: about 2 x window x 32 bytes (default 8 Mi positions = 512 MiB).

use crate::data::{FileRange, RawRecord, ranges, read_range, shuffle};
use engine::datagen::RECORD_SIZE;
use std::fs::File;
use std::path::PathBuf;
use std::sync::mpsc::sync_channel;

/// Positions per block: 128 KiB, read in one go.
pub const BLOCK: u64 = 4096;
/// Positions per window by default (8 Mi = 256 MiB).
pub const DEFAULT_WINDOW: usize = 8 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct Block {
    file: usize,
    start: u64,
    len: u64,
}

pub struct Stream {
    files: Vec<PathBuf>,
    blocks: Vec<Block>,
    /// Training positions (every epoch uses each once).
    pub positions: u64,
    /// Positions per window.
    pub window: usize,
}

impl Stream {
    /// The training stream and the positions set aside for checking: about
    /// `validation` positions, taken evenly from the ends of the files.
    pub fn open(
        dirs: &[PathBuf],
        skip: u64,
        limit: Option<u64>,
        validation: u64,
        window: usize,
    ) -> Result<(Stream, Vec<RawRecord>), String> {
        let selected = ranges(dirs, skip, limit)?;
        let used = selected.iter().filter(|r| r.len > 0).count().max(1) as u64;
        let per_file = validation.div_ceil(used);
        let mut left = validation;
        let mut checks = Vec::with_capacity(validation as usize);
        let (mut files, mut blocks, mut positions) = (Vec::new(), Vec::new(), 0u64);
        for FileRange { path, start, len } in selected {
            let held = per_file.min(len / 2).min(left);
            left -= held;
            let train = len - held;
            if held > 0 {
                let mut file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                read_range(&mut file, &path, start + train, held, &mut checks)?;
            }
            let mut offset = 0;
            while offset < train {
                let block_len = BLOCK.min(train - offset);
                blocks.push(Block {
                    file: files.len(),
                    start: start + offset,
                    len: block_len,
                });
                offset += block_len;
            }
            positions += train;
            files.push(path);
        }
        if positions == 0 {
            return Err("no positions to learn from".into());
        }
        let stream = Stream {
            files,
            blocks,
            positions,
            window: window.max(1),
        };
        Ok((stream, checks))
    }

    pub fn files(&self) -> usize {
        self.files.len()
    }

    pub fn blocks(&self) -> usize {
        self.blocks.len()
    }

    /// Memory for the windows (two at most), in bytes.
    pub fn window_bytes(&self) -> u64 {
        2 * self.window.min(self.positions as usize) as u64 * RECORD_SIZE as u64
    }

    /// One epoch: calls `train` with shuffled windows that together hold
    /// every training position exactly once. Same seed and epoch, same order.
    pub fn epoch(
        &self,
        epoch: u32,
        seed: u64,
        train: &mut dyn FnMut(&[RawRecord]),
    ) -> Result<(), String> {
        let epoch_seed = seed ^ u64::from(epoch + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut order: Vec<usize> = (0..self.blocks.len()).collect();
        shuffle(&mut order, epoch_seed);
        // Windows: consecutive groups of the shuffled blocks.
        let mut windows: Vec<Vec<usize>> = Vec::new();
        let mut size = usize::MAX;
        for b in order {
            if size >= self.window {
                windows.push(Vec::new());
                size = 0;
            }
            windows.last_mut().unwrap().push(b);
            size += self.blocks[b].len as usize;
        }
        std::thread::scope(|scope| {
            // No room in the channel: the reader holds one finished window
            // until the trainer takes it, so at most two are in memory.
            let (sender, receiver) = sync_channel::<Vec<RawRecord>>(0);
            let reader = scope.spawn(move || -> Result<(), String> {
                let mut open: Vec<Option<File>> = (0..self.files.len()).map(|_| None).collect();
                for (number, mut group) in windows.into_iter().enumerate() {
                    // Read in file order (fewer jumps on the disk); the
                    // window is shuffled afterwards anyway.
                    group.sort_by_key(|&b| (self.blocks[b].file, self.blocks[b].start));
                    let total = group.iter().map(|&b| self.blocks[b].len as usize).sum();
                    let mut window = Vec::with_capacity(total);
                    for b in group {
                        let Block { file, start, len } = self.blocks[b];
                        let path = &self.files[file];
                        if open[file].is_none() {
                            open[file] = Some(
                                File::open(path).map_err(|e| format!("{}: {e}", path.display()))?,
                            );
                        }
                        let handle = open[file].as_mut().expect("opened above");
                        read_range(handle, path, start, len, &mut window)?;
                    }
                    shuffle(&mut window, epoch_seed ^ (number as u64 + 1));
                    if sender.send(window).is_err() {
                        break;
                    }
                }
                Ok(())
            });
            for window in receiver {
                train(&window);
            }
            reader
                .join()
                .map_err(|_| "the reading thread crashed".to_string())?
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::tests::{id, numbered_folder};
    use std::collections::HashSet;

    /// Every training position comes exactly once per epoch, never one of
    /// the checking positions; the order differs between epochs and is the
    /// same again with the same seed. Two folders count together.
    #[test]
    fn every_position_once_per_epoch() {
        let a = numbered_folder("stream-a", &[(0, 90), (1, 70)]);
        let b = numbered_folder("stream-b", &[(2, 99)]);
        let dirs = [a.clone(), b.clone()];
        let (stream, checks) = Stream::open(&dirs, 0, None, 9, 1).unwrap();
        // Checking: the last 3 of every file.
        let checks: Vec<u16> = checks.iter().map(id).collect();
        assert_eq!(checks, [87, 88, 89, 167, 168, 169, 296, 297, 298]);
        assert_eq!(stream.positions, 259 - 9);

        let run = |epoch, seed| {
            let mut seen = Vec::new();
            let mut windows = 0;
            stream
                .epoch(epoch, seed, &mut |w| {
                    windows += 1;
                    seen.extend(w.iter().map(id));
                })
                .unwrap();
            (seen, windows)
        };
        let (first, windows) = run(0, 7);
        assert_eq!(first.len() as u64, stream.positions);
        let unique: HashSet<u16> = first.iter().copied().collect();
        assert_eq!(unique.len(), first.len());
        assert!(checks.iter().all(|c| !unique.contains(c)));
        // Windows smaller than a block hold one block each.
        assert_eq!(windows, 3);
        assert_eq!(run(0, 7).0, first);
        assert_ne!(run(1, 7).0, first);
        // Shuffled: not in file order.
        let mut sorted = first.clone();
        sorted.sort();
        assert_ne!(sorted, first);
        for dir in [a, b] {
            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// --skip and --limit select the same positions as in memory.
    #[test]
    fn same_selection_as_loading() {
        let dir = numbered_folder("stream-sel", &[(0, 50), (1, 40), (2, 60)]);
        let dirs = [dir.clone()];
        let (stream, checks) = Stream::open(&dirs, 30, Some(60), 6, 4096).unwrap();
        let mut seen: Vec<u16> = checks.iter().map(id).collect();
        stream.epoch(0, 1, &mut |w| seen.extend(w.iter().map(id))).unwrap();
        let mut loaded: Vec<u16> = crate::data::load(&dirs, 30, Some(60))
            .unwrap()
            .iter()
            .map(id)
            .collect();
        seen.sort();
        loaded.sort();
        assert_eq!(seen, loaded);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

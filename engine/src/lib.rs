//! Oxigem, a chess engine.

/// Name of the engine.
pub const NAME: &str = "Oxigem";
/// The UCI name. The version is not part of it, UCI sends it as `id version`.
pub const FULL_NAME: &str = NAME;
/// Detailed version: major.feature.fix. The same as in the file VERSION in
/// the project folder and in engine/Cargo.toml (tests check that). Not part
/// of the UCI name.
pub const RELEASE: &str = "3.2.1";

pub mod arena;
pub mod attacks;
pub mod baseline;
mod baseline_eval;
pub mod book;
pub mod datagen;
pub mod draw;
pub mod eval;
pub mod game;
pub mod level_eval;
pub mod movegen;
pub mod nnue;
pub mod opponents;
pub mod perft;
pub mod pgn;
pub mod play;
pub mod position;
pub mod search;
pub mod see;
pub mod sha256;
pub mod sprt;
pub mod syzygy;
pub mod strength;
pub mod table;
pub mod time;
pub mod types;
pub mod uci;

#[cfg(test)]
mod tests {
    #[test]
    fn full_name_is_the_name() {
        assert_eq!(super::FULL_NAME, "Oxigem");
    }

    #[test]
    fn release_matches_the_version_file() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../VERSION");
        let file = std::fs::read_to_string(path).expect("VERSION in the project folder");
        assert_eq!(file.trim(), super::RELEASE);
    }

    /// engine/Cargo.toml must carry the same version as VERSION. When it
    /// changes, `cargo build` in analyse, gui and nnue updates their lock files.
    #[test]
    fn cargo_version_matches_the_version_file() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../VERSION");
        let file = std::fs::read_to_string(path).expect("VERSION in the project folder");
        assert_eq!(env!("CARGO_PKG_VERSION"), file.trim());
    }
}

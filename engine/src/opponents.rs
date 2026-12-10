//! Earlier versions of the engine as opponents. Their source code is taken
//! from the git history and built on first use, below `target/opponents`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub struct Version {
    pub name: String,
    commit: String,
    /// Replacement for main.rs, for versions that do not speak UCI.
    adapter: Option<&'static str>,
}

/// (name, commit). Add each finished release here, so that the next one can
/// play against it.
pub const RELEASES: [(&str, &str); 1] = [
    // The first public release and the last one without endgame tables.
    ("3.1.2", "76b2a61"),
];

impl Version {
    /// Finds a release, or any other commit by what git calls it.
    pub fn find(name: &str) -> Result<Version, String> {
        if let Some((name, commit)) = RELEASES.iter().find(|(n, _)| *n == name) {
            return Ok(Version {
                name: name.to_string(),
                commit: commit.to_string(),
                adapter: None,
            });
        }
        let output = Command::new("git")
            .args(["rev-parse", "--verify", "--quiet", "--short=10"])
            .arg("--end-of-options")
            .arg(format!("{name}^{{commit}}"))
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .stderr(Stdio::null())
            .output()
            .map_err(|e| format!("cannot start git: {e}"))?;
        let text = String::from_utf8_lossy(&output.stdout);
        // The hash is the last line.
        let commit = text.lines().last().unwrap_or("").trim().to_string();
        if !output.status.success() || commit.is_empty() {
            let names: Vec<&str> = std::iter::once("baseline")
                .chain(RELEASES.iter().map(|(n, _)| *n))
                .collect();
            let names = names.join(" ");
            return Err(format!(
                "unknown opponent '{name}', choose {names} or a git commit"
            ));
        }
        Ok(Version {
            name: format!("commit-{commit}"),
            commit,
            adapter: None,
        })
    }

    /// Path of the program. Builds it if that has not happened yet.
    pub fn program(&self) -> Result<PathBuf, String> {
        let project = Path::new(env!("CARGO_MANIFEST_DIR"));
        let dir = project.join("target/opponents").join(&self.name);
        let program = dir.join(format!(
            "build/release/engine{}",
            std::env::consts::EXE_SUFFIX
        ));
        // The stamp is written last: it proves that this exact build finished.
        let stamp_file = dir.join("stamp.txt");
        let stamp = format!("{}\n{}", self.commit, self.adapter.unwrap_or(""));
        if program.exists() && fs::read_to_string(&stamp_file).is_ok_and(|s| s == stamp) {
            return Ok(program);
        }

        println!("Building {} from commit {} ...", self.name, self.commit);
        let failed = |e: std::io::Error| format!("cannot prepare {}: {e}", self.name);
        let source = dir.join("source");
        fs::create_dir_all(&source).map_err(failed)?;
        run(Command::new("git")
            .args(["archive", "--format=tar", "-o"])
            .arg(dir.join("source.tar"))
            .arg(format!("{}:engine", self.commit))
            .current_dir(project.parent().unwrap_or(project)))?;
        run(Command::new("tar")
            .args(["-xf", "../source.tar"])
            .current_dir(&source))?;
        if let Some(adapter) = self.adapter {
            fs::write(source.join("src/main.rs"), adapter).map_err(failed)?;
        }
        run(Command::new("cargo")
            .args(["build", "--release", "--quiet", "--target-dir"])
            .arg(dir.join("build"))
            .current_dir(&source))?;
        fs::write(&stamp_file, stamp).map_err(failed)?;
        Ok(program)
    }
}

fn run(command: &mut Command) -> Result<(), String> {
    let name = command.get_program().to_string_lossy().into_owned();
    match command.status() {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!("{name} failed ({status})")),
        Err(e) => Err(format!("cannot start {name}: {e}")),
    }
}

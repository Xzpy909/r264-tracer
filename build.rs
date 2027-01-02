//! Notes the codename and the commit, so that the programs in `examples` can show which version
//! they are.

use std::path::Path;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=Cargo.toml");
    let settings = std::fs::read_to_string("Cargo.toml").unwrap_or_default();
    let mut lines = settings.lines();
    let codename = lines.find_map(|line| line.strip_prefix("codename = "));
    let codename = codename.unwrap_or_default().trim_matches('"');
    println!("cargo:rustc-env=R264_TRACER_CODENAME={codename}");

    // This file changes with each commit and each checkout.
    let log = git(&["rev-parse", "--git-path", "logs/HEAD"]);
    if let Some(log) = log.filter(|log| Path::new(log).exists()) {
        println!("cargo:rerun-if-changed={log}");
    }
    // If this is a part of another repository, such as a program with a copy of the library,
    // its commits are of no use here.
    let prefix = git(&["rev-parse", "--show-prefix"]);
    let commit = prefix
        .filter(|prefix| prefix.is_empty())
        .and_then(|_| git(&["rev-parse", "--short", "HEAD"]));
    println!(
        "cargo:rustc-env=R264_TRACER_COMMIT={}",
        commit.unwrap_or_default()
    );
}

fn git(arguments: &[&str]) -> Option<String> {
    let output = Command::new("git").args(arguments).output().ok()?;
    let text = String::from_utf8(output.stdout).ok()?;
    output.status.success().then(|| text.trim().to_string())
}

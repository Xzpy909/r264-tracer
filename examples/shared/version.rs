//! What the programs show about themselves.

/// The number and the codename of this version, such as `1.2.3 "Moonforge"`.
fn version() -> String {
    let (number, codename) = (env!("CARGO_PKG_VERSION"), env!("R264_TRACER_CODENAME"));
    format!("{number} \"{codename}\"")
}

/// The name of a program with its version, and with the commit that it was built from if that
/// is known.
pub fn title(program: &str) -> String {
    match env!("R264_TRACER_COMMIT") {
        "" => format!("{program} {}", version()),
        commit => format!("{program} {} ({commit})", version()),
    }
}

/// Shows the version or the help text if the first option asks for that.
pub fn is_asked(program: &str, help: &str) -> bool {
    let first = std::env::args_os().nth(1).unwrap_or_default();
    match first.to_str() {
        Some("--version" | "-V") => println!("{}", title(program)),
        Some("--help" | "-h") => println!("{}\n{help}", title(program)),
        _ => return false,
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_version_has_its_own_codename() {
        let codename = env!("R264_TRACER_CODENAME");
        assert!(!codename.is_empty());
        let changes = include_str!("../../CHANGELOG.md");
        let titles: Vec<_> = changes.lines().filter(|l| l.starts_with("## ")).collect();
        assert_eq!(titles[0], "## Unreleased");
        let start = format!("## {} (", version());
        assert!(titles[1].starts_with(&start), "{}", titles[1]);
        let quoted = format!("\"{codename}\"");
        let same = titles.iter().filter(|title| title.contains(&quoted));
        assert_eq!(same.count(), 1);
    }
}

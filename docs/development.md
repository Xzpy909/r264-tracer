# Development

## Versions

The number and the codename are in `Cargo.toml`. The library and the programs in `examples`
share them. `r264enc --version` and `r264dec --version` show both, together with the commit. So
builds between two versions can be told apart too.

- **Most changes do not touch it.** If people who use the library or the programs would notice
  a change, it gets a line under "Unreleased" in [CHANGELOG.md](../CHANGELOG.md).
- **The middle number** (0.2.0 to 0.3.0) goes up with new features, and if something that
  worked before needs a change: a removed or renamed option, function or field, or another
  meaning of one. The changelog says what to change.
- **The last number** (0.2.0 to 0.2.1) goes up if there are only fixes, more speed, or smaller
  files. Encoded files can differ between any two versions.

**Each version has a new codename**, also if only the last number goes up.

A new version is a commit of its own. It changes the number in `Cargo.toml` and `Cargo.lock`
and the codename in `Cargo.toml`, and puts a title such as `## 1.2.3 "Moonforge" (2030-01-31)`
above the lines under "Unreleased". A test checks that they belong together, and that no
codename comes twice. There is a new version when enough has changed to be worth it, not on a
schedule.

### Downloads

Each version comes with the programs for Windows, Linux and macOS. To make them, start
"Release" by hand on the Actions page of GitHub. It builds and tests everything, and makes a
draft of a release with the files, the codename and the lines of the changelog. Publishing the
draft also makes the tag. If GitHub has no Mac free, the draft comes without the file for macOS.

There are extra files for processors with AVX2. `.github/build-release.sh` has the settings, and
makes one file on your own computer.

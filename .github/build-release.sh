#!/usr/bin/env bash
# Builds all programs and packs them into dist/. It works on Linux, macOS and Windows (Git Bash).
#
# Usage: .github/build-release.sh NAME [PROCESSOR]
#
# NAME is that of the system, such as Windows_x86-64. With PROCESSOR, the compiler may use
# everything that this processor can do, so the programs do not start on older ones.
set -euo pipefail

name=$1
processor=${2:-}
programs="r264dec r264enc"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml)
end=
flags=
if [ "${OS:-}" = Windows_NT ]; then
    end=.exe
    # Without this, the programs need the C runtime of Visual Studio, which not every computer has.
    flags="-C target-feature=+crt-static"
fi
if [ -n "$processor" ]; then
    flags="$flags -C target-cpu=$processor"
fi

target=target/release-$name
# The last two make the programs about 3 % faster. They are not in Cargo.toml, because all tests
# would take longer to build.
RUSTFLAGS=$flags CARGO_PROFILE_RELEASE_STRIP=symbols \
    CARGO_PROFILE_RELEASE_LTO=fat CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
    cargo build --release --locked --all-features --examples --target-dir "$target"

folder=r264-tracer-${version}_$name
rm -rf "dist/$folder"
mkdir -p "dist/$folder"
for program in $programs; do
    cp "$target/release/examples/$program$end" "dist/$folder/"
done
cp LICENSE-APACHE LICENSE-MIT NOTICE CHANGELOG.md "dist/$folder/"
# The programs contain parts of the standard library of Rust, which has licenses of its own.
cp "$(rustc --print sysroot)/share/doc/rust/COPYRIGHT-library.html" \
    "dist/$folder/LICENSES-rust.html"

# Decode a video, encode it, and decode that.
work=$target/check
mkdir -p "$work"
run="dist/$folder"
for program in $programs; do
    "$run/$program$end" --version | grep -F "$program $version \""
done
"$run/r264dec$end" tests/data/inter.h264 "$work/video.yuv"
printf 'YUV4MPEG2 W150 H86 F10:1 C420\n' > "$work/video.y4m"
size=$((150 * 86 * 3 / 2))
frames=$(($(wc -c < "$work/video.yuv") / size))
for ((frame = 0; frame < frames; frame++)); do
    printf 'FRAME\n'
    dd if="$work/video.yuv" bs=$size skip=$frame count=1 2> /dev/null
done >> "$work/video.y4m"
"$run/r264enc$end" "$work/video.y4m" "$work/video.h264"
"$run/r264dec$end" "$work/video.h264" "$work/again.yuv"
test "$(wc -c < "$work/again.yuv")" = "$(wc -c < "$work/video.yuv")"
# All systems and processors have to make the same files.
cksum < "$work/video.yuv"
cksum < "$work/video.h264"

python=$(command -v python3 || command -v python)
"$python" -c 'import shutil, sys; shutil.make_archive(sys.argv[1], "xztar", "dist", sys.argv[2])' \
    "dist/$folder" "$folder"
ls -l "dist/$folder.tar.xz"

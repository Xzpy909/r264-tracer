
## Which file?

Each has two programs: `r264dec` decodes H.264 streams, and `r264enc` makes them from `.y4m`
files or from what FFmpeg sends it. They start from the command line, and show their options
without any. Neither reads or writes MP4 and MKV files.

- **Windows_x86-64** and **Linux_x86-64** run on all usual computers.
- **AVX2** files are 5 to 10 % faster, but only start on processors with AVX2. Nearly all since 2015
  have it.
- **arm64** files are for Macs since the M1, and for computers with an ARM processor.

The Linux files need glibc 2.35 or later.

macOS blocks downloaded programs that are not signed, until you run `xattr -d com.apple.quarantine` on them.

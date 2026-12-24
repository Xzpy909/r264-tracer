# r264-tracer

An H.264/AVC video decoder in safe Rust, with no dependencies. It is written
from the public specification (ITU-T H.264). There is no encoder.

## What works

| | |
|---|---|
| Input | Raw H.264 streams (Annex B), or single NAL units |
| Pictures | Progressive, 8-bit 4:2:0, intra only (I slices) |
| Entropy coding | CAVLC |
| Macroblocks | Intra 4x4, Intra 16x16, I_PCM |
| Slices | Several per picture, in any order |
| Deblocking | Complete for intra pictures |

Everything else is reported as `Error::Unsupported`. P and B frames are the
important ones: **ordinary video does not play yet**. All parameter sets and
slice headers are parsed already, also for features that are not decoded.

Damaged data gives an error for the NAL unit concerned, and decoding goes on
with the next one. Lost macroblocks are grey and counted in the frame.

## Plan

1. **Intra pictures**: headers, CAVLC, intra prediction, deblocking.
2. **Baseline**: P slices, motion compensation, reference pictures, output
   order.
3. **Main**: CABAC, B slices, weighted prediction.
4. **High**: 8x8 transform, Intra 8x8, scaling matrices.
5. **Robustness**: conformance streams, long fuzzing runs, concealing lost
   macroblocks.
6. **Speed**: benchmarks and tuning, threads.
7. **Later**: interlaced video, 10-bit, MP4 and MKV, and the Baseline features
   that are rare in practice (slice groups, redundant slices).

## Use

```rust
use r264_tracer::{Decoder, nal};

let stream = std::fs::read("clip.h264")?;
let mut decoder = Decoder::new();
for unit in nal::annex_b_units(&stream) {
    if let Err(error) = decoder.decode_nal(unit) {
        eprintln!("{error}");
    }
    while let Some(frame) = decoder.next_frame() {
        let i420 = frame.to_i420();
        // ...
    }
}
decoder.flush();
// Take the last frame with `next_frame()`.
```

From the command line, to a raw I420 file:

```sh
cargo run --release --example decode -- clip.h264 clip.yuv
```

## Tests

`cargo test` needs nothing but Rust. The streams in `tests/data` were made with
`tests/data/generate.sh` from synthetic pictures, and the checksums are those
of FFmpeg's decoder.

Two larger comparisons with FFmpeg run on request:

```sh
cargo test --release -- --ignored
```

- `tests/ffmpeg_sweep.rs` encodes 324 small streams with x264 at different
  quantizers, slice layouts and filter settings.
- `src/random_syntax.rs` makes pictures from random valid syntax, which reaches
  every macroblock type and every CAVLC code.

## License

Either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/r264-tracer-logo-dark.svg">
    <img src="assets/r264-tracer-logo-light.svg" alt="r264-tracer" width="480">
  </picture>
</p>

# r264-tracer

An H.264/AVC video decoder and encoder in safe Rust, with no dependencies. Both are
written from the public specification (ITU-T H.264). The encoder is not finished yet, see
[Encoder](#encoder).

To try them from the command line,
[download](https://github.com/Xzpy909/r264-tracer/releases) the programs for Windows, Linux
or macOS.

[What changed in each version](CHANGELOG.md), and
[what the numbers mean](docs/development.md#versions)

## What works

| | |
|---|---|
| Input | Raw H.264 streams (Annex B), single NAL units, or pictures as MP4 and MKV files store them |
| Pictures | 4:2:0, 4:2:2, 4:4:4, RGB or black-and-white, 8 to 14 bits per sample, with I, P, B, SP and SI slices |
| 3D video | All views of the Stereo High and Multiview High profiles (MVC), as on 3D Blu-ray, or only the first one |
| Scalable video | All layers of the Scalable Baseline and Scalable High profiles (SVC), for the largest and best picture, or only the basic one |
| Transparency | The alpha plane, on request |
| Interlaced video | Frames coded as a whole, as two fields, or with a choice for each pair of macroblocks (MBAFF) |
| Entropy coding | CAVLC and CABAC |
| Macroblocks | Intra 4x4, 8x8 and 16x16, I_PCM, all inter partitions, direct prediction |
| Transform | 4x4 and 8x8, with scaling matrices, or none in lossless macroblocks |
| Weighted prediction | Explicit and implicit |
| Reference pictures | Short-term and long-term, reordering, gaps in `frame_num` |
| Output | In display order, with aspect ratio, colour description, and field order of interlaced video |
| Messages | Captions (CEA-608 and CEA-708), and all others (SEI) as they are |
| Slices | Several per picture, in any order, slice groups (FMO), redundant slices, data partitioning |
| Deblocking | Complete for the above |

That covers all of the Baseline, Main, High, High 10 and High 4:2:2 profiles,
which is what **most video files** contain, also many from professional cameras,
and the High 4:4:4 Predictive profile, which some screen recorders use. The
Stereo High and Multiview High profiles, for 3D video, are complete, and so are the
Scalable Baseline, Scalable High and Scalable High Intra profiles, which some video
conferences and surveillance cameras use. The Extended profile, which was meant for
streaming over bad connections and is hardly used, is there as well. Of the
later kinds of 3D video with depth maps (3D-AVC) or a second frame-compatible picture
(MFC), only the normal picture is decoded.

No profile allows separately coded colour planes in 3D video, but the format can
express them, and they are decoded. In scalable video the standard forbids them, so
that is an error. Other mixtures of features that no profile allows are reported as
`Error::Unsupported`.

Damaged data gives an error for the NAL unit concerned, and decoding goes on
with the next one. If the stream has a redundant slice for a lost one, that takes
its place. With data partitioning, a slice of which only the first part arrives still
has its motion. Other lost macroblocks are filled in from other frames, with motion
like that around them, or from what surrounds them. The frame counts them, and
frames that were predicted from damaged ones say so too. When one field of a
frame is not in the stream, the frame shows the other one with its lines doubled.

Decoding can start anywhere in a stream. Frames that need something from before
that count as damaged until the picture is clean, also in streams without key
frames that refresh the picture bit by bit.

## Plan

1. **Intra pictures** (done): headers, CAVLC, intra prediction, deblocking.
2. **Baseline** (done): P slices, motion compensation, reference pictures,
   output order.
3. **Main** (done): CABAC, B slices, weighted prediction.
4. **High** (done): 8x8 transform, Intra 8x8, scaling matrices.
5. **Robustness** (done): conformance streams, long fuzzing runs, concealing lost
   macroblocks.
6. **Speed** (done): benchmarks and tuning, threads.
7. **Later** (done): 10-bit video, pictures from MP4 and MKV files, interlaced
   video, slice groups and redundant slices, 4:2:2 chroma.
8. **Lossless** (done): transform bypass for 4:2:0 and 4:2:2 video.
9. **Display information** (done): colour description, sample aspect ratio, and
   whether a frame is interlaced and which field comes first.
10. **4:4:4 and RGB** (done): 4:4:4 chroma with 8 to 10 bits, also lossless.
11. **Captions and clean starts** (done): captions and other SEI messages, and knowing
    when the picture is clean again after a start without a key frame.
12. **High bit depths** (done): 11 to 14 bits per sample.
13. **3D video** (done): all views of MVC streams.
14. **Scalable video** (done): the enhancement layers of SVC streams.
15. **Very long term** (done): what hardly any files use, namely separately coded
    colour planes, alpha pictures, SP and SI slices, and data partitioning.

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

`to_i420` always gives 4:2:0 with 8 bits per sample. Video with more bits is
rounded to that; `Frame::to_i420_16` and `Frame::rows_16` give all of them. Of
4:2:2 video, both `to_i420` functions average every two rows of chroma, and of
4:4:4 video every two columns as well.
`Frame::rows` and `Frame::rows_16` give the rows as they are, and
`Frame::chroma_format` and `Frame::plane_size` tell how many there are.

To show a frame correctly, a player also needs to know a few things about it.
`Frame::sample_aspect_ratio` gives the shape of its samples,
`Frame::colour_description` and `Frame::is_full_range` tell which colours they
stand for, and `Frame::scan` tells whether it is interlaced and which field comes
first. Many streams say nothing about colours.

RGB video has the planes green, blue and red, in this order. `Frame::is_rgb` tells
them apart from Y, Cb and Cr. They are not converted, so take them with
`Frame::rows` and not with `to_i420`.

`Frame::captions` gives the closed captions that came with a frame, ready for a
decoder for CEA-608 or CEA-708. `Frame::sei_messages` has all messages.

After a start in the middle of a stream, for instance of live television, skip
frames while `Frame::is_damaged` is true. The first one that is not is clean, and
normally so are all after it, unless something gets lost.

3D video has another view in the same stream, or several. Without being asked,
the decoder leaves them out and gives the normal 2D picture. To get them all:

```rust
decoder.decode_all_views(true);
// Then for each frame:
let left = &frame;
for right in frame.views() {
    // ...
}
```

The first view is often the left one, but the stream does not have to say so. In
an MP4 file the parameter sets of the other views are in an `mvcC` box, which goes
to `Decoder::configure` after the first one.

Scalable video has a small or coarse picture, and layers that make it larger,
sharper or smoother. Without being asked, the decoder shows only the basic
picture, which takes much less time. For the best one there is:

```rust
decoder.decode_all_layers(true);
```

Parts of a higher layer that are missing are filled in from the one below.

Some video has an alpha plane, which tells how transparent each place is. To get it:

```rust
decoder.decode_alpha(true);
// Then for each frame:
if let Some(alpha) = frame.alpha() {
    // From 0 for places that cannot be seen to 255.
    let opacity = alpha.to_bytes();
}
```

`Alpha::is_premultiplied` tells whether the picture is multiplied by it already.
This is the alpha plane that the H.264 standard has. Many programs store the
opacity as a second video in the same file, which is then for the program to combine.

To know the size, colours or frame rate before decoding, for instance to set up a
window, use `StreamInfo`:

```rust
// Or `StreamInfo::from_nal` with a sequence parameter set.
let info = StreamInfo::from_config(&config)?;
println!("{}x{}, {:?} per second", info.width(), info.height(), info.frame_rate());
```

A few bytes of a hostile or damaged file are enough to ask for the largest pictures of
the standard, which can take gigabytes of memory. For files from anywhere, set a limit:

```rust
// 4K. Larger pictures give `Error::PictureTooLarge`.
decoder.set_max_picture_size(4096 * 2304);
```

This library does not read MP4 and MKV files itself. When another one does, give
the decoder what it finds:

```rust
// The contents of the `avcC` box in MP4, or of `CodecPrivate` in MKV.
decoder.configure(&config)?;
// Then each sample or block in the order of the file, with its time.
decoder.decode_sample(&data, Some(time))?;
while let Some(frame) = decoder.next_frame() {
    let time = frame.timestamp();
    // ...
}
```

After a jump to another place in the file, call `Decoder::reset` and go on with a
key frame.

From the command line, to a raw file with the planes of each frame (I420 for most
video):

```sh
cargo run --release --example r264dec -- clip.h264 clip.yuv
```

With `--views` at the end, each other view goes into a file of its own, such as
`clip.yuv.1`. With `--layers`, all layers of scalable video are decoded. With
`--alpha`, the opacity goes into `clip.yuv.alpha`.

`Decoder::with_threads` decodes several pictures at once, with the same result.
Four threads are two to three times as fast as none.

To measure the speed, without writing anything:

```sh
cargo run --release --example bench -- --threads 4 clip.h264
```

## Encoder

The encoder is **unfinished**. It is only there with the Cargo feature
`unstable-encoder`, and its API can change in any release, also in those that
promise not to break anything else.

So far it makes streams of the High, Main and Constrained Baseline profiles from
progressive 8-bit 4:2:0 video, with key frames, P-frames and B-frames. It has all sizes of
blocks for intra prediction and motion, several reference frames, weighted prediction for
fades, both transforms, CABAC and CAVLC, motion vectors in quarters of a sample and
deblocking. It can aim for a constant quality or an average bit rate, and keep to a
maximum bit rate. For that it looks ahead to find new scenes, the parts that later frames
reuse, and how many B-frames in a row are good. Frames that others are predicted from lose
most of their noise, so that noisy videos get much smaller. Errors in fine detail may be larger
than others, because they are harder to see. In two passes, it reaches a bit rate with about the
same quality everywhere. It encodes several frames at once, one on each core of the processor.
The [milestones](https://github.com/Xzpy909/r264-tracer/milestones) have the plan.

There are six speeds to choose from. All but the fastest compare ways to code a macroblock by
what they really cost, in errors and in bits, and choose the levels of the transform in the
same way. The slower ones try more. This is how many frames of 1920x1012 samples they encode
per second on four cores, and how large the files are at the same quality:

| Speed | Frames per second | Size |
|---|---|---|
| 0 | 6 | 96% |
| 1 | 7 | 97% |
| 2 (usual) | 12 | 100% |
| 3 | 18 | 106% |
| 4 | 30 | 110% |
| 5 | 38 | 119% |
| x264 `veryslow` | 5 | 134% |
| x264 `medium` | 28 | 136% |
| x264 `veryfast` | 81 | 152% |

Quality here is the average of SSIMULACRA2 and Butteraugli over all frames, which is also what
the encoder was tuned for. The sizes are averages of eight short videos with up to 704x576
samples, over a range of qualities. Four of them are noisy or calm, where the encoder is at its
best. With the other four, `medium` has 119%. x264 (version 0.164) keeps more detail than is good
for these scores. Without that (`--no-psy`), `veryslow` has 117%.

It does not write MP4 or MKV files, but gives programs for them all they need: packets
with lengths in place of start codes, the contents of `avcC` or `CodecPrivate`, and when
to show and to decode each frame. Streams tell their colours and the shape of pixels.

The program `r264enc` encodes `.y4m` files, or what FFmpeg sends it:

```sh
ffmpeg -i clip.mp4 -pix_fmt yuv420p clip.y4m
cargo run --release --features unstable-encoder --example r264enc -- clip.y4m clip.h264
```

Options such as `--quality 28`, `--speed 4` or `--bitrate 2000 --passes 2` can follow, and
`--help` explains all of them. mkvmerge and MP4Box can put the stream into an MKV or MP4 file.
FFmpeg cannot, because it does not find out when to show B-frames.

## Tests

`cargo test` needs nothing but Rust. The streams in `tests/data` were made with
`tests/data/generate.sh` from synthetic pictures, and the checksums are those
of FFmpeg's decoder, or of OpenH264 for slice groups, which FFmpeg does not
have. The streams with two views were made with the reference encoder of the ITU
(JM 19.0), and their checksums are those of its decoder. Those with several
layers come from its program for scalable video (JSVM 9.19.15) in the same way. Those
with SP and SI slices, data partitioning, separate colour planes and alpha are from JM
again. Its decoder needed repairs for the first two, which `generate.sh` names. No
encoder makes 3D video with separate colour planes, so those streams were put together
from one for each plane.

Larger tests run on request. Two compare with FFmpeg:

```sh
cargo test --release matches_ffmpeg -- --ignored
```

- `tests/ffmpeg_sweep.rs` encodes 3900 small streams with x264 at different
  quantizers, slice layouts, prediction and filter settings. A second test in it
  checks aspect ratio, colours and field order.
- `src/random_syntax.rs` makes pictures from random valid syntax, which reaches
  every macroblock type, every CAVLC code and rare uses of reference pictures,
  fields, pairs of macroblocks and prediction weights.

Another one compares random streams with slice groups with the `h264dec` program
of OpenH264:

```sh
R264_OPENH264=path/to/h264dec cargo test --release openh264 -- --ignored
```

`tests/conformance.rs` checks the official conformance streams, which have to be
downloaded first. All of them match: the 135 in the main set and 55 of the 69 in the
High profile set, of which one has an alpha plane. The other 14 in the High profile
set, and 14 more for the High 10 and High 4:2:2 profiles, come without decoded
frames, and match FFmpeg. So do 11 of the 24 streams with 4:4:4 chroma, which have 14
bits per sample. The other 13 have separately coded colour planes, which FFmpeg does
not decode. They match JM.

No official stream has SI slices or data partitioning. That was checked with streams
made with JM, for the macroblocks that only SI slices have after replacing some of
the others in them.

The 27 official streams with 3D video were compared with the two reference
decoders of the ITU, JM and JMVC, because FFmpeg only decodes the first view. All
views match in the 24 streams that one of them can decode, which have 2 to 8
views. The other three are outdated versions of streams in that set. There only
the first view could be compared, and it matches.

The 64 official streams with scalable video come with decoded frames for each of
their layers, 159 in all, and every one matches. None of them is interlaced, so
that was checked with streams made with JSVM.

With `--features unstable-encoder`, there are tests for the encoder as well. They check
that the decoder gets exactly the pictures that the encoder predicts from. On
request, `tests/encoder.rs` checks that FFmpeg does, too:

```sh
cargo test --release --features unstable-encoder --test encoder -- --ignored
```

On GitHub, the tests run on Linux and Windows for each change, with a shorter run of
the following one.

`tests/fuzz.rs` decodes damaged streams with overflow checks on, and fails if
any of them causes a panic:

```sh
cargo test --profile fuzz --test fuzz -- --ignored --nocapture
```

## License

Either of [Apache License, Version 2.0](LICENSE-APACHE) or
[MIT license](LICENSE-MIT), at your option.

Copyright 2026 xzpy, see [NOTICE](NOTICE). The library has no code from other projects.
The programs that made the test streams or were compared with are named under
[Tests](#tests).

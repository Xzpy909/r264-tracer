# Changes

[What the numbers mean](docs/development.md#versions)

## Unreleased

- Files from the encoder are 16% smaller on average at the same quality:
  - Frames that others are predicted from lose most of their noise. `Settings::denoise` and
    `--denoise false` turn that off, which keeps film grain
  - Errors in fine detail may be larger than others, because they are harder to see.
    `Settings::frequency_weighting` and `--frequency-weighting false` turn that off
  - In calm scenes there are up to 7 B-frames in a row in place of 3. The faster speeds take up to
    20% longer for that
- The encoder can keep many more cores busy. Each thread encodes a frame of its own now, in place of
  several for each frame, and the search for motion in the lookahead uses all of them as well. The
  stream still does not depend on the number of threads. With more than one, packets come later than
  before, and the encoder takes more memory. `Settings::threads` tells how much

## 0.1.0 "Sunrise" (2027-01-02)

The first version.

- The decoder handles H.264 video from the Baseline to the High 4:4:4 Predictive profile, with 3D
  video, scalable video and alpha planes on request. The README has the complete list
- The encoder makes streams of the High, Main and Constrained Baseline profiles from progressive
  8-bit 4:2:0 video, with a constant quality or a bit rate, in one pass or two, at six speeds. It is
  unfinished: the library only has it with the Cargo feature `unstable-encoder`, and its functions
  and settings can change in any version
- The programs `r264dec` and `r264enc` do both from the command line. Each version has a codename,
  which they show next to the number

For programs that used the repository before:

- The parsers for NAL units, parameter sets and slice headers (`nal::NalUnit`, `sps`, `pps`, `slice`,
  `BitReader`) are not public any more. `nal::annex_b_units` stays. `StreamInfo` tells size, format,
  colours, frame rate, profile and level without decoding anything
- New: `Decoder::set_max_picture_size` refuses pictures that would take too much memory, with
  `Error::PictureTooLarge`
- `Frame::rows` and `Frame::rows_16` return `None` for planes that do not exist, which was a panic.
  `Frame::plane_size` and `Frame::bit_depth` return zeros
- `Decoder` implements `Debug`

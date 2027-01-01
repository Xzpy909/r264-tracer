# Changelog

Versions follow [Semantic Versioning](https://semver.org).

## 1.0.0 (not released yet)

The first release: a decoder for H.264 video from the Baseline to the High 4:4:4
Predictive profile, with 3D video, scalable video and alpha planes on request. The README has
the complete list.

An encoder is under way. It is only there with the Cargo feature `unstable-encoder`, and
its API can change in any release.

For programs that used the repository before:

- The parsers for NAL units, parameter sets and slice headers (`nal::NalUnit`, `sps`,
  `pps`, `slice`, `BitReader`) are not public any more. `nal::annex_b_units` stays.
  `StreamInfo` tells size, format, colours, frame rate, profile and level without
  decoding anything.
- New: `Decoder::set_max_picture_size` refuses pictures that would take too much memory,
  with `Error::PictureTooLarge`.
- `Frame::rows` and `Frame::rows_16` return `None` for planes that do not exist, which
  was a panic. `Frame::plane_size` and `Frame::bit_depth` return zeros.
- `Decoder` implements `Debug`.

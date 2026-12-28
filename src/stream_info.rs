//! What a stream says about itself before anything is decoded.

use crate::error::{Error, Result};
use crate::frame::ChromaFormat;
use crate::nal::{AvcConfig, NalType, NalUnit};
use crate::sps::{ColourDescription, Sps};

/// What a sequence parameter set tells about the video after it, without decoding
/// anything. [`Frame`](crate::Frame) has the same for each frame.
///
/// ```no_run
/// # fn example(avcc: &[u8]) -> r264_tracer::Result<()> {
/// use r264_tracer::StreamInfo;
///
/// let info = StreamInfo::from_config(avcc)?;
/// println!("{}x{}", info.width(), info.height());
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StreamInfo {
    sps: Sps,
}

impl StreamInfo {
    /// Reads the first sequence parameter set in what
    /// [`Decoder::configure`](crate::Decoder::configure) takes: the contents of the
    /// `avcC` box in MP4, or of `CodecPrivate` in MKV.
    pub fn from_config(config: &[u8]) -> Result<StreamInfo> {
        let units = AvcConfig::parse(config)?.parameter_sets;
        let is_sps = |unit: &&[u8]| unit.first().is_some_and(|header| header & 0x1f == 7);
        let sps = units.into_iter().find(is_sps);
        StreamInfo::from_nal(sps.ok_or(Error::MissingParameterSet)?)
    }

    /// Reads a NAL unit with a sequence parameter set, given without its start code.
    /// Those have the type 7, which is in the lowest five bits of the first byte.
    /// Others are an error.
    pub fn from_nal(data: &[u8]) -> Result<StreamInfo> {
        let nal = NalUnit::parse(data)?;
        if nal.kind != NalType::Sps {
            return Err(Error::Invalid("nal_unit_type"));
        }
        let sps = Sps::parse(&nal.rbsp)?;
        Ok(StreamInfo { sps })
    }

    /// Width of the visible picture in luma samples.
    pub fn width(&self) -> usize {
        (self.sps.pic_width_in_mbs * 16 - self.sps.crop.left - self.sps.crop.right) as usize
    }

    /// Height of the visible picture in luma samples.
    pub fn height(&self) -> usize {
        let crop = self.sps.crop;
        (self.sps.frame_height_in_mbs() * 16 - crop.top - crop.bottom) as usize
    }

    /// Whether Cb and Cr are 4:2:0, 4:2:2 or 4:4:4. Black-and-white video counts as
    /// 4:2:0, because its frames have such planes.
    pub fn chroma_format(&self) -> ChromaFormat {
        self.sps.format().of_all_planes().chroma
    }

    /// Bits per sample of a plane, as for [`Frame::bit_depth`](crate::Frame::bit_depth).
    pub fn bit_depth(&self, plane: usize) -> u8 {
        match plane {
            0..3 => self.sps.format().depth(plane),
            _ => 0,
        }
    }

    /// Width and height of a sample, as for
    /// [`Frame::sample_aspect_ratio`](crate::Frame::sample_aspect_ratio).
    pub fn sample_aspect_ratio(&self) -> Option<(u16, u16)> {
        self.sps.vui.as_ref()?.sample_aspect_ratio
    }

    /// Which colours the samples stand for, as for
    /// [`Frame::colour_description`](crate::Frame::colour_description).
    pub fn colour_description(&self) -> Option<ColourDescription> {
        self.sps.vui.as_ref()?.colour_description
    }

    /// Whether samples use all values, as for
    /// [`Frame::is_full_range`](crate::Frame::is_full_range).
    pub fn is_full_range(&self) -> bool {
        let vui = self.sps.vui.as_ref();
        vui.is_some_and(|vui| vui.video_full_range_flag)
    }

    /// Frames per second as a fraction, such as (30000, 1001), or `None` if the stream
    /// does not tell. The times in a file count for more: frames can also come at
    /// other times than this says.
    pub fn frame_rate(&self) -> Option<(u32, u32)> {
        let timing = self.sps.vui.as_ref()?.timing?;
        // A frame lasts two ticks.
        let (count, time) = (
            u64::from(timing.time_scale),
            2 * u64::from(timing.num_units_in_tick),
        );
        if count == 0 || time == 0 {
            return None;
        }
        let (mut divisor, mut rest) = (count, time);
        while rest != 0 {
            (divisor, rest) = (rest, divisor % rest);
        }
        let time = u32::try_from(time / divisor).ok()?;
        Some(((count / divisor) as u32, time))
    }

    /// `profile_idc`, the number of the profile, such as 100 for High.
    pub fn profile(&self) -> u8 {
        self.sps.profile_idc
    }

    /// The byte between profile and level in the stream, which is also part of codec
    /// names such as `avc1.64001f`. `constraint_set0_flag` is its highest bit.
    pub fn constraint_flags(&self) -> u8 {
        self.sps.constraint_flags
    }

    /// `level_idc`, ten times the number of the level, such as 41 for level 4.1.
    pub fn level(&self) -> u8 {
        self.sps.level_idc
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sps::{Timing, Vui};

    #[test]
    fn frame_rates() {
        let stream = include_bytes!("../tests/data/high.h264");
        let sps = crate::nal::annex_b_units(stream).find(|unit| unit[0] & 0x1f == 7);
        let mut info = StreamInfo::from_nal(sps.unwrap()).unwrap();
        let mut rate = |num_units_in_tick, time_scale| {
            let timing = Timing {
                num_units_in_tick,
                time_scale,
                fixed_frame_rate_flag: true,
            };
            info.sps.vui = Some(Vui {
                timing: Some(timing),
                ..Vui::default()
            });
            info.frame_rate()
        };
        assert_eq!(rate(1001, 60000), Some((30000, 1001)));
        assert_eq!(rate(1, 50), Some((25, 1)));
        assert_eq!(rate(u32::MAX, 2), Some((1, u32::MAX)));
        assert_eq!(rate(u32::MAX, 1), None);
        assert_eq!((rate(0, 50), rate(1, 0)), (None, None));
    }
}

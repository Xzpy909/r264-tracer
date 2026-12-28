//! NAL units: finding them in a byte stream and unpacking them
//! (clause 7.3.1, 7.4.1 and Annex B).

use crate::error::{Error, Result};

/// The `nal_unit_type` values this crate gives a name to (Table 7-1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum NalType {
    /// Slice of a non-IDR picture.
    Slice,
    /// Data partition A of a slice, with everything but its transform coefficients
    /// (Extended profile).
    PartitionA,
    /// Data partition B, with those of intra macroblocks.
    PartitionB,
    /// Data partition C, with those of inter macroblocks.
    PartitionC,
    /// Slice of an IDR picture.
    IdrSlice,
    /// Supplemental enhancement information.
    Sei,
    /// Sequence parameter set.
    Sps,
    /// Picture parameter set.
    Pps,
    /// Access unit delimiter.
    AccessUnitDelimiter,
    /// End of sequence.
    EndOfSequence,
    /// End of stream.
    EndOfStream,
    /// Filler data.
    Filler,
    /// What the sequence parameter set before it lacks to describe an alpha plane.
    SpsExtension,
    /// Slice of an alpha plane, which is a picture of its own.
    AlphaSlice,
    /// What an MVC or SVC stream says about the slice that follows, which is one
    /// of the first view or the lowest layer.
    Prefix,
    /// Sequence parameter set for the other views of an MVC stream or the other
    /// layers of an SVC stream.
    SubsetSps,
    /// Slice of another view than the first one (MVC).
    ViewSlice,
    /// Slice of another layer than the lowest one (SVC).
    LayerSlice,
    /// Any other type.
    Other(u8),
}

/// The longer header that slices have in MVC streams (clause H.7.3.1.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ViewHeader {
    /// Whether the slice belongs to an IDR picture, the opposite of
    /// `non_idr_flag`.
    pub idr: bool,
    /// Which view the slice belongs to. This is a name and says nothing about
    /// their order.
    pub view_id: u16,
    /// `anchor_pic_flag`: whether the views of this moment need no pictures from
    /// other moments.
    pub is_anchor: bool,
    /// `inter_view_flag`: whether other views can be predicted from this one.
    pub is_inter_view: bool,
}

impl ViewHeader {
    /// Reads the three bytes after the first. SVC streams have something else
    /// there.
    fn parse(bytes: [u8; 3]) -> Option<ViewHeader> {
        let [first, second, third] = bytes;
        let is_svc = first & 0x80 != 0;
        (!is_svc).then(|| ViewHeader {
            idr: first & 0x40 == 0,
            view_id: u16::from(second) << 2 | u16::from(third >> 6),
            is_anchor: third & 4 != 0,
            is_inter_view: third & 2 != 0,
        })
    }
}

/// The longer header that slices have in SVC streams (clause G.7.3.1.1).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[allow(missing_docs)] // Fields are named after the syntax elements.
pub struct LayerHeader {
    /// Whether the slice belongs to an IDR picture.
    pub idr: bool,
    pub priority_id: u8,
    /// Whether nothing is predicted from lower layers.
    pub no_inter_layer_pred_flag: bool,
    /// Pictures with another one have another size, or stand for a larger step
    /// in quality.
    pub dependency_id: u8,
    /// Which refinement of a picture the slice belongs to, from 0.
    pub quality_id: u8,
    pub temporal_id: u8,
    pub use_ref_base_pic_flag: bool,
    pub discardable_flag: bool,
    pub output_flag: bool,
}

impl LayerHeader {
    /// Reads the three bytes after the first. MVC streams have something else
    /// there.
    fn parse(bytes: [u8; 3]) -> Option<LayerHeader> {
        let [first, second, third] = bytes;
        let is_svc = first & 0x80 != 0;
        is_svc.then_some(LayerHeader {
            idr: first & 0x40 != 0,
            priority_id: first & 0x3f,
            no_inter_layer_pred_flag: second & 0x80 != 0,
            dependency_id: second >> 4 & 7,
            quality_id: second & 15,
            temporal_id: third >> 5,
            use_ref_base_pic_flag: third & 16 != 0,
            discardable_flag: third & 8 != 0,
            output_flag: third & 4 != 0,
        })
    }

    /// `DQId`, which rises from layer to layer in a picture.
    pub(crate) fn number(&self) -> u8 {
        self.dependency_id << 4 | self.quality_id
    }
}

/// A NAL unit with its header decoded and its payload unpacked.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NalUnit {
    /// `nal_ref_idc`: 0 means that no other picture refers to this one.
    pub ref_idc: u8,
    /// What the NAL unit holds.
    pub kind: NalType,
    /// For [`NalType::Prefix`] and [`NalType::ViewSlice`].
    pub view: Option<ViewHeader>,
    /// For [`NalType::Prefix`] and [`NalType::LayerSlice`].
    pub layer: Option<LayerHeader>,
    /// The payload without emulation prevention bytes.
    pub rbsp: Vec<u8>,
}

impl NalUnit {
    /// Unpacks one NAL unit, given without its start code.
    pub fn parse(data: &[u8]) -> Result<NalUnit> {
        let (&header, payload) = data.split_first().ok_or(Error::UnexpectedEnd)?;
        if header & 0x80 != 0 {
            return Err(Error::Invalid("forbidden_zero_bit"));
        }
        let mut view = None;
        let mut layer = None;
        let mut payload = payload;
        if let 14 | 20 = header & 0x1f {
            let (extension, rest) = payload.split_first_chunk().ok_or(Error::UnexpectedEnd)?;
            view = ViewHeader::parse(*extension);
            layer = LayerHeader::parse(*extension);
            payload = rest;
        }
        let kind = match header & 0x1f {
            1 => NalType::Slice,
            2 => NalType::PartitionA,
            3 => NalType::PartitionB,
            4 => NalType::PartitionC,
            5 => NalType::IdrSlice,
            6 => NalType::Sei,
            7 => NalType::Sps,
            8 => NalType::Pps,
            9 => NalType::AccessUnitDelimiter,
            10 => NalType::EndOfSequence,
            11 => NalType::EndOfStream,
            12 => NalType::Filler,
            13 => NalType::SpsExtension,
            14 => NalType::Prefix,
            15 => NalType::SubsetSps,
            19 => NalType::AlphaSlice,
            20 if view.is_some() => NalType::ViewSlice,
            20 => NalType::LayerSlice,
            other => NalType::Other(other),
        };
        Ok(NalUnit {
            ref_idc: (header >> 5) & 3,
            kind,
            view,
            layer,
            rbsp: unescape(payload),
        })
    }
}

/// Removes `emulation_prevention_three_byte`s.
fn unescape(payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len());
    let mut copied = 0;
    let mut i = 2;
    while i < payload.len() {
        if payload[i] > 3 {
            // Neither this byte nor the next two can be the 3 of "0 0 3".
            i += 3;
        } else if payload[i] == 3 && payload[i - 1] == 0 && payload[i - 2] == 0 {
            out.extend_from_slice(&payload[copied..i]);
            copied = i + 1;
            i += 3;
        } else {
            i += 1;
        }
    }
    out.extend_from_slice(&payload[copied..]);
    out
}

/// Iterates over the NAL units of an Annex B byte stream, without their start
/// codes. Bytes before the first start code are ignored.
pub fn annex_b_units(stream: &[u8]) -> AnnexBUnits<'_> {
    let rest = match find_start_code(stream) {
        Some(at) => &stream[at + 3..],
        None => &[],
    };
    AnnexBUnits { rest }
}

/// Iterator returned by [`annex_b_units`].
#[derive(Debug, Clone)]
pub struct AnnexBUnits<'a> {
    rest: &'a [u8],
}

impl<'a> Iterator for AnnexBUnits<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<&'a [u8]> {
        while !self.rest.is_empty() {
            let (unit, rest) = match find_start_code(self.rest) {
                Some(at) => (&self.rest[..at], &self.rest[at + 3..]),
                None => (self.rest, &[][..]),
            };
            self.rest = rest;
            // A NAL unit never ends in a zero byte: these are padding or the
            // first byte of a four-byte start code.
            let len = unit.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
            if len > 0 {
                return Some(&unit[..len]);
            }
        }
        None
    }
}

/// Iterates over NAL units that each come after their length, which has
/// `length_size` bytes.
pub(crate) fn length_prefixed_units(
    data: &[u8],
    length_size: usize,
) -> impl Iterator<Item = &[u8]> {
    let mut rest = data;
    let units = std::iter::from_fn(move || {
        let (length, after) = rest.split_at_checked(length_size)?;
        let length = length.iter().fold(0, |n, &byte| n << 8 | usize::from(byte));
        // Damaged data may end early.
        let (unit, after) = after.split_at(length.min(after.len()));
        rest = after;
        Some(unit)
    });
    units.filter(|unit| !unit.is_empty())
}

/// `AVCDecoderConfigurationRecord` (ISO/IEC 14496-15).
pub(crate) struct AvcConfig<'a> {
    /// Size in bytes of the length before each NAL unit.
    pub length_size: usize,
    /// NAL units with sequence and picture parameter sets.
    pub parameter_sets: Vec<&'a [u8]>,
}

impl<'a> AvcConfig<'a> {
    pub fn parse(data: &'a [u8]) -> Result<AvcConfig<'a>> {
        let mut rest = data;
        let mut take = |count: usize| {
            let (taken, after) = rest.split_at_checked(count).ok_or(Error::UnexpectedEnd)?;
            rest = after;
            Ok(taken)
        };
        // The version, profile and level come first.
        let header = take(5)?;
        if header[0] != 1 {
            return Err(Error::Invalid("configurationVersion"));
        }
        let mut parameter_sets = Vec::new();
        for mask in [0x1f, 0xff] {
            for _ in 0..take(1)?[0] & mask {
                let length = take(2)?;
                let length = u16::from_be_bytes([length[0], length[1]]);
                parameter_sets.push(take(length.into())?);
            }
        }
        // Files with an alpha plane go on: with three bytes that repeat what the parameter
        // sets say, and with their extensions.
        let mut take_extensions = || {
            take(3)?;
            for _ in 0..take(1)?[0] {
                let length = take(2)?;
                let length = u16::from_be_bytes([length[0], length[1]]);
                parameter_sets.push(take(length.into())?);
            }
            Ok(())
        };
        // Many files leave them out where they should not.
        let _: Result<()> = take_extensions();
        Ok(AvcConfig {
            length_size: usize::from(header[4] & 3) + 1,
            parameter_sets,
        })
    }
}

/// Finds the first `00 00 01`.
fn find_start_code(data: &[u8]) -> Option<usize> {
    let mut i = 2;
    while i < data.len() {
        match data[i] {
            0 => i += 1,
            1 if data[i - 1] == 0 && data[i - 2] == 0 => return Some(i - 2),
            _ => i += 3,
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_annex_b() {
        let stream = [
            9, 0, 0, 0, 1, 0x67, 1, 2, 0, 0, 1, 0x68, 3, 0, 0, 0, 0, 1, 0, 0, 1, 0x65, 0, 1, 7,
        ];
        let units: Vec<_> = annex_b_units(&stream).collect();
        assert_eq!(units, [&[0x67, 1, 2][..], &[0x68, 3], &[0x65, 0, 1, 7]]);
        assert_eq!(annex_b_units(&[1, 2, 3]).count(), 0);
        assert_eq!(annex_b_units(&[0, 0, 1]).count(), 0);
        assert_eq!(annex_b_units(&[]).count(), 0);
    }

    #[test]
    fn units_with_lengths() {
        let units = |data, size| length_prefixed_units(data, size).collect::<Vec<_>>();
        assert_eq!(units(&[0, 2, 7, 8, 0, 0, 0, 1, 9], 2), [&[7, 8][..], &[9]]);
        // Too long, and a length that is cut off.
        assert_eq!(units(&[3, 7, 8], 1), [&[7, 8]]);
        assert_eq!(units(&[1, 7, 0], 1), [&[7]]);
        assert!(units(&[0, 0], 4).is_empty());
    }

    #[test]
    fn configuration() {
        let config = AvcConfig::parse(&[1, 0, 0, 0, 0xfd, 0xe1, 0, 2, 7, 8, 1, 0, 1, 9]).unwrap();
        assert_eq!(config.length_size, 2);
        assert_eq!(config.parameter_sets, [&[7, 8][..], &[9]]);
        assert!(AvcConfig::parse(&[1, 0, 0, 0, 0xff, 0xe1, 0, 2, 7]).is_err());
        assert!(AvcConfig::parse(&[0; 20]).is_err());
    }

    #[test]
    fn removes_emulation_prevention() {
        let cases: [(&[u8], &[u8]); 6] = [
            (&[0, 0, 3, 1], &[0, 0, 1]),
            (&[0, 0, 3, 0, 0, 3, 0], &[0, 0, 0, 0, 0]),
            (&[0, 0, 3, 3], &[0, 0, 3]),
            (&[5, 0, 3, 0, 0, 3], &[5, 0, 3, 0, 0]),
            (&[0, 3, 0, 0, 0, 3, 2], &[0, 3, 0, 0, 0, 2]),
            (&[7], &[7]),
        ];
        for (escaped, plain) in cases {
            assert_eq!(unescape(escaped), plain, "{escaped:?}");
        }
    }

    #[test]
    fn header() {
        let unit = NalUnit::parse(&[0x65, 0xaa]).unwrap();
        assert_eq!((unit.ref_idc, unit.kind), (3, NalType::IdrSlice));
        let unit = NalUnit::parse(&[0x74, 0x40, 0x00, 0x87, 0xaa]).unwrap();
        let view = ViewHeader {
            idr: false,
            view_id: 2,
            is_anchor: true,
            is_inter_view: true,
        };
        assert_eq!((unit.kind, unit.view), (NalType::ViewSlice, Some(view)));
        assert_eq!(unit.rbsp, [0xaa]);
        // SVC, and a header that is cut off.
        let unit = NalUnit::parse(&[0x74, 0xc0, 0x00, 0x87, 0xaa]).unwrap();
        assert_eq!((unit.kind, unit.view), (NalType::LayerSlice, None));
        assert!(NalUnit::parse(&[0x74, 0x40, 0x00]).is_err());
        assert!(NalUnit::parse(&[0x80]).is_err());
        assert!(NalUnit::parse(&[]).is_err());
    }
}

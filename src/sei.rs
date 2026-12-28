//! Supplemental enhancement information (clause 7.3.2.3 and Annex D).

use crate::bits::BitReader;
use crate::error::Result;
use crate::sps::Vui;

/// `payloadType` of the picture timing message.
const PICTURE_TIMING: usize = 1;

/// The messages of a NAL unit: the type and the payload of each. Ends early
/// when the data is damaged.
fn messages(rbsp: &[u8]) -> impl Iterator<Item = (usize, &[u8])> {
    // The last byte that is not zero has the stop bit and nothing else.
    let end = rbsp.iter().rposition(|&byte| byte != 0).unwrap_or(0);
    let mut rest = &rbsp[..end];
    std::iter::from_fn(move || {
        // Each byte of 255 means that another one follows.
        let mut number = || {
            let count = rest.iter().position(|&byte| byte != 0xff)?;
            let number = count * 255 + usize::from(rest[count]);
            rest = &rest[count + 1..];
            Some(number)
        };
        let (kind, size) = (number()?, number()?);
        let (payload, others) = rest.split_at_checked(size)?;
        rest = others;
        Some((kind, payload))
    })
}

/// A picture timing message that was not read yet. That takes the parameter
/// sets of the picture it belongs to, which only its first slice tells.
pub(crate) struct RawTiming(Vec<u8>);

impl RawTiming {
    /// Finds the message among those of a NAL unit.
    pub fn find(rbsp: &[u8]) -> Option<RawTiming> {
        let (_, payload) = messages(rbsp).find(|&(kind, _)| kind == PICTURE_TIMING)?;
        // For the reader, everything before the last bit that is 1 counts.
        Some(RawTiming([payload, &[0x80]].concat()))
    }

    /// Reads what tells how to show the picture, if that is there.
    pub fn read(&self, vui: Option<&Vui>) -> Option<PictureTiming> {
        let vui = vui?;
        let r = &mut BitReader::new(&self.0);
        if let Some(lengths) = vui.delay_lengths {
            r.bits(lengths.cpb_removal_delay.into()).ok()?;
            r.bits(lengths.dpb_output_delay.into()).ok()?;
        }
        if !vui.pic_struct_present_flag {
            return None;
        }
        let pic_struct = r.bits(4).ok()? as u8;
        // Table D-1.
        let timestamps = match pic_struct {
            0..=2 => 1,
            3 | 4 | 7 => 2,
            5 | 6 | 8 => 3,
            _ => return None,
        };
        let time_offset = vui.delay_lengths.map_or(24, |lengths| lengths.time_offset);
        let mut is_interlaced = None;
        for _ in 0..timestamps {
            match scan_type(r, time_offset) {
                // One interlaced field is enough.
                Ok(Some(is)) => is_interlaced = Some(is || is_interlaced == Some(true)),
                Ok(None) => {}
                Err(_) => break,
            }
        }
        Some(PictureTiming {
            pic_struct,
            is_interlaced,
        })
    }
}

/// How a picture is meant to be shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PictureTiming {
    /// Table D-1, up to 8.
    pub pic_struct: u8,
    /// Whether the source was interlaced, if the message tells (`ct_type`).
    pub is_interlaced: Option<bool>,
}

/// Reads one timestamp of a picture timing message, of which only the kind of
/// source matters here.
fn scan_type(r: &mut BitReader, time_offset_length: u8) -> Result<Option<bool>> {
    if !r.flag()? {
        return Ok(None);
    }
    let is_interlaced = match r.bits(2)? {
        0 => Some(false),
        1 => Some(true),
        _ => None,
    };
    r.bits(6)?; // nuit_field_based_flag, counting_type
    let is_full = r.flag()?;
    r.bits(10)?; // discontinuity_flag, cnt_dropped_flag, n_frames
    if is_full {
        r.bits(17)?; // seconds_value, minutes_value, hours_value
    } else if r.flag()? {
        r.bits(6)?; // seconds_value
        if r.flag()? {
            r.bits(6)?; // minutes_value
            if r.flag()? {
                r.bits(5)?; // hours_value
            }
        }
    }
    r.bits(time_offset_length.into())?;
    Ok(is_interlaced)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sps::DelayLengths;

    /// Packs numbers with their widths in bits into a NAL unit payload with a
    /// message of another type before the picture timing.
    fn message(fields: &[(u32, u32)]) -> Vec<u8> {
        let mut bits: Vec<bool> = Vec::new();
        for &(width, value) in fields {
            bits.extend((0..width).rev().map(|i| value >> i & 1 == 1));
        }
        let byte =
            |bits: &[bool]| (0..8).fold(0, |b, i| b << 1 | u8::from(bits.get(i) == Some(&true)));
        let payload: Vec<u8> = bits.chunks(8).map(byte).collect();
        let mut rbsp = vec![0xff, 2, 0xff, 1];
        rbsp.extend([7; 256]);
        rbsp.extend([1, payload.len() as u8]);
        rbsp.extend(payload);
        rbsp.push(0x80);
        rbsp
    }

    #[test]
    fn picture_timing() {
        let mut vui = Vui {
            pic_struct_present_flag: true,
            ..Vui::default()
        };
        let read = |rbsp: &[u8], vui: &Vui| RawTiming::find(rbsp)?.read(Some(vui));
        let timing = |pic_struct, is_interlaced| {
            Some(PictureTiming {
                pic_struct,
                is_interlaced,
            })
        };
        // All zeros, also at the end.
        assert_eq!(read(&message(&[(4, 0), (4, 0)]), &vui), timing(0, None));
        assert_eq!(read(&message(&[(4, 9), (4, 0)]), &vui), None);

        // One timestamp with the full time and one with only the seconds. The
        // second one is interlaced.
        let first = [(1, 1), (2, 0), (6, 0), (1, 1), (10, 5), (17, 99), (24, 3)];
        let second = [
            (1, 1),
            (2, 1),
            (6, 0),
            (1, 0),
            (10, 5),
            (1, 1),
            (6, 9),
            (1, 0),
            (24, 3),
        ];
        let both = [&[(4, 4)][..], &first, &second].concat();
        assert_eq!(read(&message(&both), &vui), timing(4, Some(true)));
        // The second one is cut off.
        assert_eq!(read(&message(&both[..9]), &vui), timing(4, Some(false)));

        vui.delay_lengths = Some(DelayLengths {
            cpb_removal_delay: 32,
            dpb_output_delay: 7,
            time_offset: 0,
        });
        let delays = [
            (32, 1),
            (7, 1),
            (4, 1),
            (1, 1),
            (2, 1),
            (6, 0),
            (1, 1),
            (10, 5),
            (17, 9),
        ];
        assert_eq!(read(&message(&delays), &vui), timing(1, Some(true)));
        vui.pic_struct_present_flag = false;
        assert_eq!(read(&message(&delays), &vui), None);
    }

    #[test]
    fn damaged_messages_end_early() {
        for rbsp in [
            &[][..],
            &[0],
            &[0x80],
            &[1, 0x80],
            &[1, 5, 0, 0x80],
            &[0xff; 9],
        ] {
            assert!(RawTiming::find(rbsp).is_none(), "{rbsp:?}");
        }
    }

    #[test]
    fn random_messages_do_not_panic() {
        let mut state = 7u32;
        let mut read = 0;
        for i in 0..50_000 {
            let mut bytes = [0u8; 40];
            for byte in &mut bytes {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *byte = (state >> 24) as u8;
            }
            (bytes[0], bytes[1]) = (1, bytes[1] % 42);
            let vui = Vui {
                pic_struct_present_flag: true,
                delay_lengths: (i % 2 == 0).then_some(DelayLengths {
                    cpb_removal_delay: 1 + bytes[37] % 32,
                    dpb_output_delay: 1 + bytes[38] % 32,
                    time_offset: bytes[39] % 32,
                }),
                ..Vui::default()
            };
            let timing = RawTiming::find(&bytes).and_then(|timing| timing.read(Some(&vui)));
            read += u32::from(timing.is_some());
        }
        assert!(read > 10_000, "{read}");
    }
}

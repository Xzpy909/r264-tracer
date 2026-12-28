//! Supplemental enhancement information (clause 7.3.2.3 and Annex D).

use crate::bits::BitReader;
use crate::error::Result;
use crate::sps::Vui;

/// `payloadType` values.
const PICTURE_TIMING: u32 = 1;
const REGISTERED_USER_DATA: u32 = 4;
const RECOVERY_POINT: u32 = 6;

/// A message that came with a picture: supplemental enhancement information
/// (SEI), such as captions or what the program that made the stream has to say.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SeiMessage {
    /// `payloadType` (clause D.1.1). For instance, 4 is user data registered by
    /// ITU-T T.35, which includes captions, and 5 is other user data that starts
    /// with a UUID.
    pub kind: u32,
    /// The payload without emulation prevention bytes.
    pub payload: Vec<u8>,
}

/// The messages of a NAL unit. Ends early when the data is damaged.
pub(crate) fn messages(rbsp: &[u8]) -> impl Iterator<Item = SeiMessage> {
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
        Some(SeiMessage {
            kind: kind.try_into().ok()?,
            payload: payload.to_vec(),
        })
    })
}

impl SeiMessage {
    /// The payload if the message is of a certain type, ready for a
    /// [`BitReader`]: that takes the last bit that is 1 for the stop bit.
    fn bits(&self, kind: u32) -> Option<Vec<u8>> {
        (self.kind == kind).then(|| [&self.payload[..], &[0x80]].concat())
    }
}

/// The caption data in a message, as ATSC A/53 Part 4 defines it.
pub(crate) fn captions(message: &SeiMessage) -> Vec<[u8; 3]> {
    // The United States, ATSC as the provider, its identifier, and `cc_data()`.
    const START: &[u8] = b"\xb5\x00\x31GA94\x03";
    let Some([flags, _, data @ ..]) = message.payload.strip_prefix(START) else {
        return Vec::new();
    };
    // `process_cc_data_flag`
    if message.kind != REGISTERED_USER_DATA || flags & 0x40 == 0 {
        return Vec::new();
    }
    let count = usize::from(flags & 0x1f);
    let packets = data.chunks_exact(3).take(count);
    packets
        .map(|bytes| [bytes[0], bytes[1], bytes[2]])
        .collect()
}

/// A recovery point message (clause D.2.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RecoveryPoint {
    /// By how much `frame_num` increases until then.
    pub frame_count: u32,
    /// Whether the pictures before this one are not those that the encoder had
    /// there, because the stream was cut and joined here.
    pub is_broken_link: bool,
}

impl RecoveryPoint {
    pub fn read(message: &SeiMessage) -> Option<RecoveryPoint> {
        let payload = message.bits(RECOVERY_POINT)?;
        let r = &mut BitReader::new(&payload);
        let frame_count = r.ue().ok()?;
        r.flag().ok()?; // exact_match_flag
        let is_broken_link = r.flag().ok()?;
        Some(RecoveryPoint {
            frame_count,
            is_broken_link,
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

impl PictureTiming {
    /// Reads what tells how to show the picture, if that is there.
    pub fn read(message: &SeiMessage, vui: &Vui) -> Option<PictureTiming> {
        let payload = message.bits(PICTURE_TIMING)?;
        let r = &mut BitReader::new(&payload);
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
        let read = |rbsp: &[u8], vui: &Vui| {
            let mut messages = messages(rbsp);
            messages.find_map(|message| PictureTiming::read(&message, vui))
        };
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
    fn caption_data() {
        let mut message = SeiMessage {
            kind: 4,
            payload: b"\xb5\0\x31GA94\x03\x42\xff\xfc12\xfd34\xff".to_vec(),
        };
        let packets = [*b"\xfc12", *b"\xfd34"];
        assert_eq!(captions(&message), packets);
        // Cut off, and with more than it says.
        message.payload[8] = 0x43;
        assert_eq!(captions(&message), packets);
        message.payload[8] = 0x41;
        assert_eq!(captions(&message), packets[..1]);
        // Told not to use them, and something else.
        message.payload[8] = 0x02;
        assert!(captions(&message).is_empty());
        message.payload[8] = 0x42;
        message.payload[7] = 0x06;
        assert!(captions(&message).is_empty());
        for length in 0..message.payload.len() {
            message.payload.truncate(length);
            captions(&message);
        }
    }

    #[test]
    fn recovery_point() {
        let read = |kind, byte| {
            let payload = vec![byte];
            RecoveryPoint::read(&SeiMessage { kind, payload })
        };
        let point = |frame_count, is_broken_link| {
            Some(RecoveryPoint {
                frame_count,
                is_broken_link,
            })
        };
        assert_eq!(read(6, 0b1100_0000), point(0, false));
        assert_eq!(read(6, 0b0010_1010), point(4, true));
        assert_eq!(read(5, 0b1100_0000), None);
        assert_eq!(read(6, 0), None);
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
            assert!(messages(rbsp).next().is_none(), "{rbsp:?}");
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
            let timing = messages(&bytes).find_map(|m| PictureTiming::read(&m, &vui));
            read += u32::from(timing.is_some());
        }
        assert!(read > 10_000, "{read}");
    }
}

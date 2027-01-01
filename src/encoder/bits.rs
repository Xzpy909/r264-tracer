//! Writing bits and NAL units, the reverse of [`crate::bits`] and
//! [`crate::nal`].

use super::StreamFormat;

/// Collects the bits of an RBSP (clause 7.2 and 9.1).
#[derive(Debug, Default)]
pub(super) struct BitWriter {
    bytes: Vec<u8>,
    /// The last bits, which do not fill a byte yet. Those above them are 0.
    rest: u64,
    /// How many there are, up to 7.
    count: u32,
}

/// What it takes to go back to an earlier moment.
#[derive(Debug, Clone, Copy)]
pub(super) struct Mark {
    len: usize,
    rest: u64,
    count: u32,
}

impl BitWriter {
    /// `u(n)` for `n` up to 32.
    #[inline]
    pub fn bits(&mut self, count: u32, value: u32) -> &mut Self {
        debug_assert!(u64::from(value) < 1 << count);
        self.rest = self.rest << count | u64::from(value);
        self.count += count;
        while self.count >= 8 {
            self.count -= 8;
            self.bytes.push((self.rest >> self.count) as u8);
        }
        self.rest &= (1 << self.count) - 1;
        self
    }

    pub fn flag(&mut self, value: bool) -> &mut Self {
        self.bits(1, value.into())
    }

    /// `ue(v)`.
    pub fn ue(&mut self, value: u32) -> &mut Self {
        debug_assert!(value < u32::MAX);
        let len = (value + 1).ilog2();
        self.bits(len, 0).bits(len + 1, value + 1)
    }

    /// `se(v)`.
    pub fn se(&mut self, value: i32) -> &mut Self {
        let size = 2 * value.unsigned_abs();
        self.ue(if value > 0 { size - 1 } else { size })
    }

    /// How many bits there are so far.
    pub fn bit_count(&self) -> usize {
        self.bytes.len() * 8 + self.count as usize
    }

    pub fn mark(&self) -> Mark {
        Mark {
            len: self.bytes.len(),
            rest: self.rest,
            count: self.count,
        }
    }

    pub fn go_back(&mut self, to: Mark) {
        self.bytes.truncate(to.len);
        (self.rest, self.count) = (to.rest, to.count);
    }

    /// Fills up the last byte with zeros.
    pub fn align_with_zeros(&mut self) {
        self.bits((8 - self.count) % 8, 0);
    }

    /// Adds whole bytes after the last one, which has to be full.
    pub fn bytes(&mut self, bytes: &[u8]) {
        debug_assert_eq!(self.count, 0);
        self.bytes.extend_from_slice(bytes);
    }

    /// Ends the RBSP with the stop bit.
    pub fn finish(mut self) -> Vec<u8> {
        self.flag(true).align_with_zeros();
        self.bytes
    }

    /// Fills up the last byte with ones, as CABAC needs it before slice data.
    pub fn align_with_ones(mut self) -> Vec<u8> {
        while self.count != 0 {
            self.flag(true);
        }
        self.bytes
    }
}

/// Appends a NAL unit with a start code or its length to `stream`.
pub(super) fn write_nal(stream: &mut Vec<u8>, format: StreamFormat, header: u8, rbsp: &[u8]) {
    let start = stream.len();
    stream.extend_from_slice(&[0, 0, 0, 1]);
    write_unit(stream, header, rbsp);
    if format == StreamFormat::Lengths {
        let length = (stream.len() - start - 4) as u32;
        stream[start..start + 4].copy_from_slice(&length.to_be_bytes());
    }
}

/// Appends a NAL unit without anything before it. Where the payload looks like a start
/// code, a byte goes in between (clause 7.4.1).
pub(super) fn write_unit(stream: &mut Vec<u8>, header: u8, rbsp: &[u8]) {
    stream.push(header);
    let mut zeros = 0;
    for &byte in rbsp {
        if zeros == 2 && byte <= 3 {
            stream.push(3);
            zeros = 0;
        }
        stream.push(byte);
        zeros = if byte == 0 { zeros + 1 } else { 0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bits::BitReader;
    use crate::nal::{NalUnit, annex_b_units};

    #[test]
    fn codes_can_be_read() {
        let values = [0, 1, 2, 3, 7, 8, 254, 255, 65535, u32::MAX - 1];
        let mut writer = BitWriter::default();
        for value in values {
            writer.ue(value).flag(true);
            writer.se((value / 2) as i32).se(-((value / 2) as i32));
            writer.bits(32, value);
        }
        let rbsp = writer.finish();
        let mut reader = BitReader::new(&rbsp);
        for value in values {
            assert_eq!(reader.ue(), Ok(value));
            assert_eq!(reader.flag(), Ok(true));
            assert_eq!(reader.se(), Ok((value / 2) as i32));
            assert_eq!(reader.se(), Ok(-((value / 2) as i32)));
            assert_eq!(reader.bits(32), Ok(value));
        }
        assert!(!reader.more_rbsp_data());
    }

    #[test]
    fn payloads_never_look_like_start_codes() {
        let payloads: [&[u8]; 4] = [
            &[0, 0, 0, 0, 0, 0, 1],
            &[0, 0, 1, 0, 0, 2, 0, 0, 3, 0, 0, 4],
            &[5, 0, 0, 0, 1, 0x80],
            &[0, 1, 0, 0, 3, 3],
        ];
        let mut stream = Vec::new();
        for payload in payloads {
            write_nal(&mut stream, StreamFormat::StartCodes, 0x65, payload);
        }
        let units: Vec<_> = annex_b_units(&stream).collect();
        assert_eq!(units.len(), payloads.len());
        for (unit, payload) in units.into_iter().zip(payloads) {
            assert_eq!(NalUnit::parse(unit).unwrap().rbsp, payload);
        }
    }
}

use crate::error::{Error, Result};

/// Reads bits and Exp-Golomb codes from an RBSP (clause 7.2 and 9.1).
///
/// The reader never goes past the `rbsp_stop_one_bit`, so running off the end
/// of damaged data is an error and not a panic.
#[derive(Debug, Clone)]
pub struct BitReader<'a> {
    data: &'a [u8],
    /// Position of the next bit.
    pos: usize,
    /// Position of the stop bit, which is also the number of payload bits.
    end: usize,
}

impl<'a> BitReader<'a> {
    /// Starts reading `rbsp`, a NAL unit payload without its header byte and
    /// with the emulation prevention bytes already removed.
    pub fn new(rbsp: &'a [u8]) -> Self {
        let end = match rbsp.iter().rposition(|&b| b != 0) {
            Some(last) => last * 8 + 7 - rbsp[last].trailing_zeros() as usize,
            None => 0,
        };
        BitReader {
            data: rbsp,
            pos: 0,
            end,
        }
    }

    /// Number of bits read so far.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Everything there is to read, from the start.
    pub(crate) fn data(&self) -> &'a [u8] {
        self.data
    }

    /// `more_rbsp_data()`: whether anything is left before the stop bit.
    pub fn more_rbsp_data(&self) -> bool {
        self.pos < self.end
    }

    /// The next 32 bits without consuming them, padded with zeros at the end.
    #[inline]
    pub(crate) fn peek32(&self) -> u32 {
        let byte = self.pos / 8;
        let shift = self.pos % 8;
        let mut window = [0u8; 8];
        if let Some(bytes) = self.data.get(byte..byte + 8) {
            window.copy_from_slice(bytes);
        } else if let Some(rest) = self.data.get(byte..) {
            window[..rest.len()].copy_from_slice(rest);
        }
        ((u64::from_be_bytes(window) << shift) >> 32) as u32
    }

    /// Consumes `n` bits.
    #[inline]
    pub(crate) fn skip(&mut self, n: u32) -> Result<()> {
        let pos = self.pos + n as usize;
        if pos > self.end {
            return Err(Error::UnexpectedEnd);
        }
        self.pos = pos;
        Ok(())
    }

    /// `u(n)` for `n` up to 32.
    #[inline]
    pub fn bits(&mut self, n: u32) -> Result<u32> {
        debug_assert!(n <= 32);
        if n == 0 {
            return Ok(0);
        }
        let value = self.peek32() >> (32 - n);
        self.skip(n)?;
        Ok(value)
    }

    /// `u(1)` as a flag.
    #[inline]
    pub fn flag(&mut self) -> Result<bool> {
        Ok(self.bits(1)? != 0)
    }

    /// `ue(v)`.
    #[inline]
    pub fn ue(&mut self) -> Result<u32> {
        let zeros = self.peek32().leading_zeros();
        if zeros == 32 {
            // Either the data ran out or the value does not fit in 32 bits.
            return Err(if self.end - self.pos <= 32 {
                Error::UnexpectedEnd
            } else {
                Error::Invalid("Exp-Golomb code")
            });
        }
        self.skip(zeros + 1)?;
        let suffix = self.bits(zeros)?;
        Ok(((1u64 << zeros) - 1) as u32 + suffix)
    }

    /// `ue(v)` that must not be larger than `max`; `what` names it in errors.
    #[inline]
    pub fn ue_max(&mut self, max: u32, what: &'static str) -> Result<u32> {
        let value = self.ue()?;
        if value > max {
            return Err(Error::Invalid(what));
        }
        Ok(value)
    }

    /// `se(v)`.
    #[inline]
    pub fn se(&mut self) -> Result<i32> {
        let code = self.ue()? as i64;
        let magnitude = (code + 1) >> 1;
        Ok(if code & 1 == 1 { magnitude } else { -magnitude } as i32)
    }

    /// `se(v)` that must lie in `min..=max`; `what` names it in errors.
    #[inline]
    pub fn se_range(&mut self, min: i32, max: i32, what: &'static str) -> Result<i32> {
        let value = self.se()?;
        if value < min || value > max {
            return Err(Error::Invalid(what));
        }
        Ok(value)
    }

    /// Moves to the next byte boundary. The skipped bits must be zero.
    pub(crate) fn align_zero(&mut self) -> Result<()> {
        let n = (8 - self.pos % 8) % 8;
        if self.bits(n as u32)? != 0 {
            return Err(Error::Invalid("alignment bits"));
        }
        Ok(())
    }

    /// Takes `n` whole bytes. The reader must be byte aligned.
    pub(crate) fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        debug_assert!(self.pos % 8 == 0);
        if self.pos + n * 8 > self.end {
            return Err(Error::UnexpectedEnd);
        }
        let start = self.pos / 8;
        self.pos += n * 8;
        Ok(&self.data[start..start + n])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_golomb() {
        // 1 010 011 00100 00101 then the stop bit.
        let data = [0b1010_0110, 0b0100_0010, 0b1100_0000];
        let mut r = BitReader::new(&data);
        for expected in 0..5 {
            assert_eq!(r.ue(), Ok(expected));
        }
        assert!(!r.more_rbsp_data());
        assert_eq!(r.ue(), Err(Error::UnexpectedEnd));

        let mut r = BitReader::new(&data);
        for expected in [0, 1, -1, 2, -2] {
            assert_eq!(r.se(), Ok(expected));
        }
    }

    #[test]
    fn largest_exp_golomb() {
        // 31 zeros, a one, 31 ones: 2^32 - 2.
        let data = [0, 0, 0, 1, 0xff, 0xff, 0xff, 0xff];
        assert_eq!(BitReader::new(&data).ue(), Ok(u32::MAX - 1));
        assert_eq!(BitReader::new(&data).se(), Ok(-i32::MAX));
        let data = [0, 0, 0, 0, 1, 0xff];
        assert!(BitReader::new(&data).ue().is_err());
    }

    #[test]
    fn stops_at_the_stop_bit() {
        let mut r = BitReader::new(&[0xab, 0x80, 0, 0]);
        assert_eq!(r.bits(8), Ok(0xab));
        assert!(!r.more_rbsp_data());
        assert_eq!(r.bits(1), Err(Error::UnexpectedEnd));
        assert!(!BitReader::new(&[]).more_rbsp_data());
        assert!(!BitReader::new(&[0, 0]).more_rbsp_data());
    }
}

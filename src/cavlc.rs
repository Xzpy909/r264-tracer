//! CAVLC residual blocks (clause 9.2).

use crate::bits::BitReader;
use crate::error::{Error, Result};

/// A variable-length code with up to 15 leading zeros and up to 3 bits after
/// the first one bit, which covers every code in this file.
///
/// Looked up by the number of leading zeros and the 3 bits after the first
/// one bit. Entries are (length, value); length 0 marks an invalid code.
pub(crate) struct Vlc(pub [[(u8, u8); 8]; 16]);

impl Vlc {
    /// Builds the table from codes written as in the standard, checking at
    /// compile time that no two codes collide. `value[i]` belongs to `codes[i]`.
    const fn new(codes: &[&str], values: &[u8]) -> Vlc {
        assert!(codes.len() == values.len());
        let mut table = [[(0, 0); 8]; 16];
        let mut i = 0;
        while i < codes.len() {
            let code = codes[i].as_bytes();
            let entry = (code.len() as u8, values[i]);
            let mut zeros = 0;
            while zeros < code.len() && code[zeros] == b'0' {
                zeros += 1;
            }
            if zeros == code.len() {
                // All zeros: whatever follows, including more zeros, matches.
                while zeros < 16 {
                    let mut suffix = 0;
                    while suffix < 8 {
                        assert!(table[zeros][suffix].0 == 0);
                        table[zeros][suffix] = entry;
                        suffix += 1;
                    }
                    zeros += 1;
                }
            } else {
                let suffix_len = code.len() - zeros - 1;
                assert!(suffix_len <= 3);
                let mut first = 0;
                let mut j = zeros + 1;
                while j < code.len() {
                    first = first * 2 + (code[j] - b'0') as usize;
                    j += 1;
                }
                let free = 1 << (3 - suffix_len);
                first *= free;
                let mut suffix = first;
                while suffix < first + free {
                    assert!(table[zeros][suffix].0 == 0);
                    table[zeros][suffix] = entry;
                    suffix += 1;
                }
            }
            i += 1;
        }
        Vlc(table)
    }

    #[inline]
    fn read(&self, r: &mut BitReader, what: &'static str) -> Result<u8> {
        let window = r.peek32();
        // The table has rows for up to 15 zeros.
        let zeros = window.leading_zeros().min(15);
        let suffix = (window << zeros << 1) >> 29;
        let (len, value) = self.0[zeros as usize & 15][suffix as usize];
        if len == 0 {
            return Err(Error::Invalid(what));
        }
        r.skip(len.into())?;
        Ok(value)
    }
}

/// `coeff_token` codes, one row for each `TotalCoeff` and one column for each
/// `TrailingOnes`, with "" where there is none.
const fn coeff_token<const N: usize>(rows: &[[&'static str; 4]; N]) -> Vlc {
    let mut codes = [""; 68];
    let mut values = [0; 68];
    let mut count = 0;
    let mut total = 0;
    while total < N {
        let mut ones = 0;
        while ones < 4 {
            if !rows[total][ones].is_empty() {
                codes[count] = rows[total][ones];
                values[count] = (total * 4 + ones) as u8;
                count += 1;
            }
            ones += 1;
        }
        total += 1;
    }
    Vlc::new(codes.split_at(count).0, values.split_at(count).0)
}

/// Codes whose value is their position in the list.
const fn indexed(codes: &[&str]) -> Vlc {
    const VALUES: [u8; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    Vlc::new(codes, VALUES.split_at(codes.len()).0)
}

/// Table 9-5 for 0 <= nC < 2, 2 <= nC < 4 and 4 <= nC < 8.
pub(crate) static COEFF_TOKEN: [Vlc; 3] = [
    coeff_token(&[
        ["1", "", "", ""],
        ["000101", "01", "", ""],
        ["00000111", "000100", "001", ""],
        ["000000111", "00000110", "0000101", "00011"],
        ["0000000111", "000000110", "00000101", "000011"],
        ["00000000111", "0000000110", "000000101", "0000100"],
        ["0000000001111", "00000000110", "0000000101", "00000100"],
        ["0000000001011", "0000000001110", "00000000101", "000000100"],
        [
            "0000000001000",
            "0000000001010",
            "0000000001101",
            "0000000100",
        ],
        [
            "00000000001111",
            "00000000001110",
            "0000000001001",
            "00000000100",
        ],
        [
            "00000000001011",
            "00000000001010",
            "00000000001101",
            "0000000001100",
        ],
        [
            "000000000001111",
            "000000000001110",
            "00000000001001",
            "00000000001100",
        ],
        [
            "000000000001011",
            "000000000001010",
            "000000000001101",
            "00000000001000",
        ],
        [
            "0000000000001111",
            "000000000000001",
            "000000000001001",
            "000000000001100",
        ],
        [
            "0000000000001011",
            "0000000000001110",
            "0000000000001101",
            "000000000001000",
        ],
        [
            "0000000000000111",
            "0000000000001010",
            "0000000000001001",
            "0000000000001100",
        ],
        [
            "0000000000000100",
            "0000000000000110",
            "0000000000000101",
            "0000000000001000",
        ],
    ]),
    coeff_token(&[
        ["11", "", "", ""],
        ["001011", "10", "", ""],
        ["000111", "00111", "011", ""],
        ["0000111", "001010", "001001", "0101"],
        ["00000111", "000110", "000101", "0100"],
        ["00000100", "0000110", "0000101", "00110"],
        ["000000111", "00000110", "00000101", "001000"],
        ["00000001111", "000000110", "000000101", "000100"],
        ["00000001011", "00000001110", "00000001101", "0000100"],
        ["000000001111", "00000001010", "00000001001", "000000100"],
        [
            "000000001011",
            "000000001110",
            "000000001101",
            "00000001100",
        ],
        [
            "000000001000",
            "000000001010",
            "000000001001",
            "00000001000",
        ],
        [
            "0000000001111",
            "0000000001110",
            "0000000001101",
            "000000001100",
        ],
        [
            "0000000001011",
            "0000000001010",
            "0000000001001",
            "0000000001100",
        ],
        [
            "0000000000111",
            "00000000001011",
            "0000000000110",
            "0000000001000",
        ],
        [
            "00000000001001",
            "00000000001000",
            "00000000001010",
            "0000000000001",
        ],
        [
            "00000000000111",
            "00000000000110",
            "00000000000101",
            "00000000000100",
        ],
    ]),
    coeff_token(&[
        ["1111", "", "", ""],
        ["001111", "1110", "", ""],
        ["001011", "01111", "1101", ""],
        ["001000", "01100", "01110", "1100"],
        ["0001111", "01010", "01011", "1011"],
        ["0001011", "01000", "01001", "1010"],
        ["0001001", "001110", "001101", "1001"],
        ["0001000", "001010", "001001", "1000"],
        ["00001111", "0001110", "0001101", "01101"],
        ["00001011", "00001110", "0001010", "001100"],
        ["000001111", "00001010", "00001101", "0001100"],
        ["000001011", "000001110", "00001001", "00001100"],
        ["000001000", "000001010", "000001101", "00001000"],
        ["0000001101", "000000111", "000001001", "000001100"],
        ["0000001001", "0000001100", "0000001011", "0000001010"],
        ["0000000101", "0000001000", "0000000111", "0000000110"],
        ["0000000001", "0000000100", "0000000011", "0000000010"],
    ]),
];

/// Table 9-5 for nC == -1.
pub(crate) static COEFF_TOKEN_CHROMA_DC: Vlc = coeff_token(&[
    ["01", "", "", ""],
    ["000111", "1", "", ""],
    ["000100", "000110", "001", ""],
    ["000011", "0000011", "0000010", "000101"],
    ["000010", "00000011", "00000010", "0000000"],
]);

/// Table 9-5 for nC == -2.
static COEFF_TOKEN_CHROMA_DC_422: Vlc = coeff_token(&[
    ["1", "", "", ""],
    ["0001111", "01", "", ""],
    ["0001110", "0001101", "001", ""],
    ["000000111", "0001100", "0001011", "00001"],
    ["000000110", "000000101", "0001010", "000001"],
    ["0000000111", "0000000110", "000000100", "0001001"],
    ["00000000111", "00000000110", "0000000101", "0001000"],
    ["000000000111", "000000000110", "00000000101", "0000000100"],
    [
        "0000000000111",
        "000000000101",
        "000000000100",
        "00000000100",
    ],
]);

/// Tables 9-7 and 9-8: `total_zeros` for each `TotalCoeff` from 1.
pub(crate) static TOTAL_ZEROS: [Vlc; 15] = [
    indexed(&[
        "1",
        "011",
        "010",
        "0011",
        "0010",
        "00011",
        "00010",
        "000011",
        "000010",
        "0000011",
        "0000010",
        "00000011",
        "00000010",
        "000000011",
        "000000010",
        "000000001",
    ]),
    indexed(&[
        "111", "110", "101", "100", "011", "0101", "0100", "0011", "0010", "00011", "00010",
        "000011", "000010", "000001", "000000",
    ]),
    indexed(&[
        "0101", "111", "110", "101", "0100", "0011", "100", "011", "0010", "00011", "00010",
        "000001", "00001", "000000",
    ]),
    indexed(&[
        "00011", "111", "0101", "0100", "110", "101", "100", "0011", "011", "0010", "00010",
        "00001", "00000",
    ]),
    indexed(&[
        "0101", "0100", "0011", "111", "110", "101", "100", "011", "0010", "00001", "0001", "00000",
    ]),
    indexed(&[
        "000001", "00001", "111", "110", "101", "100", "011", "010", "0001", "001", "000000",
    ]),
    indexed(&[
        "000001", "00001", "101", "100", "011", "11", "010", "0001", "001", "000000",
    ]),
    indexed(&[
        "000001", "0001", "00001", "011", "11", "10", "010", "001", "000000",
    ]),
    indexed(&["000001", "000000", "0001", "11", "10", "001", "01", "00001"]),
    indexed(&["00001", "00000", "001", "11", "10", "01", "0001"]),
    indexed(&["0000", "0001", "001", "010", "1", "011"]),
    indexed(&["0000", "0001", "01", "1", "001"]),
    indexed(&["000", "001", "1", "01"]),
    indexed(&["00", "01", "1"]),
    indexed(&["0", "1"]),
];

/// Table 9-9 (a): `total_zeros` for chroma DC blocks of 4:2:0.
pub(crate) static TOTAL_ZEROS_CHROMA_DC: [Vlc; 3] = [
    indexed(&["1", "01", "001", "000"]),
    indexed(&["1", "01", "00"]),
    indexed(&["1", "0"]),
];

/// Table 9-9 (b): the same for 4:2:2.
static TOTAL_ZEROS_CHROMA_DC_422: [Vlc; 7] = [
    indexed(&["1", "010", "011", "0010", "0011", "0001", "00001", "00000"]),
    indexed(&["000", "01", "001", "100", "101", "110", "111"]),
    indexed(&["000", "001", "01", "10", "110", "111"]),
    indexed(&["110", "00", "01", "10", "111"]),
    indexed(&["00", "01", "10", "11"]),
    indexed(&["00", "01", "1"]),
    indexed(&["0", "1"]),
];

/// Table 9-10: `run_before` for `zerosLeft` 1 to 6 and above 6.
pub(crate) static RUN_BEFORE: [Vlc; 7] = [
    indexed(&["1", "0"]),
    indexed(&["1", "01", "00"]),
    indexed(&["11", "10", "01", "00"]),
    indexed(&["11", "10", "01", "001", "000"]),
    indexed(&["11", "10", "011", "010", "001", "000"]),
    indexed(&["11", "000", "001", "011", "010", "101", "100"]),
    indexed(&[
        "111",
        "110",
        "101",
        "100",
        "011",
        "010",
        "001",
        "0001",
        "00001",
        "000001",
        "0000001",
        "00000001",
        "000000001",
        "0000000001",
        "00000000001",
    ]),
];

/// Table G-10 for the same ranges of nC: the values in [`COEFF_TOKEN`] from the
/// most to the least probable one.
#[rustfmt::skip]
static TOKENS_BY_RANK: [[u8; 62]; 3] = [
    [
        0, 5, 10, 15, 4, 9, 19, 14, 23, 8, 13, 18, 27, 12, 17, 22,
        31, 16, 21, 26, 35, 20, 25, 30, 39, 24, 29, 34, 43, 28, 33, 38,
        32, 36, 37, 42, 47, 40, 41, 46, 51, 44, 45, 50, 55, 48, 49, 54,
        59, 53, 52, 57, 58, 63, 56, 61, 62, 67, 60, 65, 66, 64,
    ],
    [
        0, 5, 10, 15, 19, 9, 23, 4, 13, 14, 27, 8, 17, 18, 31, 12,
        21, 22, 35, 16, 25, 26, 20, 24, 29, 30, 39, 28, 33, 34, 43, 32,
        37, 38, 47, 36, 41, 42, 51, 40, 45, 46, 44, 48, 49, 50, 55, 52,
        53, 54, 59, 56, 58, 63, 57, 60, 61, 62, 67, 64, 65, 66,
    ],
    [
        0, 5, 10, 15, 19, 23, 27, 31, 9, 14, 35, 13, 18, 17, 22, 21,
        4, 25, 26, 39, 8, 29, 30, 12, 16, 33, 34, 43, 20, 38, 24, 28,
        32, 37, 42, 47, 36, 41, 46, 51, 40, 45, 50, 55, 44, 49, 54, 48,
        53, 52, 57, 58, 59, 56, 61, 62, 63, 60, 65, 66, 67, 64,
    ],
];

/// Which `coeff_token` table a block uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Context {
    /// nC, predicted from the neighbouring blocks.
    Neighbours(u8),
    /// Chroma DC of 4:2:0 (nC == -1).
    ChromaDc,
    /// Chroma DC of 4:2:2 (nC == -2).
    ChromaDc422,
}

/// Which levels of a block there are in the slice.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Whole,
    /// Those from the first to the last of `range`. Codes are different then:
    /// they depend on `size`, how many levels there can be in blocks of 16.
    Range {
        range: (usize, usize),
        size: usize,
    },
}

/// Finds out which token a code stands for in a slice whose blocks have up to
/// `size` levels: the codes go to those that are possible (clause G.9.2.1).
fn token_of_part(table: usize, token: u8, size: usize) -> Result<u8> {
    let tokens = &TOKENS_BY_RANK[table];
    let rank = tokens.iter().position(|&other| other == token);
    let mut possible = tokens
        .iter()
        .filter(|&&token| usize::from(token >> 2) <= size && usize::from(token & 3) <= size);
    rank.and_then(|rank| possible.nth(rank))
        .copied()
        .ok_or(Error::Invalid("coeff_token"))
}

/// `residual_block_cavlc()`: reads one block into `coeffs`, which holds zeros
/// and is as long as the block (`maxNumCoeff`). The levels are stored in
/// scanning order. Returns `TotalCoeff`.
pub(crate) fn residual_block(
    r: &mut BitReader,
    context: Context,
    part: Part,
    coeffs: &mut [i32],
) -> Result<u8> {
    let coeffs = match part {
        Part::Whole => coeffs,
        Part::Range {
            range: (start, end),
            ..
        } => &mut coeffs[start..=end],
    };
    let table = |n: u8| [0, 0, 1, 1, 2, 2, 2, 2][usize::from(n.min(7))];
    let token = match context {
        Context::Neighbours(n @ 0..8) => COEFF_TOKEN[table(n)].read(r, "coeff_token")?,
        Context::Neighbours(_) => match r.bits(6)? as u8 {
            0b000011 => 0,
            // xxxxyy: TotalCoeff - 1 and TrailingOnes.
            code => code + 4,
        },
        Context::ChromaDc => COEFF_TOKEN_CHROMA_DC.read(r, "coeff_token")?,
        Context::ChromaDc422 => COEFF_TOKEN_CHROMA_DC_422.read(r, "coeff_token")?,
    };
    let token = match (context, part) {
        (Context::Neighbours(n), Part::Range { size, .. }) => token_of_part(table(n), token, size)?,
        _ => token,
    };
    let total = usize::from(token >> 2);
    let trailing_ones = usize::from(token & 3);
    if total == 0 {
        return Ok(0);
    }
    if total > coeffs.len() || trailing_ones > total {
        return Err(Error::Invalid("coeff_token"));
    }

    // Levels, from the highest frequency to the lowest.
    let mut levels = [0i32; 16];
    for level in &mut levels[..trailing_ones] {
        *level = if r.flag()? { -1 } else { 1 };
    }
    let mut suffix_length = u32::from(total > 10 && trailing_ones < 3);
    for (i, level) in levels[..total].iter_mut().enumerate().skip(trailing_ones) {
        let prefix = r.peek32().leading_zeros();
        // Prefixes above 15 only occur with large levels in High profiles;
        // 25 is enough for any level that fits in 22 bits.
        if prefix > 25 {
            return Err(Error::Invalid("level_prefix"));
        }
        #[cfg(test)]
        LONGEST_PREFIX.set(LONGEST_PREFIX.get().max(prefix));
        r.skip(prefix + 1)?;
        let suffix_size = match prefix {
            14 if suffix_length == 0 => 4,
            15.. => prefix - 3,
            _ => suffix_length,
        };
        let mut code = (prefix.min(15) << suffix_length) + r.bits(suffix_size)?;
        if prefix >= 15 && suffix_length == 0 {
            code += 15;
        }
        if prefix >= 16 {
            code += (1 << (prefix - 3)) - 4096;
        }
        if i == trailing_ones && trailing_ones < 3 {
            code += 2;
        }
        let magnitude = (code / 2 + 1) as i32;
        *level = if code % 2 == 0 { magnitude } else { -magnitude };
        if suffix_length == 0 {
            suffix_length = 1;
        }
        if magnitude > (3 << (suffix_length - 1)) && suffix_length < 6 {
            suffix_length += 1;
        }
    }

    let mut zeros_left = if total == coeffs.len() {
        0
    } else {
        // Short blocks have the tables of longer ones that end with as many
        // levels (clause G.9.2.2).
        let table = match coeffs.len() {
            max @ ..=4 => &TOTAL_ZEROS_CHROMA_DC[total - 1 + 4 - max],
            max @ ..=8 => &TOTAL_ZEROS_CHROMA_DC_422[total - 1 + 8 - max],
            max @ ..=14 => &TOTAL_ZEROS[total - 1 + 16 - max],
            _ => &TOTAL_ZEROS[total - 1],
        };
        table.read(r, "total_zeros")?
    };
    let mut position = total + usize::from(zeros_left);
    if position > coeffs.len() {
        return Err(Error::Invalid("total_zeros"));
    }
    for (i, &level) in levels[..total].iter().enumerate() {
        position -= 1;
        coeffs[position] = level;
        if zeros_left > 0 && i + 1 < total {
            let table = &RUN_BEFORE[usize::from(zeros_left.min(7)) - 1];
            let run = table.read(r, "run_before")?;
            zeros_left = zeros_left
                .checked_sub(run)
                .ok_or(Error::Invalid("run_before"))?;
            position -= usize::from(run);
        }
    }
    Ok(total as u8)
}

#[cfg(test)]
thread_local! {
    /// The highest `level_prefix`. Profiles below High end at 15.
    pub(crate) static LONGEST_PREFIX: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Turns a string of bits into an RBSP with a stop bit.
    fn rbsp(bits: &str) -> Vec<u8> {
        let bits: Vec<u8> = bits
            .bytes()
            .filter(|b| *b != b' ')
            .map(|b| b - b'0')
            .chain([1])
            .collect();
        bits.chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0, |byte, (i, b)| byte | b << (7 - i))
            })
            .collect()
    }

    /// The share of the code space no code uses, in units of 2^-19.
    fn unused(table: &Vlc) -> u32 {
        let mut unused = 0;
        for (zeros, row) in table.0.iter().enumerate() {
            // The last row also stands for more than 15 zeros.
            let weight = if zeros == 15 { 2 } else { 1 << (15 - zeros) };
            unused += weight * row.iter().filter(|e| e.0 == 0).count() as u32;
        }
        unused
    }

    #[test]
    fn codes_fill_the_code_space() {
        // A mistyped code would leave a hole or collide with another code.
        let chroma = TOTAL_ZEROS_CHROMA_DC
            .iter()
            .chain(&TOTAL_ZEROS_CHROMA_DC_422);
        for table in TOTAL_ZEROS[1..].iter().chain(chroma) {
            assert_eq!(unused(table), 0);
        }
        for table in &RUN_BEFORE[..6] {
            assert_eq!(unused(table), 0);
        }
        assert_eq!(unused(&COEFF_TOKEN_CHROMA_DC), 0);
        // These leave out only the codes with the most zeros.
        assert_eq!(unused(&TOTAL_ZEROS[0]), 1 << (19 - 9));
        assert_eq!(unused(&RUN_BEFORE[6]), 1 << (19 - 11));
    }

    #[test]
    fn luma_block() {
        // Levels 0, 3, 0, 1, -1, -1, 0, 1 in scanning order.
        let data = rbsp("0000100 0 1 1 1 0010 111 10 1 1 01");
        let mut r = BitReader::new(&data);
        let mut coeffs = [0; 16];
        let total = residual_block(&mut r, Context::Neighbours(0), Part::Whole, &mut coeffs);
        assert_eq!(total, Ok(5));
        assert_eq!(coeffs[..9], [0, 3, 0, 1, -1, -1, 0, 1, 0]);
        assert!(!r.more_rbsp_data());
    }

    #[test]
    fn escaped_levels() {
        // TotalCoeff 1, prefix 15 with a 12-bit suffix: code 15 + 15 + 2.
        let data = rbsp("000101 0000000000000001 000000000000 1");
        let mut coeffs = [0; 16];
        let mut r = BitReader::new(&data);
        assert_eq!(
            residual_block(&mut r, Context::Neighbours(0), Part::Whole, &mut coeffs),
            Ok(1)
        );
        assert_eq!(coeffs[0], 17);

        // Prefix 16 with a 13-bit suffix: 4096 more.
        let data = rbsp("000101 00000000000000001 0000000000001 1");
        let mut coeffs = [0; 16];
        let mut r = BitReader::new(&data);
        assert_eq!(
            residual_block(&mut r, Context::Neighbours(0), Part::Whole, &mut coeffs),
            Ok(1)
        );
        assert_eq!(coeffs[0], -(4096 / 2 + 17));
    }

    #[test]
    fn rejects_too_many_coefficients() {
        // TotalCoeff 16 in a block of 15.
        let data = rbsp("0000000000000100 1111111111111111");
        let mut coeffs = [0; 15];
        let mut r = BitReader::new(&data);
        assert_eq!(
            residual_block(&mut r, Context::Neighbours(0), Part::Whole, &mut coeffs),
            Err(Error::Invalid("coeff_token"))
        );
    }

    #[test]
    fn codes_of_a_part() {
        // Of blocks with at most three levels. The code is that of five levels and
        // three trailing ones, the sixth in table G-10 for many levels nearby. The
        // sixth that is possible has three levels and two trailing ones.
        let data = rbsp("010011 01 1");
        let mut coeffs = [0; 16];
        let mut r = BitReader::new(&data);
        let part = Part::Range {
            range: (4, 6),
            size: 3,
        };
        assert_eq!(
            residual_block(&mut r, Context::Neighbours(9), part, &mut coeffs),
            Ok(3)
        );
        assert_eq!(coeffs[3..8], [0, 2, -1, 1, 0]);
    }
}

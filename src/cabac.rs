//! The CABAC arithmetic decoder (clause 9.3.1 and 9.3.3.2) and the coding of
//! residual blocks with it.

use crate::bits::BitReader;
use crate::cabac_tables::{CONTEXT_COUNT, CONTEXT_INIT, COPIES, LAYER_CONTEXTS};
use crate::error::{Error, Result};

/// Table 9-44: `rangeTabLPS`.
#[rustfmt::skip]
const RANGE_LPS: [[u8; 4]; 64] = [
    [128, 176, 208, 240], [128, 167, 197, 227], [128, 158, 187, 216], [123, 150, 178, 205],
    [116, 142, 169, 195], [111, 135, 160, 185], [105, 128, 152, 175], [100, 122, 144, 166],
    [95, 116, 137, 158], [90, 110, 130, 150], [85, 104, 123, 142], [81, 99, 117, 135],
    [77, 94, 111, 128], [73, 89, 105, 122], [69, 85, 100, 116], [66, 80, 95, 110],
    [62, 76, 90, 104], [59, 72, 86, 99], [56, 69, 81, 94], [53, 65, 77, 89],
    [51, 62, 73, 85], [48, 59, 69, 80], [46, 56, 66, 76], [43, 53, 63, 72],
    [41, 50, 59, 69], [39, 48, 56, 65], [37, 45, 54, 62], [35, 43, 51, 59],
    [33, 41, 48, 56], [32, 39, 46, 53], [30, 37, 43, 50], [29, 35, 41, 48],
    [27, 33, 39, 45], [26, 31, 37, 43], [24, 30, 35, 41], [23, 28, 33, 39],
    [22, 27, 32, 37], [21, 26, 30, 35], [20, 24, 29, 33], [19, 23, 27, 31],
    [18, 22, 26, 30], [17, 21, 25, 28], [16, 20, 23, 27], [15, 19, 22, 25],
    [14, 18, 21, 24], [14, 17, 20, 23], [13, 16, 19, 22], [12, 15, 18, 21],
    [12, 14, 17, 20], [11, 14, 16, 19], [11, 13, 15, 18], [10, 12, 15, 17],
    [10, 12, 14, 16], [9, 11, 13, 15], [9, 11, 12, 14], [8, 10, 12, 14],
    [8, 9, 11, 13], [7, 9, 11, 12], [7, 9, 10, 12], [7, 8, 10, 11],
    [6, 8, 9, 11], [6, 7, 9, 10], [6, 7, 8, 9], [2, 2, 2, 2],
];

/// Table 9-45: `transIdxLPS`. After the other symbol the state goes up by one
/// until it reaches 62.
const NEXT_STATE_LPS: [u8; 64] = [
    0, 0, 1, 2, 2, 4, 4, 5, 6, 7, 8, 9, 9, 11, 11, 12, 13, 13, 15, 15, 16, 16, 18, 18, 19, 19, 21,
    21, 22, 22, 23, 24, 24, 25, 26, 26, 27, 27, 28, 29, 29, 30, 30, 30, 31, 32, 32, 33, 33, 33, 34,
    34, 35, 35, 35, 36, 36, 36, 37, 37, 37, 38, 38, 63,
];

/// Table 9-43, for frame macroblocks: `ctxIdxInc` of `significant_coeff_flag`
/// and `last_significant_coeff_flag` for each position in an 8x8 block.
#[rustfmt::skip]
const SIGNIFICANCE_8X8: [(usize, usize); 63] = [
    (0, 0), (1, 1), (2, 1), (3, 1), (4, 1), (5, 1), (5, 1), (4, 1), (4, 1),
    (3, 1), (3, 1), (4, 1), (4, 1), (4, 1), (5, 1), (5, 1), (4, 2), (4, 2),
    (4, 2), (4, 2), (3, 2), (3, 2), (6, 2), (7, 2), (7, 2), (7, 2), (8, 2),
    (9, 2), (10, 2), (9, 2), (8, 2), (7, 2), (7, 3), (6, 3), (11, 3), (12, 3),
    (13, 3), (11, 3), (6, 3), (7, 3), (8, 4), (9, 4), (14, 4), (10, 4), (9, 4),
    (8, 4), (6, 4), (11, 4), (12, 5), (13, 5), (11, 5), (6, 5), (9, 6), (14, 6),
    (10, 6), (9, 6), (11, 7), (12, 7), (13, 7), (11, 7), (14, 8), (10, 8), (12, 8),
];

/// The same for field macroblocks.
#[rustfmt::skip]
const FIELD_SIGNIFICANCE_8X8: [(usize, usize); 63] = [
    (0, 0), (1, 1), (1, 1), (2, 1), (2, 1), (3, 1), (3, 1), (4, 1), (5, 1),
    (6, 1), (7, 1), (7, 1), (7, 1), (8, 1), (4, 1), (5, 1), (6, 2), (9, 2),
    (10, 2), (10, 2), (8, 2), (11, 2), (12, 2), (11, 2), (9, 2), (9, 2), (10, 2),
    (10, 2), (8, 2), (11, 2), (12, 2), (11, 2), (9, 3), (9, 3), (10, 3), (10, 3),
    (8, 3), (11, 3), (12, 3), (11, 3), (9, 4), (9, 4), (10, 4), (10, 4), (8, 4),
    (13, 4), (13, 4), (9, 4), (9, 5), (10, 5), (10, 5), (8, 5), (13, 6), (13, 6),
    (9, 6), (9, 6), (10, 7), (10, 7), (14, 7), (14, 7), (14, 8), (14, 8), (14, 8),
];

/// `pStateIdx * 2 + valMPS` for each context.
pub(crate) type Contexts = [u8; CONTEXT_COUNT];

/// The context after a symbol, which was the more probable one or not.
pub(crate) fn next_context(context: u8, was_mps: bool) -> u8 {
    let (state, mps) = (context >> 1, context & 1);
    if was_mps {
        (state + 1).min(62) << 1 | mps
    } else {
        // In state 0 the more probable symbol changes.
        let mps = if state == 0 { 1 - mps } else { mps };
        NEXT_STATE_LPS[usize::from(state)] << 1 | mps
    }
}

pub(crate) fn range_lps(context: u8, range: u32) -> u32 {
    RANGE_LPS[usize::from(context >> 1)][(range >> 6 & 3) as usize].into()
}

/// Initial contexts (clause 9.3.1.1). `table` is 0 for I slices and
/// `cabac_init_idc + 1` for others.
pub(crate) fn initial_contexts(table: usize, slice_qp: i8) -> Contexts {
    let mut contexts = [0; CONTEXT_COUNT];
    let initial = |m: i8, n: i32| {
        let state = ((i32::from(m) * i32::from(slice_qp.max(0))) >> 4) + n;
        let state = state.clamp(1, 126) as u8;
        if state <= 63 {
            (63 - state) << 1
        } else {
            (state - 64) << 1 | 1
        }
    };
    for (context, &(m, n)) in contexts.iter_mut().zip(&CONTEXT_INIT[table]) {
        *context = initial(m, n.into());
    }
    let layer_contexts = &LAYER_CONTEXTS[table.min(1)];
    for (context, &(m, n)) in contexts[1024..].iter_mut().zip(layer_contexts) {
        *context = initial(m, n.into());
    }
    for (from, copies, count) in COPIES {
        for &to in copies {
            contexts.copy_within(from..from + count, to);
        }
    }
    contexts
}

pub(crate) struct Cabac<'a> {
    pub contexts: Contexts,
    data: &'a [u8],
    /// Index of the next byte to load. Past the end, zeros are loaded.
    next: usize,
    /// `codIRange`.
    range: u32,
    /// `codIOffset`, followed by `extra` bits that were loaded in advance.
    value: u64,
    extra: u32,
    /// Makes symbols up instead of decoding them.
    #[cfg(test)]
    pub script: Option<crate::random_syntax::Script>,
}

impl<'a> Cabac<'a> {
    /// Starts at the slice data, where `reader` is.
    pub fn new(mut reader: BitReader<'a>, contexts: Contexts) -> Result<Self> {
        while reader.position() % 8 != 0 {
            if !reader.flag()? {
                return Err(Error::Invalid("cabac_alignment_one_bit"));
            }
        }
        let mut cabac = Cabac {
            contexts,
            data: reader.data(),
            next: reader.position() / 8,
            range: 0,
            value: 0,
            extra: 0,
            #[cfg(test)]
            script: None,
        };
        cabac.start();
        Ok(cabac)
    }

    /// Initializes the decoding engine at byte `next` (clause 9.3.1.2).
    fn start(&mut self) {
        self.range = 510;
        self.value = 0;
        self.extra = 0;
        for _ in 0..2 {
            self.load_byte();
        }
        // Nine of these bits are the offset itself.
        self.extra -= 9;
    }

    #[inline]
    fn load_byte(&mut self) {
        let byte = self.data.get(self.next).copied().unwrap_or(0);
        self.next += 1;
        self.value = self.value << 8 | u64::from(byte);
        self.extra += 8;
    }

    /// Whether more bits were used than there are.
    pub fn is_overrun(&self) -> bool {
        self.next * 8 - self.extra as usize > self.data.len() * 8
    }

    /// Doubles the range `shift` times.
    #[inline]
    fn renormalize(&mut self, shift: u32) {
        self.range <<= shift;
        if self.extra < 16 {
            while self.extra <= 40 {
                self.load_byte();
            }
        }
        self.extra -= shift;
    }

    /// `DecodeDecision`.
    #[inline]
    pub fn decision(&mut self, context: usize) -> bool {
        #[cfg(test)]
        if let Some(script) = &mut self.script {
            return script.decision(context);
        }
        let state = self.contexts[context];
        let lps = range_lps(state, self.range);
        self.range -= lps;
        let scaled = u64::from(self.range) << self.extra;
        let is_mps = self.value < scaled;
        if !is_mps {
            self.value -= scaled;
            self.range = lps;
        }
        self.contexts[context] = next_context(state, is_mps);
        self.renormalize(self.range.leading_zeros() - 23);
        (state & 1 == 1) == is_mps
    }

    /// `DecodeBypass`.
    #[inline]
    pub fn bypass(&mut self) -> bool {
        #[cfg(test)]
        if let Some(script) = &mut self.script {
            return script.bypass();
        }
        self.renormalize(1);
        self.range >>= 1;
        let scaled = u64::from(self.range) << self.extra;
        let bin = self.value >= scaled;
        if bin {
            self.value -= scaled;
        }
        bin
    }

    /// `DecodeTerminate`.
    pub fn terminate(&mut self) -> bool {
        #[cfg(test)]
        if let Some(script) = &mut self.script {
            return script.terminate();
        }
        self.range -= 2;
        let bin = self.value >= u64::from(self.range) << self.extra;
        if !bin {
            self.renormalize(self.range.leading_zeros() - 23);
        }
        bin
    }

    /// Takes the samples of an I_PCM macroblock, which follow the symbol that
    /// announces them, and starts anew after them.
    /// `read` takes them from a reader.
    pub fn pcm_samples(&mut self, read: impl FnOnce(&mut BitReader) -> Result<()>) -> Result<()> {
        let position = self.next * 8 - self.extra as usize;
        let start = position.div_ceil(8);
        let data = self.data.get(start..).ok_or(Error::UnexpectedEnd)?;
        let mut reader = BitReader::new(data);
        read(&mut reader)?;
        // They fill whole bytes at any bit depth.
        self.next = start + reader.position() / 8;
        self.start();
        Ok(())
    }

    /// Exp-Golomb suffix of order `k` (clause 9.3.2.3).
    fn exp_golomb(&mut self, mut k: u32) -> Result<u32> {
        let mut value = 0;
        while self.bypass() {
            value += 1 << k;
            k += 1;
            if k > 22 {
                return Err(Error::Invalid("Exp-Golomb suffix"));
            }
        }
        for i in (0..k).rev() {
            value += u32::from(self.bypass()) << i;
        }
        Ok(value)
    }

    /// One component of `mvd_l0` or `mvd_l1`. `first` is the first context of
    /// the component and `increment` that of the first bin.
    pub fn motion_vector_difference(&mut self, first: usize, increment: usize) -> Result<i32> {
        if !self.decision(first + increment) {
            return Ok(0);
        }
        let mut magnitude = 1;
        while magnitude < 9 && self.decision(first + (magnitude + 2).min(6)) {
            magnitude += 1;
        }
        let mut magnitude = magnitude as i32;
        if magnitude == 9 {
            magnitude += self.exp_golomb(3)? as i32;
        }
        Ok(if self.bypass() { -magnitude } else { magnitude })
    }

    /// `residual_block_cabac()`: like the function for CAVLC, but `category`
    /// is `ctxBlockCat` for luma, or for chroma that is not 4:4:4. For Cb and
    /// Cr in 4:4:4 it is that of the same kind of luma block, and `plane` is 1
    /// or 2. `increment` belongs to `coded_block_flag`, and is `None` if there
    /// is no such flag. `is_field` tells whether it is in a field macroblock.
    /// Only the levels in `range` are coded.
    pub fn residual_block(
        &mut self,
        plane: usize,
        category: usize,
        increment: Option<usize>,
        is_field: bool,
        range: (usize, usize),
        coeffs: &mut [i32],
    ) -> Result<u8> {
        // The first context for each plane and category (Tables 9-34 and 9-40).
        // Categories 3 and 4 only exist for plane 0.
        const CODED: [[usize; 6]; 3] = [
            [85, 89, 93, 97, 101, 1012],
            [460, 464, 468, 0, 0, 1016],
            [472, 476, 480, 0, 0, 1020],
        ];
        /// For frame macroblocks, then for field macroblocks.
        const SIGNIFICANT: [[[usize; 6]; 3]; 2] = [
            [
                [105, 120, 134, 149, 152, 402],
                [484, 499, 513, 0, 0, 660],
                [528, 543, 557, 0, 0, 718],
            ],
            [
                [277, 292, 306, 321, 324, 436],
                [776, 791, 805, 0, 0, 675],
                [820, 835, 849, 0, 0, 733],
            ],
        ];
        const LAST: [[[usize; 6]; 3]; 2] = [
            [
                [166, 181, 195, 210, 213, 417],
                [572, 587, 601, 0, 0, 690],
                [616, 631, 645, 0, 0, 748],
            ],
            [
                [338, 353, 367, 382, 385, 451],
                [864, 879, 893, 0, 0, 699],
                [908, 923, 937, 0, 0, 757],
            ],
        ];
        const LEVEL: [[usize; 6]; 3] = [
            [227, 237, 247, 257, 266, 426],
            [952, 962, 972, 0, 0, 708],
            [982, 992, 1002, 0, 0, 766],
        ];
        const CHROMA_DC: usize = 3;
        const LUMA_8X8: usize = 5;

        if let Some(increment) = increment {
            if !self.decision(CODED[plane][category] + increment) {
                return Ok(0);
            }
        }
        let first_significant = SIGNIFICANT[usize::from(is_field)][plane][category];
        let first_last = LAST[usize::from(is_field)][plane][category];
        let significance_8x8 = match is_field {
            false => &SIGNIFICANCE_8X8,
            true => &FIELD_SIGNIFICANCE_8X8,
        };
        // Two levels of a chroma DC block of 4:2:2 share a context.
        let chroma_dc_shift = usize::from(coeffs.len() > 4);
        let mut positions = [0u8; 64];
        let mut count = 0;
        let (mut i, end) = range;
        while i < end {
            let (significant, last) = match category {
                CHROMA_DC => {
                    let increment = (i >> chroma_dc_shift).min(2);
                    (increment, increment)
                }
                LUMA_8X8 => significance_8x8[i],
                _ => (i, i),
            };
            if self.decision(first_significant + significant) {
                positions[count] = i as u8;
                count += 1;
                if self.decision(first_last + last) {
                    break;
                }
            }
            i += 1;
        }
        if i == end {
            positions[count] = end as u8;
            count += 1;
        }

        let first = LEVEL[plane][category];
        let max_above_one = if category == CHROMA_DC { 3 } else { 4 };
        let (mut ones, mut above_one) = (0, 0);
        for &position in positions[..count].iter().rev() {
            let increment = if above_one > 0 { 0 } else { (1 + ones).min(4) };
            let mut magnitude = 1;
            if self.decision(first + increment) {
                let context = first + 5 + above_one.min(max_above_one);
                magnitude = 2;
                while magnitude < 15 && self.decision(context) {
                    magnitude += 1;
                }
                if magnitude == 15 {
                    magnitude += self.exp_golomb(0)? as i32;
                }
                above_one += 1;
            } else {
                ones += 1;
            }
            coeffs[usize::from(position)] = if self.bypass() { -magnitude } else { magnitude };
        }
        Ok(count as u8)
    }
}

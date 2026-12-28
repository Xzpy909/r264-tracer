//! Test streams made of random syntax elements.
//!
//! An encoder picks sensible macroblocks and so leaves much of the syntax
//! unused. Here every macroblock is random bits that happen to be valid,
//! which reaches the rarest codes, I_PCM and every prediction mode.

use std::ffi::OsStr;
use std::fmt::Write as _;
use std::ops::Range;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use crate::Decoder;
use crate::bits::BitReader;
use crate::cabac::{Cabac, Contexts, next_context, range_lps};
use crate::cavlc::LONGEST_PREFIX;
use crate::dpb::{Dpb, OtherViews, Quality, picture_number};
use crate::frame::ChromaFormat;
use crate::macroblock::{SliceDecoder, slice_contexts};
use crate::nal::{self, NalType, NalUnit};
use crate::neighbours::{Neighbours, Usable};
use crate::picture::{Kind, Macroblock, Picture, SliceInfo};
use crate::pps::Pps;
use crate::sample::qp_offset;
use crate::slice::{MarkingOperation, SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::slice_groups::GroupMap;
use crate::sps::{PicOrderCntType, Sps};
use crate::syntax::Entropy;
use crate::transform::{LARGEST_MAGNITUDE, chroma_qp};

const WIDTH_IN_MBS: u32 = 6;
const HEIGHT_IN_MBS: u32 = 5;
/// The height of interlaced video in units of two macroblock rows.
const HEIGHT_IN_PAIRS: u32 = 3;
const PICTURES: u32 = 150;

/// A small xorshift generator.
pub(crate) struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 16
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// A symbol for the arithmetic coder.
#[derive(Clone, Copy)]
enum Bin {
    Decision(usize, bool),
    Bypass(bool),
    Terminate(bool),
    /// Zeros up to the next whole byte.
    Align,
    /// A sample of an I_PCM macroblock.
    Sample {
        value: u16,
        bits: u8,
    },
}

/// Makes up the symbols that a CABAC decoder asks for, and records them.
pub(crate) struct Script {
    random: Random,
    ones_in_16: u64,
    bins: Vec<Bin>,
}

impl Script {
    fn bin(&mut self) -> bool {
        self.random.below(16) < self.ones_in_16
    }

    pub fn decision(&mut self, context: usize) -> bool {
        let bin = self.bin();
        self.bins.push(Bin::Decision(context, bin));
        bin
    }

    pub fn bypass(&mut self) -> bool {
        let bin = self.bin();
        self.bins.push(Bin::Bypass(bin));
        bin
    }

    /// Only for `mb_type`. The end of the slice is not made up.
    pub fn terminate(&mut self) -> bool {
        let bin = self.random.below(4) == 0;
        self.bins.push(Bin::Terminate(bin));
        bin
    }

    pub fn pcm_samples(&mut self, out: &mut [u16], bits: u8) {
        self.bins.push(Bin::Align);
        for sample in out {
            *sample = self.random.below(1 << bits) as u16;
            let value = *sample;
            self.bins.push(Bin::Sample { value, bits });
        }
    }
}

/// The arithmetic encoder of clause 9.3.4, which writes at the end of a slice.
struct Encoder<'a> {
    bits: &'a mut Bits,
    contexts: Contexts,
    low: u32,
    range: u32,
    outstanding: usize,
    is_first: bool,
}

impl Encoder<'_> {
    fn encode(bits: &mut Bits, contexts: Contexts, bins: &[Bin]) {
        let mut encoder = Encoder {
            bits,
            contexts,
            low: 0,
            range: 510,
            outstanding: 0,
            is_first: true,
        };
        encoder.bits.align('1');
        for &bin in bins {
            encoder.bin(bin);
        }
        // The last bit is the stop bit, which gets added later.
        assert_eq!(encoder.bits.0.pop(), Some('1'));
    }

    fn bin(&mut self, bin: Bin) {
        match bin {
            Bin::Decision(context, bin) => {
                let state = self.contexts[context];
                let lps = range_lps(state, self.range);
                self.range -= lps;
                let is_mps = bin == (state & 1 == 1);
                if !is_mps {
                    self.low += self.range;
                    self.range = lps;
                }
                self.contexts[context] = next_context(state, is_mps);
                self.renormalize();
            }
            Bin::Bypass(bin) => {
                self.low = self.low * 2 + if bin { self.range } else { 0 };
                self.carry();
            }
            Bin::Terminate(bin) => {
                self.range -= 2;
                if !bin {
                    return self.renormalize();
                }
                self.low += self.range;
                self.range = 2;
                self.renormalize();
                self.put(self.low >> 9 & 1);
                self.bits.u(2, self.low >> 7 & 3 | 1);
                // In case samples follow.
                (self.low, self.range, self.is_first) = (0, 510, true);
            }
            Bin::Align => self.bits.align('0'),
            Bin::Sample { value, bits } => {
                self.bits.u(bits.into(), value.into());
            }
        }
    }

    fn renormalize(&mut self) {
        while self.range < 256 {
            self.range *= 2;
            self.low *= 2;
            self.carry();
        }
    }

    /// Outputs the top bit of `low`, which has just been doubled, or puts it
    /// off until it is known whether a carry will reach it.
    fn carry(&mut self) {
        let one = 1024;
        if self.low >= one {
            self.put(1);
            self.low -= one;
        } else if self.low < one / 2 {
            self.put(0);
        } else {
            self.outstanding += 1;
            self.low -= one / 2;
        }
    }

    fn put(&mut self, bit: u32) {
        if !std::mem::take(&mut self.is_first) {
            self.bits.u(1, bit);
        }
        for _ in 0..std::mem::take(&mut self.outstanding) {
            self.bits.u(1, 1 - bit);
        }
    }
}

/// Collects bits as '0' and '1' characters.
#[derive(Clone, Default)]
struct Bits(String);

impl Bits {
    fn u(&mut self, len: usize, value: u32) -> &mut Self {
        write!(self.0, "{value:0len$b}").unwrap();
        self
    }

    fn ue(&mut self, value: u32) -> &mut Self {
        let len = (value + 1).ilog2() as usize;
        self.0.extend(std::iter::repeat_n('0', len));
        self.u(len + 1, value + 1)
    }

    fn se(&mut self, value: i32) -> &mut Self {
        self.ue(if value > 0 { 2 * value - 1 } else { -2 * value } as u32)
    }

    fn align(&mut self, with: char) {
        while self.0.len() % 8 != 0 {
            self.0.push(with);
        }
    }

    /// Packs the bits, after a stop bit if there is to be one.
    fn pack(&self, stop_bit: bool) -> Vec<u8> {
        let mut bits: Vec<u8> = self.0.bytes().map(|b| b - b'0').collect();
        if stop_bit {
            bits.push(1);
        }
        bits.chunks(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0, |byte, (i, b)| byte | b << (7 - i))
            })
            .collect()
    }

    /// Makes a NAL unit with a start code and emulation prevention.
    fn nal(&self, header: u8, stream: &mut Vec<u8>) {
        stream.extend([0, 0, 0, 1, header]);
        let mut zeros = 0;
        for byte in self.pack(true) {
            if zeros >= 2 && byte <= 3 {
                stream.push(3);
                zeros = 0;
            }
            stream.push(byte);
            zeros = if byte == 0 { zeros + 1 } else { 0 };
        }
    }
}

/// Makes a stream picture by picture. A decoder follows along, because what
/// is valid depends on the pictures before.
struct Generator<'a> {
    random: &'a mut Random,
    decoder: Decoder,
    stream: Vec<u8>,
    sps: Arc<Sps>,
    /// Whether to use what the Main profile adds to Baseline.
    is_main: bool,
    /// Whether to use what the High profile adds to that.
    is_high: bool,
    /// Whether to use what only Baseline has and FFmpeg has not: slice
    /// groups and redundant slices.
    has_groups: bool,
    /// Of slice groups. OpenH264 does not notice when they change.
    run_lengths: [u32; 8],
    /// `frame_num` of the previous reference picture.
    ref_frame_num: u32,
    /// `MaxLongTermFrameIdx + 1`.
    long_term_limit: u32,
    /// Picture order counts of the next pictures, last one first.
    orders: Vec<u32>,
    /// That of the current picture.
    newest_order: u32,
    /// The end of the picture order counts used so far.
    order_end: u32,
    after_non_reference: bool,
    /// Whether the previous picture had operation 5.
    after_restart: bool,
    restarted_since_idr: bool,
    /// The first field of a frame, until the second one follows.
    first_field: Option<PictureKind>,
    /// Whether the previous picture was a field.
    after_field: bool,
}

/// How a picture is to be coded.
#[derive(Clone, Default)]
struct PictureKind {
    /// Which field it is, or `None` for a frame.
    parity: Option<usize>,
    idr: Option<u32>,
    is_reference: bool,
    frame_num: u32,
    order: u32,
    /// How much later the bottom field of a frame is shown than the top field,
    /// if the header tells.
    delta_bottom: Option<i32>,
    /// Whether slice headers have a `redundant_pic_cnt`.
    has_copies: bool,
    marking: Bits,
}

/// Whether there is a scaling matrix, and the matrix.
fn scaling_matrix(random: &mut Random, bits: &mut Bits, count_8x8: u32) {
    let is_present = random.below(2) as u32;
    bits.u(1, is_present);
    if is_present == 0 {
        return;
    }
    for i in 0..6 + count_8x8 {
        let kind = random.below(4);
        bits.u(1, u32::from(kind > 0));
        match kind {
            // The fall-back rule.
            0 => {}
            // The default list.
            1 => {
                bits.se(-8);
            }
            _ => {
                let size = if i < 6 { 16 } else { 64 };
                let count = 1 + random.below(size);
                let end = if random.below(4) == 0 { 255 } else { 40 };
                let mut last = 8;
                for _ in 0..count {
                    let value = 1 + random.below(end) as i32;
                    bits.se(i32::from((value - last) as i8));
                    last = value;
                }
                if count < size {
                    // Zero stands for repeating the last value.
                    bits.se(i32::from(-last as i8));
                }
            }
        }
    }
}

const LOG2_MAX_FRAME_NUM: usize = 4;
const LOG2_MAX_ORDER: usize = 6;

impl<'a> Generator<'a> {
    fn new(random: &'a mut Random, has_groups: bool) -> Self {
        let (is_main, is_high) = match random.below(6) {
            _ if has_groups => (false, false),
            0 | 1 => (false, false),
            2 => (true, false),
            _ => (true, true),
        };
        // FFmpeg wants the same for luma and chroma.
        // It does not have 11 and 13 bits.
        let bit_depth = match random.below(8) {
            n if is_high => [8, 8, 8, 9, 9, 10, 12, 14][n as usize],
            _ => 8,
        };
        let chroma_format = match random.below(7) {
            0 => 0,
            1 | 2 => 2,
            3 | 4 => 3,
            _ => 1,
        };
        let is_lossless = is_high && random.below(3) == 0;
        let profile = match (is_main, is_high) {
            (_, true) if is_lossless || chroma_format == 3 || bit_depth > 10 => 244,
            (_, true) if chroma_format == 2 => 122,
            (_, true) if bit_depth > 8 => 110,
            (_, true) => 100,
            (true, _) => 77,
            _ => 66,
        };
        // Level 3.
        let mut bits = Bits::default();
        bits.u(8, profile).u(8, 0).u(8, 30).ue(0);
        if is_high {
            bits.ue(chroma_format);
            if chroma_format == 3 {
                bits.u(1, 0); // separate_colour_plane_flag
            }
            bits.ue(bit_depth - 8).ue(bit_depth - 8);
            bits.u(1, is_lossless.into());
            scaling_matrix(random, &mut bits, if chroma_format == 3 { 6 } else { 2 });
        }
        bits.ue(LOG2_MAX_FRAME_NUM as u32 - 4);
        let order_type = random.below(3) as u32;
        bits.ue(order_type);
        match order_type {
            0 => {
                bits.ue(LOG2_MAX_ORDER as u32 - 4);
            }
            1 => {
                let cycle = 1 + random.below(3) as u32;
                bits.u(1, 1).se(1).se(0).ue(cycle);
                for _ in 0..cycle {
                    bits.se(2 + random.below(3) as i32);
                }
            }
            _ => {}
        }
        bits.ue(1 + random.below(5) as u32); // max_num_ref_frames
        bits.u(1, random.below(if has_groups { 1 } else { 2 }) as u32); // gaps allowed
        bits.ue(WIDTH_IN_MBS - 1);
        let is_interlaced = is_main && random.below(2) == 1;
        if is_interlaced {
            let has_pairs = random.below(2) as u32;
            bits.ue(HEIGHT_IN_PAIRS - 1).u(1, 0).u(1, has_pairs);
        } else {
            bits.ue(HEIGHT_IN_MBS - 1).u(1, 1);
        }
        // direct_8x8_inference_flag, which interlaced video needs.
        bits.u(1, u32::from(is_interlaced) | random.below(2) as u32)
            .u(1, 0);
        // VUI with nothing but the bitstream restriction.
        bits.u(1, 1).u(8, 0).u(1, 1).u(1, 1);
        bits.ue(0).ue(0).ue(16).ue(16);
        bits.ue(if order_type == 0 { 2 } else { 0 }).ue(8);

        let mut run_lengths = [1; 8];
        if has_groups {
            run_lengths = run_lengths.map(|length| length + random.below(9) as u32);
        }
        let mut generator = Generator {
            random,
            decoder: Decoder::new(),
            stream: Vec::new(),
            sps: Arc::new(Sps::parse(&bits.pack(true)).unwrap()),
            is_main,
            is_high,
            has_groups,
            run_lengths,
            ref_frame_num: 0,
            long_term_limit: 0,
            orders: Vec::new(),
            newest_order: 0,
            order_end: 0,
            after_non_reference: false,
            after_restart: false,
            restarted_since_idr: false,
            first_field: None,
            after_field: false,
        };
        assert!(generator.sps.vui.is_some());
        generator.nal(0x67, &bits);
        generator
    }

    /// Appends a NAL unit and has the decoder follow.
    fn nal(&mut self, header: u8, bits: &Bits) {
        let start = self.stream.len();
        bits.nal(header, &mut self.stream);
        self.decoder.decode_nal(&self.stream[start + 4..]).unwrap();
        while self.decoder.next_frame().is_some() {}
    }

    fn chance(&mut self, one_in: u64) -> bool {
        self.random.below(one_in) == 0
    }

    /// A frame, coded as one picture or as two fields.
    fn frame(&mut self, number: u32) {
        let is_interlaced = !self.sps.frame_mbs_only_flag;
        // When only one field of a frame is left as a reference, the marking
        // of a frame cannot remove it any more.
        let frame_num = self.ref_frame_num;
        let is_stuck = |(other, marks): (u32, [Option<i32>; 2])| {
            marks[0].is_some() != marks[1].is_some()
                && (frame_num.wrapping_sub(other)) % (1 << LOG2_MAX_FRAME_NUM) > 6
        };
        let needs_fields = self.decoder.dpb().marks().into_iter().any(is_stuck);
        if is_interlaced && (needs_fields || self.chance(2)) {
            let first = self.random.below(2) as usize;
            self.picture(number, Some(first));
            self.picture(number, Some(1 - first));
        } else {
            self.picture(number, None);
        }
    }

    fn picture(&mut self, number: u32, parity: Option<usize>) {
        let first_field = self.first_field.take();
        let mut bits = Bits::default();
        let mut below = |n: u64| {
            if self.is_main {
                self.random.below(n) as u32
            } else {
                0
            }
        };
        let (cabac, weighted, weighted_b) = (below(4).min(1), below(2), below(3));
        let has_delta = !self.sps.frame_mbs_only_flag && below(2) == 1;
        bits.ue(0).ue(0).u(1, cabac).u(1, has_delta.into());
        if self.has_groups {
            let count = 1 + self.random.below(8) as u32;
            bits.ue(count - 1);
            // OpenH264 has only these two of the seven types.
            let map_type = self.random.below(2) as u32;
            if count > 1 {
                bits.ue(map_type);
            }
            if count > 1 && map_type == 0 {
                for &length in &self.run_lengths[..count as usize] {
                    bits.ue(length - 1);
                }
            }
        } else {
            bits.ue(0);
        }
        bits.ue(0).ue(0);
        bits.u(1, weighted).u(2, weighted_b);
        // OpenH264 overlooks this offset when it deblocks I_PCM macroblocks,
        // which makes no difference below 0. In lossless 4:4:4 streams, few
        // macroblocks are usable with most of the offsets, see `is_usable`.
        let is_444 = self.sps.chroma_format_idc == 3;
        let (lowest, offsets) = match self.sps.qpprime_y_zero_transform_bypass_flag {
            true if is_444 => (-3, 4),
            _ if self.has_groups => (-12, 13),
            _ => (-12, 25),
        };
        bits.se(0).se(0);
        bits.se(self.random.below(offsets) as i32 + lowest);
        bits.u(1, 1).u(1, self.random.below(2) as u32);
        let has_copies = self.has_groups && self.chance(2);
        bits.u(1, has_copies.into());
        if self.is_high && !self.chance(6) {
            let transform_8x8 = self.random.below(4).min(1) as u32;
            bits.u(1, transform_8x8);
            let count_8x8 = if is_444 { 6 } else { 2 };
            scaling_matrix(self.random, &mut bits, count_8x8 * transform_8x8);
            bits.se(self.random.below(offsets) as i32 + lowest);
        }
        // This also makes the decoder finish the previous picture.
        self.nal(0x68, &bits);
        let pps = Pps::parse(&bits.pack(true), |_| self.sps.chroma_format_idc).unwrap();

        let by_order = matches!(self.sps.pic_order_cnt, PicOrderCntType::Lsb { .. });
        let idr =
            first_field.is_none() && (number == 0 || (self.orders.is_empty() && self.chance(12)));
        let mut is_reference = idr
            || (self.after_non_reference && !by_order)
            // FFmpeg outputs the picture with operation 5 too late otherwise.
            || self.after_restart
            || !self.chance(4);
        let mut frame_num = 0;
        if let Some(first) = &first_field {
            frame_num = first.frame_num;
            is_reference = first.is_reference;
        } else if !idr {
            frame_num = self.ref_frame_num + 1;
            // Filling a gap slides the window, see `marking`.
            let marks = self.decoder.dpb().marks();
            let long_term = marks
                .iter()
                .filter(|(_, m)| m.iter().any(|m| *m >= Some(0)));
            let can_slide = long_term.count() < usize::from(self.sps.max_num_ref_frames);
            if self.sps.gaps_in_frame_num_value_allowed_flag && can_slide && self.chance(8) {
                let end = frame_num + self.random.below(4) as u32;
                // FFmpeg goes wrong when a gap follows operation 5 or a
                // picture that is not a reference, and when it contains the
                // wrap to 0 unless picture order counts have type 0.
                // It also slides the window by single fields next to them.
                let safe = !self.after_restart
                    && !self.after_non_reference
                    && !self.after_field
                    && parity.is_none();
                if safe && (by_order || end < 1 << LOG2_MAX_FRAME_NUM) {
                    frame_num = end;
                }
            }
            frame_num %= 1 << LOG2_MAX_FRAME_NUM;
        }
        if first_field.is_some() {
            // It goes with the first one.
        } else if idr {
            self.order_end = 1;
            self.orders = vec![0];
        } else if self.orders.is_empty() {
            // One to three pictures in any order.
            let count = match self.has_groups {
                true => 1,
                false => 1 + self.random.below(3) as u32,
            };
            self.orders = (self.order_end..self.order_end + count).collect();
            for i in (1..self.orders.len()).rev() {
                self.orders
                    .swap(i, self.random.below(i as u64 + 1) as usize);
            }
            self.order_end += count;
        }
        if first_field.is_none() {
            self.newest_order = self.orders.pop().unwrap();
        }
        let order = self.newest_order * 2 + u32::from(first_field.is_some());
        let mut kind = PictureKind {
            parity,
            idr: idr.then_some(number % 2),
            is_reference,
            frame_num,
            order: order % (1 << LOG2_MAX_ORDER),
            delta_bottom: (has_delta && parity.is_none()).then(|| self.random.below(3) as i32 - 1),
            has_copies,
            marking: Bits::default(),
        };

        // The reference pictures there will be when this picture starts.
        let mut dpb = self.decoder.dpb().clone();
        let mut intra = self.header_start(&kind, 0, SliceType::I);
        // Ones are valid for what is left, and it does not matter here.
        intra.0.push_str("1111111111111111");
        let (header, _) = self.parse(&kind, &intra, &pps);
        let order_count = dpb.start_picture(&self.sps, &header, None, None).0;
        let numbers = dpb.numbers(&self.sps, &header);

        let mut restarted = false;
        if idr {
            // For fields see `interlaced_marking`.
            let long_term = match parity {
                None if self.has_groups => 0,
                None => self.random.below(2) as u32,
                Some(_) => 0,
            };
            kind.marking.u(1, 0).u(1, long_term);
            self.long_term_limit = long_term;
        } else if is_reference && !self.sps.frame_mbs_only_flag {
            restarted = self.interlaced_marking(&mut kind, &dpb, &header);
        } else if is_reference {
            restarted = self.marking(&mut kind, numbers.clone());
        }
        if is_reference {
            self.ref_frame_num = if restarted { 0 } else { frame_num };
        } else if (self.ref_frame_num + 1) % (1 << LOG2_MAX_FRAME_NUM) != frame_num {
            // The gap before this picture was filled with references.
            self.ref_frame_num = frame_num.wrapping_sub(1) % (1 << LOG2_MAX_FRAME_NUM);
        }
        if restarted {
            self.order_end = 1;
        }
        self.after_non_reference = !is_reference;
        self.after_field = parity.is_some();
        self.after_restart = restarted;
        self.restarted_since_idr = !idr && (self.restarted_since_idr || restarted);

        // One to three slices, or one or two in each slice group.
        let height_in_mbs = self.sps.frame_height_in_mbs() >> u32::from(parity.is_some());
        let has_pairs = self.sps.mb_adaptive_frame_field_flag && parity.is_none();
        let step = 1 + usize::from(has_pairs);
        let total = (WIDTH_IN_MBS * height_in_mbs) as usize / step;
        let mut slices = Vec::new();
        for group in slice_groups(&self.sps, &pps, &header, total) {
            let total = group.len();
            let mut starts = vec![0, total];
            for _ in 0..self.random.below(if self.has_groups { 2 } else { 3 }) {
                starts.push(self.random.below(total as u64) as usize);
            }
            starts.sort();
            starts.dedup();
            let ranges = starts.windows(2);
            slices.extend(ranges.map(|range| group[range[0]..range[1]].to_vec()));
        }
        if self.has_groups {
            // They can come in any order.
            for i in (1..slices.len()).rev() {
                slices.swap(i, self.random.below(i as u64 + 1) as usize);
            }
        }
        // FFmpeg has no picture order count for frames that fill a gap. When a
        // P slice borders on a B slice, its deblocking overlooks list 1.
        let has_gap = numbers[0].iter().any(|(_, exists)| !exists);
        // It also keeps the old count of a picture with operation 5.
        let has_b = self.is_main && !has_gap && !self.restarted_since_idr && !self.chance(3);
        // For direct prediction, FFmpeg remembers the reference lists of only
        // one slice of each picture.
        let mut lists = None;
        // It offers a frame as a reference for frames when only one of its
        // fields is one.
        let has_half = |(_, marks): &(u32, [Option<i32>; 2])| marks.contains(&None);
        let is_wrong = parity.is_none() && dpb.marks().iter().any(has_half);
        let can_be_inter = !idr && !is_wrong && numbers.iter().any(|n| !n.is_empty());
        let mut inter = can_be_inter && !self.chance(6);
        // Above 8 bits, FFmpeg deblocks I_PCM macroblocks with the lowest
        // quantizer and not with 0. They only occur without deblocking then,
        // and so do some lossless ones, see `is_usable`.
        let is_lossless = self.sps.qpprime_y_zero_transform_bypass_flag;
        let unfiltered = match is_lossless {
            true => self.chance(2),
            false => self.sps.bit_depth_luma > 8 && self.chance(3),
        };
        let mut copies = Vec::new();
        for units in slices {
            if !self.is_main {
                lists = None;
                inter = can_be_inter && !self.chance(6);
            }
            let slice_type = match inter {
                false => SliceType::I,
                true if has_b => SliceType::B,
                true => SliceType::P,
            };
            let mut bits = self.header_start(&kind, units[0] as u32, slice_type);
            let start = bits.clone();
            if inter {
                let lists = lists.get_or_insert_with(|| {
                    self.reference_lists(slice_type, &header, &numbers, &pps)
                });
                bits.0.push_str(&lists.0);
            }
            bits.0.push_str(&kind.marking.0);
            if pps.entropy_coding_mode_flag && inter {
                bits.ue(self.random.below(3) as u32);
            }
            let lowest = 26 + i32::from(qp_offset(self.sps.bit_depth_luma));
            // Only the lowest quantizer is lossless.
            let above_lowest = match is_lossless && !self.chance(4) {
                true => 0,
                false => self.random.below(lowest as u64 + 14) as i32,
            };
            bits.se(above_lowest - lowest);
            // With filtering only inside of slices, FFmpeg takes the sample
            // above and to the left from after the filter in some fields.
            let within_slices = 2 * u32::from(parity.is_none());
            let filter = match unfiltered {
                true => 1,
                // OpenH264 filters each slice before it decodes the next one.
                false if self.has_groups => 1 + self.random.below(2) as u32,
                false if self.sps.bit_depth_luma > 8 || is_lossless => {
                    self.random.below(2) as u32 * within_slices
                }
                false => [0, 1, within_slices][self.random.below(3) as usize],
            };
            bits.ue(filter);
            if filter != 1 {
                bits.se(self.random.below(13) as i32 - 6);
                bits.se(self.random.below(13) as i32 - 6);
            }
            let (header, _) = self.parse(&kind, &bits, &pps);
            let references = dpb.reference_lists(
                &self.sps,
                &header,
                order_count,
                &OtherViews::default(),
                Quality::Full,
            );
            let context = SliceContext::new(&self.sps, &pps, &header, references, order_count);
            let fields = has_pairs.then(|| context.for_fields(order_count));
            let numbers: Vec<_> = units.iter().map(|unit| unit * step).collect();
            self.macroblocks(
                &header,
                &pps,
                &context,
                fields.as_ref(),
                &numbers,
                &mut bits,
            );
            self.nal(kind.nal_header(), &bits);
            if kind.has_copies && self.chance(2) {
                // The code for 15 is 8 bits longer than the one for 0, so
                // samples of I_PCM macroblocks stay aligned.
                let mut copy = start.clone();
                copy.0.pop();
                copy.ue(15).0.push_str(&bits.0[start.0.len()..]);
                copies.push(copy);
            }
        }
        for copy in copies {
            self.nal(kind.nal_header(), &copy);
        }
        if parity.is_some() && first_field.is_none() {
            self.first_field = Some(kind);
        }
    }

    /// The slice header up to the picture order count.
    fn header_start(&self, kind: &PictureKind, first_mb: u32, slice_type: SliceType) -> Bits {
        let mut bits = Bits::default();
        bits.ue(first_mb);
        bits.ue(match slice_type {
            SliceType::P => 0,
            SliceType::B => 1,
            _ => 2,
        });
        bits.ue(0);
        bits.u(LOG2_MAX_FRAME_NUM, kind.frame_num);
        if !self.sps.frame_mbs_only_flag {
            bits.u(1, kind.parity.is_some().into());
            if let Some(parity) = kind.parity {
                bits.u(1, parity as u32);
            }
        }
        if let Some(id) = kind.idr {
            bits.ue(id);
        }
        if matches!(self.sps.pic_order_cnt, PicOrderCntType::Lsb { .. }) {
            bits.u(LOG2_MAX_ORDER, kind.order);
            if let Some(delta) = kind.delta_bottom {
                bits.se(delta);
            }
        }
        if kind.has_copies {
            bits.ue(0);
        }
        bits
    }

    fn parse(&self, kind: &PictureKind, bits: &Bits, pps: &Pps) -> (SliceHeader, usize) {
        let mut escaped = Vec::new();
        bits.nal(kind.nal_header(), &mut escaped);
        let nal = NalUnit::parse(&escaped[4..]).unwrap();
        let (header, reader) = SliceHeader::parse(&nal, &self.sps, pps).unwrap();
        (header, reader.position())
    }

    /// The slice header from `direct_spatial_mv_pred_flag` to
    /// `pred_weight_table()`.
    fn reference_lists(
        &mut self,
        slice_type: SliceType,
        header: &SliceHeader,
        numbers: &[Vec<(i64, bool)>; 2],
        pps: &Pps,
    ) -> Bits {
        let mut bits = Bits::default();
        let is_b = slice_type == SliceType::B;
        if is_b {
            // Temporal direct prediction in FFmpeg mixes up references that
            // have the same `frame_num`, as an old long-term one can.
            let is_spatial = self.random.below(2) == 1 || self.decoder.dpb().shares_frame_num();
            bits.u(1, is_spatial.into());
        }
        let count = numbers[0].len() + numbers[1].len();
        let mut active = Vec::new();
        bits.u(1, 1);
        for _ in 0..if is_b { 2 } else { 1 } {
            active.push(1 + self.random.below(count.min(32) as u64) as u32);
            bits.ue(active.last().unwrap() - 1);
        }
        for &active in &active {
            self.list_modification(&mut bits, active, header, numbers);
        }
        let is_weighted = if is_b {
            pps.weighted_bipred_idc == 1
        } else {
            pps.weighted_pred_flag
        };
        if !is_weighted {
            return bits;
        }
        // The two weights of a block in a B slice must not add up to more
        // than 128, or 127 with denominators of 2^7.
        let end = if is_b { 7 } else { 8 };
        let limit = if is_b { 64 } else { 128 };
        let has_chroma = self.sps.chroma_array_type() != 0;
        bits.ue(self.random.below(end) as u32);
        if has_chroma {
            bits.ue(self.random.below(end) as u32);
        }
        for _ in 0..active.iter().sum() {
            for components in if has_chroma { 1..=2 } else { 1..=1 } {
                let present = self.random.below(2) as u32;
                bits.u(1, present);
                for _ in 0..components * present {
                    bits.se(self.random.below(2 * limit) as i32 - limit as i32);
                    bits.se(self.random.below(256) as i32 - 128);
                }
            }
        }
        bits
    }

    /// `ref_pic_list_modification()` for one list.
    fn list_modification(
        &mut self,
        bits: &mut Bits,
        active: u32,
        header: &SliceHeader,
        numbers: &[Vec<(i64, bool)>; 2],
    ) {
        if self.chance(2) {
            bits.u(1, 0);
            return;
        }
        bits.u(1, 1);
        let (current, max) = picture_number(&self.sps, header);
        let mut predicted = current;
        for _ in 0..1 + self.random.below(active.into()) {
            let long_term = self.random.below(2) as usize;
            let choices: Vec<_> = numbers[long_term].iter().filter(|(_, e)| *e).collect();
            if choices.is_empty() {
                continue;
            }
            let (wanted, _) = *choices[self.random.below(choices.len() as u64) as usize];
            if long_term == 1 {
                bits.ue(2).ue(wanted as u32);
                continue;
            }
            // Up and down lead to the same number, by wrapping around.
            let up = match (wanted - predicted).rem_euclid(max) {
                0 => max,
                n => n,
            };
            if up == max || self.chance(2) {
                bits.ue(1).ue(up as u32 - 1);
            } else {
                bits.ue(0).ue((max - up) as u32 - 1);
            }
            predicted = wanted.rem_euclid(max);
        }
        bits.ue(3);
    }

    /// `dec_ref_pic_marking()` of a non-IDR picture. Returns whether it has
    /// operation 5, after which numbering starts again.
    fn marking(&mut self, kind: &mut PictureKind, numbers: [Vec<(i64, bool)>; 2]) -> bool {
        let capacity = usize::from(self.sps.max_num_ref_frames);
        // The sliding window needs a short-term picture to drop.
        let only_long_term = numbers[1].len() >= capacity;
        // A short-term picture must be gone before `frame_num` comes round.
        let frame_num = i64::from(kind.frame_num);
        let is_old = |number: i64| frame_num - number > 8;
        let has_old = numbers[0].iter().any(|(number, _)| is_old(*number));
        // OpenH264 loses pictures with most other operations.
        if !only_long_term && !has_old && (self.has_groups || self.chance(2)) {
            kind.marking.u(1, 0);
            return false;
        }
        kind.marking.u(1, 1);
        let [mut short, mut long] = numbers;
        let bits = &mut kind.marking;
        // Pictures shown later must not come before one with operation 5.
        let is_last = self.orders.is_empty() && self.newest_order + 1 == self.order_end;
        let restart = is_last && self.random.below(8) == 0;
        if restart {
            bits.ue(5);
            short.clear();
            long.clear();
            self.long_term_limit = 0;
        }
        if self.random.below(2) == 0 {
            self.long_term_limit = self.random.below(capacity as u64 + 1) as u32;
            bits.ue(4).ue(self.long_term_limit);
            long.retain(|(index, _)| *index < i64::from(self.long_term_limit));
        }
        let difference = |number: i64| (frame_num - number) as u32 - 1;
        // Long-term indices are used without holes, because FFmpeg takes
        // pictures with higher ones for the same when it deblocks.
        short.retain(|(number, _)| {
            if is_old(*number) {
                bits.ue(1).ue(difference(*number));
            }
            !is_old(*number)
        });
        if !short.is_empty() && self.long_term_limit > 0 && self.random.below(2) == 0 {
            let (number, exists) = short[self.random.below(short.len() as u64) as usize];
            if exists {
                let end = self.long_term_limit.min(long.len() as u32 + 1);
                let index = self.random.below(end.into()) as i64;
                bits.ue(3).ue(difference(number)).ue(index as u32);
                short.retain(|(n, _)| *n != number);
                long.retain(|(i, _)| *i != index);
                long.push((index, true));
            }
        }
        long.sort();
        let mut extra = self.random.below(4) == 0;
        while short.len() + long.len() >= capacity || extra {
            extra = false;
            let all = short.len() + long.len();
            if all == 0 {
                break;
            }
            let i = self.random.below(all as u64) as usize;
            if i < short.len() {
                bits.ue(1).ue(difference(short.remove(i).0));
            } else {
                bits.ue(2).ue(long.pop().unwrap().0 as u32);
            }
        }
        if self.long_term_limit > 0 && self.random.below(3) == 0 {
            let end = self.long_term_limit.min(long.len() as u32 + 1);
            bits.ue(6).ue(self.random.below(end.into()) as u32);
        }
        bits.ue(0);
        restart
    }

    /// The same for interlaced video, where fields are marked one by one. `dpb`
    /// is the state at the start of the picture.
    fn interlaced_marking(
        &mut self,
        kind: &mut PictureKind,
        dpb: &Dpb,
        header: &SliceHeader,
    ) -> bool {
        let capacity = usize::from(self.sps.max_num_ref_frames);
        let is_second = dpb.is_open();
        let split = |dpb: &Dpb| {
            let mut marks = dpb.marks();
            let first = is_second.then(|| marks.pop().unwrap().1[1 - kind.parity.unwrap()]);
            (first, marks)
        };
        let (first, before) = split(dpb);
        // The long-term index of the first field.
        let index = first.flatten().filter(|&index| index >= 0);
        // Short-term pictures must be gone before `frame_num` comes round.
        let is_old = |(other, marks): &(u32, [Option<i32>; 2])| {
            marks.contains(&Some(-1))
                && header.frame_num.wrapping_sub(*other) % (1 << LOG2_MAX_FRAME_NUM) > 8
        };
        let has_short = before.iter().any(|(_, marks)| marks.contains(&Some(-1)));
        let can_slide = match first {
            Some(_) => index.is_none(),
            None => before.len() < capacity || has_short,
        } && !before.iter().any(is_old);
        if can_slide && self.chance(2) {
            kind.marking.u(1, 0);
            return false;
        }
        // Pictures shown later must not come before one with operation 5.
        let is_last = self.orders.is_empty() && self.newest_order + 1 == self.order_end;
        if kind.parity.is_none() && is_last && self.chance(8) {
            self.long_term_limit = 0;
            kind.marking.u(1, 1).ue(5).ue(0);
            return true;
        }
        let (current, _) = picture_number(&self.sps, header);
        for attempt in 0..200 {
            let mut dpb = dpb.clone();
            let mut limit = self.long_term_limit;
            let mut operations = Vec::new();
            let mut apply = |dpb: &mut Dpb, operation: MarkingOperation| {
                dpb.apply(&self.sps, header, operation);
                operations.push(operation);
            };
            let unmark = |number: i64| MarkingOperation::UnmarkShortTerm {
                difference_of_pic_nums: (current - number) as u32,
            };
            // Of a frame, the first field is not to be touched by the second.
            let others = |dpb: &Dpb| {
                let mut numbers = dpb.numbers(&self.sps, header);
                numbers[0].retain(|(number, _)| (number ^ current) > 1 || !is_second);
                numbers
            };
            for _ in 0..self.random.below(4 + attempt / 20) {
                let [short, long] = others(&dpb);
                let mut pick = |from: &[(i64, bool)]| match from {
                    [] => None,
                    _ => Some(from[self.random.below(from.len() as u64) as usize]),
                };
                let (short_pick, long_pick) = (pick(&short), pick(&long));
                match (self.random.below(4), short_pick, long_pick) {
                    (0, Some((number, _)), _) => apply(&mut dpb, unmark(number)),
                    (1, _, Some((number, _))) => {
                        let long_term_pic_num = number as u32;
                        apply(
                            &mut dpb,
                            MarkingOperation::UnmarkLongTerm { long_term_pic_num },
                        );
                    }
                    (2, Some((number, true)), _) if limit > 0 => {
                        let long_term_frame_idx = self.random.below(limit.into()) as u32;
                        // Both fields, if they are still there.
                        let numbers = match kind.parity {
                            None => vec![number],
                            Some(_) => vec![number, number ^ 1],
                        };
                        for number in numbers {
                            if short.contains(&(number, true)) {
                                apply(
                                    &mut dpb,
                                    MarkingOperation::ShortTermToLongTerm {
                                        difference_of_pic_nums: (current - number) as u32,
                                        long_term_frame_idx,
                                    },
                                );
                            }
                        }
                    }
                    (3, ..) => {
                        limit = self.random.below(capacity as u64 + 1) as u32;
                        let max = limit.checked_sub(1);
                        apply(&mut dpb, MarkingOperation::SetMaxLongTermIndex(max));
                    }
                    _ => {}
                }
            }
            let wanted = match (first, index) {
                (Some(_), index) => index.map(|index| index as u32),
                // FFmpeg loses the first field when both are marked this way.
                (None, _) if limit > 0 && kind.parity.is_none() && self.random.below(3) == 0 => {
                    Some(self.random.below(limit.into()) as u32)
                }
                _ => None,
            };
            if let Some(long_term_frame_idx) = wanted {
                apply(
                    &mut dpb,
                    MarkingOperation::CurrentToLongTerm {
                        long_term_frame_idx,
                    },
                );
            }
            // See if all of that is allowed.
            let (first_now, after) = split(&dpb);
            let is_long = |mark: &Option<i32>| *mark >= Some(0);
            let is_mixed =
                |marks: &[Option<i32>; 2]| marks.contains(&Some(-1)) && marks.iter().any(is_long);
            // Long-term indices are used without holes, because FFmpeg takes
            // pictures with higher ones for the same when it deblocks.
            let mut indices: Vec<_> = after
                .iter()
                .filter_map(|(_, marks)| marks.iter().copied().max()?)
                .filter(|&index| index >= 0)
                .chain(wanted.map(|index| index as i32))
                .collect();
            indices.sort();
            let has_holes = indices.iter().enumerate().any(|(i, &at)| i as i32 != at);
            if first_now != first
                || after.len() >= capacity
                || after.iter().any(is_old)
                || after.iter().any(|(_, marks)| is_mixed(marks))
                || has_holes
            {
                continue;
            }
            self.long_term_limit = limit;
            let bits = &mut kind.marking;
            bits.u(1, 1);
            for operation in operations {
                write_operation(bits, operation);
            }
            bits.ue(0);
            return false;
        }
        panic!("no valid marking found");
    }

    /// Appends random macroblocks to a slice header. `fields` is the context of
    /// field macroblocks if there are pairs. `numbers` are those of the
    /// macroblocks, or of the first one of each pair, in decoding order.
    fn macroblocks(
        &mut self,
        header: &SliceHeader,
        pps: &Pps,
        context: &SliceContext,
        fields: Option<&[SliceContext; 2]>,
        numbers: &[usize],
        slice: &mut Bits,
    ) {
        let order_count = Dpb::default().start_picture(&self.sps, header, None, None);
        let mut picture = Picture::new(self.sps.clone(), header.clone(), order_count, false);
        let number = picture.add_slice(header, pps);
        let qp = header.slice_qp;
        if pps.entropy_coding_mode_flag {
            let contexts = slice_contexts(header);
            let mut cabac = Cabac::new(BitReader::new(&[0; 2]), contexts).unwrap();
            cabac.script = Some(Script {
                random: Random(1 + self.random.next()),
                ones_in_16: 0,
                bins: Vec::new(),
            });
            let entropy = Entropy::Cabac(cabac);
            let mut decoder = SliceDecoder::new(&mut picture, number, context, entropy, qp);
            decoder.field_contexts = fields;
            if fields.is_some() {
                self.cabac_pairs(&mut decoder, context, numbers);
            } else {
                self.cabac_macroblocks(&mut decoder, numbers);
            }
            Encoder::encode(slice, contexts, &script(&mut decoder).bins);
        } else if fields.is_some() {
            self.cavlc_pairs(&mut picture, number, context, fields, numbers, qp, slice);
        } else {
            self.cavlc_macroblocks(&mut picture, number, context, numbers, qp, slice);
        }
    }

    fn cabac_macroblocks(&mut self, decoder: &mut SliceDecoder, numbers: &[usize]) {
        let context = decoder.context;
        for (i, &address) in numbers.iter().enumerate() {
            let before = (decoder.qp, decoder.previous_qp_changed);
            let start = script(decoder).bins.len();
            loop {
                script(decoder).ones_in_16 = 5 + self.random.below(8);
                let result = decoder.decode_at(address, SliceDecoder::cabac_macroblock);
                if is_usable(decoder.picture, context, &[address], result.is_ok()) {
                    break;
                }
                (decoder.qp, decoder.previous_qp_changed) = before;
                script(decoder).bins.truncate(start);
            }
            let is_last = i + 1 == numbers.len();
            script(decoder).bins.push(Bin::Terminate(is_last));
        }
    }

    /// The same for pairs of field or frame macroblocks.
    fn cabac_pairs(
        &mut self,
        decoder: &mut SliceDecoder,
        context: &SliceContext,
        numbers: &[usize],
    ) {
        for (i, &first) in numbers.iter().enumerate() {
            let addresses = [0, 1].map(|i| decoder.picture.address(first + i));
            let before = (decoder.qp, decoder.previous_qp_changed);
            let start = script(decoder).bins.len();
            loop {
                script(decoder).ones_in_16 = 5 + self.random.below(8);
                let result = decoder.next_pair(first);
                if is_usable(decoder.picture, context, &addresses, result.is_ok()) {
                    break;
                }
                (decoder.qp, decoder.previous_qp_changed) = before;
                script(decoder).bins.truncate(start);
            }
            let is_last = i + 1 == numbers.len();
            script(decoder).bins.push(Bin::Terminate(is_last));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cavlc_pairs(
        &mut self,
        picture: &mut Picture,
        number: u32,
        context: &SliceContext,
        fields: Option<&[SliceContext; 2]>,
        numbers: &[usize],
        mut qp: i8,
        slice: &mut Bits,
    ) {
        let mut skip_run = None;
        for &first in numbers {
            let addresses = [0, 1].map(|i| picture.address(first + i));
            let start = slice.0.len();
            loop {
                self.random_bits(slice, 24_000);
                let data = slice.pack(true);
                let mut reader = BitReader::new(&data);
                reader.skip(start as u32).unwrap();
                let entropy = Entropy::Cavlc(reader);
                let mut decoder = SliceDecoder::new(picture, number, context, entropy, qp);
                decoder.field_contexts = fields;
                decoder.skip_run = skip_run;
                let result = decoder.next_pair(first);
                let Entropy::Cavlc(reader) = &decoder.entropy else {
                    unreachable!()
                };
                let (end, new_qp, new_run) = (reader.position(), decoder.qp, decoder.skip_run);
                slice.0.truncate(start);
                // A run that goes on could lead to a pair that is not usable.
                let is_ok = result.is_ok() && new_run.unwrap_or(0) == 0;
                if is_usable(picture, context, &addresses, is_ok) {
                    append_bits(slice, &data, start..end);
                    (qp, skip_run) = (new_qp, new_run);
                    break;
                }
            }
        }
    }

    fn random_bits(&mut self, bits: &mut Bits, count: usize) {
        // The more zeros, the longer the codes.
        let zeros_in_16 = 7 + self.random.below(7);
        for _ in 0..count {
            let bit = self.random.below(16) >= zeros_in_16;
            bits.0.push(if bit { '1' } else { '0' });
        }
    }

    fn cavlc_macroblocks(
        &mut self,
        picture: &mut Picture,
        number: u32,
        context: &SliceContext,
        numbers: &[usize],
        mut qp: i8,
        slice: &mut Bits,
    ) {
        let mut numbers = numbers.iter().copied().peekable();
        while numbers.peek().is_some() {
            if context.slice_type != SliceType::I {
                let mut run = 0;
                while let Some(&address) = numbers.peek() {
                    if !self.chance(3) {
                        break;
                    }
                    let entropy = Entropy::Cavlc(BitReader::new(&[]));
                    let result = SliceDecoder::new(picture, number, context, entropy, qp)
                        .decode_at(address, SliceDecoder::skipped_macroblock);
                    if !is_usable(picture, context, &[address], result.is_ok()) {
                        break;
                    }
                    numbers.next();
                    run += 1;
                }
                slice.ue(run);
            }
            let Some(address) = numbers.next() else {
                break;
            };
            let start = slice.0.len();
            loop {
                self.random_bits(slice, 12_000);
                let data = slice.pack(true);
                let mut reader = BitReader::new(&data);
                reader.skip(start as u32).unwrap();
                let entropy = Entropy::Cavlc(reader);
                let mut decoder = SliceDecoder::new(picture, number, context, entropy, qp);
                let result = decoder.decode_at(address, SliceDecoder::macroblock);
                let Entropy::Cavlc(reader) = &decoder.entropy else {
                    unreachable!()
                };
                let (end, new_qp) = (reader.position(), decoder.qp);
                slice.0.truncate(start);
                if is_usable(picture, context, &[address], result.is_ok()) {
                    append_bits(slice, &data, start..end);
                    qp = new_qp;
                    break;
                }
            }
        }
    }
}

/// The macroblocks of each slice group, or the pairs if there are any.
fn slice_groups(sps: &Sps, pps: &Pps, header: &SliceHeader, total: usize) -> Vec<Vec<usize>> {
    let Some(groups) = &pps.slice_groups else {
        return vec![(0..total).collect()];
    };
    let map = GroupMap::new(sps, groups, header).unwrap();
    let mut is_taken = vec![false; total];
    let mut groups = Vec::new();
    while let Some(first) = is_taken.iter().position(|is_taken| !is_taken) {
        let next = |number: &usize| Some(map.next(*number)).filter(|next| *next < total);
        let group: Vec<_> = std::iter::successors(Some(first), next).collect();
        for &number in &group {
            is_taken[number] = true;
        }
        groups.push(group);
    }
    groups
}

fn script<'a>(decoder: &'a mut SliceDecoder) -> &'a mut Script {
    match &mut decoder.entropy {
        Entropy::Cabac(cabac) => cabac.script.as_mut().unwrap(),
        Entropy::Cavlc(_) => unreachable!(),
    }
}

fn append_bits(bits: &mut Bits, data: &[u8], range: Range<usize>) {
    for i in range {
        let bit = data[i / 8] >> (7 - i % 8) & 1;
        bits.0.push(char::from(b'0' + bit));
    }
}

fn write_operation(bits: &mut Bits, operation: MarkingOperation) {
    match operation {
        MarkingOperation::UnmarkShortTerm {
            difference_of_pic_nums,
        } => bits.ue(1).ue(difference_of_pic_nums - 1),
        MarkingOperation::UnmarkLongTerm { long_term_pic_num } => bits.ue(2).ue(long_term_pic_num),
        MarkingOperation::ShortTermToLongTerm {
            difference_of_pic_nums,
            long_term_frame_idx,
        } => bits
            .ue(3)
            .ue(difference_of_pic_nums - 1)
            .ue(long_term_frame_idx),
        MarkingOperation::SetMaxLongTermIndex(max) => bits.ue(4).ue(max.map_or(0, |max| max + 1)),
        MarkingOperation::UnmarkAll => bits.ue(5),
        MarkingOperation::CurrentToLongTerm {
            long_term_frame_idx,
        } => bits.ue(6).ue(long_term_frame_idx),
    };
}

/// Whether some new macroblocks can stay in the stream. Takes them out of the
/// picture if not.
fn is_usable(
    picture: &mut Picture,
    context: &SliceContext,
    addresses: &[usize],
    is_ok: bool,
) -> bool {
    let any = |test: &dyn Fn(&Macroblock) -> bool| {
        let mut all = addresses.iter().map(|&at| &picture.macroblocks[at]);
        all.any(test)
    };
    let is_far = |mb: &Macroblock| {
        let mut vectors = mb.vectors.iter().flatten();
        vectors.any(|v| v.x.abs() >= 8000 || v.y.abs() >= 1023)
    };
    let in_range = !any(&is_far);
    let is_pcm = any(&|mb| mb.kind == Kind::Pcm);
    let is_direct = any(&|mb| mb.direct_blocks != 0);
    let damaged = std::mem::take(&mut picture.damage).is_some();
    let format = picture.format;
    // The levels of both components count, so the lower depth decides.
    let limit = 1 << (7 + format.luma_depth.min(format.chroma_depth));
    let is_filtered = |slice: &SliceInfo| slice.disable_deblocking_filter_idc != 1;
    let deblocks = picture.slices.last().is_some_and(is_filtered);
    let is_pcm_wrong = is_pcm && deblocks && format.luma_depth > 8;
    // When direct prediction in a second field starts from the first field of
    // the same frame, FFmpeg looks at macroblocks that are not there yet.
    let starts_from_first_field = match context.references[1].first() {
        Some(Some(r)) => r.parity.is_some() && r.poc.abs_diff(context.poc) <= 1,
        _ => false,
    };
    let is_direct_wrong = starts_from_first_field && is_direct;
    // When only one half on the left can be used, FFmpeg takes vertical chroma
    // prediction for DC prediction. In 4:2:2 it also gets the DC wrong.
    let is_chroma_wrong = |&address: &usize| {
        let mb = &picture.macroblocks[address];
        let Some(slice) = mb.slice.filter(|_| mb.is_intra() && mb.kind != Kind::Pcm) else {
            return false;
        };
        let usable = usable_around(picture, context, address, slice);
        let is_422 = format.chroma == ChromaFormat::Yuv422;
        usable.left[0] != usable.left[1]
            && (mb.intra_chroma_mode == 2 || (mb.intra_chroma_mode == 0 && is_422))
    };
    let is_chroma_wrong = addresses.iter().any(is_chroma_wrong);
    // For the sample above and to the left of an 8x8 block, FFmpeg looks at the
    // wrong one of two macroblocks on the left.
    let is_corner_wrong = |&address: &usize| {
        let mb = &picture.macroblocks[address];
        let Some(slice) = mb.slice.filter(|_| mb.kind == Kind::Intra8x8) else {
            return false;
        };
        let usable = usable_around(picture, context, address, slice);
        usable.left_middle != usable.left[1]
    };
    let is_corner_wrong = addresses.iter().any(is_corner_wrong);
    // When any macroblock can be lossless, FFmpeg takes the chroma quantizer
    // for the one that tells whether chroma is. In 4:4:4 it takes the right one,
    // but scales the levels as if it did not.
    let is_lossless_wrong = any(&|mb| {
        let lowest = |depth| -qp_offset(depth);
        let is_lowest = |&offset: &i8| {
            let depth = format.chroma_depth;
            chroma_qp(mb.qp, offset, depth) == lowest(depth)
        };
        let is_lossless = mb.qp == lowest(format.luma_depth);
        let has_chroma_levels = match context.is_444 {
            true => mb.coded_block_pattern != 0 || mb.kind == Kind::Intra16x16,
            false => mb.coded_block_pattern >> 4 != 0,
        };
        let mut offsets = context.chroma_qp_index_offset.iter();
        context.allows_lossless
            && has_chroma_levels
            && offsets.any(|offset| is_lowest(offset) != is_lossless)
    });
    // For vertical prediction of whole lossless macroblocks, it takes the samples
    // above from after the filter. What Intra_16x16 predicts from is not known
    // here.
    let is_vertical_wrong = any(&|mb| {
        context.allows_lossless
            && deblocks
            && mb.qp == -qp_offset(format.luma_depth)
            && (mb.kind == Kind::Intra16x16 || mb.intra_chroma_mode == 2)
    });
    // A slice seldom gets back to the lowest quantizer once it has left it. To
    // have more lossless macroblocks, half of the slices only leave it with a
    // large step, which is rare. They need a way out when all around is black or
    // white and differences do not fit.
    let header = &picture.first_header;
    let is_mostly_lossless = context.allows_lossless
        && header.slice_qp == -qp_offset(format.luma_depth)
        && header.first_mb_in_slice % 2 == 0;
    let is_small_step = is_mostly_lossless
        && any(&|mb| {
            let step = mb.qp - header.slice_qp;
            mb.kind != Kind::Pcm && step != 0 && !(4..=20).contains(&step)
        });
    let is_long = LONGEST_PREFIX.take() > 15 && picture.sps.profile_idc < 100;
    let is_usable = LARGEST_MAGNITUDE.take() < limit
        && !is_long
        && is_ok
        && in_range
        && !damaged
        && !is_pcm_wrong
        && !is_direct_wrong
        && !is_chroma_wrong
        && !is_corner_wrong
        && !is_lossless_wrong
        && !is_vertical_wrong
        && !is_small_step;
    if !is_usable {
        for &address in addresses {
            picture.blank(address);
            picture.macroblocks[address] = Macroblock::new(None);
        }
    }
    is_usable
}

/// What intra prediction of a decoded macroblock could use.
fn usable_around(picture: &Picture, context: &SliceContext, address: usize, slice: u32) -> Usable {
    let is_field = picture.macroblocks[address].is_field;
    let neighbours = Neighbours::new(picture, slice, address, is_field);
    Usable::new(&neighbours, |other| {
        !context.constrained_intra_pred || picture.macroblocks[other].is_intra()
    })
}

impl PictureKind {
    fn nal_header(&self) -> u8 {
        match (self.idr, self.is_reference) {
            (Some(_), _) => 0x65,
            (None, true) => 0x61,
            (None, false) => 0x01,
        }
    }
}

fn random_stream(random: &mut Random, pictures: u32, has_groups: bool) -> Vec<u8> {
    let mut generator = Generator::new(random, has_groups);
    for number in 0..pictures {
        generator.frame(number);
    }
    generator.stream
}

/// Set `R264_KEEP` to a directory to keep the streams.
#[test]
#[ignore = "needs ffmpeg"]
fn matches_ffmpeg() {
    in_directory("random", |dir| {
        std::thread::scope(|scope| {
            for seed in 1..=40 {
                let path = dir.join(format!("random{seed}.h264"));
                scope.spawn(move || compare(seed, &path));
            }
        });
    });
}

/// Runs a test with the directory `R264_KEEP`, or else with one that is deleted
/// at the end.
fn in_directory(name: &str, test: impl FnOnce(&Path)) {
    let keep = std::env::var_os("R264_KEEP");
    let dir = match &keep {
        Some(dir) => dir.into(),
        None => std::env::temp_dir().join(format!("r264-{name}-{}", std::process::id())),
    };
    std::fs::create_dir_all(&dir).unwrap();
    test(&dir);
    if keep.is_none() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

/// Slice groups, which FFmpeg does not have. Set `R264_OPENH264` to the
/// program `h264dec` of OpenH264, and `R264_KEEP` to keep the streams.
#[test]
#[ignore = "needs OpenH264"]
fn slice_groups_match_openh264() {
    let program = std::env::var_os("R264_OPENH264").expect("R264_OPENH264 should be set");
    in_directory("groups", |dir| {
        std::thread::scope(|scope| {
            for seed in 1..=40 {
                let program = &program;
                scope.spawn(move || compare_groups(seed, dir, program));
            }
        });
    });
}

fn compare_groups(seed: u64, dir: &Path, program: &OsStr) {
    let stream = random_stream(&mut Random(seed), PICTURES, true);
    let path = dir.join(format!("groups{seed}.264"));
    std::fs::write(&path, &stream).unwrap();
    // OpenH264 has no use for redundant slices, and loses pictures after them.
    let input = dir.join(format!("groups{seed}-primary.264"));
    std::fs::write(&input, without_copies(&stream)).unwrap();
    let output = input.with_extension("yuv");
    let mut command = Command::new(program);
    let result = command.arg(&input).arg(&output).output();
    assert!(result.unwrap().status.success(), "seed {seed}");

    let mut decoder = Decoder::new();
    for unit in nal::annex_b_units(&stream) {
        decoder.decode_nal(unit).unwrap();
    }
    decoder.flush();
    let expected = std::fs::read(&output).unwrap();
    let mut expected = expected.chunks((WIDTH_IN_MBS * HEIGHT_IN_MBS * 384) as usize);
    for number in 0..PICTURES {
        let frame = decoder.next_frame().unwrap();
        assert!(!frame.is_damaged());
        let is_same = expected.next() == Some(&frame.to_i420());
        assert!(is_same, "seed {seed}: picture {number} differs");
    }
    assert!(decoder.next_frame().is_none() && expected.next().is_none());
}

/// Leaves out the redundant slices of a stream.
fn without_copies(stream: &[u8]) -> Vec<u8> {
    let (mut sps, mut pps) = (None, None);
    let mut result = Vec::new();
    for unit in nal::annex_b_units(stream) {
        let nal = NalUnit::parse(unit).unwrap();
        match nal.kind {
            NalType::Sps => sps = Some(Sps::parse(&nal.rbsp).unwrap()),
            NalType::Pps => pps = Some(Pps::parse(&nal.rbsp, |_| 1).unwrap()),
            _ => {
                let (sps, pps) = (sps.as_ref().unwrap(), pps.as_ref().unwrap());
                let (header, _) = SliceHeader::parse(&nal, sps, pps).unwrap();
                if header.redundant_pic_cnt > 0 {
                    continue;
                }
            }
        }
        result.extend([0, 0, 0, 1]);
        result.extend(unit);
    }
    result
}

fn compare(seed: u64, path: &Path) {
    let stream = random_stream(&mut Random(seed), PICTURES, false);
    std::fs::write(path, &stream).unwrap();
    let output = Command::new("ffmpeg")
        // Its assembly code rounds large scaling factors differently.
        .args([
            "-v",
            "repeat+error",
            "-cpuflags",
            "0",
            "-threads",
            "1",
            "-i",
        ])
        .arg(path)
        .args(["-fps_mode", "passthrough", "-f", "rawvideo", "-"])
        .output()
        .expect("ffmpeg should be installed");
    // The sliding window complains when a frame has only one field left.
    let mut messages: Vec<_> = std::str::from_utf8(&output.stderr)
        .unwrap()
        .lines()
        .collect();
    messages.retain(|line| !line.ends_with("mmco: unref short failure"));
    assert!(messages.is_empty(), "seed {seed}: {messages:?}");

    let mut decoder = Decoder::new();
    for unit in nal::annex_b_units(&stream) {
        decoder.decode_nal(unit).unwrap();
    }
    decoder.flush();
    // Without chroma, FFmpeg leaves some values in the chroma planes.
    let sps = decoder.sps[0].as_ref().unwrap();
    let (mb_size, compared) = match sps.chroma_format_idc {
        0 => (384, 256),
        1 => (384, 384),
        2 => (512, 512),
        _ => (768, 768),
    };
    let mb_count = (WIDTH_IN_MBS * sps.frame_height_in_mbs()) as usize;
    let is_eight_bit = sps.bit_depth_luma == 8;
    let sample_size = if is_eight_bit { 1 } else { 2 };
    let mut expected = output.stdout.chunks(mb_count * mb_size * sample_size);
    for number in 0..PICTURES {
        let frame = decoder.next_frame().unwrap();
        assert!(!frame.is_damaged());
        let expected = expected.next().unwrap();
        let expected: Vec<_> = expected
            .chunks(sample_size)
            .map(|bytes| match *bytes {
                [low, high] => u16::from_le_bytes([low, high]),
                _ => bytes[0].into(),
            })
            .collect();
        let samples: Vec<u16> = (0..3)
            .flat_map(|plane| match frame.rows(plane) {
                Some(rows) => rows.flatten().map(|&s| s.into()).collect(),
                None => frame
                    .rows_16(plane)
                    .unwrap()
                    .flatten()
                    .copied()
                    .collect::<Vec<_>>(),
            })
            .collect();
        if let Some(at) = samples
            .iter()
            .zip(&expected)
            .take(mb_count * compared)
            .position(|(a, b)| a != b)
        {
            panic!("seed {seed}: picture {number} differs at sample {at}");
        }
    }
    assert!(decoder.next_frame().is_none() && expected.next().is_none());
}

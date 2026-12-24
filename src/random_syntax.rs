//! Test streams made of random syntax elements.
//!
//! An encoder picks sensible macroblocks and so leaves much of the syntax
//! unused. Here every macroblock is random bits that happen to be valid,
//! which reaches the rarest codes, I_PCM and every prediction mode.

use std::fmt::Write as _;
use std::ops::Range;
use std::path::Path;
use std::process::Command;
use std::sync::Arc;

use crate::cabac::{Cabac, Contexts, next_context, range_lps};
use crate::dpb::Dpb;
use crate::macroblock::{SliceDecoder, slice_contexts};
use crate::nal::{self, NalUnit};
use crate::picture::{Kind, Macroblock, Picture, SliceInfo};
use crate::pps::Pps;
use crate::sample::qp_offset;
use crate::slice::{SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::sps::{PicOrderCntType, Sps};
use crate::syntax::Entropy;
use crate::transform::LARGEST_MAGNITUDE;
use crate::{BitReader, Decoder};

const WIDTH_IN_MBS: u32 = 6;
const HEIGHT_IN_MBS: u32 = 5;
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
#[derive(Default)]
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
}

/// How a picture is to be coded.
struct PictureKind {
    idr: Option<u32>,
    is_reference: bool,
    frame_num: u32,
    order: u32,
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
    fn new(random: &'a mut Random) -> Self {
        let (is_main, is_high) = match random.below(6) {
            0 | 1 => (false, false),
            2 => (true, false),
            _ => (true, true),
        };
        // FFmpeg wants the same for luma and chroma.
        let bit_depth = match random.below(4) {
            n @ (1 | 2) if is_high => 8 + n as u32,
            _ => 8,
        };
        let profile = match (is_main, is_high) {
            (_, true) if bit_depth > 8 => 110,
            (_, true) => 100,
            (true, _) => 77,
            _ => 66,
        };
        // Level 3.
        let mut bits = Bits::default();
        bits.u(8, profile).u(8, 0).u(8, 30).ue(0);
        if is_high {
            let chroma_format = random.below(5).min(1) as u32;
            bits.ue(chroma_format);
            bits.ue(bit_depth - 8).ue(bit_depth - 8).u(1, 0);
            scaling_matrix(random, &mut bits, 2);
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
        bits.u(1, random.below(2) as u32); // gaps allowed
        bits.ue(WIDTH_IN_MBS - 1).ue(HEIGHT_IN_MBS - 1).u(1, 1);
        // direct_8x8_inference_flag
        bits.u(1, random.below(2) as u32).u(1, 0);
        // VUI with nothing but the bitstream restriction.
        bits.u(1, 1).u(8, 0).u(1, 1).u(1, 1);
        bits.ue(0).ue(0).ue(16).ue(16);
        bits.ue(if order_type == 0 { 2 } else { 0 }).ue(8);

        let mut generator = Generator {
            random,
            decoder: Decoder::new(),
            stream: Vec::new(),
            sps: Arc::new(Sps::parse(&bits.pack(true)).unwrap()),
            is_main,
            is_high,
            ref_frame_num: 0,
            long_term_limit: 0,
            orders: Vec::new(),
            newest_order: 0,
            order_end: 0,
            after_non_reference: false,
            after_restart: false,
            restarted_since_idr: false,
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

    fn picture(&mut self, number: u32) {
        let mut bits = Bits::default();
        let mut below = |n: u64| {
            if self.is_main {
                self.random.below(n) as u32
            } else {
                0
            }
        };
        let (cabac, weighted, weighted_b) = (below(4).min(1), below(2), below(3));
        bits.ue(0).ue(0).u(1, cabac).u(1, 0).ue(0).ue(0).ue(0);
        bits.u(1, weighted).u(2, weighted_b);
        bits.se(0).se(0).se(self.random.below(25) as i32 - 12);
        bits.u(1, 1).u(1, self.random.below(2) as u32).u(1, 0);
        if self.is_high && !self.chance(6) {
            let transform_8x8 = self.random.below(4).min(1) as u32;
            bits.u(1, transform_8x8);
            scaling_matrix(self.random, &mut bits, 2 * transform_8x8);
            bits.se(self.random.below(25) as i32 - 12);
        }
        // This also makes the decoder finish the previous picture.
        self.nal(0x68, &bits);
        let pps = Pps::parse(&bits.pack(true), |_| self.sps.chroma_format_idc).unwrap();

        let by_order = matches!(self.sps.pic_order_cnt, PicOrderCntType::Lsb { .. });
        let idr = number == 0 || (self.orders.is_empty() && self.chance(12));
        let is_reference = idr
            || (self.after_non_reference && !by_order)
            // FFmpeg outputs the picture with operation 5 too late otherwise.
            || self.after_restart
            || !self.chance(4);
        let mut frame_num = 0;
        if !idr {
            frame_num = self.ref_frame_num + 1;
            // Filling a gap slides the window, see `marking`.
            let [_, long_term] = self.decoder.dpb.numbers(&self.sps, 0);
            let can_slide = long_term.len() < usize::from(self.sps.max_num_ref_frames);
            if self.sps.gaps_in_frame_num_value_allowed_flag && can_slide && self.chance(8) {
                let end = frame_num + self.random.below(4) as u32;
                // FFmpeg goes wrong when a gap follows operation 5 or a
                // picture that is not a reference, and when it contains the
                // wrap to 0 unless picture order counts have type 0.
                let safe = !self.after_restart && !self.after_non_reference;
                if safe && (by_order || end < 1 << LOG2_MAX_FRAME_NUM) {
                    frame_num = end;
                }
            }
            frame_num %= 1 << LOG2_MAX_FRAME_NUM;
        }
        if idr {
            self.order_end = 1;
            self.orders = vec![0];
        } else if self.orders.is_empty() {
            // One to three pictures in any order.
            let count = 1 + self.random.below(3) as u32;
            self.orders = (self.order_end..self.order_end + count).collect();
            for i in (1..self.orders.len()).rev() {
                self.orders
                    .swap(i, self.random.below(i as u64 + 1) as usize);
            }
            self.order_end += count;
        }
        self.newest_order = self.orders.pop().unwrap();
        let mut kind = PictureKind {
            idr: idr.then_some(number % 2),
            is_reference,
            frame_num,
            order: self.newest_order * 2 % (1 << LOG2_MAX_ORDER),
            marking: Bits::default(),
        };

        // The reference pictures there will be when this picture starts.
        let mut dpb = self.decoder.dpb.clone();
        let mut intra = self.header_start(&kind, 0, SliceType::I);
        // Ones are valid for what is left, and it does not matter here.
        intra.0.push_str("1111111111111111");
        let (header, _) = self.parse(&kind, &intra, &pps);
        let order_count = dpb.start_picture(&self.sps, &header);
        let numbers = dpb.numbers(&self.sps, frame_num);

        let mut restarted = false;
        if idr {
            let long_term = self.random.below(2) as u32;
            kind.marking.u(1, 0).u(1, long_term);
            self.long_term_limit = long_term;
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
        self.after_restart = restarted;
        self.restarted_since_idr = !idr && (self.restarted_since_idr || restarted);

        // One to three slices.
        let total = (WIDTH_IN_MBS * HEIGHT_IN_MBS) as usize;
        let mut starts = vec![0, total];
        for _ in 0..self.random.below(3) {
            starts.push(self.random.below(total as u64) as usize);
        }
        starts.sort();
        starts.dedup();
        // FFmpeg has no picture order count for frames that fill a gap. When a
        // P slice borders on a B slice, its deblocking overlooks list 1.
        let has_gap = numbers[0].iter().any(|(_, exists)| !exists);
        // It also keeps the old count of a picture with operation 5.
        let has_b = self.is_main && !has_gap && !self.restarted_since_idr && !self.chance(3);
        // For direct prediction, FFmpeg remembers the reference lists of only
        // one slice of each picture.
        let mut lists = None;
        let can_be_inter = !idr && numbers.iter().any(|n| !n.is_empty());
        let mut inter = can_be_inter && !self.chance(6);
        // Above 8 bits, FFmpeg deblocks I_PCM macroblocks with the lowest
        // quantizer and not with 0. They only occur without deblocking then.
        let unfiltered = self.sps.bit_depth_luma > 8 && self.chance(3);
        for range in starts.windows(2) {
            if !self.is_main {
                lists = None;
                inter = can_be_inter && !self.chance(6);
            }
            let slice_type = match inter {
                false => SliceType::I,
                true if has_b => SliceType::B,
                true => SliceType::P,
            };
            let mut bits = self.header_start(&kind, range[0] as u32, slice_type);
            if inter {
                let lists = lists.get_or_insert_with(|| {
                    self.reference_lists(slice_type, frame_num, &numbers, &pps)
                });
                bits.0.push_str(&lists.0);
            }
            bits.0.push_str(&kind.marking.0);
            if pps.entropy_coding_mode_flag && inter {
                bits.ue(self.random.below(3) as u32);
            }
            let lowest = 26 + i32::from(qp_offset(self.sps.bit_depth_luma));
            bits.se(self.random.below(lowest as u64 + 14) as i32 - lowest);
            let filter = match unfiltered {
                true => 1,
                false if self.sps.bit_depth_luma > 8 => 2 * self.random.below(2) as u32,
                false => self.random.below(3) as u32,
            };
            bits.ue(filter);
            if filter != 1 {
                bits.se(self.random.below(13) as i32 - 6);
                bits.se(self.random.below(13) as i32 - 6);
            }
            let (header, _) = self.parse(&kind, &bits, &pps);
            let poc = order_count.frame();
            let references = dpb.reference_lists(&self.sps, &header, order_count);
            let context = SliceContext::new(&self.sps, &pps, &header, references, poc);
            self.macroblocks(&header, &pps, &context, range[0]..range[1], &mut bits);
            self.nal(kind.nal_header(), &bits);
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
        if let Some(id) = kind.idr {
            bits.ue(id);
        }
        if matches!(self.sps.pic_order_cnt, PicOrderCntType::Lsb { .. }) {
            bits.u(LOG2_MAX_ORDER, kind.order);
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
        frame_num: u32,
        numbers: &[Vec<(i32, bool)>; 2],
        pps: &Pps,
    ) -> Bits {
        let mut bits = Bits::default();
        let is_b = slice_type == SliceType::B;
        if is_b {
            // Temporal direct prediction in FFmpeg mixes up references that
            // have the same `frame_num`, as an old long-term one can.
            let is_spatial = self.random.below(2) == 1 || self.decoder.dpb.shares_frame_num();
            bits.u(1, is_spatial.into());
        }
        let count = numbers[0].len() + numbers[1].len();
        let mut active = Vec::new();
        bits.u(1, 1);
        for _ in 0..if is_b { 2 } else { 1 } {
            active.push(1 + self.random.below(count as u64) as u32);
            bits.ue(active.last().unwrap() - 1);
        }
        for &active in &active {
            self.list_modification(&mut bits, active, frame_num, numbers);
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
        frame_num: u32,
        numbers: &[Vec<(i32, bool)>; 2],
    ) {
        if self.chance(2) {
            bits.u(1, 0);
            return;
        }
        bits.u(1, 1);
        let max = 1 << LOG2_MAX_FRAME_NUM;
        let mut predicted = frame_num as i32;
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
    fn marking(&mut self, kind: &mut PictureKind, numbers: [Vec<(i32, bool)>; 2]) -> bool {
        let capacity = usize::from(self.sps.max_num_ref_frames);
        // The sliding window needs a short-term picture to drop.
        let only_long_term = numbers[1].len() >= capacity;
        // A short-term picture must be gone before `frame_num` comes round.
        let frame_num = kind.frame_num as i32;
        let is_old = |number: i32| frame_num - number > 8;
        let has_old = numbers[0].iter().any(|(number, _)| is_old(*number));
        if !only_long_term && !has_old && self.chance(2) {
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
            long.retain(|(index, _)| *index < self.long_term_limit as i32);
        }
        let difference = |number: i32| (frame_num - number) as u32 - 1;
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
                let index = self.random.below(end.into()) as i32;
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

    /// Appends random macroblocks to a slice header.
    fn macroblocks(
        &mut self,
        header: &SliceHeader,
        pps: &Pps,
        context: &SliceContext,
        range: Range<usize>,
        slice: &mut Bits,
    ) {
        let order_count = Dpb::default().start_picture(&self.sps, header);
        let mut picture = Picture::new(self.sps.clone(), header.clone(), order_count, false, None);
        let number = picture.add_slice(header, pps);
        let qp = header.slice_qp;
        if pps.entropy_coding_mode_flag {
            let contexts = slice_contexts(header);
            let bins = self.cabac_macroblocks(&mut picture, number, context, range, qp, contexts);
            Encoder::encode(slice, contexts, &bins);
        } else {
            self.cavlc_macroblocks(&mut picture, number, context, range, qp, slice);
        }
    }

    fn cabac_macroblocks(
        &mut self,
        picture: &mut Picture,
        number: u32,
        context: &SliceContext,
        range: Range<usize>,
        qp: i8,
        contexts: Contexts,
    ) -> Vec<Bin> {
        let mut cabac = Cabac::new(BitReader::new(&[0; 2]), contexts).unwrap();
        cabac.script = Some(Script {
            random: Random(1 + self.random.next()),
            ones_in_16: 0,
            bins: Vec::new(),
        });
        let entropy = Entropy::Cabac(cabac);
        let mut decoder = SliceDecoder::new(picture, number, context, entropy, qp);
        for address in range.clone() {
            let before = (decoder.qp, decoder.previous_qp_changed);
            let start = script(&mut decoder).bins.len();
            loop {
                script(&mut decoder).ones_in_16 = 5 + self.random.below(8);
                let result = decoder.decode_at(address, SliceDecoder::cabac_macroblock);
                if is_usable(decoder.picture, address, result.is_ok()) {
                    break;
                }
                (decoder.qp, decoder.previous_qp_changed) = before;
                script(&mut decoder).bins.truncate(start);
            }
            let is_last = address + 1 == range.end;
            script(&mut decoder).bins.push(Bin::Terminate(is_last));
        }
        std::mem::take(&mut script(&mut decoder).bins)
    }

    fn cavlc_macroblocks(
        &mut self,
        picture: &mut Picture,
        number: u32,
        context: &SliceContext,
        range: Range<usize>,
        mut qp: i8,
        slice: &mut Bits,
    ) {
        let mut address = range.start;
        while address < range.end {
            if context.slice_type != SliceType::I {
                let mut run = 0;
                while address < range.end && self.chance(3) {
                    let entropy = Entropy::Cavlc(BitReader::new(&[]));
                    let result = SliceDecoder::new(picture, number, context, entropy, qp)
                        .decode_at(address, SliceDecoder::skipped_macroblock);
                    if !is_usable(picture, address, result.is_ok()) {
                        break;
                    }
                    address += 1;
                    run += 1;
                }
                slice.ue(run);
                if address == range.end {
                    break;
                }
            }
            let start = slice.0.len();
            loop {
                // The more zeros, the longer the codes.
                let zeros_in_16 = 7 + self.random.below(7);
                for _ in 0..12_000 {
                    let bit = self.random.below(16) >= zeros_in_16;
                    slice.0.push(if bit { '1' } else { '0' });
                }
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
                if is_usable(picture, address, result.is_ok()) {
                    for i in start..end {
                        let bit = data[i / 8] >> (7 - i % 8) & 1;
                        slice.0.push(char::from(b'0' + bit));
                    }
                    qp = new_qp;
                    break;
                }
            }
            address += 1;
        }
    }
}

fn script<'a>(decoder: &'a mut SliceDecoder) -> &'a mut Script {
    match &mut decoder.entropy {
        Entropy::Cabac(cabac) => cabac.script.as_mut().unwrap(),
        Entropy::Cavlc(_) => unreachable!(),
    }
}

/// Whether a macroblock can stay in the stream. Takes it out of the picture
/// if not.
fn is_usable(picture: &mut Picture, address: usize, is_ok: bool) -> bool {
    let in_range = picture.macroblocks[address]
        .vectors
        .iter()
        .flatten()
        .all(|v| v.x.abs() < 8000 && v.y.abs() < 2000);
    let damaged = std::mem::take(&mut picture.uses_damaged_reference);
    let depths = picture.bit_depths;
    // The levels of both components count, so the lower depth decides.
    let limit = 1 << (7 + depths.luma.min(depths.chroma));
    let is_pcm = picture.macroblocks[address].kind == Kind::Pcm;
    let is_filtered = |slice: &SliceInfo| slice.disable_deblocking_filter_idc != 1;
    let deblocks = picture.slices.last().is_some_and(is_filtered);
    let is_pcm_wrong = is_pcm && deblocks && depths.luma > 8;
    let is_usable =
        LARGEST_MAGNITUDE.take() < limit && is_ok && in_range && !damaged && !is_pcm_wrong;
    if !is_usable {
        picture.blank(address);
        picture.macroblocks[address] = Macroblock::new(None);
    }
    is_usable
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

fn random_stream(random: &mut Random, pictures: u32) -> Vec<u8> {
    let mut generator = Generator::new(random);
    for number in 0..pictures {
        generator.picture(number);
    }
    generator.stream
}

/// Set `R264_KEEP` to a directory to keep the streams.
#[test]
#[ignore = "needs ffmpeg"]
fn matches_ffmpeg() {
    let keep = std::env::var_os("R264_KEEP");
    let dir = match &keep {
        Some(dir) => dir.into(),
        None => std::env::temp_dir().join(format!("r264-random-{}", std::process::id())),
    };
    std::fs::create_dir_all(&dir).unwrap();
    std::thread::scope(|scope| {
        for seed in 1..=40 {
            let path = dir.join(format!("random{seed}.h264"));
            scope.spawn(move || compare(seed, &path));
        }
    });
    if keep.is_none() {
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

fn compare(seed: u64, path: &Path) {
    let stream = random_stream(&mut Random(seed), PICTURES);
    std::fs::write(path, &stream).unwrap();
    let output = Command::new("ffmpeg")
        // Its assembly code rounds large scaling factors differently.
        .args(["-v", "error", "-cpuflags", "0", "-threads", "1", "-i"])
        .arg(path)
        .args(["-fps_mode", "passthrough", "-f", "rawvideo", "-"])
        .output()
        .expect("ffmpeg should be installed");
    let messages = String::from_utf8_lossy(&output.stderr);
    assert!(messages.is_empty(), "seed {seed}: {messages}");

    let mut decoder = Decoder::new();
    for unit in nal::annex_b_units(&stream) {
        decoder.decode_nal(unit).unwrap();
    }
    decoder.flush();
    // Without chroma, FFmpeg leaves some values in the chroma planes.
    let sps = decoder.sps[0].as_ref().unwrap();
    let compared = if sps.chroma_format_idc == 0 { 256 } else { 384 };
    let mb_count = (WIDTH_IN_MBS * HEIGHT_IN_MBS) as usize;
    let is_eight_bit = sps.bit_depth_luma == 8;
    let sample_size = if is_eight_bit { 1 } else { 2 };
    let mut expected = output.stdout.chunks(mb_count * 384 * sample_size);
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
        if let Some(at) = frame
            .to_i420_16()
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

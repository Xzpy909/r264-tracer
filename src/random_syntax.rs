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

use crate::dpb::{Dpb, Reference};
use crate::macroblock::SliceDecoder;
use crate::nal::{self, NalUnit};
use crate::picture::{Macroblock, Picture};
use crate::pps::Pps;
use crate::slice::{SliceHeader, SliceType};
use crate::sps::{PicOrderCntType, Sps};
use crate::transform::LARGE_RESIDUAL;
use crate::{BitReader, Decoder};

const WIDTH_IN_MBS: u32 = 6;
const HEIGHT_IN_MBS: u32 = 5;
const PICTURES: u32 = 150;

/// A small xorshift generator.
struct Random(u64);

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
}

/// How a picture is to be coded.
struct PictureKind {
    idr: Option<u32>,
    is_reference: bool,
    frame_num: u32,
    order: u32,
    marking: Bits,
}

const LOG2_MAX_FRAME_NUM: usize = 4;
const LOG2_MAX_ORDER: usize = 6;

impl<'a> Generator<'a> {
    fn new(random: &'a mut Random) -> Self {
        // Baseline profile, level 3.
        let mut bits = Bits::default();
        bits.u(8, 66).u(8, 0).u(8, 30).ue(0);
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
        bits.u(1, 1).u(1, 0);
        // VUI with nothing but the bitstream restriction.
        bits.u(1, 1).u(8, 0).u(1, 1).u(1, 1);
        bits.ue(0).ue(0).ue(16).ue(16);
        bits.ue(if order_type == 0 { 2 } else { 0 }).ue(8);

        let mut generator = Generator {
            random,
            decoder: Decoder::new(),
            stream: Vec::new(),
            sps: Arc::new(Sps::parse(&bits.pack(true)).unwrap()),
            ref_frame_num: 0,
            long_term_limit: 0,
            orders: Vec::new(),
            newest_order: 0,
            order_end: 0,
            after_non_reference: false,
            after_restart: false,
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
        bits.ue(0).ue(0).u(1, 0).u(1, 0).ue(0).ue(0).ue(0).u(3, 0);
        bits.se(0).se(0).se(self.random.below(25) as i32 - 12);
        bits.u(1, 1).u(1, self.random.below(2) as u32).u(1, 0);
        // This also makes the decoder finish the previous picture.
        self.nal(0x68, &bits);
        let pps = Pps::parse(&bits.pack(true), |_| 1).unwrap();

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
        let mut intra = self.header_start(&kind, 0, false);
        // Ones are valid for what is left, and it does not matter here.
        intra.0.push_str("1111111111111111");
        let (header, _) = self.parse(&kind, &intra, &pps);
        dpb.start_picture(&self.sps, &header);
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

        // One to three slices.
        let total = (WIDTH_IN_MBS * HEIGHT_IN_MBS) as usize;
        let mut starts = vec![0, total];
        for _ in 0..self.random.below(3) {
            starts.push(self.random.below(total as u64) as usize);
        }
        starts.sort();
        starts.dedup();
        for range in starts.windows(2) {
            let inter = !idr && numbers.iter().any(|n| !n.is_empty()) && !self.chance(6);
            let mut bits = self.header_start(&kind, range[0] as u32, inter);
            if inter {
                self.reference_list(&mut bits, frame_num, &numbers);
            }
            bits.0.push_str(&kind.marking.0);
            bits.se(self.random.below(40) as i32 - 26);
            let filter = self.random.below(3) as u32;
            bits.ue(filter);
            if filter != 1 {
                bits.se(self.random.below(13) as i32 - 6);
                bits.se(self.random.below(13) as i32 - 6);
            }
            let (header, _) = self.parse(&kind, &bits, &pps);
            let references = match header.slice_type {
                SliceType::P => dpb.list_0(&self.sps, &header),
                _ => Vec::new(),
            };
            self.macroblocks(&header, &pps, &references, range[0]..range[1], &mut bits);
            self.nal(kind.nal_header(), &bits);
        }
    }

    /// The slice header up to the picture order count.
    fn header_start(&self, kind: &PictureKind, first_mb: u32, inter: bool) -> Bits {
        let mut bits = Bits::default();
        bits.ue(first_mb).ue(if inter { 0 } else { 2 }).ue(0);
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

    /// `num_ref_idx_override_flag` and `ref_pic_list_modification()`.
    fn reference_list(&mut self, bits: &mut Bits, frame_num: u32, numbers: &[Vec<(i32, bool)>; 2]) {
        let count = numbers[0].len() + numbers[1].len();
        let active = 1 + self.random.below(count as u64) as u32;
        bits.u(1, 1).ue(active - 1);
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
        references: &[Option<Reference>],
        range: Range<usize>,
        slice: &mut Bits,
    ) {
        let order_count = Dpb::default().start_picture(&self.sps, header);
        let mut picture = Picture::new(self.sps.clone(), header.clone(), order_count);
        let number = picture.add_slice(header, pps);
        let mut qp = header.slice_qp as u8;
        let can_skip = matches!(references.first(), Some(Some(r)) if !r.damaged);

        let mut address = range.start;
        while address < range.end {
            if !references.is_empty() {
                let mut run = 0;
                while can_skip && address < range.end && self.chance(3) {
                    let reader = BitReader::new(&[]);
                    SliceDecoder::new(&mut picture, number, pps, references, reader, qp)
                        .skipped_macroblock(address)
                        .unwrap();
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
                let mut decoder =
                    SliceDecoder::new(&mut picture, number, pps, references, reader, qp);
                let result = decoder.macroblock(address);
                let (end, new_qp) = (decoder.reader.position(), decoder.qp);
                slice.0.truncate(start);
                let in_range = picture.macroblocks[address]
                    .vectors
                    .iter()
                    .all(|v| v.x.abs() < 8000 && v.y.abs() < 2000);
                let damaged = std::mem::take(&mut picture.uses_damaged_reference);
                if result.is_ok() && !LARGE_RESIDUAL.take() && in_range && !damaged {
                    for i in start..end {
                        slice
                            .0
                            .push(char::from(b'0' + (data[i / 8] >> (7 - i % 8) & 1)));
                    }
                    qp = new_qp;
                    break;
                }
                picture.blank(address);
                picture.macroblocks[address] = Macroblock::new(None);
            }
            address += 1;
        }
    }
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
        .args(["-v", "error", "-threads", "1", "-i"])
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
    let mut expected = output
        .stdout
        .chunks((WIDTH_IN_MBS * HEIGHT_IN_MBS * 384) as usize);
    for number in 0..PICTURES {
        let frame = decoder.next_frame().unwrap();
        assert!(!frame.is_damaged());
        let expected = expected.next().unwrap();
        if let Some(at) = frame
            .to_i420()
            .iter()
            .zip(expected)
            .position(|(a, b)| a != b)
        {
            panic!("seed {seed}: picture {number} differs at byte {at}");
        }
    }
    assert!(decoder.next_frame().is_none() && expected.next().is_none());
}

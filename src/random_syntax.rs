//! Test streams made of random syntax elements.
//!
//! An encoder picks sensible macroblocks and so leaves much of the syntax
//! unused. Here every macroblock is random bits that happen to be valid,
//! which reaches the rarest codes, I_PCM and every prediction mode.

use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use crate::macroblock::SliceDecoder;
use crate::nal::{self, NalUnit};
use crate::picture::Picture;
use crate::pps::Pps;
use crate::slice::SliceHeader;
use crate::sps::Sps;
use crate::transform::LARGE_RESIDUAL;
use crate::{BitReader, Decoder};
use std::sync::Arc;

const WIDTH_IN_MBS: u32 = 6;
const HEIGHT_IN_MBS: u32 = 5;
const PICTURES: u32 = 300;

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

/// A stream of `pictures` IDR pictures with one slice each.
fn random_stream(random: &mut Random, pictures: u32) -> Vec<u8> {
    let mut stream = Vec::new();
    // Baseline profile, level 3, picture order count type 2.
    let mut sps = Bits::default();
    sps.u(8, 66)
        .u(8, 0)
        .u(8, 30)
        .ue(0)
        .ue(0)
        .ue(2)
        .ue(1)
        .u(1, 0);
    sps.ue(WIDTH_IN_MBS - 1).ue(HEIGHT_IN_MBS - 1).u(1, 1);
    sps.u(1, 1).u(1, 0).u(1, 0);
    sps.nal(0x67, &mut stream);
    let sps = Arc::new(Sps::parse(&sps.pack(true)).unwrap());

    for picture in 0..pictures {
        let mut pps = Bits::default();
        pps.ue(0).ue(0).u(1, 0).u(1, 0).ue(0).ue(0).ue(0).u(3, 0);
        pps.se(0).se(0).se(random.below(25) as i32 - 12);
        pps.u(1, 1).u(1, 0).u(1, 0);
        pps.nal(0x68, &mut stream);
        let pps = Pps::parse(&pps.pack(true), |_| 1).unwrap();

        let mut slice = Bits::default();
        slice.ue(0).ue(7).ue(0).u(4, 0).ue(picture % 2).u(2, 0);
        slice.se(random.below(40) as i32 - 26);
        slice.ue(0);
        slice.se(random.below(13) as i32 - 6);
        slice.se(random.below(13) as i32 - 6);
        random_macroblocks(random, &sps, &pps, &mut slice);
        slice.nal(0x65, &mut stream);
    }
    stream
}

/// Appends random macroblocks to a slice header.
fn random_macroblocks(random: &mut Random, sps: &Arc<Sps>, pps: &Pps, slice: &mut Bits) {
    let mut escaped = Vec::new();
    slice.nal(0x65, &mut escaped);
    let nal = NalUnit::parse(&escaped[4..]).unwrap();
    let (header, _) = SliceHeader::parse(&nal, sps, pps).unwrap();
    let mut picture = Picture::new(sps.clone(), header.clone());
    let number = picture.add_slice(&header, pps);
    let mut qp = header.slice_qp as u8;

    for address in 0..picture.macroblocks.len() {
        let start = slice.0.len();
        loop {
            // The more zeros, the longer the codes.
            let zeros_in_16 = 8 + random.below(6);
            for _ in 0..12_000 {
                let bit = random.below(16) >= zeros_in_16;
                slice.0.push(if bit { '1' } else { '0' });
            }
            let data = slice.pack(true);
            let mut reader = BitReader::new(&data);
            for _ in 0..start {
                reader.skip(1).unwrap();
            }
            let mut decoder = SliceDecoder::new(&mut picture, number, pps, reader, qp);
            let result = decoder.macroblock(address);
            let (end, new_qp) = (decoder.reader.position(), decoder.qp);
            slice.0.truncate(start);
            if result.is_ok() && !LARGE_RESIDUAL.take() {
                let bits = &data[..end.div_ceil(8)];
                for i in start..end {
                    slice
                        .0
                        .push(char::from(b'0' + (bits[i / 8] >> (7 - i % 8) & 1)));
                }
                qp = new_qp;
                break;
            }
            picture.blank(address);
            picture.macroblocks[address].slice = None;
        }
    }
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
        for seed in 1..=8 {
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
        assert_eq!(frame.missing_macroblocks(), 0);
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

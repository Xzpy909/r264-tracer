//! Chooses how to code the macroblocks of a row. Several threads can do that with rows
//! of the same picture, as long as each stays a little ahead of the one below.

mod exact;
mod intra;
mod motion;
mod residual;

use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender};

use super::cost::{Block, Lambda, satd, satd_8x8};
use super::count::BitCounter;
use super::effort::Effort;
use super::finish::Margins;
use super::headers::Level;
use super::lookahead::Hints;
use super::quantize::Quantizer;
use super::syntax::{Coded, Shape, follow_qp};
use super::trellis::AllPrices;
use crate::dpb::{OrderCount, Reference};
use crate::inter::{Area, MotionVector};
use crate::macroblock::slice_contexts;
use crate::motion::Partition;
use crate::neighbours::{Neighbours, Usable};
use crate::picture::{Kind, Macroblock, Picture};
use crate::recovery::Trust;
use crate::sample::Planes;
use crate::scaling::LevelScale;
use crate::slice::{SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::sps::Sps;
use crate::transform::chroma_qp;
use motion::Place;
use residual::Quantizers;

/// How many vectors a macroblock may have. Then there are always enough left for four
/// blocks in the next one.
const MOST_VECTORS: usize = 12;

/// A picture that others can be predicted from.
#[derive(Clone)]
pub(super) struct Origin {
    /// As the decoder will have it.
    pub reference: Reference,
    pub margins: Arc<Margins>,
}

/// What it takes to choose how to code a picture, which is a single slice.
pub(super) struct Input {
    /// How many rows of macroblocks it has.
    pub rows: usize,
    /// What the decoder makes of the headers, but for a picture of two rows.
    pub sps: Arc<Sps>,
    pub header: SliceHeader,
    pub started: (OrderCount, Trust),
    /// Y, Cb and Cr in whole macroblocks.
    pub source: Arc<[Vec<u8>; 3]>,
    pub context: SliceContext,
    /// The reference lists. Slices that do not use them have empty ones.
    pub references: [Vec<Origin>; 2],
    /// The quantizer of each macroblock.
    pub qps: Arc<[u8]>,
    /// See [`all_quantizers`](super::quantize::all_quantizers).
    pub quantizers: Arc<Vec<[Quantizer; 2]>>,
    /// What the decoder multiplies levels with.
    pub scale: Arc<LevelScale>,
    /// See [`Settings::frequency_weighting`](super::Settings::frequency_weighting).
    pub weighs_detail: bool,
    pub level: Level,
    /// Whether the profile has the 8x8 transform.
    pub has_8x8: bool,
    pub has_cabac: bool,
    pub effort: Effort,
    /// From the nearest picture of each list.
    pub hints: Hints,
    /// The macroblocks that have to be I_PCM, because they are too large otherwise.
    pub raw: Vec<usize>,
}

impl Input {
    /// An empty picture with room for two rows of macroblocks.
    pub fn two_rows(&self) -> Picture {
        Picture::new(self.sps.clone(), self.header.clone(), self.started, false)
    }
}

/// What the row below needs of a macroblock.
pub(super) struct Bottom {
    macroblock: Macroblock,
    /// The last line of its samples before deblocking. Chroma has half as many.
    samples: [[u8; 16]; 3],
    /// Where the row below starts to count bits. Only the second macroblock has this, like
    /// when newer standards code rows side by side.
    counter: Option<Box<BitCounter>>,
}

/// A row to code, and the connections to those above and below. The first one and the last
/// one only have one.
pub(super) struct Task {
    pub number: usize,
    pub above: Option<Receiver<Bottom>>,
    pub below: Option<Sender<Bottom>>,
}

/// A row with all decisions made.
pub(super) struct Row {
    pub coded: Vec<Coded>,
    /// The samples before deblocking, after the place of the row above.
    planes: [Vec<u8>; 3],
}

impl Row {
    /// The samples of a plane.
    pub fn samples(&self, plane: usize) -> &[u8] {
        let plane = &self.planes[plane];
        &plane[plane.len() / 2..]
    }
}

/// Codes one row after the other.
pub(super) struct RowCoder<'a> {
    input: &'a Input,
    /// Has room for the row and the one above it. Its planes are not used.
    picture: Picture,
    /// Those of these two rows as the decoder will have them, before deblocking. Of the one
    /// above, only the last line is there.
    planes: [Vec<u8>; 3],
    /// The number of the row.
    row: usize,
    /// The quantizers of the current macroblock for luma and chroma.
    qp: [u8; 2],
    /// How many motion vectors the last macroblock of a P slice has.
    vectors_before: usize,
    /// Knows the contexts after the last macroblock, roughly. Those of the real encoder are
    /// not known before the rows above are complete. This is only used if levels are chosen
    /// by what they cost, and so are the next two.
    counter: BitCounter,
    /// The quantizer of the last macroblock.
    last_qp: i8,
    /// What levels cost in the current macroblock.
    prices: Option<Box<AllPrices>>,
}

impl<'a> RowCoder<'a> {
    pub fn new(input: &'a Input) -> RowCoder<'a> {
        let mut picture = input.two_rows();
        let Planes::Eight(planes) = &mut picture.planes else {
            unreachable!("the encoder only makes 8-bit pictures");
        };
        RowCoder {
            planes: std::mem::take(planes),
            input,
            picture,
            row: 0,
            qp: [0; 2],
            vectors_before: 0,
            counter: BitCounter::new(&slice_contexts(&input.header)),
            last_qp: 0,
            prices: None,
        }
    }

    /// Codes a row. Returns `None` if the thread with the row above has failed.
    pub fn run(&mut self, task: Task) -> Option<Row> {
        let width = self.picture.width_in_mbs;
        self.row = task.number;
        // How many the last macroblock of the row above has is not known yet.
        self.vectors_before = if self.row > 0 { MOST_VECTORS } else { 0 };
        self.last_qp = self.input.qps[self.row * width] as i8;
        let mut coded = Vec::with_capacity(width);
        let mut known = 0;
        for x in 0..width {
            if let Some(above) = &task.above {
                // The one to the right matters as well.
                while known < (x + 2).min(width) {
                    self.put_above(known, above.recv().ok()?);
                    known += 1;
                }
            }
            coded.push(self.macroblock(width + x));
            if let Some(below) = &task.below {
                // If that thread has failed, others notice as well.
                let _ = below.send(self.bottom(width + x));
            }
        }
        let planes = [0, 1, 2].map(|plane| vec![0; self.planes[plane].len()]);
        Some(Row {
            coded,
            planes: std::mem::replace(&mut self.planes, planes),
        })
    }

    /// Takes over a macroblock of the row above.
    fn put_above(&mut self, x: usize, bottom: Bottom) {
        for (plane, samples) in bottom.samples.iter().enumerate() {
            let (at, width) = self.last_line(x, plane);
            self.planes[plane][at..at + width].copy_from_slice(&samples[..width]);
        }
        self.picture.macroblocks[x] = bottom.macroblock;
        if let Some(counter) = bottom.counter {
            self.counter = *counter;
        }
    }

    /// The same for the row below.
    fn bottom(&self, address: usize) -> Bottom {
        let samples = [0, 1, 2].map(|plane| {
            let (at, width) = self.last_line(address, plane);
            let mut samples = [0; 16];
            samples[..width].copy_from_slice(&self.planes[plane][at..at + width]);
            samples
        });
        let width = self.picture.width_in_mbs;
        let is_second = address % width == 1.min(width - 1);
        let has_counter = self.input.effort.exact.is_some() && is_second;
        Bottom {
            macroblock: self.picture.macroblocks[address].clone(),
            samples,
            counter: has_counter.then(|| Box::new(self.counter.clone())),
        }
    }

    /// Where the last line of a macroblock starts in a plane, and how long it is.
    fn last_line(&self, address: usize, plane: usize) -> (usize, usize) {
        let (at, stride) = self.picture.origin(address, plane);
        let (width, height) = self.picture.format.macroblock_size(plane);
        (at + (height - 1) * stride, width)
    }

    /// The address in the whole picture of a macroblock in the row.
    fn whole_address(&self, address: usize) -> usize {
        self.row * self.picture.width_in_mbs + address % self.picture.width_in_mbs
    }

    /// Codes a macroblock and adds it to the picture. Here and below, addresses are those
    /// in the two rows.
    fn macroblock(&mut self, address: usize) -> Coded {
        let whole_address = self.whole_address(address);
        let qp = self.input.qps[whole_address];
        self.qp = [qp, chroma_qp(qp as i8, 0, 8) as u8];
        let [luma, chroma] = self.qp.map(|qp| &self.input.quantizers[usize::from(qp)]);
        let quantizers = [0, 1].map(|i| Quantizers {
            luma: &luma[i],
            chroma: &chroma[i],
        });
        let mut coded = match self.input.effort.exact {
            Some(exact) => self.choose_exactly(address, quantizers, exact),
            None => self.choose(address, quantizers),
        };
        if self.input.raw.contains(&whole_address)
            || residual::is_too_large(&coded, self.input.has_cabac)
        {
            coded = Coded::new(self.pcm(address), Shape::Large(0));
        }
        let vectors = match coded.macroblock.kind {
            Kind::Inter if !self.is_b() => coded.shape.partitions().count(),
            Kind::Skipped => 1,
            _ => 0,
        };
        let allowed = self.input.level.vectors_in_two() - self.vectors_before;
        debug_assert!(vectors <= allowed.min(MOST_VECTORS));
        self.vectors_before = vectors;
        self.picture.macroblocks[address] = match self.input.effort.exact {
            Some(_) => self.count_all(address, &coded),
            None => coded.macroblock.clone(),
        };
        coded
    }

    /// Goes on with the contexts after a macroblock. Returns it with what those after it need
    /// to know.
    fn count_all(&mut self, address: usize, coded: &Coded) -> Macroblock {
        let neighbours = Neighbours::new(&self.picture, 0, address, false);
        let mut mb = coded.macroblock.clone();
        let mut last_qp = self.last_qp;
        follow_qp(&mut mb, &mut last_qp);
        self.counter = self.count(&neighbours, |writer| {
            writer.skip_flag(mb.kind == Kind::Skipped);
            match mb.kind {
                Kind::Skipped => (),
                Kind::Pcm => writer.pcm(),
                _ => writer.macroblock(&mut mb, coded),
            }
        });
        self.last_qp = last_qp;
        mb
    }

    /// Finds out what levels cost in the current macroblock.
    fn learn_prices(&mut self) {
        self.prices = Some(Box::new(AllPrices::new(&self.counter)));
    }

    /// Chooses by estimates.
    fn choose(&mut self, address: usize, [for_inter, for_intra]: [Quantizers; 2]) -> Coded {
        let neighbours = Neighbours::new(&self.picture, 0, address, false);
        let mut best = u32::MAX;
        let mut inter = None;
        let mut skip = None;
        if self.input.context.slice_type != SliceType::I {
            let mut expected = self.expected_motion(address, &neighbours);
            expected.is_uniform = motion::is_uniform(&expected);
            // If nothing is left of the residual where the decoder expects the
            // macroblock anyway, hardly anything can be better.
            if self.is_enough(address, &expected, for_inter) {
                let skipped = Macroblock {
                    kind: Kind::Skipped,
                    ..expected
                };
                return Coded::new(skipped, Shape::Large(0));
            }
            let place = Place {
                address,
                neighbours: &neighbours,
            };
            let ways = self.choose_motion(&place, &expected).into_iter();
            let way = ways.min_by_key(|way| way.cost);
            let way = way.expect("the whole is always tried");
            skip = Some((expected.ref_idx, expected.vectors));
            best = way.cost;
            inter = Some(way);
        }

        let usable = Usable::new(&neighbours, |_| true);
        let coded = self.choose_intra(address, &neighbours, &usable, for_intra, best);
        if let Some(mut coded) = coded {
            coded.macroblock.intra_chroma_mode = self.predict_chroma(address, &usable);
            self.chroma_residual(address, &mut coded, for_intra.chroma);
            return coded;
        }
        let Some(way) = inter else {
            unreachable!("there is always an intra mode");
        };
        let mut coded = self.inter(address, way.macroblock, way.shape, for_inter);
        let mb = &mut coded.macroblock;
        if mb.coded_block_pattern == 0
            && (way.shape == Shape::Large(0) || self.is_b())
            && Some((mb.ref_idx, mb.vectors)) == skip
        {
            mb.kind = Kind::Skipped;
        }
        if self.is_b() && matches!(mb.kind, Kind::Skipped | Kind::Direct) {
            mb.direct_blocks = 0b1111;
        }
        coded
    }

    fn is_b(&self) -> bool {
        self.input.context.is_b()
    }

    /// Where a partition is in the whole picture.
    fn area(&self, address: usize, part: Partition) -> Area {
        Area {
            x: address % self.picture.width_in_mbs * 16 + part.x * 4,
            y: self.row * 16 + part.y * 4,
            width: part.width * 4,
            height: part.height * 4,
        }
    }

    /// Where it starts in a plane of the two rows.
    fn start(&self, address: usize, plane: usize, part: Partition) -> usize {
        let (at, stride) = self.picture.origin(address, plane);
        let size = if plane == 0 { 4 } else { 2 };
        at + (part.y * stride + part.x) * size
    }

    fn lambda(&self) -> Lambda {
        Lambda::new(self.qp[0])
    }

    fn new_macroblock(&self, kind: Kind) -> Macroblock {
        Macroblock {
            kind,
            qp: self.qp[0] as i8,
            ..Macroblock::new(Some(0))
        }
    }

    /// The image itself at a place in the two rows.
    fn source_at(&self, plane: usize, at: usize) -> Block<'a> {
        // The second of them is the one with this number.
        let size = self.planes[plane].len() / 2;
        let input = self.input;
        Block {
            samples: &input.source[plane][self.row * size + at - size..],
            stride: self.picture.stride(plane),
        }
    }

    /// What is in `planes` so far.
    fn prediction_at(&self, plane: usize, at: usize) -> Block<'_> {
        Block {
            samples: &self.planes[plane][at..],
            stride: self.picture.stride(plane),
        }
    }

    /// How far the prediction in `planes` is off in a square, with a transform of
    /// 4x4 or of 8x8 blocks.
    fn difference(&self, plane: usize, at: usize, size: usize, transform_8x8: bool) -> u32 {
        let compare = if transform_8x8 { satd_8x8 } else { satd };
        let prediction = self.prediction_at(plane, at);
        compare(self.source_at(plane, at), prediction, (size, size))
    }

    /// Takes the samples as they are.
    fn pcm(&mut self, address: usize) -> Macroblock {
        for plane in 0..3 {
            let (at, stride) = self.picture.origin(address, plane);
            let size = self.picture.format.macroblock_size(plane);
            let source = self.source_at(plane, at);
            copy(source, size, &mut self.planes[plane][at..], stride);
        }
        Macroblock {
            kind: Kind::Pcm,
            total_coeff: [16; 48],
            coded_block_pattern: 0x2f,
            coded_dc: 0b111,
            ..Macroblock::new(Some(0))
        }
    }
}

/// Copies a block that is 16, 8, 4 or 2 samples wide into a plane.
fn copy(block: Block, (width, height): (usize, usize), out: &mut [u8], stride: usize) {
    fn copy_rows<const W: usize>(block: Block, height: usize, out: &mut [u8], stride: usize) {
        for (y, out) in out.chunks_mut(stride).take(height).enumerate() {
            out[..W].copy_from_slice(block.row::<W>(y));
        }
    }
    match width {
        16 => copy_rows::<16>(block, height, out, stride),
        8 => copy_rows::<8>(block, height, out, stride),
        4 => copy_rows::<4>(block, height, out, stride),
        _ => copy_rows::<2>(block, height, out, stride),
    }
}

impl Origin {
    /// What a vector leads to from a block in one plane. `area` is that of luma.
    fn block<'a>(
        &'a self,
        plane: usize,
        area: Area,
        vector: MotionVector,
        buffer: &'a mut [u8; 256],
    ) -> Block<'a> {
        if plane == 0 {
            return self.margins.luma.block(area, vector, buffer);
        }
        self.margins.chroma[plane - 1].predict(area, vector, buffer);
        Block {
            samples: buffer,
            stride: 16,
        }
    }
}

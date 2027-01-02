//! Chooses how to code the macroblocks of a picture, one row after the other.

mod exact;
mod intra;
mod motion;
mod residual;

use std::sync::Arc;

use super::cost::{Block, Lambda, satd, satd_8x8};
use super::count::BitCounter;
use super::effort::Effort;
use super::headers::Level;
use super::interpolated::Margins;
use super::lookahead::Hints;
use super::syntax::{Coded, Shape, follow_qp};
use super::trellis::AllPrices;
use super::{Common, Profile};
use crate::dpb::{OrderCount, Reference};
use crate::inter::{Area, MotionVector};
use crate::macroblock::slice_contexts;
use crate::motion::Partition;
use crate::neighbours::{Neighbours, Usable};
use crate::picture::{Kind, Macroblock, Picture};
use crate::recovery::Trust;
use crate::sample::Planes;
use crate::slice::{SliceHeader, SliceType};
use crate::slice_context::SliceContext;
use crate::transform::chroma_qp;
use motion::Place;
use residual::Quantizers;
pub(super) use residual::can_be_too_large;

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
    pub common: Arc<Common>,
    /// What the decoder makes of the headers.
    pub header: SliceHeader,
    pub started: (OrderCount, Trust),
    /// Y, Cb and Cr in whole macroblocks.
    pub source: Arc<[Vec<u8>; 3]>,
    pub context: SliceContext,
    /// The reference lists. Slices that do not use them have empty ones.
    pub references: [Vec<Origin>; 2],
    /// The quantizer of each macroblock.
    pub qps: Vec<u8>,
    /// From the nearest picture of each list.
    pub hints: Hints,
}

impl Input {
    /// An empty picture with room for two rows of macroblocks.
    pub fn two_rows(&self) -> Picture {
        let sps = self.common.sps_of_two_rows.clone();
        Picture::new(sps, self.header.clone(), self.started, false)
    }

    /// Whether the profile has the 8x8 transform.
    pub fn has_8x8(&self) -> bool {
        self.common.settings.profile == Profile::High
    }

    pub fn effort(&self) -> &Effort {
        &self.common.effort
    }

    pub fn level(&self) -> &Level {
        &self.common.headers.level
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
    /// Knows the contexts after the last macroblock, roughly. This is only used if levels are
    /// chosen by what they cost, and so are the next ones.
    counter: BitCounter,
    /// The quantizer of the last macroblock.
    last_qp: i8,
    /// Both before it.
    before: (BitCounter, i8),
    /// Where the next row starts to count bits, like when newer standards code rows side by
    /// side.
    counter_below: Option<BitCounter>,
    /// What levels cost in the current macroblock.
    prices: Option<Box<AllPrices>>,
}

impl<'a> RowCoder<'a> {
    pub fn new(input: &'a Input) -> RowCoder<'a> {
        let mut picture = input.two_rows();
        let Planes::Eight(planes) = &mut picture.planes else {
            unreachable!("the encoder only makes 8-bit pictures");
        };
        let counter = BitCounter::new(&slice_contexts(&input.header));
        RowCoder {
            planes: std::mem::take(planes),
            input,
            picture,
            row: 0,
            qp: [0; 2],
            vectors_before: 0,
            before: (counter.clone(), 0),
            counter_below: None,
            counter,
            last_qp: 0,
            prices: None,
        }
    }

    /// Goes to the start of a row, which has to be the next one.
    pub fn start_row(&mut self, row: usize) {
        let width = self.picture.width_in_mbs;
        self.row = row;
        self.last_qp = self.input.qps[row * width] as i8;
        if row == 0 {
            return;
        }
        self.vectors_before = MOST_VECTORS;
        if let Some(counter) = self.counter_below.take() {
            self.counter = counter;
        }
        let (above, below) = self.picture.macroblocks.split_at_mut(width);
        above.swap_with_slice(below);
        for (plane, samples) in self.planes.iter_mut().enumerate() {
            let end = samples.len();
            let stride = self.picture.stride(plane);
            samples.copy_within(end - stride.., end / 2 - stride);
        }
    }

    /// The samples of a plane in the current row, before deblocking.
    pub fn row(&self, plane: usize) -> &[u8] {
        let plane = &self.planes[plane];
        &plane[plane.len() / 2..]
    }

    /// The address in the whole picture of a macroblock in the row.
    fn whole_address(&self, address: usize) -> usize {
        self.row * self.picture.width_in_mbs + address % self.picture.width_in_mbs
    }

    /// Codes the next macroblock of the row.
    pub fn macroblock(&mut self, x: usize) -> Coded {
        // Here and below, addresses are those in the two rows.
        let address = self.picture.width_in_mbs + x;
        let qp = self.input.qps[self.whole_address(address)];
        self.qp = [qp, chroma_qp(qp as i8, 0, 8) as u8];
        let [luma, chroma] = self
            .qp
            .map(|qp| &self.input.common.quantizers[usize::from(qp)]);
        let quantizers = [0, 1].map(|i| Quantizers {
            luma: &luma[i],
            chroma: &chroma[i],
        });
        let coded = match self.input.effort().exact {
            Some(exact) => self.choose_exactly(address, quantizers, exact),
            None => self.choose(address, quantizers),
        };
        if residual::is_too_large(&coded, self.input.common.headers.has_cabac) {
            return self.stored(x);
        }
        let vectors = match coded.macroblock.kind {
            Kind::Inter if !self.is_b() => coded.shape.partitions().count(),
            Kind::Skipped => 1,
            _ => 0,
        };
        let allowed = self.input.level().vectors_in_two() - self.vectors_before;
        debug_assert!(vectors <= allowed.min(MOST_VECTORS));
        self.vectors_before = vectors;
        self.add(address, &coded);
        coded
    }

    /// Takes the samples of a macroblock as they are, without any loss.
    fn stored(&mut self, x: usize) -> Coded {
        let address = self.picture.width_in_mbs + x;
        let coded = Coded::new(self.pcm(address), Shape::Large(0));
        self.vectors_before = 0;
        self.add(address, &coded);
        coded
    }

    /// The same in place of the last macroblock, which turned out too large.
    pub fn stored_instead(&mut self, x: usize) -> Coded {
        (self.counter, self.last_qp) = self.before.clone();
        self.stored(x)
    }

    /// Adds a macroblock to the picture.
    fn add(&mut self, address: usize, coded: &Coded) {
        self.picture.macroblocks[address] = match self.input.effort().exact {
            Some(_) => self.count_all(address, coded),
            None => coded.macroblock.clone(),
        };
        let width = self.picture.width_in_mbs;
        if self.input.effort().exact.is_some() && address == width + 1.min(width - 1) {
            self.counter_below = Some(self.counter.clone());
        }
    }

    /// Goes on with the contexts after a macroblock. Returns it with what those after it need
    /// to know.
    fn count_all(&mut self, address: usize, coded: &Coded) -> Macroblock {
        let neighbours = Neighbours::new(&self.picture, 0, address, false);
        let mut mb = coded.macroblock.clone();
        let mut last_qp = self.last_qp;
        follow_qp(&mut mb, &mut last_qp);
        let counter = self.count(&neighbours, |writer| {
            writer.skip_flag(mb.kind == Kind::Skipped);
            match mb.kind {
                Kind::Skipped => (),
                Kind::Pcm => writer.pcm(),
                _ => writer.macroblock(&mut mb, coded),
            }
        });
        self.before = (
            std::mem::replace(&mut self.counter, counter),
            std::mem::replace(&mut self.last_qp, last_qp),
        );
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

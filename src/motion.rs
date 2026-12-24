//! Motion data of P macroblocks: reading it (clause 7.3.5.1 and 7.3.5.2) and
//! predicting motion vectors (clause 8.4.1).

use crate::error::{Error, Result};
use crate::inter::{self, Area, MotionVector};
use crate::macroblock::{Neighbours, SliceDecoder};
use crate::picture::Macroblock;

/// A partition of a macroblock, in units of 4x4 blocks.
#[derive(Debug, Clone, Copy)]
struct Partition {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
}

const fn partition(x: usize, y: usize, width: usize, height: usize) -> Partition {
    Partition {
        x,
        y,
        width,
        height,
    }
}

/// `mb_type` 0 to 2 of P slices: 16x16, 16x8 and 8x16.
const LARGE_PARTITIONS: [&[Partition]; 3] = [
    &[partition(0, 0, 4, 4)],
    &[partition(0, 0, 4, 2), partition(0, 2, 4, 2)],
    &[partition(0, 0, 2, 4), partition(2, 0, 2, 4)],
];

/// `sub_mb_type` 0 to 3, relative to the 8x8 block: 8x8, 8x4, 4x8 and 4x4.
const SMALL_PARTITIONS: [&[Partition]; 4] = [
    &[partition(0, 0, 2, 2)],
    &[partition(0, 0, 2, 1), partition(0, 1, 2, 1)],
    &[partition(0, 0, 1, 2), partition(1, 0, 1, 2)],
    &[
        partition(0, 0, 1, 1),
        partition(1, 0, 1, 1),
        partition(0, 1, 1, 1),
        partition(1, 1, 1, 1),
    ],
];

/// What a neighbouring block predicts from: reference index, or -1 if it is
/// not inter predicted, and motion vector.
type NeighbourMotion = (i8, MotionVector);

impl SliceDecoder<'_> {
    /// Reads the motion data of an inter macroblock and predicts its samples.
    /// `mb_type` is below 5.
    pub(crate) fn inter_prediction(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        mb_type: u8,
    ) -> Result<()> {
        // Bit n is set once block n, in raster order, has its motion vector.
        let mut done = 0u16;
        if let Some(partitions) = LARGE_PARTITIONS.get(usize::from(mb_type)) {
            for part in *partitions {
                let index = self.ref_idx()?;
                self.set_reference(current, *part, index)?;
            }
            for part in *partitions {
                self.partition(address, neighbours, current, &mut done, *part, partitions)?;
            }
        } else {
            let mut sub_types = [0; 4];
            for sub_type in &mut sub_types {
                *sub_type = self.reader.ue_max(3, "sub_mb_type")? as usize;
            }
            for i in 0..4 {
                // P_8x8ref0 leaves out the indices because all are 0.
                let index = if mb_type == 4 { 0 } else { self.ref_idx()? };
                self.set_reference(current, partition(i % 2 * 2, i / 2 * 2, 2, 2), index)?;
            }
            for (i, sub_type) in sub_types.into_iter().enumerate() {
                for part in SMALL_PARTITIONS[sub_type] {
                    let part = Partition {
                        x: part.x + i % 2 * 2,
                        y: part.y + i / 2 * 2,
                        ..*part
                    };
                    self.partition(address, neighbours, current, &mut done, part, &[])?;
                }
            }
        }
        Ok(())
    }

    /// Predicts a P_Skip macroblock (clause 8.4.1.1).
    pub(crate) fn skip_prediction(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        current: &mut Macroblock,
    ) -> Result<()> {
        let whole = partition(0, 0, 4, 4);
        self.set_reference(current, whole, 0)?;
        let still = |motion: Option<NeighbourMotion>| match motion {
            Some(motion) => motion == (0, MotionVector::default()),
            None => true,
        };
        let left = self.motion_at(neighbours, current, 0, -1, 0);
        let above = self.motion_at(neighbours, current, 0, 0, -1);
        let vector = if still(left) || still(above) {
            MotionVector::default()
        } else {
            self.predict_vector(neighbours, current, 0, whole, &[])
        };
        self.apply(address, current, whole, vector)
    }

    fn ref_idx(&mut self) -> Result<u8> {
        let max = self.references.len() as u32 - 1;
        // te(v)
        Ok(match max {
            0 => 0,
            1 => u8::from(!self.reader.flag()?),
            _ => self.reader.ue_max(max, "ref_idx_l0")? as u8,
        })
    }

    fn set_reference(&self, current: &mut Macroblock, part: Partition, index: u8) -> Result<()> {
        let reference = self.references[usize::from(index)]
            .as_ref()
            .ok_or(Error::Invalid("missing reference picture"))?;
        for y in part.y / 2..(part.y + part.height) / 2 {
            for x in part.x / 2..(part.x + part.width) / 2 {
                current.ref_idx[y * 2 + x] = index as i8;
                current.ref_ids[y * 2 + x] = reference.id;
            }
        }
        Ok(())
    }

    /// Reads the motion vector of a partition and predicts its samples.
    fn partition(
        &mut self,
        address: usize,
        neighbours: &Neighbours,
        current: &mut Macroblock,
        done: &mut u16,
        part: Partition,
        siblings: &[Partition],
    ) -> Result<()> {
        let predicted = self.predict_vector(neighbours, current, *done, part, siblings);
        let mut component = |predicted: i16| -> Result<i16> {
            // The widest range any level allows is -2048 to 2047.75.
            let difference = self.reader.se_range(-16384, 16383, "mvd_l0")?;
            Ok(predicted.wrapping_add(difference as i16))
        };
        let vector = MotionVector {
            x: component(predicted.x)?,
            y: component(predicted.y)?,
        };
        for y in part.y..part.y + part.height {
            *done |= ((1 << part.width) - 1) << (y * 4 + part.x);
        }
        self.apply(address, current, part, vector)
    }

    /// Stores a motion vector and predicts the samples with it.
    fn apply(
        &mut self,
        address: usize,
        current: &mut Macroblock,
        part: Partition,
        vector: MotionVector,
    ) -> Result<()> {
        for y in part.y..part.y + part.height {
            current.vectors[y * 4 + part.x..][..part.width].fill(vector);
        }
        let index = current.ref_idx[part.y / 2 * 2 + part.x / 2];
        let reference = self.references[index as usize]
            .as_ref()
            .ok_or(Error::Invalid("missing reference picture"))?;
        self.picture.uses_damaged_reference |= reference.damaged;
        let width_in_mbs = self.picture.width_in_mbs;
        let area = Area {
            x: address % width_in_mbs * 16 + part.x * 4,
            y: address / width_in_mbs * 16 + part.y * 4,
            width: part.width * 4,
            height: part.height * 4,
        };
        let stride = self.picture.stride(0);
        inter::predict(
            &mut self.picture.planes,
            &reference.planes,
            stride,
            area,
            vector,
        );
        Ok(())
    }

    /// Clause 8.4.1.3. `siblings` are all the partitions of a macroblock that
    /// is split in two, which have a preferred neighbour each.
    fn predict_vector(
        &self,
        neighbours: &Neighbours,
        current: &Macroblock,
        done: u16,
        part: Partition,
        siblings: &[Partition],
    ) -> MotionVector {
        let (x, y) = (part.x as isize, part.y as isize);
        let at = |x, y| self.motion_at(neighbours, current, done, x, y);
        let a = at(x - 1, y);
        let b = at(x, y - 1);
        let c = at(x + part.width as isize, y - 1).or_else(|| at(x - 1, y - 1));
        let wanted = current.ref_idx[part.y / 2 * 2 + part.x / 2];

        if siblings.len() == 2 {
            let preferred = match (part.width, part.x, part.y) {
                (4, _, 0) => b,
                (4, _, _) => a,
                (_, 0, _) => a,
                _ => c,
            };
            if let Some((index, vector)) = preferred {
                if index == wanted {
                    return vector;
                }
            }
        }
        if let (Some((_, vector)), None, None) = (a, b, c) {
            return vector;
        }
        let candidates = [a, b, c].map(|m| m.unwrap_or((-1, MotionVector::default())));
        let mut matching = candidates.iter().filter(|(index, _)| *index == wanted);
        if let (Some((_, vector)), None) = (matching.next(), matching.next()) {
            return *vector;
        }
        let median = |[a, b, c]: [i16; 3]| a.min(b).max(a.max(b).min(c));
        MotionVector {
            x: median(candidates.map(|(_, v)| v.x)),
            y: median(candidates.map(|(_, v)| v.y)),
        }
    }

    /// Motion of the 4x4 block at (`x`, `y`) relative to the macroblock, or
    /// `None` if it is not available (clause 6.4.11.7).
    fn motion_at(
        &self,
        neighbours: &Neighbours,
        current: &Macroblock,
        done: u16,
        x: isize,
        y: isize,
    ) -> Option<NeighbourMotion> {
        let block = (y & 3) as usize * 4 + (x & 3) as usize;
        let macroblock = match (x, y) {
            (..0, ..0) => neighbours.d,
            (0..4, ..0) => neighbours.b,
            (_, ..0) => neighbours.c,
            (..0, _) => neighbours.a,
            _ => {
                let available = x < 4 && done >> block & 1 == 1;
                return available.then(|| current.motion(block));
            }
        };
        Some(self.picture.macroblocks[macroblock?].motion(block))
    }
}

impl Macroblock {
    fn motion(&self, block: usize) -> NeighbourMotion {
        (
            self.ref_idx[block / 8 * 2 + block % 4 / 2],
            self.vectors[block],
        )
    }
}

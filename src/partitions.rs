//! Data partitioning: slices in up to three parts, so that the most important one can be
//! sent with more care (clause 7.3.2.9). Without the others, motion and prediction modes
//! are still there.

use crate::bits::BitReader;
use crate::error::{Error, Result};
use crate::pps::Pps;

/// The parts of a slice besides partition A, which has everything but the levels.
#[derive(Debug, Default)]
pub(crate) struct Partitions {
    /// `slice_id`
    pub id: u32,
    /// Partition B with the levels of intra macroblocks, and partition C with those of
    /// inter macroblocks. A part that the slice has no use for does not come.
    pub parts: [Option<Part>; 2],
}

#[derive(Debug)]
pub(crate) struct Part {
    rbsp: Vec<u8>,
    /// Position of the first level in bits.
    start: usize,
}

impl Part {
    /// `slice_id`, which comes first.
    pub fn peek_id(rbsp: &[u8]) -> Result<u32> {
        BitReader::new(rbsp).ue()
    }

    /// Reads what comes before the levels, and returns the part with its
    /// `redundant_pic_cnt`.
    pub fn parse(rbsp: Vec<u8>, pps: &Pps) -> Result<(Part, u8)> {
        let mut reader = BitReader::new(&rbsp);
        reader.ue()?;
        let redundant_pic_cnt = match pps.redundant_pic_cnt_present_flag {
            true => reader.ue_max(127, "redundant_pic_cnt")? as u8,
            false => 0,
        };
        let start = reader.position();
        Ok((Part { rbsp, start }, redundant_pic_cnt))
    }

    fn reader(&self) -> Result<BitReader<'_>> {
        let mut reader = BitReader::new(&self.rbsp);
        reader.skip(self.start as u32)?;
        Ok(reader)
    }
}

/// Where the levels of a slice in partitions come from.
pub(crate) struct LevelReaders<'a> {
    /// For intra macroblocks and for inter macroblocks. `None` where there is nothing or
    /// no way to go on.
    readers: [Option<BitReader<'a>>; 2],
    /// Whether levels were missing, for both kinds.
    pub are_lost: [bool; 2],
}

impl<'a> LevelReaders<'a> {
    pub fn new(partitions: &'a Partitions) -> LevelReaders<'a> {
        let reader = |part: &'a Option<Part>| part.as_ref()?.reader().ok();
        LevelReaders {
            readers: partitions.parts.each_ref().map(reader),
            are_lost: [false; 2],
        }
    }

    /// Takes a reader, which has to come back with [`LevelReaders::put_back`] unless there
    /// was an error. Then the rest of the partition is lost.
    pub fn take(&mut self, is_intra: bool) -> Option<BitReader<'a>> {
        let which = usize::from(!is_intra);
        let reader = self.readers[which].take();
        self.are_lost[which] = true;
        reader
    }

    pub fn put_back(&mut self, is_intra: bool, reader: BitReader<'a>) {
        let which = usize::from(!is_intra);
        self.readers[which] = Some(reader);
        self.are_lost[which] = false;
    }
}

/// The error for levels that cannot be read because others before them are lost. It does
/// not leave the slice.
pub(crate) const LOST: Error = Error::Invalid("data partition");

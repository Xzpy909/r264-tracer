//! Decoding a whole picture, on this thread or on another one.

use std::sync::Arc;

use crate::bits::BitReader;
use crate::dpb::Reference;
use crate::error::Result;
use crate::layers::LayerJob;
use crate::macroblock;
use crate::partitions::Partitions;
use crate::picture::Picture;
use crate::pool::Work;
use crate::pps::Pps;
use crate::shared::{Publisher, SharedPicture, join_fields};
use crate::slice::SliceHeader;
use crate::slice_context::SliceContext;
use crate::slice_groups::GroupMap;

/// All that is needed to decode the macroblocks of a slice.
pub(crate) struct Slice {
    pub header: SliceHeader,
    pub pps: Arc<Pps>,
    pub context: SliceContext,
    /// For field macroblocks in a frame, the top field first.
    pub field_contexts: Option<Box<[SliceContext; 2]>>,
    /// `None` when there is a single slice group.
    pub groups: Option<GroupMap>,
    pub rbsp: Vec<u8>,
    /// Position of the slice data in bits.
    pub start: usize,
    /// If the slice is in data partitions: those besides the first.
    pub partitions: Option<Partitions>,
}

impl Slice {
    pub fn decode(&self, picture: &mut Picture) -> Result<()> {
        let mut reader = BitReader::new(&self.rbsp);
        reader.skip(self.start as u32)?;
        let result = macroblock::decode_slice(picture, self, reader);
        if result.is_err() {
            picture.mark_damaged_slice();
        }
        result
    }

    /// Whether its macroblocks are where the previous slice ends, and there to stay.
    fn is_in_order(&self) -> bool {
        self.groups.is_none() && self.header.redundant_pic_cnt == 0 && self.partitions.is_none()
    }
}

/// A picture whose slices have all arrived.
pub(crate) struct Job {
    pub picture: Picture,
    /// Slices that are not decoded yet.
    pub slices: Vec<Slice>,
    /// Pictures that can help to conceal losses, the best one first.
    pub references: Vec<Reference>,
    /// If the picture is the second field of a frame: the frame and the first
    /// field.
    pub frame: Option<HalfFrame>,
    /// Instead of slices, for SVC streams.
    pub layers: Option<LayerJob>,
}

/// A frame of which only one field has arrived.
pub(crate) struct HalfFrame {
    pub frame: Publisher,
    pub field: Arc<SharedPicture>,
    /// Which one it is.
    pub parity: usize,
}

impl HalfFrame {
    /// Completes the frame with the other field, if there is one.
    pub fn complete(self, other: Option<Arc<SharedPicture>>) {
        let mut fields = [Some(self.field), other];
        if self.parity == 1 {
            fields.swap(0, 1);
        }
        join_fields(self.frame, fields);
    }
}

/// Work for a thread.
pub(crate) enum Task {
    Decode(Box<Job>),
    /// For a frame whose other field never came.
    Complete(HalfFrame),
}

impl Work for Task {
    /// After a panic, which would be a bug, the picture is grey.
    fn run(self) {
        match self {
            Task::Decode(job) => job.run(),
            Task::Complete(half) => half.complete(None),
        }
    }
}

impl Job {
    fn run(self) {
        let Job {
            mut picture,
            slices,
            references,
            frame,
            layers,
        } = self;
        if let Some(layers) = layers {
            layers.run(&mut picture);
        }
        let starts: Vec<_> = slices
            .iter()
            .map(|slice| picture.start_of(&slice.header))
            .collect();
        if slices.iter().all(Slice::is_in_order) && starts.windows(2).all(|pair| pair[0] < pair[1])
        {
            picture.publish_early();
        }
        for (i, slice) in slices.iter().enumerate() {
            if slice.header.redundant_pic_cnt > 0 && !picture.needs_copy(&slice.header) {
                continue;
            }
            picture.start_slice(starts[i], starts.get(i + 1).copied());
            // Errors show in the frame, as missing macroblocks.
            let _ = slice.decode(&mut picture);
        }
        let shared = picture.shared();
        picture.finish(&references);
        if let Some(half) = frame {
            half.complete(Some(shared));
        }
    }
}

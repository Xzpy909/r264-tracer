//! The layers of SVC streams, which refine the picture of the lowest one
//! (Annex G).

mod access_unit;
mod geometry;
mod header;
mod macroblock;
mod motion;
mod picture;
mod resample;

pub(crate) use access_unit::{LayerJob, Layers, Pending, pair_fields};
pub(crate) use geometry::Area;
pub(crate) use header::{BaseOperation, LayerSlice, LayerSps};
pub(crate) use macroblock::LayerPart;

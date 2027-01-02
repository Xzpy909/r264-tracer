//! Errors in fine detail are harder to see than others. So its coefficients get larger steps
//! between levels, and its errors count less when ways to code something are compared.

use crate::sps::{ScalingList, ScalingMatrix};
use crate::transform::{ZIGZAG_4X4, ZIGZAG_8X8};

/// How large the step between two levels is for a coefficient of a 4x4 block, in units of 1/16
/// of what the quantizer says. The place is the sum of its column and its row, so the detail
/// gets finer from one to the next.
const STEPS_4X4: [u8; 7] = [16, 20, 25, 32, 40, 51, 64];

/// The same for an 8x8 block.
const STEPS_8X8: [u8; 15] = [16, 18, 20, 22, 24, 26, 29, 32, 35, 39, 43, 48, 52, 58, 64];

const fn step_4x4(at: usize) -> u8 {
    STEPS_4X4[at / 4 + at % 4]
}

const fn step_8x8(at: usize) -> u8 {
    STEPS_8X8[at / 8 + at % 8]
}

/// Tells decoders about these steps.
pub(super) fn scaling_matrix() -> ScalingMatrix {
    let mut matrix = ScalingMatrix {
        lists_4x4: [const { ScalingList::FallBack }; 6],
        lists_8x8: [const { ScalingList::FallBack }; 6],
    };
    // The first ones for intra and for inter macroblocks. Those of chroma fall back to them.
    for first in [0, 3] {
        matrix.lists_4x4[first] = ScalingList::Explicit(ZIGZAG_4X4.map(step_4x4));
    }
    for first in [0, 1] {
        matrix.lists_8x8[first] = ScalingList::Explicit(ZIGZAG_8X8.map(step_8x8));
    }
    matrix
}

/// How much the square of an error in a coefficient of a 4x4 block counts, in raster order.
pub(super) fn weight_4x4(at: usize) -> f32 {
    16.0 / f32::from(step_4x4(at))
}

/// The same for an 8x8 block.
pub(super) fn weight_8x8(at: usize) -> f32 {
    16.0 / f32::from(step_8x8(at))
}

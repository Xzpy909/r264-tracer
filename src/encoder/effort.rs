//! How much time the encoder takes to make streams small.

/// What the search for the best way to code a picture looks at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Effort {
    /// Whether the motion search compares more places, and always with a transform.
    pub searches_thoroughly: bool,
    /// How many pictures are searched at most in P slices, and in each list of B slices.
    pub references: [usize; 2],
    /// How often the vectors of a prediction from both lists are refined.
    pub both_rounds: usize,
    /// The ways to divide a macroblock that are tried after the whole: 3 stands for 8x8
    /// blocks, 1 and 2 for halves.
    pub shapes: &'static [usize],
    /// Whether 8x8 blocks in P slices are divided further.
    pub divides: bool,
    /// Whether Intra 4x4 is tried in P and B slices. In I slices it always is.
    pub has_intra_4x4: bool,
    /// Whether the places of P-frames come from a comparison of all possible ones.
    pub compares_groups: bool,
}

/// For each speed. Among the ways to save time, those that do so at the smallest loss come
/// first. This was found by comparing sizes at the same SSIMULACRA2 and Butteraugli
/// scores.
pub(super) const EFFORTS: [Effort; 5] = {
    let slowest = Effort {
        searches_thoroughly: true,
        references: [16; 2],
        both_rounds: 2,
        shapes: &[3, 1, 2],
        divides: true,
        has_intra_4x4: true,
        compares_groups: true,
    };
    let slow = Effort {
        searches_thoroughly: false,
        references: [16, 1],
        both_rounds: 1,
        ..slowest
    };
    let medium = Effort {
        compares_groups: false,
        ..slow
    };
    let fast = Effort {
        shapes: &[3],
        divides: false,
        has_intra_4x4: false,
        ..medium
    };
    let fastest = Effort {
        shapes: &[],
        ..fast
    };
    [slowest, slow, medium, fast, fastest]
};

impl Effort {
    /// For the first of two passes, in which only the sizes of pictures matter, and those
    /// only roughly.
    pub const ROUGH: Effort = Effort {
        references: [1; 2],
        ..EFFORTS[EFFORTS.len() - 1]
    };
}

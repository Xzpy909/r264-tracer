//! How much time the encoder takes to make streams small.

/// What the search for the best way to code a picture looks at.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Effort {
    /// How many pictures of each list are searched at most.
    pub references: usize,
    /// The ways to divide a macroblock that are tried after the whole: 3 stands for 8x8
    /// blocks, 1 and 2 for halves.
    pub shapes: &'static [usize],
    /// Whether 8x8 blocks in P slices are divided further.
    pub divides: bool,
    /// How often the vectors of a prediction from both lists are refined.
    pub both_rounds: usize,
    /// Distances in quarters of a sample for the last steps of the motion search.
    pub distances: &'static [i32],
}

impl Effort {
    pub const FULL: Effort = Effort {
        references: 16,
        shapes: &[3, 1, 2],
        divides: true,
        both_rounds: 2,
        distances: &[2, 1],
    };
}

//! How much time the encoder takes to make streams small.

use super::lookahead::Role;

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
    /// The pictures that lose their noise. Not those with [`Role::BReference`] that only have
    /// B-frames next to them, because that does not help.
    pub cleans: &'static [Role],
    /// If this is there, levels and macroblocks are chosen by what they really cost, and not
    /// by estimates.
    pub exact: Option<Exact>,
}

/// What is tried to find out what it really costs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Exact {
    /// How high the estimate for a way to predict a macroblock from other pictures can be, in
    /// percent of the lowest one.
    pub within: u32,
    /// The same for Intra 16x16. If that is higher, no intra mode is tried.
    pub intra_within: u32,
    pub transforms: Transforms,
    /// How many modes are tried for each small intra block.
    pub modes: usize,
    /// How often the vectors of the best way are moved by a quarter of a sample, as long as
    /// that helps.
    pub refinements: usize,
}

/// Which of the two transforms are tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Transforms {
    /// Both for each way to predict a macroblock.
    Both,
    /// The one that looks better, and the other one for the best way in the end.
    OtherInTheEnd,
    /// Only the one that looks better.
    Likely,
}

/// For each speed. Among the ways to save time, those that do so at the smallest loss come
/// first. This was found by comparing sizes at the same SSIMULACRA2 and Butteraugli
/// scores.
pub(super) const EFFORTS: [Effort; 6] = {
    let slowest = Effort {
        searches_thoroughly: true,
        references: [16; 2],
        both_rounds: 2,
        shapes: &[3, 1, 2],
        divides: true,
        has_intra_4x4: true,
        compares_groups: true,
        cleans: &[Role::Key, Role::P, Role::BReference],
        exact: Some(Exact {
            within: 125,
            intra_within: 250,
            transforms: Transforms::Both,
            modes: 3,
            refinements: 3,
        }),
    };
    let slower = Effort {
        has_intra_4x4: false,
        exact: Some(Exact {
            within: 110,
            intra_within: 220,
            transforms: Transforms::Both,
            modes: 3,
            refinements: 0,
        }),
        ..slowest
    };
    let medium = Effort {
        searches_thoroughly: false,
        references: [16, 1],
        both_rounds: 1,
        exact: Some(Exact {
            within: 110,
            intra_within: 165,
            transforms: Transforms::OtherInTheEnd,
            modes: 2,
            refinements: 0,
        }),
        ..slower
    };
    let fast = Effort {
        shapes: &[3],
        divides: false,
        exact: Some(Exact {
            within: 100,
            intra_within: 125,
            transforms: Transforms::Likely,
            modes: 1,
            refinements: 0,
        }),
        ..medium
    };
    let faster = Effort {
        shapes: &[],
        compares_groups: false,
        cleans: &[Role::Key, Role::P],
        ..fast
    };
    let fastest = Effort {
        exact: None,
        ..faster
    };
    [slowest, slower, medium, fast, faster, fastest]
};

impl Effort {
    /// For the first of two passes before one with this effort. In that, only the sizes of
    /// pictures matter, and those only roughly. But both have the same groups of pictures.
    pub fn rough(&self) -> Effort {
        Effort {
            references: [1; 2],
            compares_groups: self.compares_groups,
            cleans: self.cleans,
            ..EFFORTS[EFFORTS.len() - 1]
        }
    }

    /// The highest estimate at which a way to predict a macroblock from other pictures is still
    /// tried, given the lowest one.
    pub fn most(&self, lowest: u32) -> u32 {
        percent(lowest, self.exact.map_or(100, |exact| exact.within))
    }

    /// The same for Intra 16x16. Small blocks can be that much better.
    pub fn most_intra(&self, lowest: u32) -> u32 {
        percent(lowest, self.exact.map_or(200, |exact| exact.intra_within))
    }
}

fn percent(value: u32, percent: u32) -> u32 {
    let result = u64::from(value) * u64::from(percent) / 100;
    result.try_into().unwrap_or(u32::MAX)
}

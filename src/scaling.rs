//! Scaling lists (clause 7.4.2.1.1.1) and the factors for transform
//! coefficients that follow from them (8.5.9).

use crate::sps::{ScalingList, ScalingMatrix};
use crate::transform::{ZIGZAG_4X4, ZIGZAG_8X8};

/// Table 7-3, for intra and inter macroblocks.
const DEFAULT_4X4: [[u8; 16]; 2] = [
    [
        6, 13, 13, 20, 20, 20, 28, 28, 28, 28, 32, 32, 32, 37, 37, 42,
    ],
    [
        10, 14, 14, 20, 20, 20, 24, 24, 24, 24, 27, 27, 27, 30, 30, 34,
    ],
];

/// Table 7-4, for intra and inter macroblocks.
const DEFAULT_8X8: [[u8; 64]; 2] = [
    [
        6, 10, 10, 13, 11, 13, 16, 16, 16, 16, 18, 18, 18, 18, 18, 23, 23, 23, 23, 23, 23, 25, 25,
        25, 25, 25, 25, 25, 27, 27, 27, 27, 27, 27, 27, 27, 29, 29, 29, 29, 29, 29, 29, 31, 31, 31,
        31, 31, 31, 33, 33, 33, 33, 33, 36, 36, 36, 36, 38, 38, 38, 40, 40, 42,
    ],
    [
        9, 13, 13, 15, 13, 15, 17, 17, 17, 17, 19, 19, 19, 19, 19, 21, 21, 21, 21, 21, 21, 22, 22,
        22, 22, 22, 22, 22, 24, 24, 24, 24, 24, 24, 24, 24, 25, 25, 25, 25, 25, 25, 25, 27, 27, 27,
        27, 27, 27, 28, 28, 28, 28, 28, 30, 30, 30, 30, 32, 32, 32, 33, 33, 35,
    ],
];

/// `LevelScale4x4` for each `qP % 6`, in raster order.
pub(crate) type Scale4x4 = [[i32; 16]; 6];
/// `LevelScale8x8` for each `qP % 6`, in raster order.
pub(crate) type Scale8x8 = [[i32; 64]; 6];

pub(crate) struct LevelScale {
    /// Y, Cb and Cr of intra macroblocks, then of inter ones.
    pub scale_4x4: [Scale4x4; 6],
    /// Luma of intra macroblocks, then of inter ones. In 4:4:4 the same follows
    /// for Cb and for Cr.
    pub scale_8x8: Vec<Scale8x8>,
}

impl LevelScale {
    /// Takes the scaling matrices of the SPS and the PPS.
    pub fn new(
        sps: Option<&ScalingMatrix>,
        pps: Option<&ScalingMatrix>,
        is_444: bool,
    ) -> LevelScale {
        let mut lists_4x4 = [[16; 16]; 6];
        let mut lists_8x8 = [[16; 64]; 6];
        // What the first list of each kind falls back to: the default lists,
        // unless a PPS follows an SPS that has a matrix itself.
        let mut first_4x4 = DEFAULT_4X4;
        let mut first_8x8 = DEFAULT_8X8;
        for matrix in [sps, pps].into_iter().flatten() {
            for i in 0..6 {
                let kind = i / 3;
                let fall_back = match i % 3 {
                    0 => first_4x4[kind],
                    _ => lists_4x4[i - 1],
                };
                lists_4x4[i] = choose(&matrix.lists_4x4[i], &DEFAULT_4X4[kind], &fall_back);
            }
            for i in 0..6 {
                let kind = i % 2;
                let fall_back = match i / 2 {
                    0 => first_8x8[kind],
                    _ => lists_8x8[i - 2],
                };
                lists_8x8[i] = choose(&matrix.lists_8x8[i], &DEFAULT_8X8[kind], &fall_back);
            }
            first_4x4 = [lists_4x4[0], lists_4x4[3]];
            first_8x8 = [lists_8x8[0], lists_8x8[1]];
        }
        LevelScale {
            scale_4x4: lists_4x4.map(|list| level_scale_4x4(&list)),
            scale_8x8: lists_8x8[..if is_444 { 6 } else { 2 }]
                .iter()
                .map(level_scale_8x8)
                .collect(),
        }
    }

    /// For Y, Cb or Cr as a picture of its own: puts what is for that plane in the place
    /// of what is for luma. Needs all lists of 4:4:4.
    pub fn select_plane(&mut self, plane: usize) {
        for kind in [0, 3] {
            self.scale_4x4[kind] = self.scale_4x4[kind + plane];
        }
        for kind in [0, 1] {
            self.scale_8x8[kind] = self.scale_8x8[kind + 2 * plane];
        }
    }
}

fn choose<const N: usize>(
    list: &ScalingList<N>,
    default: &[u8; N],
    fall_back: &[u8; N],
) -> [u8; N] {
    match list {
        ScalingList::FallBack => *fall_back,
        ScalingList::Default => *default,
        ScalingList::Explicit(values) => *values,
    }
}

fn level_scale_4x4(list: &[u8; 16]) -> Scale4x4 {
    const NORM_ADJUST: [[i32; 3]; 6] = [
        [10, 16, 13],
        [11, 18, 14],
        [13, 20, 16],
        [14, 23, 18],
        [16, 25, 20],
        [18, 29, 23],
    ];
    NORM_ADJUST.map(|norm| {
        let mut scale = [0; 16];
        for (&weight, &at) in list.iter().zip(&ZIGZAG_4X4) {
            let class = match (at / 4 % 2, at % 2) {
                (0, 0) => 0,
                (1, 1) => 1,
                _ => 2,
            };
            scale[at] = i32::from(weight) * norm[class];
        }
        scale
    })
}

fn level_scale_8x8(list: &[u8; 64]) -> Scale8x8 {
    const NORM_ADJUST: [[i32; 6]; 6] = [
        [20, 18, 32, 19, 25, 24],
        [22, 19, 35, 21, 28, 26],
        [26, 23, 42, 24, 33, 31],
        [28, 25, 45, 26, 35, 33],
        [32, 28, 51, 30, 40, 38],
        [36, 32, 58, 34, 46, 43],
    ];
    NORM_ADJUST.map(|norm| {
        let mut scale = [0; 64];
        for (&weight, &at) in list.iter().zip(&ZIGZAG_8X8) {
            let class = match (at / 8 % 4, at % 4) {
                (0, 0) => 0,
                (1 | 3, 1 | 3) => 1,
                (2, 2) => 2,
                (0, 1 | 3) | (1 | 3, 0) => 3,
                (0, 2) | (2, 0) => 4,
                _ => 5,
            };
            scale[at] = i32::from(weight) * norm[class];
        }
        scale
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matrix() -> ScalingMatrix {
        ScalingMatrix {
            lists_4x4: [const { ScalingList::FallBack }; 6],
            lists_8x8: [const { ScalingList::FallBack }; 6],
        }
    }

    /// The first factors, which belong to the first weights, over their norms.
    fn first_weights(scale: &LevelScale) -> ([i32; 6], [i32; 6]) {
        (
            scale.scale_4x4.map(|s| s[0][0] / 10),
            std::array::from_fn(|i| scale.scale_8x8[i][0][0] / 20),
        )
    }

    #[test]
    fn lists_fall_back() {
        let flat = LevelScale::new(None, None, true);
        assert_eq!(first_weights(&flat), ([16; 6], [16; 6]));

        // Rule set A: the default lists.
        let mut sps = matrix();
        sps.lists_4x4[1] = ScalingList::Explicit([40; 16]);
        let expected = ([6, 40, 40, 10, 10, 10], [6, 9, 6, 9, 6, 9]);
        let scale = LevelScale::new(Some(&sps), None, true);
        assert_eq!(first_weights(&scale), expected);
        let scale = LevelScale::new(None, Some(&sps), true);
        assert_eq!(first_weights(&scale), expected);

        // Rule set B: those of the SPS, but only for the first of each kind.
        sps.lists_4x4[0] = ScalingList::Explicit([50; 16]);
        sps.lists_8x8[1] = ScalingList::Explicit([60; 64]);
        let mut pps = matrix();
        pps.lists_8x8[3] = ScalingList::Explicit([80; 64]);
        pps.lists_4x4[4] = ScalingList::Default;
        pps.lists_4x4[5] = ScalingList::Explicit([70; 16]);
        let scale = LevelScale::new(Some(&sps), Some(&pps), true);
        let expected = ([50, 50, 50, 10, 10, 70], [6, 60, 6, 80, 6, 80]);
        assert_eq!(first_weights(&scale), expected);
        let scale = LevelScale::new(Some(&sps), Some(&pps), false);
        assert_eq!(scale.scale_8x8.len(), 2);
    }
}

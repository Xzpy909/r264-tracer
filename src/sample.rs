//! Samples of 8 bits, and of 9 or 10 bits, which take up 16.

/// The most bits per sample that the arithmetic has room for.
pub(crate) const MAX_BIT_DEPTH: u8 = 10;

/// `BitDepthY` and `BitDepthC`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct BitDepths {
    pub luma: u8,
    pub chroma: u8,
}

impl BitDepths {
    pub fn of_plane(self, plane: usize) -> u8 {
        if plane == 0 { self.luma } else { self.chroma }
    }

    /// Whether every sample fits in a byte.
    pub fn is_eight(self) -> bool {
        self.luma == 8 && self.chroma == 8
    }
}

/// `QpBdOffset`: how far the quantizer goes below 0.
pub(crate) fn qp_offset(depth: u8) -> i8 {
    6 * (depth as i8 - 8)
}

/// Medium grey, which stands for samples that are not known.
pub(crate) fn grey(depth: u8) -> u16 {
    1 << (depth - 1)
}

/// Samples of a coded picture or a part of it, before cropping: Y, Cb, Cr.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Planes {
    /// For 8 bits in all planes.
    Eight([Vec<u8>; 3]),
    /// For anything above.
    Sixteen([Vec<u16>; 3]),
}

/// Evaluates an expression with the planes of either kind.
macro_rules! with_planes {
    ($planes:expr, $name:ident => $body:expr) => {
        match $planes {
            $crate::sample::Planes::Eight($name) => $body,
            $crate::sample::Planes::Sixteen($name) => $body,
        }
    };
}
pub(crate) use with_planes;

impl Planes {
    /// Grey planes for a number of luma samples.
    pub fn grey(luma_size: usize, depths: BitDepths) -> Planes {
        let sizes = [luma_size, luma_size / 4, luma_size / 4];
        if depths.is_eight() {
            Planes::Eight(sizes.map(|size| vec![grey(8) as u8; size]))
        } else {
            Planes::Sixteen([0, 1, 2].map(|plane| vec![grey(depths.of_plane(plane)); sizes[plane]]))
        }
    }
}

/// A sample as it is stored.
pub(crate) trait Sample:
    Copy + Default + Ord + Into<u16> + Into<i32> + Into<u32> + 'static
{
    /// Has room for the sums of the 6-tap filter.
    type Sum: Copy + Default + Into<i32>;

    /// The planes, which have to be of this type.
    fn planes(planes: &Planes) -> &[Vec<Self>; 3];

    /// The bit depth. For bytes this is a constant, which makes code faster.
    fn depth(depth: u8) -> u8;

    /// Drops the bits that do not fit.
    fn truncate(value: i32) -> Self;

    /// Limits a value to the range of samples.
    #[inline(always)]
    fn clip(value: i32, depth: u8) -> Self {
        Self::truncate(value.clamp(0, (1 << Self::depth(depth)) - 1))
    }

    fn average(a: Self, b: Self) -> Self;

    fn to_i16(self) -> i16;

    fn from_i16(value: i16) -> Self;

    /// The 6-tap filter of clause 8.4.2.2.1.
    fn six_tap(samples: [Self; 6]) -> Self::Sum;

    /// Rounds the result of the 6-tap filter to a sample.
    fn round(sum: Self::Sum, depth: u8) -> Self;
}

macro_rules! sample {
    ($type:ty, $sum:ty, $planes:ident, $depth:expr) => {
        impl Sample for $type {
            type Sum = $sum;

            #[inline]
            fn planes(planes: &Planes) -> &[Vec<$type>; 3] {
                match planes {
                    Planes::$planes(planes) => planes,
                    _ => unreachable!("references have the bit depth of the picture"),
                }
            }

            #[inline(always)]
            fn depth(depth: u8) -> u8 {
                $depth(depth)
            }

            #[inline(always)]
            fn truncate(value: i32) -> $type {
                value as $type
            }

            #[inline(always)]
            fn average(a: $type, b: $type) -> $type {
                ((u16::from(a) + u16::from(b) + 1) >> 1) as $type
            }

            #[inline(always)]
            fn to_i16(self) -> i16 {
                self as i16
            }

            #[inline(always)]
            fn from_i16(value: i16) -> $type {
                value as $type
            }

            #[inline(always)]
            fn six_tap(samples: [$type; 6]) -> $sum {
                let [a, b, c, d, e, f] = samples.map(<$sum>::from);
                a + f - 5 * (b + e) + 20 * (c + d)
            }

            #[inline(always)]
            fn round(sum: $sum, depth: u8) -> $type {
                ((sum + 16) >> 5).clamp(0, (1 << Self::depth(depth)) - 1) as $type
            }
        }
    };
}

sample!(u8, i16, Eight, |_| 8);
sample!(u16, i32, Sixteen, |depth| depth);

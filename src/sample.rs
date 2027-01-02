//! Samples of 8 bits, and of 9 to 14 bits, which take up 16.

use crate::frame::ChromaFormat;

/// How the samples of a picture are laid out.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Format {
    /// `BitDepthY`.
    pub luma_depth: u8,
    /// `BitDepthC`.
    pub chroma_depth: u8,
    /// Pictures without chroma have grey planes as in 4:2:0.
    pub chroma: ChromaFormat,
    /// Whether it is a single plane of a 4:4:4 picture whose planes are coded on their
    /// own. It is decoded like a picture without chroma.
    pub is_single_plane: bool,
}

impl Format {
    /// Bits per sample of a plane.
    pub fn depth(self, plane: usize) -> u8 {
        if plane == 0 {
            self.luma_depth
        } else {
            self.chroma_depth
        }
    }

    /// The format of the whole, if this is one of several planes.
    pub fn of_all_planes(self) -> Format {
        match self.is_single_plane {
            true => Format {
                chroma: ChromaFormat::Yuv444,
                is_single_plane: false,
                ..self
            },
            false => self,
        }
    }

    /// Whether every sample fits in a byte.
    pub fn is_eight(self) -> bool {
        self.luma_depth == 8 && self.chroma_depth == 8
    }

    /// Whether a plane is luma or coded in the same way, as Cb and Cr are in
    /// 4:4:4.
    #[inline]
    pub fn is_like_luma(self, plane: usize) -> bool {
        plane == 0 || self.chroma == ChromaFormat::Yuv444
    }

    /// How far to shift a horizontal and a vertical position in luma samples
    /// to the right for the one in a plane.
    #[inline]
    pub fn shifts(self, plane: usize) -> (usize, usize) {
        match (plane, self.chroma) {
            (0, _) => (0, 0),
            (_, ChromaFormat::Yuv420) => (1, 1),
            (_, ChromaFormat::Yuv422) => (1, 0),
            (_, ChromaFormat::Yuv444) => (0, 0),
        }
    }

    /// Width and height of a macroblock in a plane.
    #[inline]
    pub fn macroblock_size(self, plane: usize) -> (usize, usize) {
        let (x, y) = self.shifts(plane);
        (16 >> x, 16 >> y)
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
    pub fn grey(luma_size: usize, format: Format) -> Planes {
        let sizes = [0, 1, 2].map(|plane| {
            let (x, y) = format.shifts(plane);
            luma_size >> (x + y)
        });
        if format.is_eight() {
            Planes::Eight(sizes.map(|size| vec![grey(8) as u8; size]))
        } else {
            Planes::Sixteen([0, 1, 2].map(|plane| vec![grey(format.depth(plane)); sizes[plane]]))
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

    /// The average of three samples. The one in the middle counts twice.
    fn average_of_three(a: Self, b: Self, c: Self) -> Self;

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
            fn average_of_three(a: $type, b: $type, c: $type) -> $type {
                // This is rounded down without more bits.
                Self::average((a & c) + ((a ^ c) >> 1), b)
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

//! Logarithms and powers that are good enough for the quantizer. Unlike those of the
//! standard library they are the same everywhere, and the compiler can turn them into
//! vector instructions.

/// The base 2 logarithm of a positive number, with an error below 0.0005.
#[inline(always)]
pub(super) fn log2(value: f32) -> f32 {
    let bits = value.to_bits();
    let exponent = (bits >> 23) as i32 - 127;
    // From 1 to 2.
    let m = f32::from_bits(bits & 0x7f_ffff | 0x3f80_0000);
    let slope = 2.626_229 + m * (-1.774_733 + m * (0.700_751_5 - m * 0.110_030_97));
    exponent as f32 + (m - 1.0) * slope
}

/// 2 to the power of a number between -120 and 120, with a relative error below 0.0002.
#[inline(always)]
pub(super) fn exp2(value: f32) -> f32 {
    // Adding this rounds to an integer, which is then in the lowest bits.
    const LARGE: f32 = 12_582_912.0;
    let rounded = value + LARGE;
    let rest = value - (rounded - LARGE);
    let power = f32::from_bits((rounded.to_bits() << 23).wrapping_add(0x3f80_0000));
    power * (0.999_924_5 + rest * (0.693_105_3 + rest * (0.242_64 + rest * 0.056_005_81)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn close_to_the_real_ones() {
        for i in -120_000..=120_000 {
            let x = i as f32 / 1000.0;
            let power = f64::from(x).exp2();
            assert!((f64::from(exp2(x)) / power - 1.0).abs() < 2e-4, "{x}");
            assert!((log2(power as f32) - x).abs() < 6e-4, "{x}");
        }
        assert_eq!(log2(1.0), 0.0);
    }
}

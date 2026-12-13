// SPDX-License-Identifier: MIT OR Apache-2.0

//! YCbCr to RGB on 8-bit samples, as OpenSlide converts Aperio JPEG 2000 tiles (TIFF compression
//! 33003): their three components are Y, Cb and Cr with no colour transform in the codestream.
//!
//! OpenSlide adds to Y what four tables of Cb and Cr give, then clamps to 0..=255:
//! red `round(1.402 (Cr - 128))`, blue `round(1.772 (Cb - 128))`, green
//! `(round(65536 (0.5 - 0.34414 (Cb - 128))) + round(65536 (-0.71414 (Cr - 128)))) >> 16`.
//! The fixed-point expressions below give exactly the same values for every Cb and Cr (the test
//! checks all of them against the tables), with no table: a vector computes them in its lanes.

/// Red adds `(R_CR * Cr + R_BIAS) >> R_SHIFT` to Y.
pub(crate) const R_CR: i32 = 5743;
/// The rounding half and the `- 128` of Cr, folded: `2^11 - 128 * R_CR`.
pub(crate) const R_BIAS: i32 = (1 << (R_SHIFT - 1)) - 128 * R_CR;
pub(crate) const R_SHIFT: i32 = 12;
/// Blue adds `(B_CB * Cb + B_BIAS) >> B_SHIFT` to Y.
pub(crate) const B_CB: i32 = 29033;
/// `2^13 - 128 * B_CB`.
pub(crate) const B_BIAS: i32 = (1 << (B_SHIFT - 1)) - 128 * B_CB;
pub(crate) const B_SHIFT: i32 = 14;
/// Green adds `(G_CB * Cb + G_CR * Cr + G_BIAS) >> G_SHIFT` to Y.
pub(crate) const G_CB: i32 = -360_857;
pub(crate) const G_CR: i32 = -748_830;
/// OpenSlide's `0.5` (any of 524 294..=524 303 gives its values), then the `- 128` of Cb and Cr.
pub(crate) const G_BIAS: i32 = 524_300 - 128 * (G_CB + G_CR);
pub(crate) const G_SHIFT: i32 = 20;

/// The RGB of one pixel of 8-bit `y`, `cb` and `cr`. The vector kernels compute the same in
/// 32-bit lanes (`crate::native::math::Simd::store_ycbcr_rgb8`).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::inline_always,
    reason = "clamped to 0..=255 before the cast; inlined into the dispatched packing loops"
)]
#[inline(always)]
pub(crate) fn ycbcr_to_rgb([y, cb, cr]: [u8; 3]) -> [u8; 3] {
    let (y, cb, cr) = (i32::from(y), i32::from(cb), i32::from(cr));
    let red = (R_CR * cr + R_BIAS) >> R_SHIFT;
    let green = (G_CB * cb + G_CR * cr + G_BIAS) >> G_SHIFT;
    let blue = (B_CB * cb + B_BIAS) >> B_SHIFT;
    [red, green, blue].map(|delta| (y + delta).clamp(0, 255) as u8)
}

/// `numerator / denominator` rounded half away from zero, exactly (`denominator > 0`).
const fn round_div(numerator: i64, denominator: i64) -> i64 {
    if numerator >= 0 {
        (2 * numerator + denominator) / (2 * denominator)
    } else {
        -((denominator - 2 * numerator) / (2 * denominator))
    }
}

/// The RGB of one pixel of `bits`-bit samples (1 to 16): OpenSlide's formula with the offset
/// `c = 2^(bits - 1)` for Cb and Cr in place of 128, clamped to `0..=2^bits - 1`. Its constants
/// as fractions, rounded exactly: red adds `round(701/500 (Cr - c))`, blue
/// `round(443/250 (Cb - c))`, green `(round(65536 (0.5 - 0.34414 (Cb - c))) +
/// round(65536 (-0.71414 (Cr - c)))) >> 16`. At 8 bits it is [`ycbcr_to_rgb`] (OpenSlide's
/// tables); deeper samples have no reference implementation to match, and where the real
/// product falls exactly halfway between two integers it rounds away from zero, which a
/// floating-point evaluation of the formula may not.
pub(crate) fn ycbcr_to_rgb_deep([y, cb, cr]: [i32; 3], bits: u8) -> [i32; 3] {
    let offset = 1_i64 << (bits - 1);
    let (cb, cr) = (i64::from(cb) - offset, i64::from(cr) - offset);
    let red = round_div(701 * cr, 500);
    let blue = round_div(443 * cb, 250);
    // 65536 * 0.34414 = 70 479 872 / 3125 and 65536 * 0.71414 = 146 255 872 / 3125
    let green_cb = round_div(32_768 * 3125 - 70_479_872 * cb, 3125);
    let green_cr = round_div(-146_255_872 * cr, 3125);
    let green = (green_cb + green_cr) >> 16;
    let max = (1_i64 << bits) - 1;
    [red, green, blue].map(|delta| {
        let value = (i64::from(y) + delta).clamp(0, max);
        i32::try_from(value).unwrap_or(i32::MAX)
    })
}

#[cfg(test)]
mod tests {
    /// How far apart the sampled values of an exhaustive loop are: 1 (every value) natively; under
    /// Miri, which interprets the code hundreds of times slower, a coarse grid that still holds
    /// both ends of the range (`255 = 15 * 17`, `4095 = 15 * 273`, `65535 = 15 * 4369`).
    const fn grid(native: usize, miri: usize) -> usize {
        if cfg!(miri) { miri } else { native }
    }

    use super::{ycbcr_to_rgb, ycbcr_to_rgb_deep};

    /// lamelle's `YcbcrTables::openslide` (crates/lamelle/src/codecs/ycbcr.rs), as it is.
    struct YcbcrTables {
        r: [i32; 256],
        g_cb: [i32; 256],
        g_cr: [i32; 256],
        b: [i32; 256],
    }

    impl YcbcrTables {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        fn openslide() -> YcbcrTables {
            let mut t = YcbcrTables {
                r: [0; 256],
                g_cb: [0; 256],
                g_cr: [0; 256],
                b: [0; 256],
            };
            for v in 0..256 {
                let c = f64::from(v as i32 - 128);
                t.r[v] = (1.402 * c).round() as i32;
                t.g_cb[v] = (65536.0 * (0.5 - 0.34414 * c)).round() as i32;
                t.g_cr[v] = (65536.0 * (-0.71414 * c)).round() as i32;
                t.b[v] = (1.772 * c).round() as i32;
            }
            t
        }

        fn delta(&self, cb: u8, cr: u8) -> [i32; 3] {
            let (cb, cr) = (cb as usize, cr as usize);
            let g = (self.g_cb[cb] + self.g_cr[cr]) >> 16;
            [self.r[cr], g, self.b[cb]]
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        fn rgb(&self, y: i32, cb: u8, cr: u8) -> [u8; 3] {
            self.delta(cb, cr).map(|d| (y + d).clamp(0, 255) as u8)
        }
    }

    /// lamelle's reference formula (`ycbcr_to_rgb` of crates/lamelle/src/codecs/j2k/codestream.rs).
    #[allow(clippy::cast_possible_truncation)]
    fn openslide_formula([y, cb, cr]: [i32; 3]) -> [i32; 3] {
        let (cb, cr) = (f64::from(cb - 128), f64::from(cr - 128));
        let g = ((65536.0 * (0.5 - 0.34414 * cb)).round() as i64
            + (65536.0 * (-0.71414 * cr)).round() as i64)
            >> 16;
        [
            y + (1.402 * cr).round() as i32,
            y + g as i32,
            y + (1.772 * cb).round() as i32,
        ]
    }

    /// Every Y, Cb and Cr: the fixed-point arithmetic gives OpenSlide's tables' bytes.
    #[test]
    fn matches_openslide_tables_everywhere() {
        let tables = YcbcrTables::openslide();
        for cb in (0..=255_u8).step_by(grid(1, 17)) {
            for cr in (0..=255_u8).step_by(grid(1, 17)) {
                let formula = openslide_formula([0, i32::from(cb), i32::from(cr)]);
                assert_eq!(formula, tables.delta(cb, cr), "cb {cb} cr {cr}");
                for y in (0..=255_u8).step_by(grid(1, 5)) {
                    assert_eq!(
                        ycbcr_to_rgb([y, cb, cr]),
                        tables.rgb(i32::from(y), cb, cr),
                        "y {y} cb {cb} cr {cr}"
                    );
                }
            }
        }
    }

    /// The deep formula at 8 bits is OpenSlide's tables too.
    #[test]
    fn deep_at_8_bits_matches_the_tables() {
        for cb in (0..=255_u8).step_by(grid(1, 17)) {
            for cr in (0..=255_u8).step_by(grid(1, 17)) {
                for y in [0_u8, 1, 37, 128, 200, 254, 255] {
                    let deep = ycbcr_to_rgb_deep([y, cb, cr].map(i32::from), 8);
                    assert_eq!(
                        deep,
                        ycbcr_to_rgb([y, cb, cr]).map(i32::from),
                        "{y} {cb} {cr}"
                    );
                }
            }
        }
    }

    /// The formula at `bits` bits in `f64`, as the specification of deeper samples states it.
    #[allow(clippy::cast_possible_truncation)]
    fn deep_f64([y, cb, cr]: [i32; 3], bits: u8) -> [i32; 3] {
        let c = f64::from(1_i32 << (bits - 1));
        let (cb, cr) = (f64::from(cb) - c, f64::from(cr) - c);
        let g = ((65536.0 * (0.5 - 0.34414 * cb)).round() as i64
            + (65536.0 * (-0.71414 * cr)).round() as i64)
            >> 16;
        let max = (1_i32 << bits) - 1;
        [
            y + (1.402 * cr).round() as i32,
            y + g as i32,
            y + (1.772 * cb).round() as i32,
        ]
        .map(|it| it.clamp(0, max))
    }

    /// Ours against [`deep_f64`]: equal, or 1 apart where the real red or blue product is
    /// exactly halfway between two integers (`f64` rounds 1.402 and 1.772, then the product,
    /// so it falls on either side there). Returns how many such ties differed.
    fn check_deep(ycc: [i32; 3], bits: u8) -> usize {
        let ours = ycbcr_to_rgb_deep(ycc, bits);
        let reference = deep_f64(ycc, bits);
        if ours == reference {
            return 0;
        }
        let offset = 1_i64 << (bits - 1);
        let (cb, cr) = (i64::from(ycc[1]) - offset, i64::from(ycc[2]) - offset);
        let red_tie = (701 * cr).rem_euclid(500) == 250;
        let blue_tie = (443 * cb).rem_euclid(250) == 125;
        let near = |k: usize| (ours[k] - reference[k]).abs() <= 1;
        assert!(
            ours[1] == reference[1]
                && (ours[0] == reference[0] || (red_tie && near(0)))
                && (ours[2] == reference[2] || (blue_tie && near(2))),
            "{ycc:?} at {bits} bits: {ours:?} against {reference:?}"
        );
        1
    }

    /// 12 bits: every Cb and Cr, Y in the middle and at both ends (the clamps).
    #[test]
    fn deep_at_12_bits_is_the_formula() {
        let mut ties = 0;
        for cb in (0..4096).step_by(grid(1, 273)) {
            for cr in (0..4096).step_by(grid(1, 273)) {
                for y in [0, 2048, 4095] {
                    ties += check_deep([y, cb, cr], 12);
                }
            }
        }
        assert!(ties < 4096 * 64, "{ties}");
    }

    /// 16 bits: every Cb against a spread of Cr and the reverse, Y in the middle and at both ends.
    #[test]
    fn deep_at_16_bits_is_the_formula() {
        let spread: Vec<i32> = (0..65536)
            .step_by(251)
            .chain([65535, 32767, 32768])
            .collect();
        for full in (0..65536).step_by(grid(1, 4369)) {
            for &other in spread.iter().step_by(grid(1, 17)) {
                for y in [0, 1, 32768, 65534, 65535] {
                    check_deep([y, full, other], 16);
                    check_deep([y, other, full], 16);
                }
            }
        }
    }
}

//! WebAssembly `simd128`: two 128-bit vectors of four lanes, when the module is built with it.
//! It has no fused multiply-add: [`Simd::mul_add`] computes in `f64`, which gives the fused result
//! but in rare lanes, which run lane by lane.

use core::arch::wasm32::*;

use crate::native::math::Simd;

#[derive(Clone, Copy)]
pub(crate) struct Simd128(());

impl Simd128 {
    pub(crate) fn new() -> Self {
        Self(())
    }
}

/// Eight lanes: the low four, then the high four.
#[derive(Clone, Copy)]
pub(crate) struct V(v128, v128);

#[inline(always)]
fn each(a: V, f: impl Fn(v128) -> v128) -> V {
    V(f(a.0), f(a.1))
}

#[inline(always)]
fn both(a: V, b: V, f: impl Fn(v128, v128) -> v128) -> V {
    V(f(a.0, b.0), f(a.1, b.1))
}

/// Lanes `N..` of `a` followed by the first `N` lanes of `b` (`N` < 4).
#[inline(always)]
fn ext<const N: usize>(a: v128, b: v128) -> v128 {
    match N {
        0 => a,
        1 => i32x4_shuffle::<1, 2, 3, 4>(a, b),
        2 => i32x4_shuffle::<2, 3, 4, 5>(a, b),
        _ => i32x4_shuffle::<3, 4, 5, 6>(a, b),
    }
}

/// [`crate::native::color::round_to_u8`] of four samples, one value per 32-bit lane.
#[inline(always)]
fn quantize_u8(value: v128) -> v128 {
    let zero = f32x4_splat(0.0);
    // NaN and negatives to 0 (an ordered compare is false for NaN), then at most 255.
    let value = v128_and(value, f32x4_ge(value, zero));
    let value = f32x4_pmin(f32x4_splat(255.0), value);
    let floor = f32x4_floor(value);
    let up = f32x4_ge(f32x4_sub(value, floor), f32x4_splat(0.5));
    i32x4_trunc_sat_f32x4(f32x4_add(floor, v128_and(up, f32x4_splat(1.0))))
}

/// `a * b + c` of two lanes in `f64` ([`crate::native::math::mul_add_in_f64`]), and the lanes
/// that land on a tie of `f32`.
#[inline(always)]
fn mul_add_f64x2(a: v128, b: v128, c: v128) -> (v128, v128) {
    let wide = f64x2_add(f64x2_mul(a, b), c);
    let tie = i64x2_eq(
        v128_and(wide, i64x2_splat((1 << 29) - 1)),
        i64x2_splat(1 << 28),
    );
    (f32x4_demote_f64x2_zero(wide), tie)
}

/// [`crate::native::math::mul_add_in_f64`] on four lanes: the result, and a mask of the lanes
/// that need the fused operation instead (non-zero when any does). Those are the ties of `f32`
/// and the results in `0 < |x| <= f32::MIN_POSITIVE`, where `f32` has fewer bits than the tie
/// test assumes. A sum in `f64` that rounds to zero is exact or far from a tie: the product of
/// two `f32` has at most 48 significant bits, and the `f32` it is added to is a multiple of
/// 2^-149, so a sum below 2^-149 that is not exact in `f64` cannot be within 2^-203 of 2^-150.
#[inline(always)]
fn mul_add_in_f64(a: v128, b: v128, c: v128) -> (v128, v128) {
    let low = |x: v128| f64x2_promote_low_f32x4(x);
    let high = |x: v128| f64x2_promote_low_f32x4(i32x4_shuffle::<2, 3, 2, 3>(x, x));
    let (first, first_tie) = mul_add_f64x2(low(a), low(b), low(c));
    let (second, second_tie) = mul_add_f64x2(high(a), high(b), high(c));
    let narrow = i32x4_shuffle::<0, 1, 4, 5>(first, second);
    // 0 < |narrow| <= f32::MIN_POSITIVE, as integers: the bits minus one below its bits
    let tiny = u32x4_lt(
        i32x4_sub(f32x4_abs(narrow), i32x4_splat(1)),
        u32x4_splat(f32::MIN_POSITIVE.to_bits()),
    );
    (narrow, v128_or(v128_or(first_tie, second_tie), tiny))
}

/// [`Simd::mul_add`] lane by lane with [`f32::mul_add`]: the rare vectors with a lane that
/// [`mul_add_in_f64`] cannot round.
#[cold]
#[inline(never)]
fn mul_add_fused(a: V, b: V, c: V) -> V {
    let simd = Simd128::new();
    let (a, b, c) = (simd.to_array(a), simd.to_array(b), simd.to_array(c));
    let lanes: [f32; 8] = core::array::from_fn(|i| a[i].mul_add(b[i], c[i]));
    simd.load(&lanes)
}

#[allow(
    clippy::inline_always,
    reason = "single vector operations, inlined into the dispatched kernels"
)]
impl Simd for Simd128 {
    type F = V;

    #[inline(always)]
    fn load(self, slice: &[f32]) -> V {
        let lanes: &[f32; 8] = slice[..8].try_into().unwrap_or_else(|_| unreachable!());
        V(
            f32x4(lanes[0], lanes[1], lanes[2], lanes[3]),
            f32x4(lanes[4], lanes[5], lanes[6], lanes[7]),
        )
    }
    #[inline(always)]
    fn splat(self, value: f32) -> V {
        V(f32x4_splat(value), f32x4_splat(value))
    }
    #[inline(always)]
    fn store(self, value: V, slice: &mut [f32]) {
        slice[..8].copy_from_slice(&self.to_array(value));
    }
    #[inline(always)]
    fn to_array(self, value: V) -> [f32; 8] {
        [
            f32x4_extract_lane::<0>(value.0),
            f32x4_extract_lane::<1>(value.0),
            f32x4_extract_lane::<2>(value.0),
            f32x4_extract_lane::<3>(value.0),
            f32x4_extract_lane::<0>(value.1),
            f32x4_extract_lane::<1>(value.1),
            f32x4_extract_lane::<2>(value.1),
            f32x4_extract_lane::<3>(value.1),
        ]
    }
    #[inline(always)]
    fn add(self, a: V, b: V) -> V {
        both(a, b, |a, b| f32x4_add(a, b))
    }
    #[inline(always)]
    fn sub(self, a: V, b: V) -> V {
        both(a, b, |a, b| f32x4_sub(a, b))
    }
    #[inline(always)]
    fn mul(self, a: V, b: V) -> V {
        both(a, b, |a, b| f32x4_mul(a, b))
    }
    #[inline(always)]
    fn div(self, a: V, b: V) -> V {
        both(a, b, |a, b| f32x4_div(a, b))
    }
    #[inline(always)]
    fn mul_add(self, a: V, b: V, c: V) -> V {
        let (low, low_risky) = mul_add_in_f64(a.0, b.0, c.0);
        let (high, high_risky) = mul_add_in_f64(a.1, b.1, c.1);
        if v128_any_true(v128_or(low_risky, high_risky)) {
            return mul_add_fused(a, b, c);
        }
        V(low, high)
    }
    #[inline(always)]
    fn floor(self, a: V) -> V {
        each(a, |a| f32x4_floor(a))
    }
    #[inline(always)]
    fn round_ties_even(self, a: V) -> V {
        each(a, |a| f32x4_nearest(a))
    }
    #[inline(always)]
    fn min(self, a: V, b: V) -> V {
        both(a, b, |a, b| {
            v128_bitselect(b, a, v128_or(f32x4_lt(b, a), f32x4_ne(a, a)))
        })
    }
    #[inline(always)]
    fn max(self, a: V, b: V) -> V {
        both(a, b, |a, b| {
            v128_bitselect(b, a, v128_or(f32x4_gt(b, a), f32x4_ne(a, a)))
        })
    }
    #[inline(always)]
    fn zip_low(self, a: V, b: V) -> V {
        V(
            i32x4_shuffle::<0, 4, 1, 5>(a.0, b.0),
            i32x4_shuffle::<2, 6, 3, 7>(a.0, b.0),
        )
    }
    #[inline(always)]
    fn zip_high(self, a: V, b: V) -> V {
        V(
            i32x4_shuffle::<0, 4, 1, 5>(a.1, b.1),
            i32x4_shuffle::<2, 6, 3, 7>(a.1, b.1),
        )
    }
    #[inline(always)]
    fn deinterleave(self, a: V, b: V) -> (V, V) {
        (
            V(
                i32x4_shuffle::<0, 2, 4, 6>(a.0, a.1),
                i32x4_shuffle::<0, 2, 4, 6>(b.0, b.1),
            ),
            V(
                i32x4_shuffle::<1, 3, 5, 7>(a.0, a.1),
                i32x4_shuffle::<1, 3, 5, 7>(b.0, b.1),
            ),
        )
    }
    #[inline(always)]
    fn slide<const SHIFT: usize>(self, a: V, b: V) -> V {
        match SHIFT {
            0 => a,
            1 => V(ext::<1>(a.0, a.1), ext::<1>(a.1, b.0)),
            2 => V(ext::<2>(a.0, a.1), ext::<2>(a.1, b.0)),
            3 => V(ext::<3>(a.0, a.1), ext::<3>(a.1, b.0)),
            4 => V(a.1, b.0),
            5 => V(ext::<1>(a.1, b.0), ext::<1>(b.0, b.1)),
            6 => V(ext::<2>(a.1, b.0), ext::<2>(b.0, b.1)),
            _ => V(ext::<3>(a.1, b.0), ext::<3>(b.0, b.1)),
        }
    }
    #[inline(always)]
    fn store_rgb8(self, rgb: [V; 3], out: &mut [u8; 24]) {
        store_bytes(rgb.map(|it| each(it, quantize_u8)), out);
    }
    #[inline(always)]
    fn store_ycbcr_rgb8(self, [y, cb, cr]: [V; 3], out: &mut [u8; 24]) {
        use crate::native::ycbcr::{
            B_BIAS, B_CB, B_SHIFT, G_BIAS, G_CB, G_CR, G_SHIFT, R_BIAS, R_CR, R_SHIFT,
        };
        let (y, cb, cr) = (
            each(y, quantize_u8),
            each(cb, quantize_u8),
            each(cr, quantize_u8),
        );
        let times = |a: v128, k: i32| i32x4_mul(a, i32x4_splat(k));
        let shift = |a: v128, bias: i32, by: i32| {
            i32x4_shr(i32x4_add(a, i32x4_splat(bias)), by.unsigned_abs())
        };
        let red = each(cr, |cr| shift(times(cr, R_CR), R_BIAS, R_SHIFT));
        let green = both(cb, cr, |cb, cr| {
            shift(i32x4_add(times(cb, G_CB), times(cr, G_CR)), G_BIAS, G_SHIFT)
        });
        let blue = each(cb, |cb| shift(times(cb, B_CB), B_BIAS, B_SHIFT));
        // y + delta; the narrowing of `store_bytes` saturates to 0..=255
        store_bytes(
            [red, green, blue].map(|delta| both(y, delta, |a, b| i32x4_add(a, b))),
            out,
        );
    }
}

/// Eight pixels, their R, G and B in the 32-bit lanes of `rgb` (saturated to 0..=255),
/// interleaved into `out`.
#[inline(always)]
fn store_bytes(rgb: [V; 3], out: &mut [u8; 24]) {
    let [r, g, b] = rgb.map(|it| {
        // Eight values as bytes 0..8 of a vector, saturated.
        let words = u16x8_narrow_i32x4(it.0, it.1);
        u8x16_narrow_i16x8(words, words)
    });
    // Bytes r0 g0 b0 r1 ...: sixteen from the first eight of each, then the last eight.
    let rg = i8x16_shuffle::<0, 16, 0, 1, 17, 1, 2, 18, 2, 3, 19, 3, 4, 20, 4, 5>(r, g);
    let first = i8x16_shuffle::<0, 1, 16, 3, 4, 17, 6, 7, 18, 9, 10, 19, 12, 13, 20, 15>(rg, b);
    let rg = i8x16_shuffle::<21, 5, 6, 22, 6, 7, 23, 7, 0, 0, 0, 0, 0, 0, 0, 0>(r, g);
    let second = i8x16_shuffle::<0, 21, 2, 3, 22, 5, 6, 23, 0, 0, 0, 0, 0, 0, 0, 0>(rg, b);
    let mut bytes = [0_u8; 16];
    // SAFETY: `bytes` holds the sixteen bytes written; v128 stores are unaligned.
    unsafe { v128_store(bytes.as_mut_ptr().cast(), first) };
    out[..16].copy_from_slice(&bytes);
    // SAFETY: as above.
    unsafe { v128_store(bytes.as_mut_ptr().cast(), second) };
    out[16..].copy_from_slice(&bytes[..8]);
}

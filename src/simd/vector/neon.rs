//! NEON: two 128-bit vectors of four lanes. Every aarch64 processor has it.

use core::arch::aarch64::*;

use crate::native::math::{DequantParams, HtQuadPair, HtQuadPairF32, Simd, ht_window16};

#[derive(Clone, Copy)]
pub(crate) struct Neon(());

impl Neon {
    pub(crate) fn new() -> Self {
        Self(())
    }
}

/// Eight lanes: the low four, then the high four.
#[derive(Clone, Copy)]
pub(crate) struct V(float32x4_t, float32x4_t);

/// `f` on each half.
#[inline(always)]
fn each(a: V, f: impl Fn(float32x4_t) -> float32x4_t) -> V {
    V(f(a.0), f(a.1))
}

/// `f` on each pair of halves.
#[inline(always)]
fn both(a: V, b: V, f: impl Fn(float32x4_t, float32x4_t) -> float32x4_t) -> V {
    V(f(a.0, b.0), f(a.1, b.1))
}

/// Lanes `N..` of `a` followed by the first `N` lanes of `b` (`N` < 4).
#[inline(always)]
fn ext<const N: usize>(a: float32x4_t, b: float32x4_t) -> float32x4_t {
    // SAFETY: NEON (aarch64).
    unsafe {
        match N {
            0 => a,
            1 => vextq_f32::<1>(a, b),
            2 => vextq_f32::<2>(a, b),
            _ => vextq_f32::<3>(a, b),
        }
    }
}

/// [`crate::native::color::round_to_u8`] of four samples, one value per 32-bit lane.
#[inline(always)]
fn quantize_u8(value: float32x4_t) -> uint32x4_t {
    // SAFETY: NEON (aarch64).
    unsafe {
        // NaN and negatives to 0 (an ordered compare is false for NaN), then at most 255.
        let positive = vcgeq_f32(value, vdupq_n_f32(0.0));
        let value = vreinterpretq_f32_u32(vandq_u32(vreinterpretq_u32_f32(value), positive));
        let value = vminq_f32(value, vdupq_n_f32(255.0));
        // Half away from zero: exactly `vcvtaq` on the clamped value.
        vcvtaq_u32_f32(value)
    }
}

/// The samples and `v_n` of one HT quad, and the bits it takes from `window` (16 bytes, the
/// quad's first bit at `bit` of the first byte); the per-quad half of
/// [`crate::native::math::ht_quad_pair_reference`].
#[inline(always)]
fn ht_quad(
    window: &[u8; 16],
    bit: u32,
    inf: u32,
    uq: u32,
    p_shift: i32,
) -> (uint32x4_t, uint32x4_t, u32) {
    // SAFETY: NEON (aarch64) for every operation; the load reads the 16 bytes of `window`.
    unsafe {
        let ones = vdupq_n_u32(u32::MAX);
        let one = vdupq_n_u32(1);
        let zero = vdupq_n_u32(0);
        let inf_v = vdupq_n_u32(inf);
        let lanes = vld1q_s32([4, 5, 6, 7].as_ptr());
        let right = |value: uint32x4_t, count: int32x4_t| vshlq_u32(value, vnegq_s32(count));
        let significant = vsubq_u32(zero, vandq_u32(right(inf_v, lanes), one));
        let emb_k = vandq_u32(right(inf_v, vaddq_s32(lanes, vdupq_n_s32(8))), one);
        let emb_1 = vandq_u32(right(inf_v, vaddq_s32(lanes, vdupq_n_s32(4))), one);
        let m_n = vandq_u32(vsubq_u32(vdupq_n_u32(uq), emb_k), significant);

        // Exclusive prefix sum: the bit offset of each sample.
        let pairs = vaddq_u32(m_n, vextq_u32::<3>(zero, m_n));
        let inclusive = vaddq_u32(pairs, vextq_u32::<2>(zero, pairs));
        let offsets = vextq_u32::<3>(zero, inclusive);
        let total = vgetq_lane_u32::<3>(inclusive);

        let positions = vaddq_u32(offsets, vdupq_n_u32(bit));
        let indices = vaddq_u32(
            vmulq_u32(vshrq_n_u32::<3>(positions), vdupq_n_u32(0x0101_0101)),
            vdupq_n_u32(0x0302_0100),
        );
        let gathered = vreinterpretq_u32_u8(vqtbl1q_u8(
            vld1q_u8(window.as_ptr()),
            vreinterpretq_u8_u32(indices),
        ));
        let ms_val = right(
            gathered,
            vreinterpretq_s32_u32(vandq_u32(positions, vdupq_n_u32(7))),
        );

        let shift = vreinterpretq_s32_u32(m_n);
        let mask = vmvnq_u32(vshlq_u32(ones, shift));
        let e1 = vshlq_u32(emb_1, shift);
        let v_n = vandq_u32(
            vorrq_u32(vorrq_u32(vandq_u32(ms_val, mask), e1), one),
            significant,
        );
        let magnitude = vshlq_u32(vaddq_u32(v_n, vdupq_n_u32(2)), vdupq_n_s32(p_shift));
        let samples = vandq_u32(vorrq_u32(vshlq_n_u32::<31>(ms_val), magnitude), significant);
        (samples, v_n, total)
    }
}

/// [`DequantParams`] on four words.
#[inline(always)]
fn dequantize4(word: uint32x4_t, params: DequantParams) -> float32x4_t {
    // SAFETY: NEON (aarch64).
    unsafe {
        let magnitude = vandq_u32(word, vdupq_n_u32(0x7FFF_FFFF));
        let samples = if params.irreversible_midpoint {
            let scaled = vmulq_n_f32(
                vcvtq_f32_s32(vreinterpretq_s32_u32(magnitude)),
                params.scale,
            );
            let sign = vandq_u32(word, vdupq_n_u32(0x8000_0000));
            vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(scaled), sign))
        } else {
            let shifted = vshlq_u32(magnitude, vdupq_n_s32(-(params.shift as i32)));
            let sign = vshrq_n_s32::<31>(vreinterpretq_s32_u32(word));
            let signed = vsubq_s32(veorq_s32(vreinterpretq_s32_u32(shifted), sign), sign);
            vcvtq_f32_s32(signed)
        };
        vmulq_n_f32(samples, params.step)
    }
}

#[allow(
    clippy::inline_always,
    reason = "single vector operations, inlined into the dispatched kernels"
)]
impl Simd for Neon {
    type F = V;

    #[inline(always)]
    fn load(self, slice: &[f32]) -> V {
        let lanes: &[f32; 8] = slice[..8].try_into().unwrap_or_else(|_| unreachable!());
        // SAFETY: NEON (aarch64); `lanes` holds the eight values read.
        unsafe { V(vld1q_f32(lanes.as_ptr()), vld1q_f32(lanes.as_ptr().add(4))) }
    }
    #[inline(always)]
    fn splat(self, value: f32) -> V {
        // SAFETY: NEON (aarch64).
        let half = unsafe { vdupq_n_f32(value) };
        V(half, half)
    }
    #[inline(always)]
    fn store(self, value: V, slice: &mut [f32]) {
        let lanes: &mut [f32; 8] = (&mut slice[..8])
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        // SAFETY: NEON (aarch64); `lanes` holds the eight values written.
        unsafe {
            vst1q_f32(lanes.as_mut_ptr(), value.0);
            vst1q_f32(lanes.as_mut_ptr().add(4), value.1);
        }
    }
    #[inline(always)]
    fn to_array(self, value: V) -> [f32; 8] {
        let mut lanes = [0.0; 8];
        self.store(value, &mut lanes);
        lanes
    }
    #[inline(always)]
    fn add(self, a: V, b: V) -> V {
        // SAFETY: NEON (aarch64).
        both(a, b, |a, b| unsafe { vaddq_f32(a, b) })
    }
    #[inline(always)]
    fn sub(self, a: V, b: V) -> V {
        // SAFETY: NEON (aarch64).
        both(a, b, |a, b| unsafe { vsubq_f32(a, b) })
    }
    #[inline(always)]
    fn mul(self, a: V, b: V) -> V {
        // SAFETY: NEON (aarch64).
        both(a, b, |a, b| unsafe { vmulq_f32(a, b) })
    }
    #[inline(always)]
    fn div(self, a: V, b: V) -> V {
        // SAFETY: NEON (aarch64).
        both(a, b, |a, b| unsafe { vdivq_f32(a, b) })
    }
    #[inline(always)]
    fn mul_add(self, a: V, b: V, c: V) -> V {
        // SAFETY: NEON (aarch64); `vfmaq_f32(c, a, b)` is `c + a * b` rounded once.
        V(unsafe { vfmaq_f32(c.0, a.0, b.0) }, unsafe {
            vfmaq_f32(c.1, a.1, b.1)
        })
    }
    #[inline(always)]
    fn floor(self, a: V) -> V {
        // SAFETY: NEON (aarch64).
        each(a, |a| unsafe { vrndmq_f32(a) })
    }
    #[inline(always)]
    fn round_ties_even(self, a: V) -> V {
        // SAFETY: NEON (aarch64).
        each(a, |a| unsafe { vrndnq_f32(a) })
    }
    #[inline(always)]
    fn min(self, a: V, b: V) -> V {
        // SAFETY: NEON (aarch64).
        both(a, b, |a, b| unsafe {
            let take_b = vorrq_u32(vcltq_f32(b, a), vmvnq_u32(vceqq_f32(a, a)));
            vbslq_f32(take_b, b, a)
        })
    }
    #[inline(always)]
    fn max(self, a: V, b: V) -> V {
        // SAFETY: NEON (aarch64).
        both(a, b, |a, b| unsafe {
            let take_b = vorrq_u32(vcgtq_f32(b, a), vmvnq_u32(vceqq_f32(a, a)));
            vbslq_f32(take_b, b, a)
        })
    }
    #[inline(always)]
    fn zip_low(self, a: V, b: V) -> V {
        // SAFETY: NEON (aarch64).
        unsafe { V(vzip1q_f32(a.0, b.0), vzip2q_f32(a.0, b.0)) }
    }
    #[inline(always)]
    fn zip_high(self, a: V, b: V) -> V {
        // SAFETY: NEON (aarch64).
        unsafe { V(vzip1q_f32(a.1, b.1), vzip2q_f32(a.1, b.1)) }
    }
    #[inline(always)]
    fn deinterleave(self, a: V, b: V) -> (V, V) {
        // SAFETY: NEON (aarch64).
        unsafe {
            (
                V(vuzp1q_f32(a.0, a.1), vuzp1q_f32(b.0, b.1)),
                V(vuzp2q_f32(a.0, a.1), vuzp2q_f32(b.0, b.1)),
            )
        }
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
        // SAFETY: NEON (aarch64).
        let planes = rgb.map(|it| unsafe {
            let words = vcombine_u16(vmovn_u32(quantize_u8(it.0)), vmovn_u32(quantize_u8(it.1)));
            vmovn_u16(words)
        });
        // SAFETY: NEON (aarch64); `out` holds the 24 bytes written.
        unsafe {
            vst3_u8(
                out.as_mut_ptr(),
                uint8x8x3_t(planes[0], planes[1], planes[2]),
            )
        };
    }
    #[inline(always)]
    fn store_ycbcr_rgb8(self, [y, cb, cr]: [V; 3], out: &mut [u8; 24]) {
        use crate::native::ycbcr::{
            B_BIAS, B_CB, B_SHIFT, G_BIAS, G_CB, G_CR, G_SHIFT, R_BIAS, R_CR, R_SHIFT,
        };
        // Four pixels: their R, G and B, each 0..=255 in a 32-bit lane.
        // SAFETY: NEON (aarch64).
        let half = |y: float32x4_t, cb: float32x4_t, cr: float32x4_t| unsafe {
            let y = vreinterpretq_s32_u32(quantize_u8(y));
            let cb = vreinterpretq_s32_u32(quantize_u8(cb));
            let cr = vreinterpretq_s32_u32(quantize_u8(cr));
            let red = vshrq_n_s32::<R_SHIFT>(vmlaq_n_s32(vdupq_n_s32(R_BIAS), cr, R_CR));
            let green = vshrq_n_s32::<G_SHIFT>(vmlaq_n_s32(
                vmlaq_n_s32(vdupq_n_s32(G_BIAS), cb, G_CB),
                cr,
                G_CR,
            ));
            let blue = vshrq_n_s32::<B_SHIFT>(vmlaq_n_s32(vdupq_n_s32(B_BIAS), cb, B_CB));
            // y + delta, saturated to 0..=255 by the narrowing
            [red, green, blue].map(|delta| vqmovun_s32(vaddq_s32(y, delta)))
        };
        let low = half(y.0, cb.0, cr.0);
        let high = half(y.1, cb.1, cr.1);
        // SAFETY: NEON (aarch64).
        let planes: [uint8x8_t; 3] =
            core::array::from_fn(|c| unsafe { vqmovn_u16(vcombine_u16(low[c], high[c])) });
        // SAFETY: NEON (aarch64); `out` holds the 24 bytes written.
        unsafe {
            vst3_u8(
                out.as_mut_ptr(),
                uint8x8x3_t(planes[0], planes[1], planes[2]),
            )
        };
    }
    const HT_QUAD_PAIR: bool = true;

    #[inline(always)]
    fn dequantize_eight(self, words: [u32; 8], params: DequantParams) -> [f32; 8] {
        let mut out = [0.0_f32; 8];
        // SAFETY: NEON (aarch64); each load and store covers four words of its array.
        unsafe {
            for half in 0..2 {
                let word = vld1q_u32(words.as_ptr().add(4 * half));
                let magnitude = vandq_u32(word, vdupq_n_u32(0x7FFF_FFFF));
                let samples = if params.irreversible_midpoint {
                    let scaled = vmulq_n_f32(
                        vcvtq_f32_s32(vreinterpretq_s32_u32(magnitude)),
                        params.scale,
                    );
                    let sign = vandq_u32(word, vdupq_n_u32(0x8000_0000));
                    vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(scaled), sign))
                } else {
                    let shifted = vshlq_u32(magnitude, vdupq_n_s32(-(params.shift as i32)));
                    let sign = vshrq_n_s32::<31>(vreinterpretq_s32_u32(word));
                    let signed = vsubq_s32(veorq_s32(vreinterpretq_s32_u32(shifted), sign), sign);
                    vcvtq_f32_s32(signed)
                };
                vst1q_f32(
                    out.as_mut_ptr().add(4 * half),
                    vmulq_n_f32(samples, params.step),
                );
            }
        }
        out
    }

    /// The two quads one after the other on four-lane vectors (see
    /// [`crate::native::math::ht_quad_pair_reference`]).
    #[inline(always)]
    fn ht_quad_pair(
        self,
        data: &[u8],
        position: &mut usize,
        inf: [u32; 2],
        uq: [u32; 2],
        p_shift: u32,
    ) -> HtQuadPair {
        let first = *position;
        let (samples0, v_n0, bits0) = ht_quad(
            ht_window16(data, first),
            (first & 7) as u32,
            inf[0],
            uq[0],
            p_shift as i32,
        );
        let second = first.wrapping_add(bits0 as usize);
        let (samples1, v_n1, bits1) = ht_quad(
            ht_window16(data, second),
            (second & 7) as u32,
            inf[1],
            uq[1],
            p_shift as i32,
        );
        *position = second.wrapping_add(bits1 as usize);
        let mut out = HtQuadPair {
            top: [0; 4],
            bottom: [0; 4],
            v_n: [0; 4],
        };
        // SAFETY: NEON (aarch64); each store writes the four words of its array.
        unsafe {
            vst1q_u32(out.top.as_mut_ptr(), vuzp1q_u32(samples0, samples1));
            vst1q_u32(out.bottom.as_mut_ptr(), vuzp2q_u32(samples0, samples1));
            vst1q_u32(out.v_n.as_mut_ptr(), vuzp2q_u32(v_n0, v_n1));
        }
        out
    }

    /// As `ht_quad_pair`, dequantized in the vectors before the rows are stored.
    #[inline(always)]
    fn ht_quad_pair_f32(
        self,
        data: &[u8],
        position: &mut usize,
        inf: [u32; 2],
        uq: [u32; 2],
        p_shift: u32,
        params: DequantParams,
    ) -> HtQuadPairF32 {
        let first = *position;
        let (samples0, v_n0, bits0) = ht_quad(
            ht_window16(data, first),
            (first & 7) as u32,
            inf[0],
            uq[0],
            p_shift as i32,
        );
        let second = first.wrapping_add(bits0 as usize);
        let (samples1, v_n1, bits1) = ht_quad(
            ht_window16(data, second),
            (second & 7) as u32,
            inf[1],
            uq[1],
            p_shift as i32,
        );
        *position = second.wrapping_add(bits1 as usize);
        let (samples0, samples1) = (dequantize4(samples0, params), dequantize4(samples1, params));
        let mut out = HtQuadPairF32 {
            top: [0.0; 4],
            bottom: [0.0; 4],
            v_n: [0; 4],
        };
        // SAFETY: NEON (aarch64); each store writes the four words of its array.
        unsafe {
            vst1q_f32(out.top.as_mut_ptr(), vuzp1q_f32(samples0, samples1));
            vst1q_f32(out.bottom.as_mut_ptr(), vuzp2q_f32(samples0, samples1));
            vst1q_u32(out.v_n.as_mut_ptr(), vuzp2q_u32(v_n0, v_n1));
        }
        out
    }
}

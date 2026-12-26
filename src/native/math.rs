use alloc::vec::Vec;

pub(crate) const SIMD_WIDTH: usize = 8;

/// Number of bits required to represent an unsigned 32-bit magnitude.
///
/// The count is kept in its natural `0..=32` range instead of being
/// calculated in a wider type and narrowed at each call site.
pub(crate) const fn bit_width_u32(mut value: u32) -> u8 {
    let mut bits = 0_u8;
    while value != 0 {
        bits += 1;
        value >>= 1;
    }
    bits
}

/// Smallest exponent whose power of two is at least `value`.
pub(crate) const fn ceil_log2_u32(value: u32) -> u8 {
    if value <= 1 {
        0
    } else {
        bit_width_u32(value - 1)
    }
}

#[allow(
    non_camel_case_types,
    reason = "the name of the vector types of `core::simd`"
)]
mod inner {
    use super::SIMD_WIDTH;
    use core::ops::{Add, AddAssign, DivAssign, Mul, MulAssign, Sub, SubAssign};

    /// An instruction set for eight `f32` lanes: the scalar code ([`ScalarSimd`]) or a vector
    /// backend of `crate::simd`. Every operation gives the scalar code's values, lane by lane,
    /// so the pixels do not depend on the instruction set.
    pub(crate) trait Simd: Copy + Clone + Send + Sync {
        /// Eight lanes.
        type F: Copy;

        /// The first eight values of `slice`.
        fn load(self, slice: &[f32]) -> Self::F;
        fn splat(self, value: f32) -> Self::F;
        /// Into the first eight values of `slice`.
        fn store(self, value: Self::F, slice: &mut [f32]);
        #[allow(dead_code)] // the tests use it
        fn to_array(self, value: Self::F) -> [f32; SIMD_WIDTH];
        fn add(self, a: Self::F, b: Self::F) -> Self::F;
        fn sub(self, a: Self::F, b: Self::F) -> Self::F;
        fn mul(self, a: Self::F, b: Self::F) -> Self::F;
        fn div(self, a: Self::F, b: Self::F) -> Self::F;
        /// `a * b + c`, rounded once, as [`f32::mul_add`].
        fn mul_add(self, a: Self::F, b: Self::F, c: Self::F) -> Self::F;
        fn floor(self, a: Self::F) -> Self::F;
        fn round_ties_even(self, a: Self::F) -> Self::F;
        /// As [`f32::min`]: `b` when `b < a` or `a` is NaN, else `a`.
        fn min(self, a: Self::F, b: Self::F) -> Self::F;
        /// As [`f32::max`]: `b` when `b > a` or `a` is NaN, else `a`.
        fn max(self, a: Self::F, b: Self::F) -> Self::F;
        /// Lanes 0..4 of `a` and `b`, alternating.
        fn zip_low(self, a: Self::F, b: Self::F) -> Self::F;
        /// Lanes 4..8 of `a` and `b`, alternating.
        fn zip_high(self, a: Self::F, b: Self::F) -> Self::F;
        #[allow(dead_code)] // the tests use it
        /// The even lanes of `a` then of `b`, and their odd lanes.
        fn deinterleave(self, a: Self::F, b: Self::F) -> (Self::F, Self::F);
        /// Lanes `SHIFT..` of `a` followed by the first `SHIFT` lanes of `b` (`SHIFT` < 8).
        fn slide<const SHIFT: usize>(self, a: Self::F, b: Self::F) -> Self::F;
        /// The 8-bit pack of eight pixels (`crate::native::color::round_to_u8` of each sample:
        /// rounded half away from zero, saturated, NaN to 0), interleaved into `out`.
        fn store_rgb8(self, rgb: [Self::F; 3], out: &mut [u8; 24]);
        /// [`Simd::store_rgb8`] of eight Y, Cb, Cr pixels, each turned to RGB on its 8-bit
        /// samples in between (`crate::native::ycbcr::ycbcr_to_rgb`): OpenSlide's bytes.
        #[allow(
            clippy::inline_always,
            reason = "the reference of the vector kernels, inlined into the dispatched packs"
        )]
        #[inline(always)]
        fn store_ycbcr_rgb8(self, ycc: [Self::F; 3], out: &mut [u8; 24]) {
            self.store_rgb8(ycc, out);
            for pixel in out.as_chunks_mut::<3>().0 {
                *pixel = crate::native::ycbcr::ycbcr_to_rgb(*pixel);
            }
        }

        /// Whether the `wide_*` kernels below run here. Each returns false, having done
        /// nothing, when it does not, and the caller takes its eight-lane kernel.
        const WIDE: bool = false;
        /// The horizontal synthesis of columns `first_column..` of a row that starts low-pass
        /// into `out` (see `idwt::banded`).
        #[allow(clippy::too_many_arguments)]
        fn wide_synthesize_row<const REVERSIBLE: bool>(
            self,
            _low: &[f32],
            _high: &[f32],
            _out: &mut [f32],
            _first_column: usize,
            _high_pass: f32,
            _row_scale: f32,
        ) -> bool {
            false
        }
        /// The vertical lifting of a window of rows (see `idwt::banded`).
        fn wide_lift_window<const REVERSIBLE: bool, const ROWS: usize>(
            self,
            _rows: &mut [&mut [f32]; ROWS],
        ) -> bool {
            false
        }
        /// The RGB8 pack of the whole of `out`; the planes hold as many pixels.
        fn wide_pack_rgb8<const YCBCR: bool>(self, _planes: [&[f32]; 3], _out: &mut [u8]) -> bool {
            false
        }
        /// The fused ICT and RGB8 pack of the whole of `out`.
        fn wide_ict_rgb8<const CENTERED: bool, const YCBCR: bool>(
            self,
            _planes: [&[f32]; 3],
            _addends: [f32; 3],
            _shift: [f32; 3],
            _out: &mut [u8],
        ) -> bool {
            false
        }

        /// Whether [`Simd::ht_quad_pair`] runs on vectors here, so that the HT block decoder
        /// should use it; false for the scalar code, which has its own per-sample path.
        const HT_QUAD_PAIR: bool = false;
        /// [`Simd::ht_quad_pair`] with the rows dequantized by [`dequantize_word`].
        fn ht_quad_pair_f32(
            self,
            data: &[u8],
            position: &mut usize,
            inf: [u32; 2],
            uq: [u32; 2],
            p_shift: u32,
            params: DequantParams,
        ) -> HtQuadPairF32 {
            let pair = self.ht_quad_pair(data, position, inf, uq, p_shift);
            HtQuadPairF32 {
                top: pair.top.map(|word| dequantize_word(word, params)),
                bottom: pair.bottom.map(|word| dequantize_word(word, params)),
                v_n: pair.v_n,
            }
        }
        #[allow(dead_code)] // the tests use it
        /// Eight HT coefficient words as samples ([`dequantize_word`] of each).
        fn dequantize_eight(self, words: [u32; 8], params: DequantParams) -> [f32; 8] {
            words.map(|word| dequantize_word(word, params))
        }
        /// The magnitude/sign samples of two HT quads, decoded from the MagSgn bytes `data`
        /// from bit `position` (advanced past both quads). See [`HtQuadPair`]. The default is
        /// the reference every backend must match; `data` ends in at least 16 bytes of padding.
        fn ht_quad_pair(
            self,
            data: &[u8],
            position: &mut usize,
            inf: [u32; 2],
            uq: [u32; 2],
            p_shift: u32,
        ) -> HtQuadPair {
            ht_quad_pair_reference(data, position, inf, uq, p_shift)
        }
    }

    /// How [`Simd::dequantize_eight`] turns HT coefficient words into samples (see
    /// `ht_block_decode::Dequantizer`, which builds it).
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct DequantParams {
        pub(crate) irreversible_midpoint: bool,
        pub(crate) shift: u32,
        pub(crate) scale: f32,
        pub(crate) step: f32,
    }

    /// One HT coefficient word (sign in bit 31, magnitude below) as a sample: the reference of
    /// [`Simd::dequantize_eight`].
    #[inline(always)]
    #[allow(
        clippy::cast_possible_wrap,
        clippy::cast_precision_loss,
        reason = "magnitudes are at most 31 bits, so the signed conversion is exact"
    )]
    pub(crate) fn dequantize_word(word: u32, params: DequantParams) -> f32 {
        if params.irreversible_midpoint {
            let magnitude = (word & 0x7FFF_FFFF) as i32 as f32 * params.scale;
            // Setting the sign bit of a non-negative value negates it.
            f32::from_bits(magnitude.to_bits() | (word & 0x8000_0000)) * params.step
        } else {
            let magnitude = ((word & 0x7FFF_FFFF) >> params.shift) as i32;
            let sign = (word as i32) >> 31;
            ((magnitude ^ sign) - sign) as f32 * params.step
        }
    }

    /// [`HtQuadPair`] with the rows dequantized: the top and bottom rows as samples.
    #[derive(Clone, Copy, Debug)]
    pub(crate) struct HtQuadPairF32 {
        pub(crate) top: [f32; 4],
        pub(crate) bottom: [f32; 4],
        pub(crate) v_n: [u32; 4],
    }

    /// The samples of two quads: the top and bottom row of the 4x2 samples, and the `v_n` of the
    /// bottom samples of each column (quad 0 column 0, quad 0 column 1, quad 1 column 0, ...).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct HtQuadPair {
        pub(crate) top: [u32; 4],
        pub(crate) bottom: [u32; 4],
        pub(crate) v_n: [u32; 4],
    }

    /// The 16 bytes from the byte holding bit `position`; past the data, all ones like the padding.
    #[inline(always)]
    pub(crate) fn ht_window16(data: &[u8], position: usize) -> &[u8; 16] {
        data.get(position >> 3..)
            .and_then(<[u8]>::first_chunk::<16>)
            .unwrap_or(&[0xFF; 16])
    }

    /// [`Simd::ht_quad_pair`] on plain integers, sample by sample. Needs `uq <= 25`.
    #[allow(clippy::cast_possible_truncation, reason = "bit offsets below 8")]
    pub(crate) fn ht_quad_pair_reference(
        data: &[u8],
        position: &mut usize,
        inf: [u32; 2],
        uq: [u32; 2],
        p_shift: u32,
    ) -> HtQuadPair {
        let mut samples = [0_u32; 8];
        let mut v_ns = [0_u32; 8];
        for quad in 0..2 {
            let window = ht_window16(data, *position);
            let bit = (*position & 7) as u32;
            let mut offset = 0_u32;
            for lane in 0..4 {
                let significant = 0_u32.wrapping_sub((inf[quad] >> (4 + lane)) & 1);
                let m_n = uq[quad].wrapping_sub((inf[quad] >> (12 + lane)) & 1) & significant;
                let at = ((offset + bit) >> 3) as usize;
                let word = u32::from_le_bytes([
                    window[at],
                    window[at + 1],
                    window[at + 2],
                    window[at + 3],
                ]);
                let ms_val = word >> ((offset + bit) & 7);
                let mask = !(!0_u32 << m_n);
                let e1 = ((inf[quad] >> (8 + lane)) & 1) << m_n;
                let v_n = ((ms_val & mask) | e1 | 1) & significant;
                let magnitude = (v_n + 2) << p_shift;
                samples[quad * 4 + lane] = ((ms_val << 31) | magnitude) & significant;
                v_ns[quad * 4 + lane] = v_n;
                offset += m_n;
            }
            *position += offset as usize;
        }
        HtQuadPair {
            top: [samples[0], samples[2], samples[4], samples[6]],
            bottom: [samples[1], samples[3], samples[5], samples[7]],
            v_n: [v_ns[1], v_ns[3], v_ns[5], v_ns[7]],
        }
    }

    /// The scalar code: the reference of every backend.
    #[derive(Copy, Clone)]
    pub(crate) struct ScalarSimd;

    #[allow(
        clippy::inline_always,
        reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
    )]
    impl Simd for ScalarSimd {
        type F = [f32; SIMD_WIDTH];

        #[inline(always)]
        fn load(self, slice: &[f32]) -> Self::F {
            let mut val = [0.0f32; SIMD_WIDTH];
            val.copy_from_slice(&slice[..SIMD_WIDTH]);
            val
        }
        #[inline(always)]
        fn splat(self, value: f32) -> Self::F {
            [value; SIMD_WIDTH]
        }
        #[inline(always)]
        fn store(self, value: Self::F, slice: &mut [f32]) {
            slice[..SIMD_WIDTH].copy_from_slice(&value);
        }
        #[inline(always)]
        fn to_array(self, value: Self::F) -> [f32; SIMD_WIDTH] {
            value
        }
        #[inline(always)]
        fn add(self, a: Self::F, b: Self::F) -> Self::F {
            core::array::from_fn(|i| a[i] + b[i])
        }
        #[inline(always)]
        fn sub(self, a: Self::F, b: Self::F) -> Self::F {
            core::array::from_fn(|i| a[i] - b[i])
        }
        #[inline(always)]
        fn mul(self, a: Self::F, b: Self::F) -> Self::F {
            core::array::from_fn(|i| a[i] * b[i])
        }
        #[inline(always)]
        fn div(self, a: Self::F, b: Self::F) -> Self::F {
            core::array::from_fn(|i| a[i] / b[i])
        }
        #[inline(always)]
        fn mul_add(self, a: Self::F, b: Self::F, c: Self::F) -> Self::F {
            core::array::from_fn(|i| super::mul_add(a[i], b[i], c[i]))
        }
        #[inline(always)]
        fn floor(self, a: Self::F) -> Self::F {
            a.map(super::floor_f32)
        }
        #[inline(always)]
        fn round_ties_even(self, a: Self::F) -> Self::F {
            a.map(f32::round_ties_even)
        }
        #[inline(always)]
        fn min(self, a: Self::F, b: Self::F) -> Self::F {
            core::array::from_fn(|i| {
                if b[i] < a[i] || a[i].is_nan() {
                    b[i]
                } else {
                    a[i]
                }
            })
        }
        #[inline(always)]
        fn max(self, a: Self::F, b: Self::F) -> Self::F {
            core::array::from_fn(|i| {
                if b[i] > a[i] || a[i].is_nan() {
                    b[i]
                } else {
                    a[i]
                }
            })
        }
        #[inline(always)]
        fn zip_low(self, a: Self::F, b: Self::F) -> Self::F {
            [a[0], b[0], a[1], b[1], a[2], b[2], a[3], b[3]]
        }
        #[inline(always)]
        fn zip_high(self, a: Self::F, b: Self::F) -> Self::F {
            [a[4], b[4], a[5], b[5], a[6], b[6], a[7], b[7]]
        }
        #[inline(always)]
        fn deinterleave(self, a: Self::F, b: Self::F) -> (Self::F, Self::F) {
            let lanes = |parity: usize| -> Self::F {
                core::array::from_fn(|lane| {
                    let index = 2 * lane + parity;
                    if index < SIMD_WIDTH {
                        a[index]
                    } else {
                        b[index - SIMD_WIDTH]
                    }
                })
            };
            (lanes(0), lanes(1))
        }
        #[inline(always)]
        fn slide<const SHIFT: usize>(self, a: Self::F, b: Self::F) -> Self::F {
            let mut val = [0.0f32; SIMD_WIDTH];
            val[..SIMD_WIDTH - SHIFT].copy_from_slice(&a[SHIFT..]);
            val[SIMD_WIDTH - SHIFT..].copy_from_slice(&b[..SHIFT]);
            val
        }
        #[inline(always)]
        fn store_rgb8(self, [r, g, b]: [Self::F; 3], out: &mut [u8; 24]) {
            for (i, pixel) in out.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                *pixel = [
                    crate::native::color::round_to_u8(r[i]),
                    crate::native::color::round_to_u8(g[i]),
                    crate::native::color::round_to_u8(b[i]),
                ];
            }
        }
    }

    /// Ignored: the instruction set is chosen once per process (`crate::simd`).
    pub(crate) struct Level;
    impl Level {
        #[allow(
            clippy::inline_always,
            reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
        )]
        #[inline(always)]
        pub(crate) fn new() -> Self {
            Level
        }
    }

    /// Eight `f32` lanes of instruction set `S`.
    #[derive(Copy, Clone)]
    pub(crate) struct f32x8<S: Simd> {
        val: S::F,
        simd: S,
    }

    #[allow(
        clippy::inline_always,
        reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
    )]
    impl<S: Simd> f32x8<S> {
        #[inline(always)]
        pub(crate) fn from_slice(simd: S, slice: &[f32]) -> Self {
            Self {
                val: simd.load(slice),
                simd,
            }
        }
        #[inline(always)]
        pub(crate) fn splat(simd: S, value: f32) -> Self {
            Self {
                val: simd.splat(value),
                simd,
            }
        }
        #[inline(always)]
        fn with(self, val: S::F) -> Self {
            Self {
                val,
                simd: self.simd,
            }
        }
        #[inline(always)]
        pub(crate) fn mul_add(self, mul: Self, addend: Self) -> Self {
            self.with(self.simd.mul_add(self.val, mul.val, addend.val))
        }
        #[inline(always)]
        pub(crate) fn floor(self) -> Self {
            self.with(self.simd.floor(self.val))
        }
        #[inline(always)]
        pub(crate) fn round_ties_even(self) -> Self {
            self.with(self.simd.round_ties_even(self.val))
        }
        #[inline(always)]
        pub(crate) fn store(self, slice: &mut [f32]) {
            self.simd.store(self.val, slice);
        }

        #[inline(always)]
        pub(crate) fn zip_low(self, other: Self) -> Self {
            self.with(self.simd.zip_low(self.val, other.val))
        }
        #[inline(always)]
        pub(crate) fn zip_high(self, other: Self) -> Self {
            self.with(self.simd.zip_high(self.val, other.val))
        }
        /// Lanes `SHIFT..` of `self` followed by the first `SHIFT` lanes of `next`.
        #[inline(always)]
        pub(crate) fn slide<const SHIFT: usize>(self, next: Self) -> Self {
            self.with(self.simd.slide::<SHIFT>(self.val, next.val))
        }

        #[inline(always)]
        pub(crate) fn min(self, other: Self) -> Self {
            self.with(self.simd.min(self.val, other.val))
        }
        #[inline(always)]
        pub(crate) fn max(self, other: Self) -> Self {
            self.with(self.simd.max(self.val, other.val))
        }
        /// The 8-bit pack of eight pixels, interleaved into `out` (see [`Simd::store_rgb8`]),
        /// or with `YCBCR` of eight Y, Cb, Cr turned to RGB (see [`Simd::store_ycbcr_rgb8`]).
        #[inline(always)]
        pub(crate) fn store_rgb8_as<const YCBCR: bool>(samples: [Self; 3], out: &mut [u8; 24]) {
            let simd = samples[0].simd;
            if YCBCR {
                simd.store_ycbcr_rgb8(samples.map(|it| it.val), out);
            } else {
                simd.store_rgb8(samples.map(|it| it.val), out);
            }
        }
    }

    macro_rules! binary {
        ($trait:ident, $method:ident, $assign:ident, $assign_method:ident) => {
            impl<S: Simd> $trait for f32x8<S> {
                type Output = Self;
                #[inline(always)]
                fn $method(self, rhs: Self) -> Self {
                    self.with(self.simd.$method(self.val, rhs.val))
                }
            }
            impl<S: Simd> $trait<f32> for f32x8<S> {
                type Output = Self;
                #[inline(always)]
                fn $method(self, rhs: f32) -> Self {
                    self.with(self.simd.$method(self.val, self.simd.splat(rhs)))
                }
            }
            impl<S: Simd> $assign for f32x8<S> {
                #[inline(always)]
                fn $assign_method(&mut self, rhs: Self) {
                    *self = $trait::$method(*self, rhs);
                }
            }
            impl<S: Simd> $assign<f32> for f32x8<S> {
                #[inline(always)]
                fn $assign_method(&mut self, rhs: f32) {
                    *self = $trait::$method(*self, rhs);
                }
            }
        };
    }
    binary!(Add, add, AddAssign, add_assign);
    binary!(Sub, sub, SubAssign, sub_assign);
    binary!(Mul, mul, MulAssign, mul_assign);
    impl<S: Simd> DivAssign<f32> for f32x8<S> {
        #[inline(always)]
        fn div_assign(&mut self, rhs: f32) {
            *self = self.with(self.simd.div(self.val, self.simd.splat(rhs)));
        }
    }

    /// Runs `$body` with `$simd` the instruction set of this process: the scalar code without
    /// the `simd` feature.
    #[cfg(not(feature = "simd"))]
    macro_rules! simd_dispatch {
        ($level:expr, $simd:ident => $body:expr) => {{
            let _ = $level;
            let $simd = $crate::native::math::ScalarSimd;
            $body
        }};
    }

    /// Runs `$body` with `$simd` the instruction set of this process, chosen once
    /// (`crate::simd::Isa`), the body compiled for it.
    #[cfg(feature = "simd")]
    macro_rules! simd_dispatch {
        ($level:expr, $simd:ident => $body:expr) => {{
            let _ = $level;
            match $crate::simd::Isa::current() {
                #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
                $crate::simd::Isa::Avx2(token) => token.vectorize(
                    #[inline(always)]
                    || {
                        let $simd = token;
                        $body
                    },
                ),
                #[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
                $crate::simd::Isa::Avx512(token) => token.vectorize(
                    #[inline(always)]
                    || {
                        let $simd = token;
                        $body
                    },
                ),
                #[cfg(target_arch = "aarch64")]
                $crate::simd::Isa::Neon(token) => {
                    let $simd = token;
                    $body
                }
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                $crate::simd::Isa::Simd128(token) => {
                    let $simd = token;
                    $body
                }
                $crate::simd::Isa::Scalar => {
                    let $simd = $crate::native::math::ScalarSimd;
                    $body
                }
            }
        }};
    }

    pub(crate) use simd_dispatch as dispatch;
}

// Note that these polyfills can be very imprecise, but hopefully good enough
// for the vast majority of cases.

#[allow(
    clippy::inline_always,
    reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
)]
#[inline(always)]
pub(crate) fn mul_add(a: f32, b: f32, c: f32) -> f32 {
    // The 9/7 lifting path must use one rounding step on every CPU target so
    // its output does not change with compile-time FMA availability. Hosted
    // builds use the hardware-backed intrinsic; no-std keeps the libm oracle.
    // WebAssembly has no fused multiply-add: `f32::mul_add` is a library call
    // there, and the product and sum in `f64` give the same value.
    // With the feature `wasm-unfused`, the product and the sum round each
    // on their own: not j2k's samples, at a fraction of the cost.
    #[cfg(all(target_arch = "wasm32", feature = "wasm-unfused"))]
    return a * b + c;
    #[cfg(all(target_arch = "wasm32", not(feature = "wasm-unfused")))]
    return mul_add_in_f64(a, b, c);
    #[cfg(not(target_arch = "wasm32"))]
    a.mul_add(b, c)
}

/// [`f32::mul_add`] through `f64`: the product of two `f32` is exact in `f64`, so `a * b + c`
/// rounds once there, then again to `f32`. The second rounding gives the fused result unless the
/// first landed on a tie of `f32` (a sum with more than 53 significant bits rounded onto a
/// half-way point) or below the normal range of `f32`, where it has fewer bits; those take the
/// library call.
#[cfg(any(all(target_arch = "wasm32", not(feature = "wasm-unfused")), test))]
#[allow(
    clippy::inline_always,
    reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
)]
#[inline(always)]
pub(crate) fn mul_add_in_f64(a: f32, b: f32, c: f32) -> f32 {
    let wide = f64::from(a) * f64::from(b) + f64::from(c);
    if f64_rounds_twice_badly(wide.to_bits()) {
        return a.mul_add(b, c);
    }
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the rounding to f32 is the point"
    )]
    let narrow = wide as f32;
    narrow
}

/// The `f64` bits of [`mul_add_in_f64`] whose rounding to `f32` may differ from one rounding of
/// the exact value: a tie between two `f32` (the 29 bits below the `f32` significand are
/// `1000…0`), or a non-zero magnitude under `f32::MIN_POSITIVE`.
#[cfg(any(all(target_arch = "wasm32", not(feature = "wasm-unfused")), test))]
#[allow(
    clippy::inline_always,
    reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
)]
#[inline(always)]
pub(crate) const fn f64_rounds_twice_badly(bits: u64) -> bool {
    const TIE: u64 = 1 << 28;
    const BELOW_F32: u64 = (1 << 29) - 1;
    // the exponent field of 2^-126, f32::MIN_POSITIVE
    const F32_NORMAL_EXPONENT: u64 = 1023 - 126;
    let magnitude = bits & !(1 << 63);
    bits & BELOW_F32 == TIE || (magnitude != 0 && magnitude >> 52 < F32_NORMAL_EXPONENT)
}

// Hosted builds floor and round with the standard methods: one instruction
// on aarch64 and inside an x86 SIMD dispatch, where SSE4.1 or AVX2 is
// enabled. On baseline x86-64 outside a dispatch each is a library call per
// sample, so loops that round run inside a `dispatch!` (see below and `cargo
// xtask x86-codegen-audit`). [`soft_rounding`] is exact without the
// instructions, but it made AVX2 output loops about 5% slower on a Ryzen
// 7 5800X3D, so only no-std builds use it.

#[allow(
    clippy::inline_always,
    reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
)]
#[inline(always)]
pub(crate) fn floor_f32(x: f32) -> f32 {
    x.floor()
}

/// Rounds half away from zero, as [`f32::round`].
#[allow(
    clippy::inline_always,
    reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
)]
#[inline(always)]
pub(crate) fn round_f32(x: f32) -> f32 {
    x.round()
}

#[allow(
    clippy::inline_always,
    reason = "the centered irreversible-output rounding boundary is shared by hot decode loops"
)]
#[inline(always)]
pub(crate) fn round_ties_even_then_add(sample: f32, addend: f32) -> f32 {
    let nearest = sample.round_ties_even();

    nearest + addend
}

#[allow(
    clippy::inline_always,
    reason = "tiny SIMD and scalar wrappers must disappear inside transform loops"
)]
#[inline(always)]
pub(crate) fn pow2i(exp: i32) -> f32 {
    // Build the power from its IEEE-754 bits so every exponent is exact, not
    // only those a 32-bit shift reaches: high-bit-depth quantization steps
    // need powers such as 2^38. Below the normal range the result is
    // subnormal, then zero; above it the result is infinity.
    if exp > 127 {
        f32::INFINITY
    } else if exp >= -126 {
        f32::from_bits((exp + 127).unsigned_abs() << 23)
    } else if exp >= -149 {
        f32::from_bits(1_u32 << (exp + 149).unsigned_abs())
    } else {
        0.0
    }
}

// Baseline x86-64 has no floor, round or fused multiply-add instruction, so
// outside a dispatch each is a library call per sample (aarch64 has them
// all). Loops that floor, round or fuse a multiply-add, and hot loops that
// should use the CPU's widest vectors, run inside a `dispatch!`:
// `dispatch!(Level::new(), simd => foo_at(simd, ...))` around an
// `#[inline(always)] fn foo_at<S: Simd>(_simd: S, ...)`. Target features reach
// only code inlined into the dispatched closure, so the loop and every helper
// it calls must be `#[inline(always)]`. Generic code receives helpers as
// `#[inline(always)]` closures, not function items, whose `Fn` shims are not
// inlined, and a helper called several times is a nested `#[inline(always)]`
// function rather than a closure, which may be outlined. `cargo xtask
// x86-codegen-audit` checks baseline x86-64 code for both.
#[allow(unused_imports)] // used by the vector kernels and their tests
#[cfg(test)]
pub(crate) use inner::ht_quad_pair_reference;
#[allow(unused_imports)] // used by the vector kernels
pub(crate) use inner::{
    DequantParams, HtQuadPair, HtQuadPairF32, Level, ScalarSimd, Simd, dequantize_word, dispatch,
    f32x8, ht_window16,
};

/// Runs `f` inside a `dispatch!`, for crates above this one that convert
/// decoded samples: the loops `f` runs, and the rounding in them, compile at
/// the CPU's widest SIMD level instead of calling the C library per sample
/// on baseline x86-64. As the convention above requires, `f` is an
/// `#[inline(always)]` closure and everything it calls is `#[inline(always)]`.
#[doc(hidden)]
#[inline]
pub fn at_simd_level<R>(f: impl FnOnce() -> R) -> R {
    dispatch!(Level::new(), _simd => f())
}

/// Inclusive signed range of a component with `1..=16` bits, the bounds
/// [`round_clamped_native`] packs signed native samples to; more bits clamp
/// to 16.
#[doc(hidden)]
#[must_use]
pub fn signed_native_bounds(bit_depth: u8) -> (f32, f32) {
    let magnitude = 1_u16 << (bit_depth.clamp(1, 16) - 1);
    (-f32::from(magnitude), f32::from(magnitude - 1))
}

/// Largest unsigned value of a component with `1..=16` bits, the upper bound
/// [`round_clamped_native`] packs unsigned native samples to; more bits
/// clamp to 16.
#[doc(hidden)]
#[must_use]
pub fn unsigned_native_max(bit_depth: u8) -> f32 {
    f32::from(u16::MAX >> (16 - bit_depth.clamp(1, 16)))
}

/// Rounds `sample`, clamped to the integer bounds `[min, max]`, half away
/// from zero, as two's complement in the low bits of a `u32`, NaN as zero:
/// for bounds within 16 bits, the bytes a saturating cast of the rounded
/// sample to the 8- or 16-bit integer of those bounds gives, and what
/// `Image::push_native_sample_bytes` packs. Clamping to integer bounds
/// before rounding cannot change the rounded value, and [`round_f32`] rounds
/// ties away from zero exactly like truncating `x ± 0.5` in `f64`. Native
/// packing and the `j2k` crate's 16-bit output convert through it.
///
/// A saturating float-to-int cast converts lane by lane on x86-64, so there
/// the value is added to 1.5 x 2^23 instead, which vectorizes: a whole value
/// within 16 bits then lies in `[2^23, 2^24)`, where `f32` integers are
/// exact and the mantissa bits hold 2^22 plus the value. Elsewhere the cast
/// is one vector instruction (`fcvtzs` on aarch64), and faster.
#[doc(hidden)]
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::inline_always,
    reason = "the clamped value fits 16 bits, whose two's complement is kept; inlined into the dispatched packing loops"
)]
#[inline(always)]
pub fn round_clamped_native(sample: f32, min: f32, max: f32) -> u32 {
    // The callers supply ordered finite bounds. Explicit comparisons preserve
    // NaN without repeating clamp's bounds assertion for every sample, which
    // otherwise prevents vectorizing the packing loop.
    let clamped = if sample < min { min } else { sample };
    let clamped = if clamped > max { max } else { clamped };
    let rounded = round_f32(clamped);
    if cfg!(target_arch = "x86_64") {
        let rounded = if rounded.is_nan() { 0.0 } else { rounded };
        (rounded + 12_582_912.0).to_bits()
    } else {
        rounded as i32 as u32
    }
}

/// An unsigned `bit_depth`-bit decoded sample as an 8-bit output sample:
/// rounded, clamped to the component's range, and scaled to `0..=255`.
///
/// Deeper than 16 bits it scales by the component's whole range, as the
/// 8-bit planes of a full-image decode quantize it, rather than saturating at
/// 16 bits. The `j2k` crate's 8-bit outputs and the direct CPU plans convert
/// through it.
#[doc(hidden)]
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::inline_always,
    reason = "samples are rounded and clamped to the unsigned 8-bit output domain before conversion; inlined into the callers' SIMD dispatch"
)]
#[inline(always)]
pub fn sample_as_u8_native(sample: f32, bit_depth: u8) -> u8 {
    if bit_depth == 8 {
        return round_clamped_native(sample, 0.0, f32::from(u8::MAX)) as u8;
    }
    if bit_depth > 16 {
        let source_max = ((1_u64 << bit_depth.min(63)) - 1) as f32;
        return round_f32((sample / source_max) * f32::from(u8::MAX)) as u8;
    }
    let max_value = if bit_depth >= 16 {
        f32::from(u16::MAX)
    } else {
        f32::from(((1_u16 << bit_depth) - 1).max(1))
    };
    // The low 16 bits hold the rounded sample clamped to `[0, max_value]`,
    // NaN as zero, which scales to zero as NaN rounds to it.
    let clamped = f32::from(round_clamped_native(sample, 0.0, max_value) as u16);
    round_f32((clamped / max_value) * f32::from(u8::MAX)) as u8
}

/// A wrapper around `Vec<f32>` that pads the vector to a multiple of `N` elements.
/// This allows SIMD operations to safely process the data without bounds checking
/// at the end of the buffer.
#[derive(Debug)]
pub(crate) struct SimdBuffer<const N: usize> {
    data: Vec<f32>,
    original_len: usize,
}

crate::native::move_only::assert_move_only!(SimdBuffer<8>);

#[derive(Debug, Clone, Copy)]
pub(crate) struct SimdBufferAllocationError;

impl<const N: usize> SimdBuffer<N> {
    /// Create an empty buffer without allocating.
    pub(crate) const fn empty() -> Self {
        Self {
            data: Vec::new(),
            original_len: 0,
        }
    }

    /// Create a new `SimdBuffer` filled with zeros using fallible allocation.
    pub(crate) fn try_zeros(original_len: usize) -> Result<Self, SimdBufferAllocationError> {
        let padded_len = Self::padded_len(original_len).ok_or(SimdBufferAllocationError)?;
        let mut data = Vec::new();
        data.try_reserve_exact(padded_len)
            .map_err(|_| SimdBufferAllocationError)?;
        data.resize(padded_len, 0.0);
        Ok(Self { data, original_len })
    }

    /// Create a zeroed buffer of `original_len` samples whose allocation also
    /// holds `capacity_len` samples, for callers that later fill it through
    /// [`Self::padded_scratch`].
    pub(crate) fn try_zeros_with_capacity(
        original_len: usize,
        capacity_len: usize,
    ) -> Result<Self, SimdBufferAllocationError> {
        let padded_len = Self::padded_len(original_len).ok_or(SimdBufferAllocationError)?;
        let capacity =
            Self::padded_len(capacity_len.max(original_len)).ok_or(SimdBufferAllocationError)?;
        let mut data = Vec::new();
        crate::native::try_zero_fill_decode_elements(&mut data, capacity)
            .map_err(|_| SimdBufferAllocationError)?;
        data.truncate(padded_len);
        Ok(Self { data, original_len })
    }

    /// The first `len` samples of the allocation, which may extend past the
    /// logical length into retained capacity. Returns `None` when the
    /// allocation is smaller. Never reallocates. The logical samples keep their
    /// values; samples past them are zero the first time they are exposed.
    /// Callers must restore the layout with [`Self::compact_from_padding`].
    pub(crate) fn padded_scratch(&mut self, len: usize) -> Option<&mut [f32]> {
        if len > self.data.capacity() {
            return None;
        }
        if self.data.len() < len {
            self.data.resize(len, 0.0);
        }
        Some(&mut self.data[..len])
    }

    /// Move a `width` x `height` window at (`x`, `y`) of a row-major image
    /// `stride` samples wide, written through [`Self::padded_scratch`], to the
    /// front as the buffer's `width`-wide samples, passing each moved row to
    /// `finish_row`. Restores the logical length with zeroed SIMD padding.
    pub(crate) fn compact_from_padding(
        &mut self,
        stride: usize,
        (x, y): (usize, usize),
        (width, height): (usize, usize),
        mut finish_row: impl FnMut(&mut [f32]),
    ) -> Result<(), SimdBufferAllocationError> {
        let fits = x.checked_add(width).is_some_and(|end| end <= stride)
            && width.checked_mul(height) == Some(self.original_len)
            && y.checked_add(height)
                .and_then(|rows| rows.checked_mul(stride))
                .is_some_and(|end| end <= self.data.len());
        if !fits {
            return Err(SimdBufferAllocationError);
        }
        // Each destination row starts at or before its source row, so moving
        // rows front to back never overwrites a row still to be moved.
        for row in 0..height {
            let source = (y + row) * stride + x;
            let target = row * width;
            self.data.copy_within(source..source + width, target);
            finish_row(&mut self.data[target..target + width]);
        }
        let padded_len = Self::padded_len(self.original_len).ok_or(SimdBufferAllocationError)?;
        self.data.truncate(padded_len);
        self.data[self.original_len..].fill(0.0);
        Ok(())
    }

    /// Reset the logical length and zero every accessible sample while retaining
    /// an existing allocation whenever it is large enough.
    pub(crate) fn try_reset_zeros(
        &mut self,
        original_len: usize,
    ) -> Result<(), SimdBufferAllocationError> {
        let padded_len = Self::padded_len(original_len).ok_or(SimdBufferAllocationError)?;
        if padded_len > self.data.capacity() {
            return Err(SimdBufferAllocationError);
        }
        self.data.resize(padded_len, 0.0);
        self.data.fill(0.0);

        self.original_len = original_len;
        Ok(())
    }

    /// Reset the logical length for a decode that overwrites every sample in
    /// `[0, original_len)`, retaining an existing allocation whenever it is
    /// large enough. Those samples keep stale values until overwritten; only
    /// newly grown samples and the SIMD padding tail are zeroed.
    pub(crate) fn try_reset_for_overwrite(
        &mut self,
        original_len: usize,
    ) -> Result<(), SimdBufferAllocationError> {
        let padded_len = Self::padded_len(original_len).ok_or(SimdBufferAllocationError)?;
        if padded_len > self.data.capacity() {
            return Err(SimdBufferAllocationError);
        }
        // Growth and the tail together zero exactly [min(len, original_len), padded_len).

        self.data.resize(padded_len, 0.0);
        self.data[original_len..].fill(0.0);
        self.original_len = original_len;
        Ok(())
    }

    /// Exchange the logical samples with `samples`, which must hold exactly
    /// that many and room for the SIMD padding; `samples` receives the previous
    /// allocation. Returns `false`, changing nothing, when they do not fit.
    pub(crate) fn swap_samples(&mut self, samples: &mut Vec<f32>) -> bool {
        let Some(padded_len) = Self::padded_len(self.original_len) else {
            return false;
        };
        if samples.len() != self.original_len || samples.capacity() < padded_len {
            return false;
        }
        core::mem::swap(&mut self.data, samples);
        self.data.resize(padded_len, 0.0);
        true
    }

    /// Take `samples` as the logical samples of an unallocated buffer, when
    /// they have room for the SIMD padding; `samples` is left empty. Returns
    /// `false`, changing nothing, otherwise.
    pub(crate) fn adopt_samples(&mut self, samples: &mut Vec<f32>) -> bool {
        let Some(padded_len) = Self::padded_len(samples.len()) else {
            return false;
        };
        if self.data.capacity() != 0 || samples.capacity() < padded_len {
            return false;
        }
        self.original_len = samples.len();
        self.data = core::mem::take(samples);
        self.data.resize(padded_len, 0.0);
        true
    }

    /// Returns only the original (non-padded) data as an immutable slice.
    pub(crate) fn truncated(&self) -> &[f32] {
        &self.data[..self.original_len]
    }

    /// Allocated element capacity retained by this decode buffer.
    pub(crate) fn capacity(&self) -> usize {
        self.data.capacity()
    }

    /// Returns the length padded to a multiple of `N`
    pub(crate) fn padded_len(original_len: usize) -> Option<usize> {
        if N == 0 {
            return None;
        }
        let remainder = original_len % N;
        let padding = (N - remainder) % N;
        original_len.checked_add(padding)
    }
}

impl<const N: usize> core::ops::Deref for SimdBuffer<N> {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<const N: usize> core::ops::DerefMut for SimdBuffer<N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use super::{f64_rounds_twice_badly, mul_add_in_f64};

    /// Values where the sum in `f64` lands on a tie of `f32`, under `f32::MIN_POSITIVE`, or on
    /// zero, then pseudo-random ones at the scales of the wavelet and colour transforms.
    #[test]
    fn mul_add_in_f64_is_fused() {
        let mut cases = vec![
            (1.0 + f32::EPSILON, 1.0 + f32::EPSILON, -1.0 - f32::EPSILON),
            // the sum is 1 + 2^-24, half-way between two f32
            (1.0, f32::EPSILON / 2.0, 1.0),
            (1.0, 1.0, f32::EPSILON / 2.0),
            (f32::MIN_POSITIVE, 0.75, f32::MIN_POSITIVE * 0.25),
            (f32::MIN_POSITIVE, 1e-3, 1e-45),
            (0.0, -1.0, 0.0),
            (-0.0, 1.0, -0.0),
            (f32::MAX, 2.0, -f32::MAX),
            (f32::INFINITY, 0.0, 1.0),
            (f32::NAN, 1.0, 1.0),
        ];
        let mut state = 0x9e37_79b9_u32;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            f32::from_bits(state)
        };
        // Miri interprets the code hundreds of times slower
        let rounds = if cfg!(miri) { 2_000 } else { 200_000 };
        for _ in 0..rounds {
            let (a, b, c) = (next(), next(), next());
            cases.push((a, b, c));
            // finite values at the scales of the transforms
            let unit = |x: f32| {
                if x.is_finite() {
                    x.fract() * 512.0
                } else {
                    0.5
                }
            };
            cases.push((unit(a), -1.586_134_3, unit(c)));
            cases.push((unit(a) + unit(b), 0.443_506_85, unit(c)));
        }
        for (a, b, c) in cases {
            let fused = a.mul_add(b, c);
            let ours = mul_add_in_f64(a, b, c);
            assert!(
                fused.to_bits() == ours.to_bits() || (fused.is_nan() && ours.is_nan()),
                "{a:e} * {b:e} + {c:e}: {fused:e} fused, {ours:e} through f64"
            );
        }
        // 1 + 2^-24, half-way between 1 and the next f32
        assert!(f64_rounds_twice_badly(
            (1.0 + f64::from(f32::EPSILON) / 2.0).to_bits()
        ));
        assert!(!f64_rounds_twice_badly(0.0_f64.to_bits()));
        assert!(!f64_rounds_twice_badly((-0.0_f64).to_bits()));
        assert!(f64_rounds_twice_badly(1e-40_f64.to_bits()));
    }
}

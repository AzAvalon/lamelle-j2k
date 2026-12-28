//! AVX2 with FMA: one 256-bit vector of eight lanes. Detected at run time: an [`Avx2`] value is
//! the proof that the processor has both, which makes their instructions sound to run.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(feature = "avx512")]
use super::avx512;
use crate::native::math::{DequantParams, HtQuadPair, HtQuadPairF32, Simd, ht_window16};

/// With `WIDE` (made with the feature `avx512` only), also the proof of the AVX-512 extensions of
/// `Avx2::widen`: the eight-lane operations are the same, compiled with them, and the
/// sixteen-lane kernels run.
#[derive(Clone, Copy)]
pub(crate) struct Avx2<const WIDE: bool = false>(());

/// The `MagSgn` bits of a quad. Known without waiting for the vectors, so that the load of the
/// next quad's bits starts early.
#[inline(always)]
fn ht_quad_bits(inf: u32, uq: u32) -> usize {
    let significant = inf & 0xF0;
    let shorter = significant & (inf >> 8);
    uq.wrapping_mul(significant.count_ones())
        .wrapping_sub(shorter.count_ones()) as usize
}

impl Avx2 {
    pub(crate) fn detect() -> Option<Self> {
        (std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma"))
            .then_some(Self(()))
    }

    /// The AVX-512 form, on processors with F, BW, DQ, VL, VBMI and VBMI2 (Ice Lake, Zen 4 and
    /// later, which leaves out those that lower their clock the most).
    #[cfg(feature = "avx512")]
    pub(crate) fn widen(self) -> Option<Avx2<true>> {
        (std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512dq")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vbmi2"))
        .then_some(Avx2(()))
    }
}

impl<const WIDE: bool> Avx2<WIDE> {
    /// Runs `run` compiled for the instruction set: what it inlines (the kernels are
    /// `#[inline(always)]`) uses it.
    #[inline(always)]
    pub(crate) fn vectorize<R>(self, run: impl FnOnce() -> R) -> R {
        #[target_feature(enable = "avx2,fma")]
        fn with_avx2<R>(run: impl FnOnce() -> R) -> R {
            run()
        }
        #[cfg(feature = "avx512")]
        #[target_feature(
            enable = "avx2,fma,avx512f,avx512bw,avx512dq,avx512vl,avx512vbmi,avx512vbmi2"
        )]
        fn with_avx512<R>(run: impl FnOnce() -> R) -> R {
            run()
        }
        #[cfg(feature = "avx512")]
        if WIDE {
            // SAFETY: an `Avx2<true>` exists only on a processor with these (`widen`).
            return unsafe { with_avx512(run) };
        }
        // SAFETY: an `Avx2` exists only on a processor with AVX2 and FMA (`detect`).
        unsafe { with_avx2(run) }
    }
}

/// [`crate::native::color::round_to_u8`] of eight samples, one value per 32-bit lane.
#[inline(always)]
fn quantize_u8(value: __m256) -> __m256i {
    // SAFETY: called from `Avx2` methods only.
    unsafe {
        let zero = _mm256_setzero_ps();
        // NaN and negatives to 0 (an ordered compare is false for NaN), then at most 255.
        let value = _mm256_and_ps(value, _mm256_cmp_ps::<_CMP_GE_OQ>(value, zero));
        let value = _mm256_min_ps(value, _mm256_set1_ps(255.0));
        // Half away from zero; adding 0.5 first would round the float below 0.5 up.
        let floor = _mm256_floor_ps(value);
        let up = _mm256_cmp_ps::<_CMP_GE_OQ>(_mm256_sub_ps(value, floor), _mm256_set1_ps(0.5));
        _mm256_cvttps_epi32(_mm256_add_ps(floor, _mm256_and_ps(up, _mm256_set1_ps(1.0))))
    }
}

/// Eight pixels of 8-bit samples, one in each 32-bit lane of `r`, `g` and `b` (0..=255),
/// interleaved into `out`.
#[inline(always)]
fn store_bytes([r, g, b]: [__m256i; 3], out: &mut [u8; 24]) {
    // SAFETY: called from `Avx2` methods only.
    let (low, high) = unsafe {
        let packed = _mm256_or_si256(
            r,
            _mm256_or_si256(_mm256_slli_epi32::<8>(g), _mm256_slli_epi32::<16>(b)),
        );
        // The three low bytes of each lane, four pixels a 128-bit half.
        let order = _mm256_setr_epi8(
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1, //
            0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, -1, -1, -1, -1,
        );
        let bytes = _mm256_shuffle_epi8(packed, order);
        (
            _mm256_castsi256_si128(bytes),
            _mm256_extracti128_si256::<1>(bytes),
        )
    };
    let (first, second) = out.split_at_mut(12);
    let mut lanes = [0_u8; 16];
    // SAFETY: as above; `lanes` holds the sixteen bytes written.
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast(), low) };
    first.copy_from_slice(&lanes[..12]);
    // SAFETY: as above.
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast(), high) };
    second.copy_from_slice(&lanes[..12]);
}

#[allow(
    clippy::inline_always,
    reason = "single vector operations, inlined into the dispatched kernels"
)]
impl<const WIDE: bool> Simd for Avx2<WIDE> {
    type F = __m256;
    #[cfg(feature = "avx512")]
    const WIDE: bool = WIDE;

    #[cfg(feature = "avx512")]
    #[inline(always)]
    fn wide_synthesize_row<const REVERSIBLE: bool>(
        self,
        low: &[f32],
        high: &[f32],
        out: &mut [f32],
        first_column: usize,
        high_pass: f32,
        row_scale: f32,
    ) -> bool {
        if !WIDE || low.len() < 16 || high.len() < 16 {
            return false;
        }
        // SAFETY: `self` is wide, so the processor has the kernel's features.
        unsafe {
            avx512::synthesize_row::<REVERSIBLE>(
                low,
                high,
                out,
                first_column,
                high_pass,
                row_scale,
            );
        }
        true
    }

    #[cfg(feature = "avx512")]
    #[inline(always)]
    fn wide_lift_window<const REVERSIBLE: bool, const ROWS: usize>(
        self,
        rows: &mut [&mut [f32]; ROWS],
    ) -> bool {
        if WIDE {
            // SAFETY: as above.
            unsafe { avx512::lift_window::<REVERSIBLE, ROWS>(rows) };
        }
        WIDE
    }

    #[cfg(feature = "avx512")]
    #[inline(always)]
    fn wide_pack_rgb8<const YCBCR: bool>(self, planes: [&[f32]; 3], out: &mut [u8]) -> bool {
        if WIDE {
            // SAFETY: as above.
            unsafe { avx512::pack_rgb8::<YCBCR>(planes, out) };
        }
        WIDE
    }

    #[cfg(feature = "avx512")]
    #[inline(always)]
    fn wide_ict_rgb8<const CENTERED: bool, const YCBCR: bool>(
        self,
        planes: [&[f32]; 3],
        addends: [f32; 3],
        shift: [f32; 3],
        out: &mut [u8],
    ) -> bool {
        if WIDE {
            // SAFETY: as above.
            unsafe { avx512::ict_rgb8::<CENTERED, YCBCR>(planes, addends, shift, out) };
        }
        WIDE
    }

    #[inline(always)]
    fn load(self, slice: &[f32]) -> __m256 {
        let lanes: &[f32; 8] = slice[..8].try_into().unwrap_or_else(|_| unreachable!());
        // SAFETY: AVX2 (`self`); `lanes` holds the eight values read.
        unsafe { _mm256_loadu_ps(lanes.as_ptr()) }
    }
    #[inline(always)]
    fn splat(self, value: f32) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe { _mm256_set1_ps(value) }
    }
    #[inline(always)]
    fn store(self, value: __m256, slice: &mut [f32]) {
        let lanes: &mut [f32; 8] = (&mut slice[..8])
            .try_into()
            .unwrap_or_else(|_| unreachable!());
        // SAFETY: AVX2 (`self`); `lanes` holds the eight values written.
        unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), value) }
    }
    #[inline(always)]
    fn to_array(self, value: __m256) -> [f32; 8] {
        let mut lanes = [0.0; 8];
        self.store(value, &mut lanes);
        lanes
    }
    #[inline(always)]
    fn add(self, a: __m256, b: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe { _mm256_add_ps(a, b) }
    }
    #[inline(always)]
    fn sub(self, a: __m256, b: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe { _mm256_sub_ps(a, b) }
    }
    #[inline(always)]
    fn mul(self, a: __m256, b: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe { _mm256_mul_ps(a, b) }
    }
    #[inline(always)]
    fn div(self, a: __m256, b: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe { _mm256_div_ps(a, b) }
    }
    #[inline(always)]
    fn mul_add(self, a: __m256, b: __m256, c: __m256) -> __m256 {
        // SAFETY: FMA (`self`).
        unsafe { _mm256_fmadd_ps(a, b, c) }
    }
    #[inline(always)]
    fn floor(self, a: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe { _mm256_floor_ps(a) }
    }
    #[inline(always)]
    fn round_ties_even(self, a: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe { _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a) }
    }
    #[inline(always)]
    fn min(self, a: __m256, b: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe {
            let take_b = _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_LT_OQ>(b, a),
                _mm256_cmp_ps::<_CMP_UNORD_Q>(a, a),
            );
            _mm256_blendv_ps(a, b, take_b)
        }
    }
    #[inline(always)]
    fn max(self, a: __m256, b: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe {
            let take_b = _mm256_or_ps(
                _mm256_cmp_ps::<_CMP_GT_OQ>(b, a),
                _mm256_cmp_ps::<_CMP_UNORD_Q>(a, a),
            );
            _mm256_blendv_ps(a, b, take_b)
        }
    }
    #[inline(always)]
    fn zip_low(self, a: __m256, b: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe {
            _mm256_permute2f128_ps::<0x20>(_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b))
        }
    }
    #[inline(always)]
    fn zip_high(self, a: __m256, b: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe {
            _mm256_permute2f128_ps::<0x31>(_mm256_unpacklo_ps(a, b), _mm256_unpackhi_ps(a, b))
        }
    }
    #[inline(always)]
    fn deinterleave(self, a: __m256, b: __m256) -> (__m256, __m256) {
        // SAFETY: AVX2 (`self`).
        unsafe {
            // Per 128-bit half: a0 a2 b0 b2 | a4 a6 b4 b6, then the 64-bit pairs in order.
            let even = _mm256_shuffle_ps::<0b10_00_10_00>(a, b);
            let odd = _mm256_shuffle_ps::<0b11_01_11_01>(a, b);
            (
                _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(
                    even,
                ))),
                _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(_mm256_castps_pd(
                    odd,
                ))),
            )
        }
    }
    #[inline(always)]
    fn slide<const SHIFT: usize>(self, a: __m256, b: __m256) -> __m256 {
        // SAFETY: AVX2 (`self`).
        unsafe {
            // The upper half of `a` and the lower half of `b`: with `a` (or `b`) the window of
            // twelve lanes each 128-bit half shifts by bytes.
            let middle = _mm256_castps_si256(_mm256_permute2f128_ps::<0x21>(a, b));
            let (a, b) = (_mm256_castps_si256(a), _mm256_castps_si256(b));
            _mm256_castsi256_ps(match SHIFT {
                0 => a,
                1 => _mm256_alignr_epi8::<4>(middle, a),
                2 => _mm256_alignr_epi8::<8>(middle, a),
                3 => _mm256_alignr_epi8::<12>(middle, a),
                4 => middle,
                5 => _mm256_alignr_epi8::<4>(b, middle),
                6 => _mm256_alignr_epi8::<8>(b, middle),
                _ => _mm256_alignr_epi8::<12>(b, middle),
            })
        }
    }
    #[inline(always)]
    fn store_rgb8(self, [r, g, b]: [__m256; 3], out: &mut [u8; 24]) {
        store_bytes([quantize_u8(r), quantize_u8(g), quantize_u8(b)], out);
    }
    #[inline(always)]
    fn store_ycbcr_rgb8(self, [y, cb, cr]: [__m256; 3], out: &mut [u8; 24]) {
        use crate::native::ycbcr::{
            B_BIAS, B_CB, B_SHIFT, G_BIAS, G_CB, G_CR, G_SHIFT, R_BIAS, R_CR, R_SHIFT,
        };
        // SAFETY: AVX2 (`self`).
        let rgb = unsafe {
            let (y, cb, cr) = (quantize_u8(y), quantize_u8(cb), quantize_u8(cr));
            let times = |a: __m256i, k: i32| _mm256_mullo_epi32(a, _mm256_set1_epi32(k));
            let red = _mm256_srai_epi32::<R_SHIFT>(_mm256_add_epi32(
                times(cr, R_CR),
                _mm256_set1_epi32(R_BIAS),
            ));
            let green = _mm256_srai_epi32::<G_SHIFT>(_mm256_add_epi32(
                _mm256_add_epi32(times(cb, G_CB), times(cr, G_CR)),
                _mm256_set1_epi32(G_BIAS),
            ));
            let blue = _mm256_srai_epi32::<B_SHIFT>(_mm256_add_epi32(
                times(cb, B_CB),
                _mm256_set1_epi32(B_BIAS),
            ));
            [red, green, blue].map(|delta| {
                let sum = _mm256_add_epi32(y, delta);
                _mm256_min_epi32(
                    _mm256_max_epi32(sum, _mm256_setzero_si256()),
                    _mm256_set1_epi32(255),
                )
            })
        };
        store_bytes(rgb, out);
    }
    const HT_QUAD_PAIR: bool = true;

    #[inline(always)]
    fn dequantize_eight(self, words: [u32; 8], params: DequantParams) -> [f32; 8] {
        let mut out = [0.0_f32; 8];
        // SAFETY: AVX2 (`self`); the load and the store cover the eight words of their arrays.
        unsafe {
            let word = _mm256_loadu_si256(words.as_ptr().cast());
            let magnitude = _mm256_and_si256(word, _mm256_set1_epi32(0x7FFF_FFFF));
            let samples = if params.irreversible_midpoint {
                let scaled =
                    _mm256_mul_ps(_mm256_cvtepi32_ps(magnitude), _mm256_set1_ps(params.scale));
                let sign = _mm256_and_si256(word, _mm256_set1_epi32(i32::MIN));
                _mm256_or_ps(scaled, _mm256_castsi256_ps(sign))
            } else {
                let shifted = _mm256_srl_epi32(magnitude, _mm_cvtsi32_si128(params.shift as i32));
                let sign = _mm256_srai_epi32::<31>(word);
                _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_xor_si256(shifted, sign), sign))
            };
            _mm256_storeu_ps(
                out.as_mut_ptr(),
                _mm256_mul_ps(samples, _mm256_set1_ps(params.step)),
            );
        }
        out
    }

    /// Two quads at once, one per 128-bit half: bit counts by prefix sums, each sample's bytes
    /// by a byte shuffle of the quad's 16-byte window, then variable shifts (see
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
        // `uq` at most 25 keeps every sample inside the 16-byte window (7 + 3 * 25 + 32 bits).
        // SAFETY: AVX2 (`self`) for every operation in this block; the loads read 16 bytes of
        // the two windows, the stores write the 16 bytes of the arrays.
        unsafe {
            let pair = |first: u32, second: u32| {
                _mm256_set_m128i(_mm_set1_epi32(second as i32), _mm_set1_epi32(first as i32))
            };
            let ones = _mm256_set1_epi32(-1);
            let one = _mm256_set1_epi32(1);
            let inf_v = pair(inf[0], inf[1]);
            let sig_shift = _mm256_setr_epi32(4, 5, 6, 7, 4, 5, 6, 7);
            let significant = _mm256_sub_epi32(
                _mm256_setzero_si256(),
                _mm256_and_si256(_mm256_srlv_epi32(inf_v, sig_shift), one),
            );
            let emb_k = _mm256_and_si256(
                _mm256_srlv_epi32(inf_v, _mm256_add_epi32(sig_shift, _mm256_set1_epi32(8))),
                one,
            );
            let emb_1 = _mm256_and_si256(
                _mm256_srlv_epi32(inf_v, _mm256_add_epi32(sig_shift, _mm256_set1_epi32(4))),
                one,
            );
            let m_n = _mm256_and_si256(_mm256_sub_epi32(pair(uq[0], uq[1]), emb_k), significant);

            // Exclusive prefix sum inside each quad: the bit offset of each sample.
            let pairs = _mm256_add_epi32(m_n, _mm256_slli_si256::<4>(m_n));
            let inclusive = _mm256_add_epi32(pairs, _mm256_slli_si256::<8>(pairs));
            let offsets = _mm256_slli_si256::<4>(inclusive);
            let [first_bits, second_bits] = [0, 1].map(|quad| ht_quad_bits(inf[quad], uq[quad]));

            let first = *position;
            let second = first.wrapping_add(first_bits);
            let window0 = _mm_loadu_si128(ht_window16(data, first).as_ptr().cast());
            let window1 = _mm_loadu_si128(ht_window16(data, second).as_ptr().cast());
            let window = _mm256_set_m128i(window1, window0);
            let positions =
                _mm256_add_epi32(offsets, pair((first & 7) as u32, (second & 7) as u32));
            let indices = _mm256_add_epi32(
                _mm256_shuffle_epi8(
                    _mm256_srli_epi32::<3>(positions),
                    _mm256_broadcastsi128_si256(_mm_setr_epi8(
                        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
                    )),
                ),
                _mm256_set1_epi32(0x0302_0100),
            );
            let gathered = _mm256_shuffle_epi8(window, indices);
            let ms_val =
                _mm256_srlv_epi32(gathered, _mm256_and_si256(positions, _mm256_set1_epi32(7)));
            *position = second.wrapping_add(second_bits);

            let shift = _mm256_and_si256(m_n, _mm256_set1_epi32(31));
            let mask = _mm256_andnot_si256(_mm256_sllv_epi32(ones, shift), ones);
            let e1 = _mm256_sllv_epi32(emb_1, shift);
            let v_n = _mm256_and_si256(
                _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(ms_val, mask), e1), one),
                significant,
            );
            let magnitude = _mm256_sll_epi32(
                _mm256_add_epi32(v_n, _mm256_set1_epi32(2)),
                _mm_cvtsi32_si128(p_shift as i32),
            );
            let samples = _mm256_and_si256(
                _mm256_or_si256(_mm256_slli_epi32::<31>(ms_val), magnitude),
                significant,
            );

            // Even lanes (top row) and odd lanes (bottom row) of both quads, in order.
            let unzip = |x: __m256i, odd: bool| {
                let picked = if odd {
                    _mm256_shuffle_epi32::<0b11_01_11_01>(x)
                } else {
                    _mm256_shuffle_epi32::<0b10_00_10_00>(x)
                };
                _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b10_00>(picked))
            };
            let mut out = HtQuadPair {
                top: [0; 4],
                bottom: [0; 4],
                v_n: [0; 4],
            };
            _mm_storeu_si128(out.top.as_mut_ptr().cast(), unzip(samples, false));
            _mm_storeu_si128(out.bottom.as_mut_ptr().cast(), unzip(samples, true));
            _mm_storeu_si128(out.v_n.as_mut_ptr().cast(), unzip(v_n, true));
            out
        }
    }

    /// As `ht_quad_pair`, with the rows dequantized in the vectors before they are stored.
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
        // `uq` at most 25 keeps every sample inside the 16-byte window (7 + 3 * 25 + 32 bits).
        // SAFETY: AVX2 (`self`) for every operation in this block; the loads read 16 bytes of
        // the two windows, the stores write the 16 bytes of the arrays.
        unsafe {
            let pair = |first: u32, second: u32| {
                _mm256_set_m128i(_mm_set1_epi32(second as i32), _mm_set1_epi32(first as i32))
            };
            let ones = _mm256_set1_epi32(-1);
            let one = _mm256_set1_epi32(1);
            let inf_v = pair(inf[0], inf[1]);
            let sig_shift = _mm256_setr_epi32(4, 5, 6, 7, 4, 5, 6, 7);
            let significant = _mm256_sub_epi32(
                _mm256_setzero_si256(),
                _mm256_and_si256(_mm256_srlv_epi32(inf_v, sig_shift), one),
            );
            let emb_k = _mm256_and_si256(
                _mm256_srlv_epi32(inf_v, _mm256_add_epi32(sig_shift, _mm256_set1_epi32(8))),
                one,
            );
            let emb_1 = _mm256_and_si256(
                _mm256_srlv_epi32(inf_v, _mm256_add_epi32(sig_shift, _mm256_set1_epi32(4))),
                one,
            );
            let m_n = _mm256_and_si256(_mm256_sub_epi32(pair(uq[0], uq[1]), emb_k), significant);

            // Exclusive prefix sum inside each quad: the bit offset of each sample.
            let pairs = _mm256_add_epi32(m_n, _mm256_slli_si256::<4>(m_n));
            let inclusive = _mm256_add_epi32(pairs, _mm256_slli_si256::<8>(pairs));
            let offsets = _mm256_slli_si256::<4>(inclusive);
            let [first_bits, second_bits] = [0, 1].map(|quad| ht_quad_bits(inf[quad], uq[quad]));

            let first = *position;
            let second = first.wrapping_add(first_bits);
            let window0 = _mm_loadu_si128(ht_window16(data, first).as_ptr().cast());
            let window1 = _mm_loadu_si128(ht_window16(data, second).as_ptr().cast());
            let window = _mm256_set_m128i(window1, window0);
            let positions =
                _mm256_add_epi32(offsets, pair((first & 7) as u32, (second & 7) as u32));
            let indices = _mm256_add_epi32(
                _mm256_shuffle_epi8(
                    _mm256_srli_epi32::<3>(positions),
                    _mm256_broadcastsi128_si256(_mm_setr_epi8(
                        0, 0, 0, 0, 4, 4, 4, 4, 8, 8, 8, 8, 12, 12, 12, 12,
                    )),
                ),
                _mm256_set1_epi32(0x0302_0100),
            );
            let gathered = _mm256_shuffle_epi8(window, indices);
            let ms_val =
                _mm256_srlv_epi32(gathered, _mm256_and_si256(positions, _mm256_set1_epi32(7)));
            *position = second.wrapping_add(second_bits);

            let shift = _mm256_and_si256(m_n, _mm256_set1_epi32(31));
            let mask = _mm256_andnot_si256(_mm256_sllv_epi32(ones, shift), ones);
            let e1 = _mm256_sllv_epi32(emb_1, shift);
            let v_n = _mm256_and_si256(
                _mm256_or_si256(_mm256_or_si256(_mm256_and_si256(ms_val, mask), e1), one),
                significant,
            );
            let magnitude = _mm256_sll_epi32(
                _mm256_add_epi32(v_n, _mm256_set1_epi32(2)),
                _mm_cvtsi32_si128(p_shift as i32),
            );
            let samples = _mm256_and_si256(
                _mm256_or_si256(_mm256_slli_epi32::<31>(ms_val), magnitude),
                significant,
            );

            // Dequantize all eight samples, then take the even lanes (top row) and the odd lanes
            // (bottom row) of both quads, in order.
            let magnitude_mask = _mm256_set1_epi32(0x7FFF_FFFF);
            let magnitude = _mm256_and_si256(samples, magnitude_mask);
            let values = if params.irreversible_midpoint {
                let scaled =
                    _mm256_mul_ps(_mm256_cvtepi32_ps(magnitude), _mm256_set1_ps(params.scale));
                let sign = _mm256_and_si256(samples, _mm256_set1_epi32(i32::MIN));
                _mm256_or_ps(scaled, _mm256_castsi256_ps(sign))
            } else {
                let shifted = _mm256_srl_epi32(magnitude, _mm_cvtsi32_si128(params.shift as i32));
                let sign = _mm256_srai_epi32::<31>(samples);
                _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_xor_si256(shifted, sign), sign))
            };
            let values = _mm256_castps_si256(_mm256_mul_ps(values, _mm256_set1_ps(params.step)));
            let unzip = |x: __m256i, odd: bool| {
                let picked = if odd {
                    _mm256_shuffle_epi32::<0b11_01_11_01>(x)
                } else {
                    _mm256_shuffle_epi32::<0b10_00_10_00>(x)
                };
                _mm256_castsi256_si128(_mm256_permute4x64_epi64::<0b10_00>(picked))
            };
            let mut out = HtQuadPairF32 {
                top: [0.0; 4],
                bottom: [0.0; 4],
                v_n: [0; 4],
            };
            _mm_storeu_si128(out.top.as_mut_ptr().cast(), unzip(values, false));
            _mm_storeu_si128(out.bottom.as_mut_ptr().cast(), unzip(values, true));
            _mm_storeu_si128(out.v_n.as_mut_ptr().cast(), unzip(v_n, true));
            out
        }
    }
}

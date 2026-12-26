//! The sixteen-lane AVX-512 kernels of the hottest loops after Tier-1: 5/3 and 9/7 lifting in
//! both directions and the RGB8 packs. Each gives the values of the eight-lane kernel it stands
//! for, operation by operation. Ends of rows are masked loads and stores, so there is no scalar
//! tail. Called through [`super::Avx2<true>`], which proves the processor runs them.

#[cfg(target_arch = "x86")]
use core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

use crate::math::{dwt, mct};

/// The first `len.min(16)` lanes.
#[inline]
fn first_lanes(len: usize) -> __mmask16 {
    if len >= 16 { !0 } else { (1_u16 << len) - 1 }
}

/// Up to sixteen values of `slice` from `at`, zeros past its end.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn load_part(slice: &[f32], at: usize) -> __m512 {
    let rest = slice.get(at..).unwrap_or_default();
    // SAFETY: the mask keeps the load inside the `rest.len()` values of `rest`.
    unsafe { _mm512_maskz_loadu_ps(first_lanes(rest.len()), rest.as_ptr()) }
}

/// The first values of `value` into `slice` from `at`, as many as it holds, at most sixteen.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn store_part(value: __m512, slice: &mut [f32], at: usize) {
    let rest = slice.get_mut(at..).unwrap_or_default();
    // SAFETY: the mask keeps the store inside the `rest.len()` values of `rest`.
    unsafe { _mm512_mask_storeu_ps(rest.as_mut_ptr(), first_lanes(rest.len()), value) }
}

/// A band row under the symmetric extension of its row (F.3.7): sample `i` past the end is
/// sample `mirror - i`, each times `scale`.
#[derive(Clone, Copy)]
struct Band<'a> {
    samples: &'a [f32],
    mirror: i32,
    scale: __m512,
}

impl Band<'_> {
    /// Samples `16 * block..` of the extended band, of which those within a few of the end are
    /// exact: farther ones reach no output. The band holds sixteen samples or more.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    fn block(self, block: usize) -> __m512 {
        let start = 16 * block;
        if let Some(lanes) = self
            .samples
            .get(start..)
            .and_then(<[f32]>::first_chunk::<16>)
        {
            // SAFETY: the sixteen values of `lanes`.
            let lanes = unsafe { _mm512_loadu_ps(lanes.as_ptr()) };
            return _mm512_mul_ps(lanes, self.scale);
        }
        let base = self.samples.len() - 16;
        let iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let index = _mm512_add_epi32(iota, _mm512_set1_epi32(start as i32));
        let index = _mm512_min_epi32(
            index,
            _mm512_sub_epi32(_mm512_set1_epi32(self.mirror), index),
        );
        let index = _mm512_sub_epi32(index, _mm512_set1_epi32(base as i32));
        // A negative index takes some lane of the sixteen, never outside them.
        let lanes = _mm512_permutexvar_ps(index, load_part(self.samples, base));
        _mm512_mul_ps(lanes, self.scale)
    }
}

/// Lane 15 of `previous`, then lanes 0..15 of `value`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn before(previous: __m512, value: __m512) -> __m512 {
    _mm512_castsi512_ps(_mm512_alignr_epi32::<15>(
        _mm512_castps_si512(value),
        _mm512_castps_si512(previous),
    ))
}

/// Lanes 1..16 of `value`, then lane 0 of `next`.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn after(value: __m512, next: __m512) -> __m512 {
    _mm512_castsi512_ps(_mm512_alignr_epi32::<1>(
        _mm512_castps_si512(next),
        _mm512_castps_si512(value),
    ))
}

/// `low` and `high` alternating, scaled, into `out` from `at`, as many as it holds.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn interleave(low: __m512, high: __m512, scale: __m512, out: &mut [f32], at: usize) {
    let first = _mm512_setr_epi32(0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
    let second = _mm512_add_epi32(first, _mm512_set1_epi32(8));
    let front = _mm512_permutex2var_ps(low, first, high);
    let back = _mm512_permutex2var_ps(low, second, high);
    store_part(_mm512_mul_ps(front, scale), out, at);
    store_part(_mm512_mul_ps(back, scale), out, at + 16);
}

/// The horizontal synthesis of columns `first_column..` of a row that starts low-pass, as many
/// as `out` holds, from its two band rows, of sixteen samples or more each. `first_column` is a
/// multiple of 32. With `REVERSIBLE`, 5/3 (the two scales unused), else 9/7: both bands are
/// scaled as they are loaded (`K`, `high_pass`) and the row's samples by `row_scale`. A block of
/// sixteen pairs is lifted at a time; one before `first_column` warms up the lifting, its wrong
/// left edge spreading a few lanes of it only.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(super) fn synthesize_row<const REVERSIBLE: bool>(
    low: &[f32],
    high: &[f32],
    out: &mut [f32],
    first_column: usize,
    high_pass: f32,
    row_scale: f32,
) {
    let odd = (low.len() + high.len()) % 2;
    let (low_len, high_len) = (low.len() as i32, high.len() as i32);
    let (low_scale, high_scale) = if REVERSIBLE {
        (1.0, 1.0)
    } else {
        (dwt::DWT97_KAPPA_F32, high_pass)
    };
    let low = Band {
        samples: low,
        mirror: if odd == 0 {
            2 * low_len - 1
        } else {
            2 * low_len - 2
        },
        scale: _mm512_set1_ps(low_scale),
    };
    let high = Band {
        samples: high,
        mirror: if odd == 0 {
            2 * high_len - 2
        } else {
            2 * high_len - 1
        },
        scale: _mm512_set1_ps(high_scale),
    };
    let first = first_column / 32;
    let start = first.saturating_sub(1);
    let end = first + out.len().div_ceil(32);
    // T.800 F.3.7: high sample -1 mirrors high sample 0.
    let edge = |value: __m512| _mm512_permutexvar_ps(_mm512_setzero_si512(), value);
    let column = |block: usize| 32 * (block - first);

    if REVERSIBLE {
        let quarter = _mm512_set1_ps(0.25);
        let half = _mm512_set1_ps(0.5);
        let update = |previous: __m512, high: __m512, low: __m512| {
            let sum = _mm512_add_ps(before(previous, high), high);
            let sum = _mm512_fmadd_ps(sum, quarter, half);
            _mm512_sub_ps(low, _mm512_roundscale_ps::<_MM_FROUND_TO_NEG_INF>(sum))
        };
        let mut high0 = high.block(start);
        let first_low = low.block(start);
        let mut low1 = update(edge(high0), high0, first_low);
        for block in start..end {
            let next_high0 = high.block(block + 1);
            let next_low1 = update(high0, next_high0, low.block(block + 1));
            let sum = _mm512_add_ps(low1, after(low1, next_low1));
            let sum = _mm512_mul_ps(sum, half);
            let high1 = _mm512_add_ps(high0, _mm512_roundscale_ps::<_MM_FROUND_TO_NEG_INF>(sum));
            if block >= first {
                interleave(low1, high1, _mm512_set1_ps(1.0), out, column(block));
            }
            (high0, low1) = (next_high0, next_low1);
        }
        return;
    }

    let delta = _mm512_set1_ps(dwt::IDWT97_NEG_DELTA_F32);
    let gamma = _mm512_set1_ps(dwt::IDWT97_NEG_GAMMA_F32);
    let beta = _mm512_set1_ps(dwt::IDWT97_NEG_BETA_F32);
    let alpha = _mm512_set1_ps(dwt::IDWT97_NEG_ALPHA_F32);
    let row_scale = _mm512_set1_ps(row_scale);
    // Low sample `k` lies between high samples `k - 1` and `k`; high sample `k` between low
    // samples `k` and `k + 1`.
    let update = |previous: __m512, high: __m512, low: __m512, c: __m512| {
        _mm512_fmadd_ps(_mm512_add_ps(before(previous, high), high), c, low)
    };
    let predict = |low: __m512, next: __m512, high: __m512, c: __m512| {
        _mm512_fmadd_ps(_mm512_add_ps(low, after(low, next)), c, high)
    };
    let (low0, high0) = (low.block(start), high.block(start));
    let (next_low0, mut next_high0) = (low.block(start + 1), high.block(start + 1));
    let low1 = update(edge(high0), high0, low0, delta);
    let mut next_low1 = update(high0, next_high0, next_low0, delta);
    let mut high1 = predict(low1, next_low1, high0, gamma);
    let mut low2 = update(edge(high1), high1, low1, beta);
    for block in start..end {
        let (block_low0, block_high0) = (low.block(block + 2), high.block(block + 2));
        let block_low1 = update(next_high0, block_high0, block_low0, delta);
        let next_high1 = predict(next_low1, block_low1, next_high0, gamma);
        let next_low2 = update(high1, next_high1, next_low1, beta);
        let high2 = predict(low2, next_low2, high1, alpha);
        if block >= first {
            interleave(low2, high2, row_scale, out, column(block));
        }
        (next_high0, next_low1, high1, low2) = (block_high0, block_low1, next_high1, next_low2);
    }
}

/// The vertical lifting of [`crate::native::j2c::idwt`]'s window of `ROWS` rows of equal width,
/// wavefront `j` running step `k` on row `STEPS + 2 * j - k` from its two neighbors.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(super) fn lift_window<const REVERSIBLE: bool, const ROWS: usize>(
    rows: &mut [&mut [f32]; ROWS],
) {
    let steps = if REVERSIBLE { 2 } else { 4 };
    let coefficients = [
        _mm512_set1_ps(dwt::IDWT97_NEG_DELTA_F32),
        _mm512_set1_ps(dwt::IDWT97_NEG_GAMMA_F32),
        _mm512_set1_ps(dwt::IDWT97_NEG_BETA_F32),
        _mm512_set1_ps(dwt::IDWT97_NEG_ALPHA_F32),
    ];
    let lift = |step: usize, current: __m512, above: __m512, below: __m512| {
        let sum = _mm512_add_ps(above, below);
        if !REVERSIBLE {
            _mm512_fmadd_ps(sum, coefficients[step], current)
        } else if step == 0 {
            let sum = _mm512_mul_ps(
                _mm512_add_ps(sum, _mm512_set1_ps(2.0)),
                _mm512_set1_ps(0.25),
            );
            _mm512_sub_ps(current, _mm512_roundscale_ps::<_MM_FROUND_TO_NEG_INF>(sum))
        } else {
            let sum = _mm512_mul_ps(sum, _mm512_set1_ps(0.5));
            _mm512_add_ps(current, _mm512_roundscale_ps::<_MM_FROUND_TO_NEG_INF>(sum))
        }
    };
    let width = rows[0].len();
    for at in (0..width).step_by(16) {
        let mut window = [_mm512_setzero_ps(); ROWS];
        for row in 0..ROWS {
            window[row] = load_part(rows[row], at);
        }
        for wavefront in 0..(ROWS - steps) / 2 {
            for step in 0..steps {
                let row = 2 * wavefront + steps - step;
                window[row] = lift(step, window[row], window[row - 1], window[row + 1]);
            }
        }
        // The first and last rows are only read.
        for row in 1..ROWS - 1 {
            store_part(window[row], rows[row], at);
        }
    }
}

/// [`crate::native::color::round_to_u8`] of sixteen samples: NaN and negatives to 0, at most
/// 255, halves away from zero.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn quantize(value: __m512) -> __m512i {
    // `max` gives its second operand for NaN.
    let value = _mm512_min_ps(
        _mm512_max_ps(value, _mm512_setzero_ps()),
        _mm512_set1_ps(255.0),
    );
    let floor = _mm512_roundscale_ps::<_MM_FROUND_TO_NEG_INF>(value);
    let up = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(_mm512_sub_ps(value, floor), _mm512_set1_ps(0.5));
    let whole = _mm512_cvttps_epi32(floor);
    _mm512_mask_add_epi32(whole, up, whole, _mm512_set1_epi32(1))
}

/// Y, Cb, Cr bytes turned to RGB as [`crate::native::ycbcr::ycbcr_to_rgb`] does.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn ycbcr_to_rgb([y, cb, cr]: [__m512i; 3]) -> [__m512i; 3] {
    use crate::native::ycbcr::{
        B_BIAS, B_CB, B_SHIFT, G_BIAS, G_CB, G_CR, G_SHIFT, R_BIAS, R_CR, R_SHIFT,
    };
    let times = |a: __m512i, k: i32| _mm512_mullo_epi32(a, _mm512_set1_epi32(k));
    let red = _mm512_srai_epi32::<{ R_SHIFT as u32 }>(_mm512_add_epi32(
        times(cr, R_CR),
        _mm512_set1_epi32(R_BIAS),
    ));
    let green = _mm512_srai_epi32::<{ G_SHIFT as u32 }>(_mm512_add_epi32(
        _mm512_add_epi32(times(cb, G_CB), times(cr, G_CR)),
        _mm512_set1_epi32(G_BIAS),
    ));
    let blue = _mm512_srai_epi32::<{ B_SHIFT as u32 }>(_mm512_add_epi32(
        times(cb, B_CB),
        _mm512_set1_epi32(B_BIAS),
    ));
    [red, green, blue].map(
        #[inline(always)]
        |delta| {
            let sum = _mm512_add_epi32(y, delta);
            _mm512_min_epi32(
                _mm512_max_epi32(sum, _mm512_setzero_si512()),
                _mm512_set1_epi32(255),
            )
        },
    )
}

/// The pixels of `out` (whole triples), sixteen at a time: `samples` gives the Red, Green and
/// Blue (with `YCBCR`, Y, Cb and Cr) of the sixteen from a pixel index.
#[inline]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
fn pack<const YCBCR: bool>(out: &mut [u8], samples: impl Fn(usize) -> [__m512; 3]) {
    // The three low bytes of each 32-bit lane.
    const ORDER: [u8; 64] = {
        let mut order = [0; 64];
        let mut i = 0;
        while i < 48 {
            order[i] = (i / 3 * 4 + i % 3) as u8;
            i += 1;
        }
        order
    };
    // SAFETY: the 64 bytes of `ORDER`.
    let order = unsafe { _mm512_loadu_si512(ORDER.as_ptr().cast()) };
    for (block, chunk) in out.chunks_mut(48).enumerate() {
        let [a, b, c] = samples(16 * block);
        let mut rgb = [quantize(a), quantize(b), quantize(c)];
        if YCBCR {
            rgb = ycbcr_to_rgb(rgb);
        }
        let [r, g, b] = rgb;
        let dwords = _mm512_or_si512(
            r,
            _mm512_or_si512(_mm512_slli_epi32::<8>(g), _mm512_slli_epi32::<16>(b)),
        );
        let bytes = _mm512_permutexvar_epi8(order, dwords);
        let mask = if chunk.len() >= 48 {
            (1_u64 << 48) - 1
        } else {
            (1_u64 << chunk.len()) - 1
        };
        // SAFETY: the mask keeps the store inside the `chunk.len()` bytes of `chunk`.
        unsafe { _mm512_mask_storeu_epi8(chunk.as_mut_ptr().cast(), mask, bytes) }
    }
}

/// `crate::native::color::pack_rgb8` (with `YCBCR`, `pack_ycbcr_rgb8`) of the `len` first
/// pixels; `out` holds `3 * len` bytes.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(super) fn pack_rgb8<const YCBCR: bool>([r, g, b]: [&[f32]; 3], out: &mut [u8]) {
    pack::<YCBCR>(
        out,
        #[inline(always)]
        |at| [load_part(r, at), load_part(g, at), load_part(b, at)],
    );
}

/// The fused ICT pack of `crate::native::j2c::mct`: the 9/7 inverse colour transform, `addends`,
/// with `CENTERED` the rounding to whole numbers then `shift`, and the RGB8 pack.
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
pub(super) fn ict_rgb8<const CENTERED: bool, const YCBCR: bool>(
    [luma, cb, cr]: [&[f32]; 3],
    addends: [f32; 3],
    shift: [f32; 3],
    out: &mut [u8],
) {
    let red_cr = _mm512_set1_ps(mct::ICT_INV_R_CR);
    let green_cr = _mm512_set1_ps(mct::ICT_INV_G_CR);
    let green_cb = _mm512_set1_ps(mct::ICT_INV_G_CB);
    let blue_cb = _mm512_set1_ps(mct::ICT_INV_B_CB);
    let level = [
        _mm512_set1_ps(addends[0]),
        _mm512_set1_ps(addends[1]),
        _mm512_set1_ps(addends[2]),
    ];
    let shift = [
        _mm512_set1_ps(shift[0]),
        _mm512_set1_ps(shift[1]),
        _mm512_set1_ps(shift[2]),
    ];
    pack::<YCBCR>(
        out,
        #[inline(always)]
        |at| {
            let y = load_part(luma, at);
            let b = load_part(cb, at);
            let r = load_part(cr, at);
            let mut rgb = [
                _mm512_add_ps(_mm512_fmadd_ps(r, red_cr, y), level[0]),
                _mm512_add_ps(
                    _mm512_fmadd_ps(r, green_cr, _mm512_fmadd_ps(b, green_cb, y)),
                    level[1],
                ),
                _mm512_add_ps(_mm512_fmadd_ps(b, blue_cb, y), level[2]),
            ];
            if CENTERED {
                for (value, shift) in rgb.iter_mut().zip(shift) {
                    *value = _mm512_add_ps(
                        _mm512_roundscale_ps::<_MM_FROUND_TO_NEAREST_INT>(*value),
                        shift,
                    );
                }
            }
            rgb
        },
    );
}

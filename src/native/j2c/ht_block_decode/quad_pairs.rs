// SPDX-License-Identifier: MIT OR Apache-2.0

//! One quad row of a cleanup-and-magnitude/sign block decode on vectors: the cleanup symbols of
//! a pair of quads (serial: MEL and VLC), then their samples two quads at a time. The vector work
//! of a pair does not depend on the next pair's symbols, so the core overlaps the two.

use super::cleanup::{decode_dense_pair_symbols, decode_initial_pair_symbols, decode_pair_symbols};
use super::magnitude::decode_magnitude_sign_pair_from_cleanup;
use super::readers::{FlatBitReader, MelDecoder, VlcBits};
use crate::native::math::{DequantParams, Simd, dequantize_word};

/// Largest per-sample bit budget (`missing_msbs + 2`) the vector kernels take: a quad then spans
/// at most `7 + 3 * 25` bits plus 32 for its last sample, inside the 16-byte window, and
/// `p >= 7` so the 31-bit `p == 0` reconstruction never occurs.
pub(super) const MAX_VECTOR_MMSBP2: u32 = 25;

/// What a quad row stores for each decoded word: the word itself (`Raw`, for the passes that
/// follow to refine) or the final dequantized `f32` (`DequantParams`, for blocks that end here).
pub(super) trait QuadOutput: Copy {
    type Sample: Copy;
    /// The stored form of the word zero.
    fn zero(self) -> Self::Sample;
    /// Decode the two quads that start at bit `position` of the MagSgn bytes `data`: their
    /// top and bottom rows in the stored form, and the `v_n` lanes.
    fn quad_pair<S: Simd>(
        self,
        simd: S,
        data: &[u8],
        position: &mut usize,
        inf: [u32; 2],
        uq: [u32; 2],
        p_shift: u32,
    ) -> ([Self::Sample; 4], [Self::Sample; 4], [u32; 4]);
    /// The per-quad code for the last one or two quads of a row whose width is not a multiple
    /// of four; arguments as `decode_magnitude_sign_pair_from_cleanup`.
    #[allow(
        clippy::too_many_arguments,
        reason = "the cursor state of the per-quad code"
    )]
    fn tail_pair(
        self,
        magsgn: &mut FlatBitReader<'_>,
        decoded_data: &mut [Self::Sample],
        v_n_scratch: &mut [u32],
        inf: u32,
        uq: u32,
        mmsbp2: u32,
        p: u32,
        width: u32,
        stride: usize,
        second_row_present: bool,
        x: &mut u32,
        dp: &mut usize,
        vp: &mut usize,
        carry: &mut u32,
    ) -> Option<()>;
}

/// The decoded words as they are.
#[derive(Clone, Copy)]
pub(super) struct Raw;

impl QuadOutput for Raw {
    type Sample = u32;
    #[inline(always)]
    fn zero(self) -> u32 {
        0
    }
    #[inline(always)]
    fn quad_pair<S: Simd>(
        self,
        simd: S,
        data: &[u8],
        position: &mut usize,
        inf: [u32; 2],
        uq: [u32; 2],
        p_shift: u32,
    ) -> ([u32; 4], [u32; 4], [u32; 4]) {
        let pair = simd.ht_quad_pair(data, position, inf, uq, p_shift);
        (pair.top, pair.bottom, pair.v_n)
    }
    #[inline(always)]
    fn tail_pair(
        self,
        magsgn: &mut FlatBitReader<'_>,
        decoded_data: &mut [u32],
        v_n_scratch: &mut [u32],
        inf: u32,
        uq: u32,
        mmsbp2: u32,
        p: u32,
        width: u32,
        stride: usize,
        second_row_present: bool,
        x: &mut u32,
        dp: &mut usize,
        vp: &mut usize,
        carry: &mut u32,
    ) -> Option<()> {
        decode_magnitude_sign_pair_from_cleanup(
            magsgn,
            decoded_data,
            v_n_scratch,
            inf,
            uq,
            mmsbp2,
            p,
            width,
            stride,
            second_row_present,
            x,
            dp,
            vp,
            carry,
        )
    }
}

impl QuadOutput for DequantParams {
    type Sample = f32;
    #[inline(always)]
    fn zero(self) -> f32 {
        dequantize_word(0, self)
    }
    #[inline(always)]
    fn quad_pair<S: Simd>(
        self,
        simd: S,
        data: &[u8],
        position: &mut usize,
        inf: [u32; 2],
        uq: [u32; 2],
        p_shift: u32,
    ) -> ([f32; 4], [f32; 4], [u32; 4]) {
        let pair = simd.ht_quad_pair_f32(data, position, inf, uq, p_shift, self);
        (pair.top, pair.bottom, pair.v_n)
    }
    /// Direct blocks have a width that is a multiple of four, so no quad is left over.
    #[inline(always)]
    fn tail_pair(
        self,
        _: &mut FlatBitReader<'_>,
        _: &mut [f32],
        _: &mut [u32],
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: u32,
        _: usize,
        _: bool,
        _: &mut u32,
        _: &mut usize,
        _: &mut usize,
        _: &mut u32,
    ) -> Option<()> {
        None
    }
}

/// The quad row at line `y`: [`decode_row_of`] for the kind of row it is. `joint` is that of
/// [`joint_lookup_pays`].
#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    reason = "row walker of the dispatched block decode, with its inputs explicit"
)]
#[inline(always)]
pub(super) fn decode_quad_pair_row<S: Simd, V: VlcBits, O: QuadOutput>(
    joint: bool,
    simd: S,
    output: O,
    mel: &mut MelDecoder<'_>,
    vlc: &mut V,
    run: &mut i32,
    magsgn: &mut FlatBitReader<'_>,
    scratch: &mut [u16],
    decoded_data: &mut [O::Sample],
    v_n_scratch: &mut [u32],
    missing_msbs: u32,
    width: u32,
    height: u32,
    y: u32,
    stride: u32,
    sstr: usize,
) -> Option<()> {
    macro_rules! row {
        ($kind:expr) => {
            decode_row_of::<S, V, O, { $kind }>(
                simd,
                output,
                mel,
                vlc,
                run,
                magsgn,
                scratch,
                decoded_data,
                v_n_scratch,
                missing_msbs,
                width,
                height,
                y,
                stride,
                sstr,
            )
        };
    }
    if y == 0 {
        return row!(FIRST);
    }
    // Bit 0 of a `v_n` tells whether one of the two samples it stands for is significant. If all
    // are, no quad has an empty context, and a pair takes one lookup.
    let above = v_n_scratch.get(..=width as usize / 4 * 2)?;
    if joint && above.iter().fold(1, |all, v| all & v) != 0 {
        row!(DENSE)
    } else {
        row!(OTHER)
    }
}

/// Coded bits a sample from which [`joint_lookup_pays`].
const JOINT_BITS_PER_SAMPLE: u64 = 4;

/// Whether the dense rows of a block of `width` x `height` samples, with a cleanup segment of
/// `length` bytes, take the joint table: blocks of low rates decode faster without it.
pub(super) fn joint_lookup_pays(length: usize, width: u32, height: u32) -> bool {
    length as u64 * 8 >= JOINT_BITS_PER_SAMPLE * u64::from(width) * u64::from(height)
}

/// The kinds of quad rows, each with a pair loop of its own.
const FIRST: u8 = 0;
/// All above is significant.
const DENSE: u8 = 1;
const OTHER: u8 = 2;

/// The quad row of the kind `KIND` at line `y` (0 for the first row, whose `uq` is as decoded):
/// symbols, then samples, a pair of quads at a time; the vector kernel takes full groups of four
/// columns, the per-quad code the last one or two quads. Leaves the cleanup scratch, `v_n` and
/// output as the separate cleanup and magnitude/sign row functions do. The rows are sliced to
/// their pairs up front, so the pair loop has hardly any bounds checks.
#[allow(
    clippy::inline_always,
    clippy::too_many_arguments,
    clippy::cast_possible_truncation,
    reason = "row walker of the dispatched block decode, with its inputs explicit; 16-bit symbols"
)]
#[inline(always)]
fn decode_row_of<S: Simd, V: VlcBits, O: QuadOutput, const KIND: u8>(
    simd: S,
    output: O,
    mel: &mut MelDecoder<'_>,
    vlc: &mut V,
    run: &mut i32,
    magsgn: &mut FlatBitReader<'_>,
    scratch: &mut [u16],
    decoded_data: &mut [O::Sample],
    v_n_scratch: &mut [u32],
    missing_msbs: u32,
    width: u32,
    height: u32,
    y: u32,
    stride: u32,
    sstr: usize,
) -> Option<()> {
    let p = 30 - missing_msbs;
    let mmsbp2 = missing_msbs + 2;
    let stride = stride as usize;
    let second_row_present = y + 1 < height;
    let columns = width as usize;
    let full = columns / 4;
    let mut c_q = 0u32;
    let mut carry = 0u32;
    let zero = output.zero();

    let row_offset = (y >> 1) as usize * sstr;
    let (above_rows, rest) = scratch.split_at_mut(row_offset);
    let symbols = rest.get_mut(..sstr)?;
    let above: &[u16] = if KIND == FIRST {
        &[]
    } else {
        above_rows.get(row_offset - sstr..)?
    };
    let (pair_symbols, tail_symbols) = symbols.split_at_mut_checked(4 * full)?;
    let pair_symbols = pair_symbols.as_chunks_mut::<4>().0;

    // `kappa` of a later row's quad: from the `v_n` of the row above (read before this row
    // overwrites it), as soon as it has two significant samples.
    let kappa = |inf: u32, above: u32| {
        let mut gamma = inf & 0xF0;
        gamma &= gamma.wrapping_sub(0x10);
        if gamma != 0 { (above | 2).ilog2() } else { 1 }
    };

    {
        let rows = decoded_data.get_mut(y as usize * stride..)?;
        let (first, second) = match rows.split_at_mut_checked(stride) {
            Some((first, second)) => (first, second),
            None => (rows, Default::default()),
        };
        let first = first.get_mut(..4 * full)?.as_chunks_mut::<4>().0;
        let second = if second_row_present {
            second.get_mut(..4 * full)?.as_chunks_mut::<4>().0
        } else {
            Default::default()
        };
        // One entry per pair, and one more for the carry: slicing to exactly that lets the pair
        // loop drop its bounds checks.
        let v_n = v_n_scratch.get_mut(..2 * full + 2)?.as_chunks_mut::<2>().0;
        let above_pairs = if KIND == FIRST {
            Default::default()
        } else {
            above.get(..4 * full + 4)?.as_chunks::<4>().0
        };

        for (index, (pair, top_out)) in pair_symbols.iter_mut().zip(first.iter_mut()).enumerate() {
            // Two quads in zero context inside one MEL run of zeros code no VLC, U-VLC or
            // MagSgn bits: they are the symbols zero (and `u` one on the first row), when the
            // row above also leaves their context empty.
            let in_run = c_q == 0 && *run >= 4;
            let [inf0, u0, inf1, u1] = if KIND == FIRST {
                if in_run {
                    *run -= 4;
                    [0, 1, 0, 1]
                } else {
                    decode_initial_pair_symbols::<true, _>(mel, vlc, run, &mut c_q, true)?
                }
            } else if KIND == DENSE {
                decode_dense_pair_symbols(vlc, &mut c_q)
            } else {
                let (here, next) = (above_pairs[index], above_pairs[index + 1]);
                let table = [here[0], here[1], here[2], here[3], next[0]];
                if in_run && (table[0] | table[2]) & 0xA0 == 0 && table[4] & 0x20 == 0 {
                    *run -= 4;
                    [0; 4]
                } else {
                    decode_pair_symbols::<true, _>(
                        mel,
                        vlc,
                        run,
                        &mut c_q,
                        |k| u32::from(table[k]),
                        true,
                    )?
                }
            };
            *pair = [inf0 as u16, u0 as u16, inf1 as u16, u1 as u16];
            let (uq0, uq1) = if KIND == FIRST {
                (u0, u1)
            } else {
                let [above0, above1] = v_n[index];
                let [above2, _] = v_n[index + 1];
                (
                    u0 + kappa(inf0, above0 | above1),
                    u1 + kappa(inf1, above1 | above2),
                )
            };
            if uq0 > mmsbp2 || uq1 > mmsbp2 {
                return None;
            }

            if (inf0 | inf1) & 0xF0 == 0 {
                top_out.fill(zero);
                if let Some(second) = second.get_mut(index) {
                    second.fill(zero);
                }
                v_n[index] = [carry, 0];
                carry = 0;
            } else {
                let mut position = magsgn.position();
                let (top, bottom, lanes) = output.quad_pair(
                    simd,
                    magsgn.bytes(),
                    &mut position,
                    [inf0, inf1],
                    [uq0, uq1],
                    p - 1,
                );
                magsgn.set_position(position);
                *top_out = top;
                if let Some(second) = second.get_mut(index) {
                    *second = bottom;
                }
                v_n[index] = [carry | lanes[0], lanes[1] | lanes[2]];
                carry = lanes[3];
            }
        }
    }

    let mut vp = 2 * full;
    let mut dp = y as usize * stride + 4 * full;
    let mut x = 4 * full as u32;
    let mut sp = 4 * full;
    if x < width {
        // Width not a multiple of four: the one or two quads that are left.
        let second_quad = x + 2 < width;
        let [inf0, u0, inf1, u1] = if KIND == FIRST {
            decode_initial_pair_symbols::<true, _>(mel, vlc, run, &mut c_q, second_quad)?
        } else {
            let above_at = |k: usize| u32::from(above.get(4 * full + k).copied().unwrap_or(0));
            decode_pair_symbols::<true, _>(mel, vlc, run, &mut c_q, above_at, second_quad)?
        };
        let tail = tail_symbols.get_mut(..4)?;
        tail.copy_from_slice(&[inf0 as u16, u0 as u16, inf1 as u16, u1 as u16]);
        sp += 4;
        let (uq0, uq1) = if KIND == FIRST {
            (u0, u1)
        } else {
            (
                u0 + kappa(inf0, v_n_scratch[vp] | v_n_scratch[vp + 1]),
                u1 + kappa(inf1, v_n_scratch[vp + 1] | v_n_scratch[vp + 2]),
            )
        };
        let mut column = x;
        for (inf, uq) in [(inf0, uq0), (inf1, uq1)] {
            if column >= width {
                break;
            }
            output.tail_pair(
                magsgn,
                decoded_data,
                v_n_scratch,
                inf,
                uq,
                mmsbp2,
                p,
                width,
                stride,
                second_row_present,
                &mut column,
                &mut dp,
                &mut vp,
                &mut carry,
            )?;
        }
        x = column;
    }
    let _ = x;
    let sentinel = if sp == 4 * full {
        tail_symbols
    } else {
        &mut tail_symbols[4..]
    };
    // With no room left in the row, the next row's first symbols stand in; it rewrites them.
    if let Some(sentinel) = sentinel.get_mut(..2) {
        sentinel.fill(0);
    }
    v_n_scratch[vp] = carry;

    Some(())
}

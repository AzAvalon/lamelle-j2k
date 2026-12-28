// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-planes to coefficients. A bit-plane is stored as one word for each 16 columns of a stripe,
//! like the state in `grid`, so a decision costs one bit operation; the bits of each coefficient
//! are put together once, after the last pass. As in j2k 0.15.1.

use super::grid::{COLUMNS, Grid, ROWS};
use super::neighbours::TOP_ROW;
use super::state::SignMagnitude;

/// Bit-planes put together at once: a byte of each coefficient.
const GROUP: usize = 8;
/// A word with at most as many bits to look at (significant samples by bit-planes) is put
/// together a sample at a time.
const FEW_BITS: usize = 40;
const LOW_NIBBLES: u64 = 0x0F0F_0F0F_0F0F_0F0F;

/// The bits of a row in eight bit-planes, lowest first, as a byte for each column.
#[allow(clippy::inline_always, reason = "Tier-1 output hot path")]
#[inline(always)]
fn row_bytes(planes: &[u64; GROUP], row: usize) -> [u8; COLUMNS] {
    let mut nibbles = [0; 2];
    for (step, word) in planes.iter().enumerate() {
        nibbles[step / 4] |= (word >> row & TOP_ROW) << (step % 4);
    }
    let [low, high] = nibbles;
    let even = (low & LOW_NIBBLES | (high & LOW_NIBBLES) << 4).to_le_bytes();
    let odd = (low >> 4 & LOW_NIBBLES | high & !LOW_NIBBLES).to_le_bytes();
    let mut bytes = [0; COLUMNS];
    for at in 0..COLUMNS / 2 {
        bytes[2 * at] = even[at];
        bytes[2 * at + 1] = odd[at];
    }
    bytes
}

/// Write the coefficients of a stripe of the block in `grid` to `out`, row after row. `planes`
/// holds all the words of the highest bit-plane, then those of the next one, down to bit
/// `lowest`. Returns whether any is not zero.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(super) fn assemble<S: SignMagnitude>(
    grid: &Grid,
    planes: &[u64],
    lowest: u32,
    stripe: usize,
    out: &mut [S],
) -> bool {
    let shape = grid.shape;
    let words = shape.words();
    let count = planes.len() / words;
    let mut significant = false;
    for column in 0..shape.columns() {
        let index = stripe * shape.columns() + column;
        let width = COLUMNS.min(shape.width - column * COLUMNS);
        let any = (0..count).fold(0, |any, plane| any | planes[plane * words + index]);
        significant |= any != 0;
        let negative = grid.cell(index).map_or(0, |cell| cell.signs.negative);
        if any.count_ones() as usize * count <= FEW_BITS {
            for out in out.chunks_exact_mut(shape.width).take(ROWS) {
                out[column * COLUMNS..][..width].fill(S::default());
            }
            let mut todo = any;
            while todo != 0 {
                let at = todo.trailing_zeros();
                todo &= todo - 1;
                let magnitude = (0..count).fold(0, |bits, plane| {
                    bits << 1 | planes[plane * words + index] >> at & 1
                });
                let (row, x) = (at as usize % ROWS, column * COLUMNS + at as usize / ROWS);
                out[row * shape.width + x] = S::new(magnitude << lowest, negative >> at & 1 != 0);
            }
            continue;
        }
        let mut rows = [[S::default(); COLUMNS]; ROWS];
        for first in (0..count).step_by(GROUP) {
            let mut group = [0; GROUP];
            for (step, word) in group.iter_mut().enumerate().take(count - first) {
                *word = planes[(count - 1 - first - step) * words + index];
            }
            #[allow(clippy::cast_possible_truncation, reason = "at most 63 bit-planes")]
            let shift = lowest + first as u32;
            for (row, samples) in rows.iter_mut().enumerate() {
                for (sample, byte) in samples.iter_mut().zip(row_bytes(&group, row)) {
                    *sample = sample.with_bits(byte, shift);
                }
            }
        }
        let signs = [negative, 0, 0, 0, 0, 0, 0, 0];
        for ((row, samples), out) in rows
            .iter()
            .enumerate()
            .zip(out.chunks_exact_mut(shape.width))
        {
            let signs = row_bytes(&signs, row);
            for ((out, &sample), sign) in out[column * COLUMNS..][..width]
                .iter_mut()
                .zip(samples)
                .zip(signs)
            {
                *out = sample.with_bits(sign, S::SIGN);
            }
        }
    }
    significant
}

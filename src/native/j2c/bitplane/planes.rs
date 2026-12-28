// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bit-planes to coefficients. A bit-plane is stored as one word for each 16 columns of a stripe,
//! like the state in `grid`, so a decision costs one bit operation; the bits of each coefficient
//! are put together once, after the last pass. As in j2k 0.15.1.

use super::grid::{COLUMNS, Grid, ROWS};
use super::neighbours::TOP_ROW;
use super::state::Coefficient;

/// Bit-planes put together at once: a byte of each coefficient.
const GROUP: usize = 8;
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

/// Write the coefficients of the block in `grid` to `out`, row after row. `planes` holds all the
/// words of the highest bit-plane, then those of the next one, down to bit `lowest`.
#[cfg_attr(target_arch = "x86_64", inline(always))]
pub(super) fn assemble(grid: &Grid, planes: &[u64], lowest: u32, out: &mut [Coefficient]) {
    let shape = grid.shape;
    let words = shape.words();
    let count = planes.len() / words;
    for (stripe, out) in out.chunks_mut(shape.width * ROWS).enumerate() {
        for column in 0..shape.columns() {
            let index = stripe * shape.columns() + column;
            let mut rows = [[0_u64; COLUMNS]; ROWS];
            for first in (0..count).step_by(GROUP) {
                let mut group = [0; GROUP];
                for (step, word) in group.iter_mut().enumerate().take(count - first) {
                    *word = planes[(count - 1 - first - step) * words + index];
                }
                #[allow(clippy::cast_possible_truncation, reason = "at most 63 bit-planes")]
                let shift = lowest + first as u32;
                for (row, samples) in rows.iter_mut().enumerate() {
                    for (sample, byte) in samples.iter_mut().zip(row_bytes(&group, row)) {
                        *sample |= u64::from(byte) << shift;
                    }
                }
            }
            let negative = grid.cell(index).map_or(0, |cell| cell.signs.negative);
            let signs = [negative, 0, 0, 0, 0, 0, 0, 0];
            for ((row, samples), out) in rows
                .iter()
                .enumerate()
                .zip(out.chunks_exact_mut(shape.width))
            {
                let signs = row_bytes(&signs, row);
                for ((out, &magnitude), sign) in
                    out[column * COLUMNS..].iter_mut().zip(samples).zip(signs)
                {
                    *out = Coefficient::from_bits(magnitude | u64::from(sign) << 63);
                }
            }
        }
    }
}

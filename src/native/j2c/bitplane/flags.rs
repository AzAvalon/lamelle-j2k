// SPDX-License-Identifier: MIT OR Apache-2.0

//! Packed per-stripe-column state for the normal-neighbor arithmetic path.
//!
//! One `u32` per stripe column (four rows) carries everything the three
//! passes consult, so a coefficient's zero-coding context is a shift and a
//! table load, and a newly significant coefficient updates three words (six
//! at a stripe edge) instead of eight neighbor bytes plus scan masks.
//!
//! Bit layout, for window rows `-1..=4` (the stripe's four rows plus the row
//! above and below) and columns `-1..=1`:
//! - `3 * (row + 1) + (col + 1)`: significance of that neighbor (bits 0-17);
//! - 18: sign of row -1; `19 + 3 * row` for rows 0-4: sign of the column's
//!   own coefficient in that row (bits 19, 22, 25, 28, 31);
//! - `20 + 3 * row`, rows 0-3: magnitude refinement has run (bits 20-29);
//! - `21 + 3 * row`, rows 0-3: coded in this bitplane's significance
//!   propagation pass (bits 21-30).
//!
//! Shifting a word right by `3 * row` aligns row `row`'s 3x3 neighborhood
//! with bits 0-8 and its own refinement and visit bits with bits 20 and 21.
//! Sign bits are only ever set together with the matching significance bit.

use super::super::build::SubBandType;
use crate::math::classic::{
    SIGN_CONTEXT_LOOKUP, ZERO_CTX_HH_LOOKUP, ZERO_CTX_HL_LOOKUP, ZERO_CTX_LL_LH_LOOKUP,
};

/// The coefficient's own significance within a row-aligned window.
pub(in crate::native::j2c) const SIGMA_THIS: u32 = 1 << 4;
/// The eight neighbors within a row-aligned window.
pub(in crate::native::j2c) const SIGMA_NEIGHBOURS: u32 = 0x1EF;
/// Magnitude refinement has run, row-aligned.
pub(in crate::native::j2c) const MU_THIS: u32 = 1 << 20;
/// Coded in this bitplane's significance propagation pass, row-aligned.
pub(in crate::native::j2c) const PI_THIS: u32 = 1 << 21;
/// All four rows' `PI_THIS` bits.
pub(in crate::native::j2c) const PI_ALL: u32 = PI_THIS | PI_THIS << 3 | PI_THIS << 6 | PI_THIS << 9;

/// Zero-coding context label for a row-aligned 3x3 window (bits 0-8, the
/// centre ignored), derived from the byte-indexed Table D.1 lookups.
const fn zero_coding_window_table(byte_table: &[u8; 256]) -> [u8; 512] {
    const fn bit(window: usize, index: usize) -> usize {
        (window >> index) & 1
    }
    let mut table = [0_u8; 512];
    let mut window = 0;
    while window < 512 {
        // Neighbor byte, MSB to LSB: TL, T, TR, L, BL, R, BR, B.
        let byte = (bit(window, 0) << 7)
            | (bit(window, 1) << 6)
            | (bit(window, 2) << 5)
            | (bit(window, 3) << 4)
            | (bit(window, 6) << 3)
            | (bit(window, 5) << 2)
            | (bit(window, 8) << 1)
            | bit(window, 7);
        table[window] = byte_table[byte];
        window += 1;
    }
    table
}

static ZERO_CODING_LL_LH: [u8; 512] = zero_coding_window_table(&ZERO_CTX_LL_LH_LOOKUP);
static ZERO_CODING_HL: [u8; 512] = zero_coding_window_table(&ZERO_CTX_HL_LOOKUP);
static ZERO_CODING_HH: [u8; 512] = zero_coding_window_table(&ZERO_CTX_HH_LOOKUP);

pub(in crate::native::j2c) fn zero_coding_table(sub_band_type: SubBandType) -> &'static [u8; 512] {
    match sub_band_type {
        SubBandType::LowLow | SubBandType::LowHigh => &ZERO_CODING_LL_LH,
        SubBandType::HighLow => &ZERO_CODING_HL,
        SubBandType::HighHigh => &ZERO_CODING_HH,
    }
}

/// Zero-coding context label for the row of the column word `flags` whose
/// window starts at bit `shift` (three times the row).
#[allow(
    clippy::inline_always,
    reason = "Tier-1 context lookup is a measured coefficient-loop hot path"
)]
#[inline(always)]
pub(in crate::native::j2c) fn zero_coding_label(table: &[u8; 512], flags: u32, shift: u32) -> u8 {
    table[((flags >> shift) & SIGMA_NEIGHBOURS) as usize]
}

/// Sign-coding context label and XOR bit (Table D.3) for the row whose window
/// starts at bit `shift`, from the column word and its left and right neighbors.
/// The four neighbors' significance and sign bits are gathered into one byte
/// with a shift and a mask each, which indexes [`SIGN_BY_NEIGHBORS`].
#[allow(
    clippy::inline_always,
    clippy::cast_possible_truncation,
    reason = "Tier-1 context lookup is a measured coefficient-loop hot path; the index is a byte"
)]
#[inline(always)]
pub(in crate::native::j2c) fn sign_coding_label(
    flags: u32,
    left: u32,
    right: u32,
    shift: u32,
) -> (u8, u8) {
    // Byte bits: 1, 3, 5 and 7 the north, west, east and south significance,
    // as in the window; 0, 2, 4 and 6 the west, east, north and south signs.
    // The sign of row - 1 is bit 18 for row 0 and 19 + 3 * (row - 1) after.
    let north_sign = flags >> if shift == 0 { 14 } else { 12 + shift };
    let index = ((flags >> shift) & 0xAA)
        | ((left >> (19 + shift)) & 1)
        | ((right >> (17 + shift)) & 4)
        | (north_sign & 16)
        | ((flags >> (16 + shift)) & 64);
    let entry = SIGN_BY_NEIGHBORS[index as usize];
    (entry & 0x7F, entry >> 7)
}

/// The label and XOR bit of [`sign_context_from_words`] for a gathered byte
/// of [`sign_coding_label`]: the label in bits 0-6, the XOR bit in bit 7.
static SIGN_BY_NEIGHBORS: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut index = 0u32;
    while index < 256 {
        // The byte's bits back in the words of row 0.
        let flags = (index & 0xAA) | ((index >> 4) & 1) << 18 | ((index >> 6) & 1) << 22;
        let left = (index & 1) << 19;
        let right = ((index >> 2) & 1) << 19;
        let (label, xor) = sign_context_from_words(flags, left, right, 0);
        table[index as usize] = label | xor << 7;
        index += 1;
    }
    table
};

/// Table D.3 from the column word and its neighbors, the reference of
/// [`SIGN_BY_NEIGHBORS`].
#[allow(
    clippy::cast_possible_truncation,
    reason = "the merged index is a byte"
)]
const fn sign_context_from_words(flags: u32, left: u32, right: u32, shift: u32) -> (u8, u8) {
    let window = flags >> shift;
    let significances = (((window >> 1) & 1) << 6)
        | (((window >> 3) & 1) << 4)
        | (((window >> 5) & 1) << 2)
        | ((window >> 7) & 1);
    // The sign of row - 1 is bit 18 for row 0 and 19 + 3 * (row - 1) after.
    let north_sign_bit = if shift == 0 { 18 } else { 16 + shift };
    let signs = (((flags >> north_sign_bit) & 1) << 6)
        | (((left >> (19 + shift)) & 1) << 4)
        | (((right >> (19 + shift)) & 1) << 2)
        | ((flags >> (22 + shift)) & 1);
    let merged = ((significances & signs) << 1) | (significances & !signs);
    SIGN_CONTEXT_LOOKUP[merged as usize]
}

/// Record that the row at window shift `shift` (three times the row) of the
/// column word at `index` became significant
/// with sign `sign`. The column's own word is the caller's register copy
/// `own`; neighbor words are updated in `flags`, whose row stride is
/// `stride` (one padding column and one padding stripe on every side).
#[allow(clippy::inline_always, reason = "Tier-1 coefficient-loop hot path")]
#[inline(always)]
pub(in crate::native::j2c) fn set_significant(
    flags: &mut [u32],
    live: &mut [u64],
    own: &mut u32,
    index: usize,
    stride: usize,
    shift: u32,
    sign: u32,
) {
    *own |= (SIGMA_THIS | sign << 19) << shift;
    mark_live(live, index);
    flags[index - 1] |= (1 << 5) << shift;
    flags[index + 1] |= (1 << 3) << shift;
    if shift == 0 {
        // Row 4 of the stripe above: significance bits 15-17, sign bit 31.
        let north = index - stride;
        mark_live(live, north);
        flags[north - 1] |= 1 << 17;
        flags[north] |= 1 << 16 | sign << 31;
        flags[north + 1] |= 1 << 15;
    } else if shift == 9 {
        // Row -1 of the stripe below: significance bits 0-2, sign bit 18.
        let south = index + stride;
        mark_live(live, south);
        flags[south - 1] |= 1 << 2;
        flags[south] |= 1 << 1 | sign << 18;
        flags[south + 1] |= 1;
    }
}

/// Marks the column words `index - 1..=index + 1` live: one bit a flag word, set once the word
/// is non-zero (a word only gains bits within a code block), so the passes go from one live
/// word to the next instead of loading every word. `live` holds a bit for every flag word and
/// a spare `u64`.
#[allow(clippy::inline_always, reason = "Tier-1 coefficient-loop hot path")]
#[inline(always)]
pub(in crate::native::j2c) fn mark_live(live: &mut [u64], index: usize) {
    let first = index - 1;
    let (word, bit) = (first / 64, first % 64);
    live[word] |= 7 << bit;
    // The words past bit 63 go to the next `u64`: none below bit 62.
    live[word + 1] |= 3 >> (63 - bit);
}

/// The first live column word in `from..end`, or `end`.
#[allow(clippy::inline_always, reason = "Tier-1 column-scan hot path")]
#[inline(always)]
pub(in crate::native::j2c) fn next_live(live: &[u64], from: usize, end: usize) -> usize {
    let mut at = from;
    while at < end {
        let rest = live[at / 64] >> (at % 64);
        if rest != 0 {
            return (at + rest.trailing_zeros() as usize).min(end);
        }
        at = (at | 63) + 1;
    }
    end
}

#[cfg(test)]
mod tests {
    use super::{sign_coding_label, sign_context_from_words};

    /// The gathered byte and its table give Table D.3 as the words do, at
    /// every row, for words with any bits set.
    #[test]
    fn sign_label_by_byte_is_the_reference() {
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            #[allow(clippy::cast_possible_truncation, reason = "low bits of the state")]
            let word = seed as u32;
            word
        };
        for _ in 0..200_000 {
            let (flags, left, right) = (next(), next(), next());
            for shift in [0, 3, 6, 9] {
                assert_eq!(
                    sign_coding_label(flags, left, right, shift),
                    sign_context_from_words(flags, left, right, shift),
                    "{flags:#x} {left:#x} {right:#x} {shift}"
                );
            }
        }
    }
}

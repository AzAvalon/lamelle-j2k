// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared MQ arithmetic-coder probability table (ITU-T T.800 Table C.2).

pub(crate) use crate::math::classic::MQ_STATES as QE_TABLE;

/// A context word: Qe in bits 0-15 and the table row `index << 1 | mps` in bits 16-23, so a
/// decision reads its Qe from the context itself, with no table load on the chain from one
/// decision to the next in the same context.
#[allow(
    clippy::cast_possible_truncation,
    reason = "MQ state indices fit in 6 bits and Qe in 16"
)]
pub(crate) const fn context_word(index: usize, mps: u32) -> u32 {
    QE_TABLE[index].qe | (((index as u32) << 1 | mps) << 16)
}

/// The context word after a renormalizing MPS (low half) and after an LPS (high half), by
/// table row (`index << 1 | mps`).
const fn next_context_words() -> [u64; 128] {
    let mut next = [0u64; 128];
    let mut row = 0usize;
    while row < 2 * QE_TABLE.len() {
        let (index, mps) = (row >> 1, (row & 1) as u32);
        let state = QE_TABLE[index];
        let after_mps = context_word(state.nmps as usize, mps) as u64;
        let after_lps = context_word(state.nlps as usize, mps ^ state.switch as u32) as u64;
        next[row] = after_mps | after_lps << 32;
        row += 1;
    }
    next
}

pub(crate) const NEXT_CONTEXT_WORDS: [u64; 128] = next_context_words();

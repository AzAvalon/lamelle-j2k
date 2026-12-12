// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared MQ arithmetic-coder probability table (ITU-T T.800 Table C.2).

pub(crate) use crate::math::classic::MQ_STATES as QE_TABLE;

#[allow(
    clippy::cast_possible_truncation,
    clippy::similar_names,
    reason = "MQ state indices fit in 7 bits and the paired MPS/LPS transitions are domain terms"
)]
const fn packed_decoder_states() -> [u64; 256] {
    let mut packed = [0; 256];
    let mut mps = 0u8;
    while mps <= 1 {
        let mut index = 0usize;
        while index < QE_TABLE.len() {
            let state = QE_TABLE[index];
            let context = index as u8 | (mps << 7);
            let next_mps = state.nmps | (mps << 7);
            let next_lps = state.nlps | ((mps ^ state.switch as u8) << 7);
            packed[context as usize] = state.qe as u64
                | ((mps as u64) << 16)
                | ((next_mps as u64) << 24)
                | ((next_lps as u64) << 32);
            index += 1;
        }
        mps += 1;
    }
    packed
}

pub(crate) const PACKED_DECODER_STATES: [u64; 256] = packed_decoder_states();

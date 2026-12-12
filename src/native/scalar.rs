// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use crate::native::error::bail;
use crate::native::{
    DecodingError, HtCodeBlockDecodeJob, J2kCodeBlockDecodeJob, J2kCodeBlockStyle, J2kSubBandType,
    MAX_CLASSIC_DECODE_BITPLANES, Result, add_roi_shift_to_bitplanes, j2c,
};

mod classic_decode;
use self::classic_decode::{CodeBlockOutputLayout, checked_code_block_output_layout};
pub(crate) use self::classic_decode::{
    J2kCodeBlockDecodeWorkspace, decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint,
};
mod ht_decode;
mod research_transforms;
pub(crate) use self::ht_decode::{
    HtCodeBlockDecodeWorkspace, decode_ht_code_block_scalar,
    decode_ht_code_block_scalar_with_workspace_midpoint,
};

fn internal_j2k_sub_band_type(sub_band_type: J2kSubBandType) -> j2c::build::SubBandType {
    match sub_band_type {
        J2kSubBandType::LowLow => j2c::build::SubBandType::LowLow,
        J2kSubBandType::HighLow => j2c::build::SubBandType::HighLow,
        J2kSubBandType::LowHigh => j2c::build::SubBandType::LowHigh,
        J2kSubBandType::HighHigh => j2c::build::SubBandType::HighHigh,
    }
}

pub(crate) fn internal_j2k_code_block_style(
    style: J2kCodeBlockStyle,
) -> j2c::codestream::CodeBlockStyle {
    j2c::codestream::CodeBlockStyle {
        selective_arithmetic_coding_bypass: style.selective_arithmetic_coding_bypass,
        reset_context_probabilities: style.reset_context_probabilities,
        termination_on_each_pass: style.termination_on_each_pass,
        vertically_causal_context: style.vertically_causal_context,
        segmentation_symbols: style.segmentation_symbols,
        high_throughput_block_coding: false,
        mixed_block_coding: false,
    }
}

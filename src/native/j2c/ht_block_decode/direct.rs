// SPDX-License-Identifier: MIT OR Apache-2.0

//! Blocks that end with their cleanup pass, decoded straight to final dequantized samples in
//! the sub-band storage: no sign-magnitude block and no conversion pass over it.

use super::super::build::CodeBlock;
use super::super::decode::DecompositionStorage;
use super::cleanup::{cleanup_segment_suffix_length, cleanup_symbol_stride};
use super::magnitude::decode_cleanup_to_f32;
use super::quad_pairs::MAX_VECTOR_MMSBP2;
use super::state::{HtBlockDecodeContext, dequantizer};
use super::state::{resized_u16_scratch, resized_u32_scratch};
use super::validation::validate_combined_decode;
use super::{HtCodeBlockSegments, collect_code_block_data_into};
use crate::native::error::{DecodingError, Result};

/// Whether `code_block` can take [`decode_to_f32`]: one coding pass (so nothing refines it),
/// no ROI shift, a width of whole quad pairs and bit budgets the vector kernels cover.
pub(crate) fn takes_direct_decode(
    code_block: &CodeBlock,
    total_bitplanes: u8,
    roi_shift: u8,
    strict: bool,
) -> Result<bool> {
    let width = code_block.rect.width();
    Ok(roi_shift == 0
        && code_block.number_of_coding_passes == 1
        && width != 0
        && width.is_multiple_of(4)
        && u32::from(code_block.missing_bit_planes) + 2 <= MAX_VECTOR_MMSBP2
        && validate_combined_decode(
            code_block.missing_bit_planes,
            total_bitplanes,
            code_block.number_of_coding_passes,
            strict,
        )?)
}

/// Gather the segments of `code_block` into `ctx`, apart from [`decode_to_f32`] so that the
/// storage they come from is free again to be borrowed for the output.
pub(crate) fn load_segments(
    code_block: &CodeBlock,
    storage: &DecompositionStorage<'_>,
    ctx: &mut HtBlockDecodeContext,
) -> Result<(u32, u32)> {
    ctx.segment_data.clear();
    ctx.scratch
        .prepare(code_block.rect.width(), code_block.rect.height())?;
    collect_code_block_data_into(code_block, storage, &mut ctx.segment_data)
}

/// Decode `code_block` (see [`takes_direct_decode`]), its segments loaded by [`load_segments`], into `out`, whose rows are `stride`
/// samples apart and start at the block's first sample. Gives false, with `out` untouched, when
/// this processor has no vector kernels; the caller then takes the general path.
#[allow(
    clippy::too_many_arguments,
    reason = "the geometry and dequantization of the block"
)]
pub(crate) fn decode_to_f32(
    code_block: &CodeBlock,
    total_bitplanes: u8,
    ctx: &mut HtBlockDecodeContext,
    segment_lengths: (u32, u32),
    out: &mut [f32],
    stride: u32,
    irreversible_midpoint: bool,
    step: f32,
) -> Result<bool> {
    let width = code_block.rect.width();
    let height = code_block.rect.height();
    let (cleanup_length, refinement_length) = segment_lengths;
    let segments = HtCodeBlockSegments::from_combined_payload(
        &ctx.segment_data,
        cleanup_length,
        refinement_length,
    )?;
    let cleanup = segments.cleanup;
    let lcup = cleanup.len();
    let failure = DecodingError::CodeBlockDecodeFailure;
    if lcup < 2 {
        return Err(failure.into());
    }
    let scup = cleanup_segment_suffix_length(cleanup, lcup).ok_or(failure)?;
    let sstr = cleanup_symbol_stride(width);
    let quad_rows = height.div_ceil(2) as usize;
    let scratch = &mut ctx.scratch;
    let v_n_scratch =
        resized_u32_scratch(&mut scratch.v_n, width.div_ceil(2) as usize + 2).ok_or(failure)?;
    let symbols =
        resized_u16_scratch(&mut scratch.cleanup, sstr * (quad_rows + 1)).ok_or(failure)?;
    decode_cleanup_to_f32(
        cleanup,
        lcup,
        scup,
        out,
        u32::from(code_block.missing_bit_planes),
        width,
        height,
        stride,
        sstr,
        symbols,
        v_n_scratch,
        &mut scratch.magsgn,
        &mut scratch.vlc,
        dequantizer(total_bitplanes, irreversible_midpoint, step),
    )
    .ok_or(failure.into())
}

// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    DecodingError, J2kCodeBlockDecodeJob, MAX_CLASSIC_DECODE_BITPLANES, Result,
    add_roi_shift_to_bitplanes, bail, internal_j2k_code_block_style, internal_j2k_sub_band_type,
    j2c,
};
use crate::native::j2c::bitplane::Row;

/// Reusable scratch for scalar classic J2K code-block decoding.
#[derive(Default)]
#[doc(hidden)]
pub struct J2kCodeBlockDecodeWorkspace {
    bit_plane_decode_context: j2c::bitplane::BitPlaneDecodeContext,
}

impl core::fmt::Debug for J2kCodeBlockDecodeWorkspace {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("J2kCodeBlockDecodeWorkspace")
            .field("allocated_bytes", &self.allocated_bytes().ok())
            .finish_non_exhaustive()
    }
}

impl J2kCodeBlockDecodeWorkspace {
    pub(crate) fn prepare(&mut self, width: u32, height: u32) -> Result<()> {
        self.bit_plane_decode_context.prepare(width, height)
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        self.bit_plane_decode_context.allocated_bytes()
    }
}

/// Adapter scalar classic J2K decoder helper that reuses caller-provided scratch.
#[doc(hidden)]
pub fn decode_j2k_code_block_scalar_with_workspace(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
) -> Result<()> {
    decode_j2k_code_block_scalar_with_workspace_inner(job, output, workspace, false)
}

/// Adapter scalar classic J2K decoder helper using irreversible midpoint reconstruction.
#[doc(hidden)]
pub fn decode_j2k_code_block_scalar_with_workspace_midpoint(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
) -> Result<()> {
    decode_j2k_code_block_scalar_with_workspace_inner(job, output, workspace, true)
}

fn decode_j2k_code_block_scalar_with_workspace_inner(
    job: J2kCodeBlockDecodeJob<'_>,
    output: &mut [f32],
    workspace: &mut J2kCodeBlockDecodeWorkspace,
    irreversible_midpoint: bool,
) -> Result<()> {
    let layout =
        checked_code_block_output_layout(job.width, job.height, job.output_stride, output.len())?;
    let style = internal_j2k_code_block_style(job.style);
    let sub_band_type = internal_j2k_sub_band_type(job.sub_band_type);
    let coded_bitplanes = add_roi_shift_to_bitplanes(
        job.total_bitplanes,
        job.roi_shift,
        MAX_CLASSIC_DECODE_BITPLANES,
    )?;

    j2c::bitplane::decode_code_block_segments_validated(
        job.data,
        job.segments,
        job.width,
        job.height,
        job.missing_bit_planes,
        job.number_of_coding_passes,
        coded_bitplanes,
        sub_band_type,
        &style,
        job.strict,
        &mut workspace.bit_plane_decode_context,
    )?;

    write_j2k_code_block_output(
        &mut workspace.bit_plane_decode_context,
        job,
        layout,
        output,
        irreversible_midpoint,
    )
}

#[derive(Debug, Clone, Copy)]
pub(super) struct CodeBlockOutputLayout {
    pub(super) stride: usize,
}

pub(super) fn checked_code_block_output_layout(
    width: u32,
    height: u32,
    output_stride: usize,
    output_len: usize,
) -> Result<CodeBlockOutputLayout> {
    let stride = usize::try_from(width).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
    let height = height as usize;
    let required_len = if height == 0 {
        0
    } else {
        output_stride
            .checked_mul(height - 1)
            .and_then(|prefix| prefix.checked_add(stride))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?
    };
    if output_len < required_len {
        bail!(DecodingError::CodeBlockDecodeFailure);
    }
    Ok(CodeBlockOutputLayout { stride })
}

fn write_j2k_code_block_output(
    decode_context: &mut j2c::bitplane::BitPlaneDecodeContext,
    job: J2kCodeBlockDecodeJob<'_>,
    layout: CodeBlockOutputLayout,
    output: &mut [f32],
    irreversible_midpoint: bool,
) -> Result<()> {
    let midpoint =
        decode_context.midpoint_reconstructor(job.number_of_coding_passes, job.roi_shift);
    let step = job.dequantization_step;
    decode_context.for_each_row(0..job.height as usize, |number, row| {
        let start = number * job.output_stride;
        let output = &mut output[start..start + layout.stride];
        match row {
            Row::Zero(_) => output.fill(0.0),
            Row::Narrow(row) => midpoint.reconstruct_row(row, output, step, irreversible_midpoint),
            Row::Wide(row) => midpoint.reconstruct_row(row, output, step, irreversible_midpoint),
        }
        Ok(())
    })
}

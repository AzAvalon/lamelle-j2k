// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::mem::size_of;

use super::super::build::{CodeBlock, SubBandType};
use super::super::codestream::CodeBlockStyle;
use super::grid::{Grid, Shape};
use super::neighbours::{Contexts, INITIAL};
use crate::native::error::{DecodingError, Result, ValidationError, bail};
use crate::native::{
    DEFAULT_MAX_DECODE_BYTES, checked_decode_usize_product2, try_reserve_decode_elements,
    try_resize_decode_elements,
};

// JPEG 2000 Part 1 permits up to 38 sample bits; keep additional headroom for
// guard bits and ROI-shifted code-block magnitudes while reserving one sign bit.
#[allow(clippy::cast_possible_truncation, reason = "u64 is eight bytes")]
pub(crate) const BITPLANE_BIT_SIZE: u32 = size_of::<u64>() as u32 * 8 - 1;

/// Sign in bit 63, magnitude in bits 0-62.
#[derive(Copy, Clone, Debug, Default)]
pub(crate) struct Coefficient(u64);

impl Coefficient {
    #[allow(clippy::trivially_copy_pass_by_ref, reason = "stable accessor")]
    pub(crate) fn get_i64(&self) -> i64 {
        let mut magnitude = (self.0 & !(1_u64 << 63)).cast_signed();
        // Map sign (0 for positive, 1 for negative) to 1, -1.
        magnitude *= 1 - 2 * i64::from(self.0 >> 63 != 0);
        magnitude
    }

    /// From the sign in bit 31 and the magnitude below, as the AVX-512 lanes write them.
    pub(crate) fn from_sign_magnitude(value: u32) -> Self {
        let value = u64::from(value);
        Self((value & 0x7FFF_FFFF) | (value >> 31) << 63)
    }

    pub(super) fn from_bits(bits: u64) -> Self {
        Self(bits)
    }

    pub(crate) fn to_bits(self) -> u64 {
        self.0
    }
}

#[derive(Default)]
pub(crate) struct BitPlaneDecodeBuffers {
    pub(super) combined_layers: Vec<u8>,
    pub(super) segment_ranges: Vec<usize>,
    pub(super) segment_coding_passes: Vec<u8>,
}

impl BitPlaneDecodeBuffers {
    pub(crate) fn prepare(&mut self, data_len: usize, boundary_len: usize) -> Result<()> {
        self.combined_layers.clear();
        self.segment_ranges.clear();
        self.segment_coding_passes.clear();
        try_reserve_decode_elements(&mut self.combined_layers, data_len)?;
        try_reserve_decode_elements(&mut self.segment_ranges, boundary_len)?;
        try_reserve_decode_elements(&mut self.segment_coding_passes, boundary_len)
    }

    pub(super) fn reset(&mut self) -> Option<()> {
        self.combined_layers.clear();
        self.segment_ranges.clear();
        self.segment_coding_passes.clear();

        // The design of these two buffers is that the ranges are stored
        // as [idx, idx + 1), so we need to store the first 0 when resetting.
        push_preallocated(&mut self.segment_ranges, 0)?;
        push_preallocated(&mut self.segment_coding_passes, 0)
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        let mut bytes = 0usize;
        include_capacity::<u8>(&mut bytes, self.combined_layers.capacity())?;
        include_capacity::<usize>(&mut bytes, self.segment_ranges.capacity())?;
        include_capacity::<u8>(&mut bytes, self.segment_coding_passes.capacity())?;
        Ok(bytes)
    }
}

pub(super) fn push_preallocated<T>(values: &mut Vec<T>, value: T) -> Option<()> {
    if values.len() == values.capacity() {
        return None;
    }
    values.push(value);
    Some(())
}

pub(super) fn extend_preallocated<T: Copy>(values: &mut Vec<T>, source: &[T]) -> Option<()> {
    let required_len = values.len().checked_add(source.len())?;
    if required_len > values.capacity() {
        return None;
    }
    values.extend_from_slice(source);
    Some(())
}

fn include_capacity<T>(bytes: &mut usize, capacity: usize) -> Result<()> {
    let additional = capacity
        .checked_mul(size_of::<T>())
        .ok_or(ValidationError::ImageTooLarge)?;
    *bytes = bytes
        .checked_add(additional)
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok(())
}

#[derive(Default)]
pub(crate) struct BitPlaneDecodeContext {
    /// Which coefficients are significant, negative, visited and refined.
    pub(super) grid: Grid,
    /// The decoded bits: a word for each cell of the grid and bit-plane, from the highest
    /// bit-plane with a pass down.
    pub(super) planes: Vec<u64>,
    /// The bit of the last of `planes`.
    pub(super) lowest_plane: u32,
    /// The decoded coefficients, row after row.
    pub(super) coefficients: Vec<Coefficient>,
    /// The code-block style for the current code-block.
    pub(super) style: CodeBlockStyle,
    /// The number of bitplanes (minus implicitly missing bitplanes) to decode.
    pub(super) bitplanes: u8,
    /// Whether strict mode is enabled.
    pub(super) strict: bool,
    /// The maximum number of coding passes to process.
    pub(super) max_coding_passes: u8,
    /// The type of sub-band the current code block belongs to.
    pub(super) sub_band_type: SubBandType,
    /// The arithmetic decoder contexts.
    pub(super) contexts: Contexts,
}

/// Bytes of the workspace of `width` x `height` blocks.
pub(crate) fn classic_decode_workspace_bytes(width: u32, height: u32) -> Result<usize> {
    let coefficients = checked_decode_usize_product2(width as usize, height as usize)?;
    let mut bytes = 0;
    include_capacity::<Coefficient>(&mut bytes, coefficients)?;
    if let Some(shape) = Shape::new(width, height) {
        include_capacity::<u8>(&mut bytes, Grid::bytes(shape)?)?;
        include_capacity::<u64>(&mut bytes, most_plane_words(shape)?)?;
    }
    if bytes > DEFAULT_MAX_DECODE_BYTES {
        return Err(ValidationError::ImageTooLarge.into());
    }
    Ok(bytes)
}

/// The words of the bit-planes of a block with as many as there can be.
fn most_plane_words(shape: Shape) -> Result<usize> {
    checked_decode_usize_product2(shape.words(), BITPLANE_BIT_SIZE as usize)
}

impl BitPlaneDecodeContext {
    /// Allocate a workspace able to decode `width` x `height` blocks.
    pub(crate) fn prepare(&mut self, width: u32, height: u32) -> Result<()> {
        self.planes.clear();
        if let Some(shape) = Shape::new(width, height) {
            self.grid.reset(shape)?;
            try_reserve_decode_elements(&mut self.planes, most_plane_words(shape)?)?;
        }
        self.coefficients.clear();
        let coefficients = checked_decode_usize_product2(width as usize, height as usize)?;
        try_reserve_decode_elements(&mut self.coefficients, coefficients)
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        let mut bytes = self.grid.allocated_bytes();
        include_capacity::<Coefficient>(&mut bytes, self.coefficients.capacity())?;
        include_capacity::<u64>(&mut bytes, self.planes.capacity())?;
        Ok(bytes)
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::trivially_copy_pass_by_ref,
        reason = "the stable reset boundary mirrors validated codestream job fields explicitly"
    )]
    pub(super) fn reset_for_job(
        &mut self,
        width: u32,
        height: u32,
        missing_bit_planes: u8,
        number_of_coding_passes: u8,
        sub_band_type: SubBandType,
        code_block_style: &CodeBlockStyle,
        total_bitplanes: u8,
        strict: bool,
    ) -> Result<()> {
        self.sub_band_type = sub_band_type;
        self.style = *code_block_style;
        self.strict = strict;
        self.contexts = INITIAL;

        self.bitplanes = if strict {
            total_bitplanes
                .checked_sub(missing_bit_planes)
                .ok_or(DecodingError::InvalidBitplaneCount)?
        } else {
            total_bitplanes.saturating_sub(missing_bit_planes)
        };

        self.max_coding_passes = if self.bitplanes == 0 {
            0
        } else {
            1 + 3 * (self.bitplanes - 1)
        };

        if self.max_coding_passes < number_of_coding_passes && strict {
            bail!(DecodingError::TooManyCodingPasses);
        }

        let Some(shape) = Shape::new(width, height) else {
            self.coefficients.clear();
            return Ok(());
        };
        self.grid.reset(shape)?;
        // The first bit-plane only has a cleanup pass, the others three passes.
        let passes = number_of_coding_passes.min(self.max_coding_passes);
        let planes = passes.checked_sub(1).map_or(0, |last| last.div_ceil(3) + 1);
        self.lowest_plane = u32::from(self.bitplanes - planes);
        self.planes.clear();
        try_resize_decode_elements(
            &mut self.planes,
            checked_decode_usize_product2(shape.words(), usize::from(planes))?,
            0,
        )?;
        // Every coefficient is written after the passes: what the last block left does not matter.
        try_resize_decode_elements(
            &mut self.coefficients,
            checked_decode_usize_product2(shape.width, shape.height)?,
            Coefficient::default(),
        )
    }

    /// Completely reset context so that it can be reused for a new code-block.
    #[allow(
        clippy::trivially_copy_pass_by_ref,
        reason = "stable borrowed style boundary"
    )]
    pub(crate) fn reset(
        &mut self,
        code_block: &CodeBlock,
        sub_band_type: SubBandType,
        code_block_style: &CodeBlockStyle,
        total_bitplanes: u8,
        strict: bool,
    ) -> Result<()> {
        self.reset_for_job(
            code_block.rect.width(),
            code_block.rect.height(),
            code_block.missing_bit_planes,
            code_block.number_of_coding_passes,
            sub_band_type,
            code_block_style,
            total_bitplanes,
            strict,
        )
    }

    /// Whether the block has no samples.
    pub(super) fn is_empty(&self) -> bool {
        self.coefficients.is_empty()
    }

    /// The coefficients of a block without passes.
    pub(super) fn clear_coefficients(&mut self) {
        self.coefficients.fill(Coefficient::default());
    }

    pub(crate) fn coefficient_rows(&self) -> impl Iterator<Item = &[Coefficient]> {
        self.coefficients.chunks_exact(self.grid.shape.width.max(1))
    }

    /// Midpoint reconstruction for this code block's decoded coefficients.
    pub(crate) fn midpoint_reconstructor(
        &self,
        number_of_coding_passes: u8,
        roi_shift: u8,
    ) -> super::reconstruction::MidpointReconstructor {
        super::reconstruction::MidpointReconstructor::new(
            self.bitplanes,
            number_of_coding_passes,
            roi_shift,
        )
    }
}

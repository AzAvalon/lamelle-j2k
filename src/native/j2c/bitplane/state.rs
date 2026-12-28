// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;
use core::mem::size_of;
use core::ops::Range;

use super::super::build::{CodeBlock, SubBandType};
use super::super::codestream::CodeBlockStyle;
use super::grid::{Grid, ROWS, Shape};
use super::neighbours::{Contexts, INITIAL};
use super::planes::assemble;
use crate::native::error::{DecodingError, Result, ValidationError, bail};
use crate::native::math::{Level, dispatch};
use crate::native::{
    DEFAULT_MAX_DECODE_BYTES, checked_decode_usize_product2, try_reserve_decode_elements,
    try_resize_decode_elements,
};

// JPEG 2000 Part 1 permits up to 38 sample bits; keep additional headroom for
// guard bits and ROI-shifted code-block magnitudes while reserving one sign bit.
#[allow(clippy::cast_possible_truncation, reason = "u64 is eight bytes")]
pub(crate) const BITPLANE_BIT_SIZE: u32 = size_of::<u64>() as u32 * 8 - 1;

/// A decoded coefficient: the sign in the top bit, 1 for negative, and the magnitude below.
pub(crate) trait SignMagnitude: Copy + Default {
    /// The bit of the sign.
    const SIGN: u32;

    fn new(magnitude: u64, negative: bool) -> Self;

    /// With the bits of `byte` set from bit `shift` on.
    fn with_bits(self, byte: u8, shift: u32) -> Self;

    /// The sign in bit 63.
    fn wide(self) -> u64;

    /// The sign in bit 31, for a magnitude below 2^31.
    fn narrow(self) -> u32;

    fn signed(self) -> i64 {
        let wide = self.wide();
        let magnitude = (wide & !(1 << 63)).cast_signed();
        if wide >> 63 == 0 {
            magnitude
        } else {
            -magnitude
        }
    }
}

impl SignMagnitude for u32 {
    const SIGN: u32 = 31;

    #[inline(always)]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the magnitude is below 2^31"
    )]
    fn new(magnitude: u64, negative: bool) -> Self {
        magnitude as u32 | Self::from(negative) << Self::SIGN
    }

    #[inline(always)]
    fn with_bits(self, byte: u8, shift: u32) -> Self {
        // The bits past the sign are zeros.
        self | Self::from(byte) << (shift % Self::BITS)
    }

    #[inline(always)]
    fn wide(self) -> u64 {
        u64::from(self & 0x7FFF_FFFF) | u64::from(self >> 31) << 63
    }

    #[inline(always)]
    fn narrow(self) -> u32 {
        self
    }
}

impl SignMagnitude for u64 {
    const SIGN: u32 = 63;

    #[inline(always)]
    fn new(magnitude: u64, negative: bool) -> Self {
        magnitude | Self::from(negative) << Self::SIGN
    }

    #[inline(always)]
    fn with_bits(self, byte: u8, shift: u32) -> Self {
        self | Self::from(byte) << (shift % Self::BITS)
    }

    #[inline(always)]
    fn wide(self) -> u64 {
        self
    }

    #[inline(always)]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the magnitude is below 2^31"
    )]
    fn narrow(self) -> u32 {
        self as u32 | (self >> 32) as u32 & 1 << 31
    }
}

/// A row of a decoded code-block.
pub(crate) enum Row<'a> {
    /// All zeros, as the slice is.
    Zero(&'a [u32]),
    /// At most 31 bit-planes.
    Narrow(&'a [u32]),
    Wide(&'a [u64]),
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
    /// The coefficients of a stripe, where the block has at most 31 bit-planes.
    narrow: Vec<u32>,
    /// The same where it has more.
    wide: Vec<u64>,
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
    let stripe = checked_decode_usize_product2(width as usize, ROWS)?;
    let mut bytes = 0;
    include_capacity::<u32>(&mut bytes, stripe)?;
    include_capacity::<u64>(&mut bytes, stripe)?;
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
        self.narrow.clear();
        self.wide.clear();
        if let Some(shape) = Shape::new(width, height) {
            self.grid.reset(shape)?;
            try_reserve_decode_elements(&mut self.planes, most_plane_words(shape)?)?;
        }
        let stripe = checked_decode_usize_product2(width as usize, ROWS)?;
        try_reserve_decode_elements(&mut self.narrow, stripe)?;
        try_reserve_decode_elements(&mut self.wide, stripe)
    }

    pub(crate) fn allocated_bytes(&self) -> Result<usize> {
        let mut bytes = self.grid.allocated_bytes();
        include_capacity::<u32>(&mut bytes, self.narrow.capacity())?;
        include_capacity::<u64>(&mut bytes, self.wide.capacity())?;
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

        let shape = Shape::new(width, height).ok_or(DecodingError::CodeBlockDecodeFailure)?;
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

    /// Give `take` the decoded rows `rows` with their numbers.
    pub(crate) fn for_each_row(
        &mut self,
        rows: Range<usize>,
        mut take: impl FnMut(usize, Row<'_>) -> Result<()>,
    ) -> Result<()> {
        let shape = self.grid.shape;
        let rows = rows.start..rows.end.min(shape.height);
        let narrow = self.bitplanes <= 31;
        let len = checked_decode_usize_product2(shape.width, ROWS)?;
        if narrow {
            try_resize_decode_elements(&mut self.narrow, len, 0)?;
        } else {
            try_resize_decode_elements(&mut self.wide, len, 0)?;
        }
        for stripe in rows.start / ROWS..rows.end.div_ceil(ROWS) {
            let any = dispatch!(Level::new(), simd => {
                let _ = simd;
                if narrow {
                    assemble(&self.grid, &self.planes, self.lowest_plane, stripe, &mut self.narrow)
                } else {
                    assemble(&self.grid, &self.planes, self.lowest_plane, stripe, &mut self.wide)
                }
            });
            for row in rows.start.max(stripe * ROWS)..rows.end.min((stripe + 1) * ROWS) {
                let range = (row % ROWS) * shape.width..(row % ROWS + 1) * shape.width;
                take(
                    row,
                    if narrow && !any {
                        Row::Zero(&self.narrow[range])
                    } else if narrow {
                        Row::Narrow(&self.narrow[range])
                    } else {
                        Row::Wide(&self.wide[range])
                    },
                )?;
            }
        }
        Ok(())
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

//! The decoder engine: JPEG 2000 Part 1 and HTJ2K (Part 15) codestreams and JP2 files, from
//! the headers to the samples of the components. Derived from the engine of the `j2k` crates
//! 0.15 (`dicom-toolkit-jpeg2000`, itself a fork of `hayro-jpeg2000`); see `NOTICE.md`.

#![forbid(unsafe_code)]

use alloc::vec::Vec;

use crate::native::error::bail;

macro_rules! define_ht_code_block_job {
    (
        $(#[$meta:meta])*
        pub struct $name:ident $(<$lt:lifetime>)? {
            $($prefix:tt)*
        }
    ) => {
        $(#[$meta])*
        pub struct $name $(<$lt>)? {
            $($prefix)*
            /// Cleanup segment length in bytes.
            pub cleanup_length: u32,
            /// Refinement segment length in bytes.
            pub refinement_length: u32,
            /// Code-block width in samples.
            pub width: u32,
            /// Code-block height in samples.
            pub height: u32,
            /// Output row stride, in samples, for the target sub-band storage.
            pub output_stride: usize,
            /// Missing most-significant bit planes for this code block.
            pub missing_bit_planes: u8,
            /// Number of coding passes present for this code block.
            pub number_of_coding_passes: u8,
            /// Total coded bitplanes for the parent sub-band.
            pub num_bitplanes: u8,
            /// Region-of-interest maxshift value from RGN marker metadata.
            pub roi_shift: u8,
            /// Whether vertically causal context was enabled.
            pub stripe_causal: bool,
            /// Whether strict decode validation is enabled for the parent image.
            pub strict: bool,
            /// Dequantization step to apply to decoded coefficients.
            pub dequantization_step: f32,
        }
    };
}

mod backend;
mod color;
mod control;
mod error;
#[doc(hidden)]
pub(crate) use control::DecodeOperationControl;
mod ht_adapter;
mod inspect;
#[macro_use]
pub(crate) mod log;
mod direct_plan;
mod direct_roi;
pub(crate) mod math;
mod move_only;
#[doc(hidden)]
pub mod packet_math;
pub(crate) mod profile;
mod roi;
#[doc(hidden)]
pub(crate) use color::ComponentRowSink;
#[doc(hidden)]
pub(crate) use color::rgb8_pack;
pub(crate) use color::ycbcr;
pub(crate) use color::{Bitmap, ColorSpace, ComponentPlane, RawBitmap};
pub(crate) use color::{
    ResolvedColor, convert_color_space, interleave_and_convert_after_mct,
    resolve_alpha_and_color_space, resolve_palette_indices, validate_and_reorder_channels,
    validate_interleaved_output_buffer,
};
#[doc(hidden)]
pub(crate) use direct_roi::{
    J2kRequiredBandRegion, idwt_required_input_window_for_rects, idwt_required_output_margin,
};
pub(crate) use inspect::{
    J2kCodestreamComponentHeader, J2kCodestreamHeaderError, J2kCodestreamHeaderMetadata,
    inspect_j2k_codestream_header, looks_like_j2k_codestream,
};
#[doc(hidden)]
pub(crate) use jp2::{
    Jp2ChannelAssociation, Jp2ChannelDefinition, Jp2ChannelType, Jp2ColorSpec, Jp2ComponentMapping,
    Jp2ComponentMappingType, Jp2ComponentMetadata, Jp2FileKind, Jp2FileMetadata,
    Jp2ImageHeaderMetadata, Jp2PaletteColumn, Jp2PaletteMetadata,
    inspect_jp2_container_with_operation_control, inspect_jp2_container_with_settings,
};
#[doc(hidden)]
pub(crate) use math::{
    at_simd_level, round_clamped_native, sample_as_u8_native, signed_native_bounds,
    unsigned_native_max,
};
#[doc(hidden)]
pub(crate) use roi::idwt_band_index;
pub(crate) use roi::{add_roi_shift_to_bitplanes, apply_roi_maxshift_inverse_i64, validate_roi};

#[doc(hidden)]
pub(crate) use crate::types::{J2kCodeBlockSegment, J2kCodeBlockStyle, J2kSubBandType};
pub(crate) use error::{
    ColorError, DecodeError, DecodeErrorClass, DecodingError, FormatError, Result, TileError,
    ValidationError,
};
pub(crate) use j2c::{CpuDecodeParallelism, DecoderContext, DecoderWorkspace, LaneMemory};

mod j2c;
pub(crate) use j2c::is_capacity_error;
mod jp2;
pub(crate) mod reader;

const MAX_CLASSIC_DECODE_BITPLANES: u8 = j2c::MAX_BITPLANE_COUNT;

pub(crate) use crate::types::MAX_JPEG2000_PART1_COMPONENTS as MAX_J2K_SPEC_COMPONENTS;
pub(crate) const MAX_J2K_TILE_COUNT: u64 = u16::MAX as u64 + 1;
#[doc(hidden)]
pub(crate) use crate::types::DEFAULT_MAX_DECODE_BYTES;

/// The threads a [`CpuDecodeParallelism::Auto`] decode runs on: the global
/// worker pool's size with the `parallel` feature, else one.
#[doc(hidden)]
#[must_use]
pub fn cpu_decode_pool_threads() -> usize {
    1
}

#[inline]
pub(crate) fn checked_decode_usize_product2(left: usize, right: usize) -> Result<usize> {
    left.checked_mul(right)
        .ok_or(ValidationError::ImageTooLarge.into())
}

#[inline]
fn checked_decode_byte_cap(len: usize) -> Result<usize> {
    if len > DEFAULT_MAX_DECODE_BYTES {
        bail!(ValidationError::ImageTooLarge);
    }
    Ok(len)
}

#[inline]
pub(crate) fn checked_decode_byte_len2(left: usize, right: usize) -> Result<usize> {
    checked_decode_byte_cap(checked_decode_usize_product2(left, right)?)
}

#[inline]
pub(crate) fn checked_decode_byte_len3(first: usize, second: usize, third: usize) -> Result<usize> {
    let partial = checked_decode_usize_product2(first, second)?;
    checked_decode_byte_cap(checked_decode_usize_product2(partial, third)?)
}

#[inline]
pub(crate) fn checked_decode_byte_len4(
    first: usize,
    second: usize,
    third: usize,
    fourth: usize,
) -> Result<usize> {
    let partial = checked_decode_usize_product2(first, second)?;
    let partial = checked_decode_usize_product2(partial, third)?;
    checked_decode_byte_cap(checked_decode_usize_product2(partial, fourth)?)
}

#[inline]
pub(crate) fn try_reserve_decode_elements<T>(values: &mut Vec<T>, target_len: usize) -> Result<()> {
    checked_decode_byte_len2(target_len, size_of::<T>())?;
    if target_len > values.capacity() {
        values
            .try_reserve_exact(target_len - values.len())
            .map_err(|_| DecodingError::HostAllocationFailed)?;
    }
    Ok(())
}

#[inline]
pub(crate) fn try_resize_decode_elements<T: Clone>(
    values: &mut Vec<T>,
    target_len: usize,
    value: T,
) -> Result<()> {
    try_reserve_decode_elements(values, target_len)?;
    values.resize(target_len, value);
    Ok(())
}

/// [`try_resize_decode_elements`] to zeros. On a pool of at most
/// [`MAX_POOL_THREADS_FOR_ZEROED_BUFFERS`] threads, an empty buffer whose
/// capacity is short of `target_len` is replaced by a zeroed allocation
/// instead of being zeroed here: memory fresh from the system is already
/// zero, so the threads that fill the buffer take its page faults, instead
/// of this thread taking every one of them first while the pool waits.
pub(crate) fn try_zero_fill_decode_elements<T: Copy + Default + bytemuck::Zeroable>(
    values: &mut Vec<T>,
    target_len: usize,
) -> Result<()> {
    zero_fill_decode_elements(values, target_len, fresh_decode_buffers_come_zeroed())
}

/// Most pool threads for which fresh decode buffers come zeroed from the
/// allocator. First-touch page faults on one allocation from many threads
/// at once contend in the kernel: on 4 to 10 threads, spreading them over
/// the pool cut a process's first decode of a 4096 x 2048 RGB image by 10 to
/// 15%, but on 18 threads the faults took about four times the system time
/// and HTJ2K images, which decode each page quickly, lost 3 to 7%.
const MAX_POOL_THREADS_FOR_ZEROED_BUFFERS: usize = 10;

/// Whether [`try_zero_fill_decode_elements`] takes an empty buffer that
/// needs a new allocation zeroed from the allocator instead of zeroing it.
pub(crate) fn fresh_decode_buffers_come_zeroed() -> bool {
    cpu_decode_pool_threads() <= MAX_POOL_THREADS_FOR_ZEROED_BUFFERS
}

/// [`try_zero_fill_decode_elements`] with the choice made. An empty buffer
/// short of capacity holds nothing that is read, so it is released rather
/// than copied into a larger allocation; the new one comes zeroed from the
/// allocator when `zeroed_allocation`, else it is zeroed here.
fn zero_fill_decode_elements<T: Copy + Default + bytemuck::Zeroable>(
    values: &mut Vec<T>,
    target_len: usize,
    zeroed_allocation: bool,
) -> Result<()> {
    checked_decode_byte_len2(target_len, size_of::<T>())?;
    if values.is_empty() && values.capacity() < target_len {
        *values = Vec::new();
        if zeroed_allocation {
            *values = bytemuck::allocation::try_zeroed_vec(target_len)
                .map_err(|()| DecodingError::HostAllocationFailed)?;
            return Ok(());
        }
    }
    try_resize_decode_elements(values, target_len, T::default())
}

#[inline]
pub(crate) fn checked_decode_sample_count(width: u32, height: u32) -> Result<usize> {
    #[cfg(target_pointer_width = "64")]
    {
        usize::try_from(u64::from(width) * u64::from(height))
            .map_err(|_| ValidationError::ImageTooLarge.into())
    }

    #[cfg(not(target_pointer_width = "64"))]
    {
        checked_decode_usize_product2(width as usize, height as usize)
    }
}

#[inline]
fn native_bytes_per_sample(bit_depth: u8) -> Result<usize> {
    if bit_depth == 0 || bit_depth > 63 {
        bail!(ValidationError::ImageTooLarge);
    }
    Ok(usize::from(bit_depth).div_ceil(8).max(1))
}

#[doc(hidden)]
pub(crate) use backend::{
    HtCodeBlockBatchJob, HtCodeBlockDecodeJob, HtCodeBlockDecoder, HtSubBandDecodeJob,
    J2kCodeBlockBatchJob, J2kCodeBlockDecodeJob, J2kIdwtBand, J2kIdwtNormalization,
    J2kInverseMctJob, J2kRect, J2kSingleDecompositionIdwtJob, J2kStoreComponentJob,
    J2kSubBandDecodeJob, J2kWaveletTransform,
};

mod scalar;
#[doc(hidden)]
pub(crate) use scalar::{
    HtCodeBlockDecodeWorkspace, J2kCodeBlockDecodeWorkspace, decode_ht_code_block_scalar,
    decode_ht_code_block_scalar_with_workspace_midpoint,
    decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint,
};

/// JP2 signature box: 00 00 00 0C 6A 50 20 20
pub(crate) const JP2_MAGIC: &[u8] = b"\x00\x00\x00\x0C\x6A\x50\x20\x20";
/// Codestream signature: FF 4F FF 51 (SOC + SIZ markers)
pub(crate) const CODESTREAM_MAGIC: &[u8] = b"\xFF\x4F\xFF\x51";

mod image;
#[doc(hidden)]
pub(crate) use image::RegionRowsBlocker;
pub(crate) use image::{DecodeSettings, Image};

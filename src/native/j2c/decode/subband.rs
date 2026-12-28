// SPDX-License-Identifier: MIT OR Apache-2.0

use super::{
    CodeBlock, ComponentInfo, CpuDecodeParallelism, DecodeAllocationBudget, DecodingError,
    DecompositionStorage, Header, HtCodeBlockBatchJob, HtCodeBlockDecodeJob, HtCodeBlockDecoder,
    HtSubBandDecodeJob, J2kCodeBlockBatchJob, J2kCodeBlockDecodeJob, J2kCodeBlockDecodeWorkspace,
    J2kSubBandDecodeJob, MAX_BITPLANE_COUNT, Result, SubBand, SubBandDecodeParameters, Tile,
    TileDecodeContext, Vec, add_roi_shift_to_bitplanes, apply_roi_maxshift_inverse_i64, bitplane,
    classic_decode_job_parameters, collect_classic_code_block_data,
    decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint, ht_block_decode,
    ht_code_block_has_decodable_passes, sub_band_decode_parameters,
};

use core::ops::Range;

use crate::native::j2c::codestream::{QuantizationStyle, WaveletTransform};

mod classic;
mod ht;
mod pending;
mod placement;
use self::classic::decode_sub_band_classic_blocks;
use self::ht::{decode_sub_band_ht_blocks, decode_sub_band_ht_blocks_i64};
use self::pending::{collect_pending_classic_blocks, collect_pending_ht_blocks};
pub(in crate::native::j2c::decode) use self::pending::{
    count_classic_code_blocks, count_ht_code_blocks,
};
pub(crate) use self::placement::BlockPlacement;

/// Decode the code-blocks of the tile's `components` into their sub-bands.
#[allow(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
pub(crate) fn decode_component_tile_bit_planes<'a>(
    tile: &Tile<'a>,
    components: Range<usize>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    header: &Header<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
) -> Result<()> {
    if core::mem::take(&mut storage.stale_coefficients) {
        storage.coefficients.fill(0.0);
        storage.coefficients_i64.fill(0);
    }

    let component_infos = tile
        .component_infos
        .get(components.clone())
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    for (tile_decompositions_idx, component_info) in components.zip(component_infos) {
        // Only decode the resolution levels we actually care about.
        for resolution in
            0..component_info.num_resolution_levels() - header.skipped_resolution_levels
        {
            let tile_composition = &storage.tile_decompositions[tile_decompositions_idx];
            let sub_band_iter = tile_composition.sub_band_iter(resolution, &storage.decompositions);

            for sub_band_idx in sub_band_iter {
                decode_sub_band_bitplanes(
                    sub_band_idx,
                    resolution,
                    component_info,
                    tile_ctx,
                    storage,
                    header,
                    ht_decoder,
                    cpu_decode_parallelism,
                    profile_enabled,
                )?;
            }
        }
    }

    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
pub(super) fn decode_sub_band_bitplanes(
    sub_band_idx: usize,
    resolution: u8,
    component_info: &ComponentInfo,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'_>,
    header: &Header<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
) -> Result<()> {
    decode_sub_band_blocks(
        sub_band_idx,
        resolution,
        component_info,
        tile_ctx,
        storage,
        header,
        ht_decoder,
        cpu_decode_parallelism,
        profile_enabled,
    )?;
    if component_info.wavelet_transform() == WaveletTransform::Reversible53
        && component_info.quantization_info.quantization_style != QuantizationStyle::NoQuantization
    {
        let coefficients = storage.sub_bands[sub_band_idx].coefficients.clone();
        round_to_integers(&mut storage.coefficients[coefficients]);
    }
    Ok(())
}

/// Rounds the coefficients of a 5/3 component with quantization, which are fractions. The 5/3
/// filters and the colour transform are made for whole numbers: some of their routes work on
/// integers and others on `f32`, which would give a region other samples than the whole image.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "the cast is only used below 2^23, where the whole part converts exactly"
)]
fn round_to_integers(coefficients: &mut [f32]) {
    // From this magnitude on, every f32 is a whole number.
    const WHOLE: f32 = (1 << 23) as f32;
    for value in coefficients {
        if value.abs() < WHOLE {
            *value = (*value + 0.5_f32.copysign(*value)) as i32 as f32;
        }
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
fn decode_sub_band_blocks(
    sub_band_idx: usize,
    resolution: u8,
    component_info: &ComponentInfo,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'_>,
    header: &Header<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
) -> Result<()> {
    tile_ctx.operation_control.check()?;
    let sub_band = storage.sub_bands[sub_band_idx].clone();
    let SubBandDecodeParameters {
        dequantization_step,
        irreversible_midpoint,
        num_bitplanes,
    } = sub_band_decode_parameters(&sub_band, resolution, component_info)?;
    let style = component_info.coding_style.parameters.code_block_style;

    if style.allows_mixed_block_coding() {
        decode_sub_band_classic_blocks(
            sub_band_idx,
            &sub_band,
            component_info,
            tile_ctx,
            storage,
            header,
            ht_decoder,
            cpu_decode_parallelism,
            num_bitplanes,
            dequantization_step,
            irreversible_midpoint,
        )?;
        if storage.exact_integer_decode {
            return decode_sub_band_ht_blocks_i64(
                sub_band_idx,
                &sub_band,
                component_info,
                tile_ctx,
                storage,
                header,
                num_bitplanes,
                profile_enabled,
            );
        }
        return decode_sub_band_ht_blocks(
            sub_band_idx,
            &sub_band,
            component_info,
            tile_ctx,
            storage,
            header,
            ht_decoder,
            cpu_decode_parallelism,
            num_bitplanes,
            dequantization_step,
            irreversible_midpoint,
            profile_enabled,
        );
    }

    if style.uses_high_throughput_block_coding() {
        if storage.exact_integer_decode {
            decode_sub_band_ht_blocks_i64(
                sub_band_idx,
                &sub_band,
                component_info,
                tile_ctx,
                storage,
                header,
                num_bitplanes,
                profile_enabled,
            )?;
            return Ok(());
        }
        decode_sub_band_ht_blocks(
            sub_band_idx,
            &sub_band,
            component_info,
            tile_ctx,
            storage,
            header,
            ht_decoder,
            cpu_decode_parallelism,
            num_bitplanes,
            dequantization_step,
            irreversible_midpoint,
            profile_enabled,
        )?;
        return Ok(());
    }
    decode_sub_band_classic_blocks(
        sub_band_idx,
        &sub_band,
        component_info,
        tile_ctx,
        storage,
        header,
        ht_decoder,
        cpu_decode_parallelism,
        num_bitplanes,
        dequantization_step,
        irreversible_midpoint,
    )
}

/// Where `code_block` lands in `sub_band`'s stored rectangle.
pub(super) fn stored_placement(code_block: &CodeBlock, sub_band: &SubBand) -> BlockPlacement {
    BlockPlacement::new(code_block.rect, sub_band.storage_rect)
}

/// Code-blocks are built in row order within each precinct. A banded Tier-1
/// decode visits only the row it is decoding; whole-window paths visit all.
/// The blocks to visit, and where the first is in `blocks`.
pub(super) fn tier1_code_blocks(
    blocks: &[CodeBlock],
    band_y0: Option<u32>,
) -> (usize, &[CodeBlock]) {
    let Some(band_y0) = band_y0 else {
        return (0, blocks);
    };
    let start = blocks.partition_point(|block| block.rect.y0 < band_y0);
    let end = blocks.partition_point(|block| block.rect.y0 <= band_y0);
    (start, &blocks[start..end])
}

pub(super) fn code_block_required_by_index(
    storage: &DecompositionStorage<'_>,
    sub_band_idx: usize,
    code_block: &CodeBlock,
) -> bool {
    storage
        .roi_plan
        .as_ref()
        .is_none_or(|plan| plan.code_block_required(sub_band_idx, code_block.rect))
}

pub(crate) fn should_decode_classic_sub_band_in_parallel(
    parallelism: CpuDecodeParallelism,
    code_block_count: usize,
) -> bool {
    // As for HT, one worker decodes straight into the sub-band: staging would
    // give every block its own workspace and copy the slab back.
    should_decode_ht_sub_band_in_parallel(parallelism, code_block_count)
}

pub(crate) fn should_decode_ht_sub_band_in_parallel(
    parallelism: CpuDecodeParallelism,
    code_block_count: usize,
) -> bool {
    parallelism == CpuDecodeParallelism::Auto && code_block_count >= 4 && {
        // One worker cannot overlap HT entropy jobs; keep its existing serial
        // workspace instead of collecting and scattering parallel staging.

        false
    }
}

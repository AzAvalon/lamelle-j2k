//! Decoding JPEG2000 code streams.
//!
//! This is the "core" module of the crate that orchestrates all
//! stages in such a way that a given codestream is decoded into its
//! component channels.

use alloc::vec::Vec;

use super::build::{CodeBlock, Decomposition, Layer, Precinct, Segment, SubBand, SubBandType};
use super::codestream::{ComponentInfo, Header, QuantizationStyle, WaveletTransform};
use super::ht_block_decode;
use super::roi::{roi_required_output_margin, tile_intersects_output_region};
use super::tag_tree::TagNode;
use super::tile::{ComponentTile, ParsedTiles, ResolutionTile, Tile};
use super::work::StructureWork;
use super::{ComponentData, bitplane, build, idwt, mct, segment, tile};
use crate::native::error::{ColorError, DecodingError, Result, TileError, ValidationError, bail};
use crate::native::j2c::segment::MAX_BITPLANE_COUNT;
use crate::native::profile;
use crate::native::reader::BitReader;
use crate::native::{
    ComponentRowSink, HtCodeBlockBatchJob, HtCodeBlockDecodeJob, HtCodeBlockDecoder,
    HtSubBandDecodeJob, J2kCodeBlockBatchJob, J2kCodeBlockDecodeJob, J2kCodeBlockDecodeWorkspace,
    J2kCodeBlockStyle, J2kStoreComponentJob, J2kSubBandDecodeJob, J2kSubBandType,
    add_roi_shift_to_bitplanes, apply_roi_maxshift_inverse_i64, checked_decode_sample_count,
    decode_j2k_code_block_scalar_with_workspace,
    decode_j2k_code_block_scalar_with_workspace_midpoint,
};
use core::ops::Range;

mod allocation;
mod banded_tier1;
mod direct_plan;
mod peak;
mod planes_floor;
mod reuse;
mod reversible_exact;
pub(crate) use reversible_exact::StreamedSamples;
mod state;
mod store;
mod subband;
mod subband_params;
mod tier1;
mod tier1_lanes;
mod workspace;
pub(crate) use self::allocation::DecodeAllocationBudget;
use self::direct_plan::collect_classic_code_block_data;
pub(crate) use self::peak::{WorkspaceBytes, WorkspacePeak, record_workspace};
pub(crate) use self::planes_floor::full_decode_planes_floor;
pub(crate) use self::reuse::is_capacity_error;
pub(crate) use self::state::{DecompositionStorage, TileDecodeContext, TileDecompositions};
use self::store::{
    apply_inverse_mct_per_tile, apply_sign_shift_after_mct, fused_last_level,
    publish_exact_planes_as_floats, store, store_last_level_bands,
};
use self::subband::decode_component_tile_bit_planes;
pub(crate) use self::subband_params::sub_band_decode_parameters;
use self::subband_params::{
    SubBandDecodeParameters, classic_decode_job_parameters, ht_code_block_has_decodable_passes,
};
pub(crate) use self::tier1_lanes::LaneMemory;
pub(crate) use self::workspace::{CpuDecodeParallelism, DecoderContext, DecoderWorkspace};

/// [`decode_with_capacity_retry`] that hands a region decode's samples to
/// `row_sink` as they are finished, when every tile can stream them (see
/// [`streams_rows`]). Otherwise the samples land in the component planes as
/// usual, and `ctx` records which happened.
pub(crate) fn decode_rows_with_capacity_retry<'a>(
    data: &'a [u8],
    header: &Header<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    row_sink: &mut Option<&mut dyn ComponentRowSink>,
    directory: Option<&alloc::sync::Arc<segment::directory::PacketDirectory>>,
) -> Result<()> {
    run_decode_with_capacity_retry(ctx, |ctx| {
        decode(
            data,
            header,
            retained_image_bytes,
            ctx,
            ht_decoder,
            row_sink,
            directory,
        )
    })
}

fn run_decode_with_capacity_retry<'a>(
    ctx: &mut DecoderContext<'a>,
    mut decode: impl FnMut(&mut DecoderContext<'a>) -> Result<()>,
) -> Result<()> {
    ctx.operation_control().check()?;
    ctx.storage.release_all_allocations();
    let retained_component_bytes = ctx.tile_decode_context.retained_channel_bytes()?;
    let retained_tier1_bytes = ctx.tile_decode_context.retained_tier1_bytes()?;
    let retained_idwt_bytes = ctx.tile_decode_context.idwt_capacity_bytes()?;
    let retained_scratch_bytes = retained_tier1_bytes
        .checked_add(retained_idwt_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    ctx.record_decode_start(
        retained_component_bytes,
        retained_tier1_bytes,
        retained_idwt_bytes,
    );

    ctx.tile_decode_context.streamed_samples = 0;
    ctx.tile_decode_context.exact_rct_tiles.clear();
    let first_result = decode(ctx);
    let result = ctx.retry_without_retained_scratch_on_capacity(
        retained_scratch_bytes,
        first_result,
        &mut decode,
    );

    ctx.release_storage_after_decode(result.is_ok());
    ctx.tile_decode_context.exact_rct_tiles = Vec::new();
    let retained_component_bytes = ctx.tile_decode_context.retained_channel_bytes()?;
    let retained_tier1_bytes = ctx.tile_decode_context.retained_tier1_bytes()?;
    let retained_idwt_bytes = ctx.tile_decode_context.idwt_capacity_bytes()?;
    ctx.record_decode_complete(
        retained_component_bytes,
        retained_tier1_bytes,
        retained_idwt_bytes,
    );
    result
}

pub(crate) fn prepare_region_tiles<'a>(
    data: &'a [u8],
    header: &Header<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
) -> Result<ParsedTiles<'a>> {
    // The parsed graph remains live for the complete region session. Start it
    // from a fresh lifetime-free workspace so its baseline is exact and later
    // stripe allocations can account the retained graph explicitly.
    ctx.release_reusable_allocations();
    let mut reader = BitReader::with_cancellation(data, ctx.operation_control().cancellation());
    let tiles = tile::parse(&mut reader, header, retained_image_bytes)?;
    if tiles.is_empty() {
        bail!(TileError::Invalid);
    }
    Ok(tiles)
}

fn decode<'a>(
    data: &'a [u8],
    header: &Header<'a>,
    retained_image_bytes: usize,
    ctx: &mut DecoderContext<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    row_sink: &mut Option<&mut dyn ComponentRowSink>,
    directory: Option<&alloc::sync::Arc<segment::directory::PacketDirectory>>,
) -> Result<()> {
    let mut reused_baseline = ctx.prepare_reused_decode_baseline(retained_image_bytes)?;
    let profile_enabled = profile::profile_stages_enabled();
    let total_start = profile::profile_now(profile_enabled);
    let mut profile_timings = DecodeProfileTimings::default();
    let stage_start = profile::profile_now(profile_enabled);
    let mut reader = BitReader::with_cancellation(data, ctx.operation_control().cancellation());
    let mut parsed_tiles = tile::parse(&mut reader, header, reused_baseline.parser_live);
    if reused_baseline.scratch_capacity == 0
        && reused_baseline.channel_capacity != 0
        && matches!(
            parsed_tiles.as_ref(),
            Err(error) if is_capacity_error(error)
        )
    {
        // Retained component buffers are an optimization, not a reason for an
        // otherwise valid decode to fail its aggregate allocation cap.
        ctx.discard_reused_channels();
        reused_baseline = reuse::ReusedDecodeBaseline {
            parser_live: retained_image_bytes,
            channel_capacity: 0,
            scratch_capacity: 0,
        };
        reader = BitReader::with_cancellation(data, ctx.operation_control().cancellation());
        parsed_tiles = tile::parse(&mut reader, header, reused_baseline.parser_live);
    }
    let tiles = parsed_tiles?;
    let tiles = {
        let mut tiles = tiles;
        tiles.set_packet_directory(directory.cloned());
        tiles
    };
    profile_timings.parse_tiles_us += profile::elapsed_us(stage_start);

    decode_parsed_tiles(
        header,
        &tiles,
        tiles.structural_workspace_bytes(),
        reused_baseline,
        ctx,
        ht_decoder,
        row_sink,
        profile_enabled,
        profile_timings,
        total_start,
    )
}

fn finalize_deferred_last_level(
    tiles: &ParsedTiles<'_>,
    tile_ctx: &mut TileDecodeContext,
) -> Result<()> {
    // Planes holding a last level's sub-bands need the deferred MCT's pack or
    // the single-component native grayscale pack.
    let Some(level) = tile_ctx.fused_last_level.take() else {
        return Ok(());
    };
    if tile_ctx.defer_gray_last_level
        && tiles.len() == 1
        && !tiles[0].mct
        && tile_ctx.channel_data.len() == 1
    {
        let info = &tiles[0].component_infos[0];
        let shift = mct::SampleShift::for_transform(
            info.unsigned_level_shift(),
            info.wavelet_transform(),
            tile_ctx.round_irreversible_output,
        );
        tile_ctx.deferred_gray_last_level = Some((level, shift));
        Ok(())
    } else {
        bail!(DecodingError::IncompletePlaneStore);
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "the parsed decode boundary keeps graph ownership, allocation baseline, adapter, and profiling state explicit"
)]
fn decode_parsed_tiles<'a>(
    header: &Header<'a>,
    tiles: &ParsedTiles<'a>,
    structural_workspace_bytes: usize,
    reused_baseline: reuse::ReusedDecodeBaseline,
    ctx: &mut DecoderContext<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    row_sink: &mut Option<&mut dyn ComponentRowSink>,
    profile_enabled: bool,
    mut profile_timings: DecodeProfileTimings,
    total_start: Option<profile::ProfileInstant>,
) -> Result<()> {
    if tiles.is_empty() {
        bail!(TileError::Invalid);
    }
    ensure_tiles_share_sample_type(tiles)?;
    let (structural_workspace_bytes, reused_baseline, cpu_decode_parallelism) = choose_region_idwt(
        header,
        tiles,
        ctx,
        (ht_decoder.is_some(), row_sink.is_some()),
        structural_workspace_bytes,
        reused_baseline,
    )?;
    let stream_rows = ctx.tile_decode_context.stream_rows;
    // The row-streamed IDWT writes rows straight into the planes, so they
    // need no padding.
    let last_idwt_level_padding = last_idwt_level_padding(
        header,
        tiles,
        ctx.tile_decode_context.output_region,
        ht_decoder.is_some(),
    )
    .filter(|_| !ctx.tile_decode_context.line_region_idwt);

    let retained_decode_baseline = ctx.reset(
        header,
        &tiles[0],
        structural_workspace_bytes,
        reused_baseline.channel_capacity,
        ht_decoder.is_some(),
        last_idwt_level_padding,
    )?;
    let retained_decode_base_without_scratch = retained_decode_baseline
        .checked_sub(reused_baseline.scratch_capacity)
        .ok_or(ValidationError::ImageTooLarge)?;
    let (tile_ctx, storage) = (&mut ctx.tile_decode_context, &mut ctx.storage);

    // Under Auto, the tiles may decode at once on worker contexts. On any
    // failure the loop below decodes every tile again, in order.

    storage.structure_work = StructureWork::for_decode(header, tiles)?;

    let decoded_by_workers = false;

    tile_ctx.fused_last_level = None;
    for tile in tiles.iter().filter(|_| !decoded_by_workers) {
        tile_ctx.operation_control.check()?;
        ltrace!(
            "tile {} rect [{},{} {}x{}]",
            tile.idx,
            tile.rect.x0,
            tile.rect.y0,
            tile.rect.width(),
            tile.rect.height(),
        );

        if let Some(output_region) = tile_ctx.output_region
            && !tile_intersects_output_region(tile.rect, &header.size_data, output_region)
        {
            ltrace!("tile {} outside output region, skipped", tile.idx);
            continue;
        }

        let output = match row_sink.as_deref_mut() {
            Some(sink) if stream_rows => TileOutput::Sink(sink),
            _ => TileOutput::Planes,
        };
        decode_tile(
            tile,
            header,
            tile_ctx,
            storage,
            ht_decoder,
            cpu_decode_parallelism,
            profile_enabled,
            &mut profile_timings,
            retained_decode_base_without_scratch,
            output,
        )?;
    }

    tile_ctx.operation_control.check()?;
    ensure_every_sample_streamed(header, tile_ctx)?;
    tile_ctx.ensure_unzeroed_planes_overwritten()?;

    tile_ctx.deferred_mct = None;
    tile_ctx.deferred_gray_last_level = None;
    // Streamed rows were transformed on the way to the sink.
    if tiles.iter().any(|tile| tile.mct) && !stream_rows {
        let stage_start = profile::profile_now(profile_enabled);
        let parallel = cpu_decode_parallelism == CpuDecodeParallelism::Auto;
        apply_inverse_mct(tile_ctx, header, tiles, ht_decoder, parallel)?;
        profile_timings.mct_us += profile::elapsed_us(stage_start);
    }
    finalize_deferred_last_level(tiles, tile_ctx)?;
    publish_exact_planes_as_floats(tile_ctx)?;

    if profile_enabled {
        emit_decode_profile_row(tile_ctx, &profile_timings, total_start);
    }

    // The returned image only borrows channel data. Parsed tile and packet
    // graphs borrow the codestream and must be released. Tier-1, IDWT and
    // decomposition owners are lifetime-free and remain available to the
    // next image.
    ctx.release_storage_after_decode(true);

    Ok(())
}

/// The planes hold integers or floats for the whole image, as the first tile
/// needs, so every tile must need the same.
fn ensure_tiles_share_sample_type(tiles: &[Tile<'_>]) -> Result<()> {
    let exact_integer_decode = tile_requires_exact_integer_decode(&tiles[0]);
    if tiles
        .iter()
        .any(|tile| tile_requires_exact_integer_decode(tile) != exact_integer_decode)
    {
        bail!(DecodingError::UnsupportedFeature(
            "tiles that differ in needing exact integer decode"
        ));
    }
    Ok(())
}

/// A decode that streamed its rows has no planes: the sink must have
/// received every sample of every component, transformed, once.
fn ensure_every_sample_streamed(header: &Header<'_>, tile_ctx: &TileDecodeContext) -> Result<()> {
    if !tile_ctx.stream_rows {
        return Ok(());
    }
    let expected = tile_ctx
        .output_region
        .map(OutputRegion::dimensions)
        .and_then(|(width, height)| checked_decode_sample_count(width, height).ok())
        .and_then(|samples| samples.checked_mul(header.component_infos.len()))
        .ok_or(ValidationError::ImageTooLarge)?;
    if tile_ctx.streamed_samples != expected {
        bail!(DecodingError::IncompletePlaneStore);
    }
    Ok(())
}

/// The inverse MCT of the decoded tiles. One transform of the whole planes
/// serves when every tile has the first tile's MCT and wavelets. Tile-part
/// COD and COC can set them per tile, and then each tile with an MCT
/// transforms its own samples.
fn apply_inverse_mct(
    tile_ctx: &mut TileDecodeContext,
    header: &Header<'_>,
    tiles: &[Tile<'_>],
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
) -> Result<()> {
    // A tile whose colour transform runs in integers transforms its own
    // samples, as tiles with their own MCT do.
    if !mct_matches_first_tile(tiles) || !tile_ctx.exact_rct_tiles.is_empty() {
        return apply_inverse_mct_per_tile(tile_ctx, header, tiles);
    }
    mct::apply_inverse(
        tile_ctx,
        &tiles[0].component_infos,
        header,
        ht_decoder,
        parallel,
    )?;
    apply_sign_shift_after_mct(tile_ctx, &tiles[0].component_infos);
    Ok(())
}

/// Whether every tile has the first tile's MCT and, with an MCT, its
/// wavelets, which also round the components after the first three.
fn mct_matches_first_tile(tiles: &[Tile<'_>]) -> bool {
    let first = &tiles[0];
    tiles.iter().all(|tile| {
        tile.mct == first.mct
            && (!tile.mct
                || tile.component_infos.iter().zip(&first.component_infos).all(
                    |(component, first)| component.wavelet_transform() == first.wavelet_transform(),
                ))
    })
}

/// The padded size each component plane reserves so that a region decode can
/// write its last IDWT level straight into the plane: the region expanded by
/// the IDWT margin on every side, within the image. `None` when it cannot or
/// would not save memory. A hook may store IDWT output itself, exact-integer
/// and subsampled decodes take other paths, and when several tiles meet the
/// region no one tile owns the plane. Every plane holds its padding for the
/// whole decode while the padding replaces one component's window at a time,
/// so it pays off only when all planes' padding together is smaller than one
/// padded window.
fn last_idwt_level_padding(
    header: &Header<'_>,
    tiles: &ParsedTiles<'_>,
    output_region: Option<OutputRegion>,
    hooked: bool,
) -> Option<(u32, u32)> {
    if !region_decode_without_hook_or_special_samples(tiles, output_region, hooked) {
        return None;
    }
    let output_region = output_region?;
    let mut covering = tiles
        .iter()
        .filter(|tile| tile_intersects_output_region(tile.rect, &header.size_data, output_region));
    let components = &covering.next()?.component_infos;
    if covering.next().is_some() {
        return None;
    }
    let margin = components
        .iter()
        .map(|component| roi_required_output_margin(component.wavelet_transform()))
        .max()?;
    let padded = |start: u32, len: u32, bound: u32| {
        let end = start.checked_add(len)?;
        let after = bound.checked_sub(end)?;
        len.checked_add(margin.min(start))?
            .checked_add(margin.min(after))
    };
    let width = padded(
        output_region.x,
        output_region.width,
        header.size_data.image_width(),
    )?;
    let height = padded(
        output_region.y,
        output_region.height,
        header.size_data.image_height(),
    )?;
    let window = u64::from(width) * u64::from(height);
    let padding = window - u64::from(output_region.width) * u64::from(output_region.height);
    let planes = u64::try_from(components.len()).ok()?;
    (planes.checked_mul(padding)? < window).then_some((width, height))
}

/// Whether a decode is a region decode without a code-block decoder hook,
/// whose components need neither exact-integer samples nor subsampling: the
/// decodes whose region IDWT may write into `channel_data` itself.
fn region_decode_without_hook_or_special_samples(
    tiles: &ParsedTiles<'_>,
    output_region: Option<OutputRegion>,
    hooked: bool,
) -> bool {
    output_region.is_some()
        && !hooked
        && tiles.first().is_some_and(|tile| {
            tile.component_infos.iter().all(|component| {
                !component.requires_exact_integer_decode()
                    && component.size_info.horizontal_resolution == 1
                    && component.size_info.vertical_resolution == 1
            })
        })
}

/// Record in `ctx` whether a region decode runs the row-streamed IDWT and,
/// if it `wants_rows`, whether it streams them (see [`streams_rows`]). A
/// decode that streams gives up the context's retained capacity first (see
/// `release_retained_before_streaming`), and the decode goes on with the
/// returned structural bytes, baseline and parallelism.
///
/// Rows that stream only from serial bands, under `Auto` because the pool's
/// bands can't take a tile, stream serially when the region's planes would
/// pass the decode budget even in a fresh context: the planes decode would
/// be refused, so this costs no decode that succeeds today its parallelism.
fn choose_region_idwt(
    header: &Header<'_>,
    tiles: &ParsedTiles<'_>,
    ctx: &mut DecoderContext<'_>,
    (hooked, wants_rows): (bool, bool),
    structural_workspace_bytes: usize,
    reused_baseline: reuse::ReusedDecodeBaseline,
) -> Result<(usize, reuse::ReusedDecodeBaseline, CpuDecodeParallelism)> {
    let line_region_idwt = ctx.line_region_idwt
        && ctx.tile_decode_context.line_region_idwt_permitted
        && region_decode_without_hook_or_special_samples(
            tiles,
            ctx.tile_decode_context.output_region,
            hooked,
        );
    ctx.tile_decode_context.line_region_idwt = line_region_idwt;
    let streams = |tile_ctx: &TileDecodeContext, parallelism| {
        wants_rows && line_region_idwt && streams_rows(header, tiles, tile_ctx, parallelism)
    };
    let mut parallelism = ctx.cpu_decode_parallelism;
    let mut stream_rows = streams(&ctx.tile_decode_context, parallelism);
    if !stream_rows
        && parallelism == CpuDecodeParallelism::Auto
        && streams(&ctx.tile_decode_context, CpuDecodeParallelism::Serial)
        && planes_pass_budget(
            header,
            &ctx.tile_decode_context,
            structural_workspace_bytes,
            reused_baseline,
        )
    {
        parallelism = CpuDecodeParallelism::Serial;
        stream_rows = true;
    }
    ctx.tile_decode_context.stream_rows = stream_rows;
    ctx.tile_decode_context.streamed_samples = 0;
    ctx.tile_decode_context.exact_rct_tiles.clear();
    let (structural_workspace_bytes, reused_baseline) = if stream_rows {
        ctx.release_retained_before_streaming(structural_workspace_bytes, reused_baseline)?
    } else {
        (structural_workspace_bytes, reused_baseline)
    };
    Ok((structural_workspace_bytes, reused_baseline, parallelism))
}

/// Run the execution route decision on parsed headers and a fresh context.
/// No sample, code-block or transform storage is allocated by this query.
pub(crate) fn region_rows_plan(
    data: &[u8],
    header: &Header<'_>,
    retained_image_bytes: usize,
    region: (u32, u32, u32, u32),
    parallelism: CpuDecodeParallelism,
    control: &crate::native::DecodeOperationControl,
) -> Result<bool> {
    let mut context = DecoderContext::default();
    context.set_output_region(Some(region));
    context.permit_line_region_idwt(true);
    context.set_cpu_decode_parallelism(if control.has_cancellation() {
        CpuDecodeParallelism::Serial
    } else {
        parallelism
    });
    let baseline = context.prepare_reused_decode_baseline(retained_image_bytes)?;
    let tiles = tile::parse(
        &mut BitReader::with_cancellation(data, control.cancellation()),
        header,
        baseline.parser_live,
    )?;
    choose_region_idwt(
        header,
        &tiles,
        &mut context,
        (false, true),
        tiles.structural_workspace_bytes(),
        baseline,
    )?;
    Ok(context.tile_decode_context.stream_rows)
}

/// Whether the output region's component planes would pass the decode
/// budget beside `structural_workspace_bytes` without the context's
/// retained capacity, as `reset` charges them; planes too large to count
/// pass it too.
fn planes_pass_budget(
    header: &Header<'_>,
    tile_ctx: &TileDecodeContext,
    structural_workspace_bytes: usize,
    reused_baseline: reuse::ReusedDecodeBaseline,
) -> bool {
    let (width, height) = tile_ctx.output_region.map_or(
        (
            header.size_data.image_width(),
            header.size_data.image_height(),
        ),
        OutputRegion::dimensions,
    );
    let fresh = structural_workspace_bytes
        .saturating_sub(reused_baseline.channel_capacity)
        .saturating_sub(reused_baseline.scratch_capacity);
    planes_floor::region_planes_bytes(header, width, height).map_or(true, |planes| {
        planes.saturating_add(fresh) > tile_ctx.planes_budget()
    })
}

/// Whether a region decode on the row-streamed IDWT can hand its samples to
/// a row sink instead of component planes: every tile decodes its Tier-1 in
/// bands, serially (see [`tile_bands`]) or on the pool (see [`pool_bands`]),
/// so all components can advance together; the image and tiles have no
/// offsets and there are one to four components (see
/// [`image_streams_rows`]); and each tile with an inverse MCT has three
/// components or more, the first three with one wavelet, as
/// `apply_inverse_mct_per_tile` requires.
/// `ensure_every_sample_streamed` checks afterwards that the rows covered
/// the region.
fn streams_rows(
    header: &Header<'_>,
    tiles: &ParsedTiles<'_>,
    tile_ctx: &TileDecodeContext,
    parallelism: CpuDecodeParallelism,
) -> bool {
    let components = header.component_infos.len();
    image_streams_rows(header)
        && tiles.iter().all(|tile| {
            let infos = &tile.component_infos;
            infos.len() == components
                // The row-streamed IDWT already excludes hooks.
                && (tile_bands(header, tile, tile_ctx, false, parallelism)
                    || pool_bands(header, tile, tile_ctx, false, parallelism))
                && infos
                    .iter()
                    .all(|component| !component.requires_exact_integer_decode())
                // Each tile's rows take its own MCT, as the planes do. A tile
                // whose MCT the planes reject decodes into them instead, so
                // the decode reports their error.
                && (!tile.mct
                    || (components >= 3
                        && infos[1..3].iter().all(|component| {
                            component.wavelet_transform() == infos[0].wavelet_transform()
                        })))
        })
}

/// The conditions of [`streams_rows`] that the main header settles: the
/// image and its tiles have no offsets, and there are one to four
/// components. The plans that choose a streamed route before decoding
/// check them here too (see `Image::region_decode_streams_rows`).
pub(crate) fn image_streams_rows(header: &Header<'_>) -> bool {
    let size = &header.size_data;
    size.image_area_x_offset == 0
        && size.image_area_y_offset == 0
        && size.tile_x_offset == 0
        && size.tile_y_offset == 0
        && (1..=4).contains(&header.component_infos.len())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct OutputRegion {
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) width: u32,
    pub(crate) height: u32,
}

impl OutputRegion {
    pub(crate) fn from_tuple(region: (u32, u32, u32, u32)) -> Self {
        let (x, y, width, height) = region;
        Self {
            x,
            y,
            width,
            height,
        }
    }

    fn dimensions(self) -> (u32, u32) {
        (self.width, self.height)
    }
}

#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodeDebugCounters {
    pub(crate) decoded_code_blocks: usize,
    pub(crate) skipped_code_blocks: usize,
    pub(crate) idwt_output_samples: usize,
    /// Sub-band coefficients held in storage, summed over decoded tiles.
    pub(crate) stored_coefficients: usize,
    /// Code-blocks built, and the layer records built for them, summed over
    /// decoded tiles. Region decodes give layers only to code-blocks they read.
    pub(crate) built_code_blocks: usize,
    pub(crate) built_layer_records: usize,
    /// Precinct records built, summed over decoded tiles. Region decodes
    /// build none for precincts they never parse.
    pub(crate) built_precincts: usize,
    /// Progression positions region precinct selection walked, summed over
    /// decoded tiles.
    pub(crate) selection_scanned_packets: usize,
    /// Empty decomposition capacity discarded before region selection.
    pub(crate) selection_released_storage_bytes: usize,
    /// Components whose bands decoded on the worker pool ahead of the
    /// streamed IDWT, summed over decoded tiles.
    pub(crate) pool_band_components: usize,
    /// Components that gave up the pool for whole windows because a band
    /// was left running with no worker to finish it.
    pub(crate) pool_band_fallbacks: usize,
    /// Pool bands planned in parts, summed over decoded tiles.
    pub(crate) pool_band_parts: usize,

    /// The bytes the decode's budget starts from after `reset`, retained
    /// capacity included.
    pub(crate) decode_baseline_bytes: usize,
    /// The largest decode workspace sampled at stage boundaries, by owner.
    pub(crate) workspace_peak: WorkspacePeak,
    pub(crate) ht_phase_stats: ht_block_decode::HtBlockDecodeStats,
}

#[allow(
    clippy::too_many_arguments,
    reason = "the tile boundary keeps ordered stages and live selection/workspace owners explicit without extra allocation or indirection"
)]
fn decode_tile<'a>(
    tile: &Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
    retained_decode_baseline: usize,
    output: TileOutput<'_, '_>,
) -> Result<()> {
    storage.reset_for_next_tile();
    let retained_decode_baseline = retained_decode_baseline
        .checked_add(tile_ctx.retained_scratch_bytes()?)
        .ok_or(ValidationError::ImageTooLarge)?;
    if retained_decode_baseline > crate::native::DEFAULT_MAX_DECODE_BYTES {
        return Err(ValidationError::ImageTooLarge.into());
    }
    storage.exact_integer_decode = tile_requires_exact_integer_decode(tile);
    if storage.exact_integer_decode {
        validate_exact_integer_decode_tile(tile)?;
    }
    storage.defer_coefficient_zeroing =
        defers_coefficient_zeroing(cpu_decode_parallelism, tile_ctx);

    // This is the method that orchestrates all steps.

    // First, we build the decompositions, including their sub-bands, precincts
    // and code blocks.
    let stage_start = profile::profile_now(profile_enabled);
    // Region decode builds its ROI plan first so that precincts the decode
    // will never parse get no code-blocks or tag trees.
    let selection = match tile_ctx.output_region {
        Some(output_region) => build::select_region_precincts(
            tile,
            header,
            storage,
            output_region,
            retained_decode_baseline,
        )?,
        // A decode that builds every precinct reads the packets a region
        // decode of the whole image reads.
        None => {
            build::select_whole_image_precincts(tile, header, storage, retained_decode_baseline)?
        }
    };
    // The selection stays live through packet parsing, so its bytes are part
    // of the baseline every later phase budgets against until it is dropped.
    let selection_bytes = selection
        .as_ref()
        .map_or(0, build::PrecinctSelection::owned_bytes);
    tile_ctx.debug_counters.selection_scanned_packets += selection
        .as_ref()
        .map_or(0, build::PrecinctSelection::scanned_packets);
    tile_ctx.debug_counters.selection_released_storage_bytes += selection
        .as_ref()
        .map_or(0, build::PrecinctSelection::released_storage_bytes);
    build::build(
        tile,
        storage,
        retained_decode_baseline
            .checked_add(selection_bytes)
            .ok_or(ValidationError::ImageTooLarge)?,
        tile_ctx.output_region.is_some(),
        build::BuildWorkspace::DecodePixels {
            skipped_resolution_levels: header.skipped_resolution_levels,
            // A code-block decoder hook may rely on every component's
            // coefficients being live together, so it keeps the tile layout,
            // as do streamed rows, which decode the components together.
            coefficient_layout: if ht_decoder.is_some() || tile_ctx.stream_rows {
                build::CoefficientLayout::Tile
            } else {
                build::CoefficientLayout::Component
            },
        },
        // Only a region decode builds just the selected precincts.
        tile_ctx.output_region.and(selection.as_ref()),
    )?;
    if tile_ctx.output_region.is_some() {
        prepare_region_storage(
            tile,
            header,
            tile_ctx,
            storage,
            ht_decoder.is_some(),
            cpu_decode_parallelism,
        )?;
    }
    count_built_storage(tile_ctx, storage);
    record_workspace(tile_ctx, storage, selection_bytes)?;
    profile_timings.build_us += profile::elapsed_us(stage_start);
    // Next, we parse the layers/segments for each code block.
    let stage_start = profile::profile_now(profile_enabled);
    let packet_stats = zero_coefficients_while(storage, |storage| {
        segment::parse_selected(tile, header, storage, selection.as_ref())
    })?;
    let _ = packet_stats;

    record_workspace(tile_ctx, storage, selection_bytes)?;
    drop(selection);
    storage.structural_workspace_bytes = storage
        .structural_workspace_bytes
        .checked_sub(selection_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    profile_timings.segment_us += profile::elapsed_us(stage_start);
    // The code-blocks the AVX-512 lanes can decode, all at once; the passes below take them
    // from there, and decode the others themselves.
    let stage_start = profile::profile_now(profile_enabled);
    if ht_decoder.is_none() {
        tier1_lanes::decode_tile(tile, header, tile_ctx, storage)?;
    } else {
        tile_ctx.tier1_lanes.clear();
    }
    profile_timings.codeblock_us += profile::elapsed_us(stage_start);
    decode_components(
        tile,
        header,
        tile_ctx,
        storage,
        ht_decoder,
        cpu_decode_parallelism,
        profile_enabled,
        profile_timings,
        output,
    )?;
    Ok(())
}

/// Count what `build` stored: the coefficients, zeroed or reserved for
/// zeroing beside packet parsing, and the code-blocks, layer records and
/// precincts.
fn count_built_storage(tile_ctx: &mut TileDecodeContext, storage: &DecompositionStorage<'_>) {
    let counters = &mut tile_ctx.debug_counters;
    counters.stored_coefficients += storage.coefficients.len() + storage.unzeroed_coefficients;

    counters.built_code_blocks += storage.code_blocks.len();
    counters.built_layer_records += storage.layers.len();
    counters.built_precincts += storage.precincts.len();
}

/// Whether `build` may leave the coefficients unzeroed for packet parsing,
/// which never reads them, so that another pool thread zeroes them while this
/// one parses: an `Auto` full-image decode running on a pool of two or more
/// threads. Region decodes size their coefficients after `build`.
fn defers_coefficient_zeroing(
    cpu_decode_parallelism: CpuDecodeParallelism,
    tile_ctx: &TileDecodeContext,
) -> bool {
    let pooled = false;
    pooled
        && cpu_decode_parallelism == CpuDecodeParallelism::Auto
        && tile_ctx.output_region.is_none()
}

/// Run `parse`, which never reads the coefficients, while another pool
/// thread zeroes those `build` only reserved. `build` reserved them, so the
/// zeroing does not allocate; it ends before this returns, also on error.
fn zero_coefficients_while<'a, R: Send>(
    storage: &mut DecompositionStorage<'a>,
    parse: impl FnOnce(&mut DecompositionStorage<'a>) -> Result<R> + Send,
) -> Result<R> {
    let unzeroed = core::mem::take(&mut storage.unzeroed_coefficients);
    if unzeroed == 0 {
        return parse(storage);
    }
    let mut coefficients = core::mem::take(&mut storage.coefficients);

    let parsed = {
        coefficients.resize(unzeroed, 0.0);
        parse(storage)
    };
    storage.coefficients = coefficients;
    parsed
}

/// After `build`, choose how a region decode's IDWT and Tier-1 run and size
/// its coefficient storage to match.
fn prepare_region_storage(
    tile: &Tile<'_>,
    header: &Header<'_>,
    tile_ctx: &TileDecodeContext,
    storage: &mut DecompositionStorage<'_>,
    hooked: bool,
    cpu_decode_parallelism: CpuDecodeParallelism,
) -> Result<()> {
    if storage.roi_plan.is_none() {
        build::release_unused_roi_workspace(storage, tile.component_infos.len())?;
    }
    storage.line_region_idwt = tile_ctx.line_region_idwt && storage.roi_plan.is_some();
    storage.last_idwt_level_in_channels =
        !storage.line_region_idwt && idwt::last_level_fits_channels(storage, tile_ctx, header)?;
    // Region decode sizes coefficient storage to the code-blocks the ROI
    // plan keeps, clipped to the windows the IDWT reads unless a hook
    // writes whole code-blocks, or to the whole tile when there is no plan.
    let clip_to_idwt_windows = clips_to_idwt_windows(tile_ctx, hooked);
    storage.banded_tier1 = storage.line_region_idwt
        && tile_bands(header, tile, tile_ctx, hooked, cpu_decode_parallelism);

    storage.lockstep_lines =
        (storage.banded_tier1 || storage.parallel_bands) && tile_ctx.stream_rows;

    build::allocate_deferred_coefficients(
        storage,
        header.skipped_resolution_levels,
        clip_to_idwt_windows,
    )?;
    Ok(())
}

/// Whether a tile clips its stored windows to the ones the IDWT reads: a hook
/// writes whole code-blocks instead.
fn clips_to_idwt_windows(tile_ctx: &TileDecodeContext, hooked: bool) -> bool {
    {
        let _ = tile_ctx;
        !hooked
    }
}

/// Whether `tile` decodes its Tier-1 in bands on this decode's row-streamed
/// IDWT (see [`banded_tier1::applies`]). The tile's layout and
/// [`streams_rows`], which needs every tile to band, share this check.
fn tile_bands(
    header: &Header<'_>,
    tile: &Tile<'_>,
    tile_ctx: &TileDecodeContext,
    hooked: bool,
    parallelism: CpuDecodeParallelism,
) -> bool {
    tile_ctx.line_region_idwt
        && banded_tier1::applies(
            header,
            tile,
            parallelism,
            clips_to_idwt_windows(tile_ctx, hooked),
        )
}

/// Whether `tile` decodes its bands on the worker pool ahead of this
/// decode's row-streamed IDWT (see [`parallel_bands::applies`]).
fn pool_bands(
    header: &Header<'_>,
    tile: &Tile<'_>,
    tile_ctx: &TileDecodeContext,
    hooked: bool,
    parallelism: CpuDecodeParallelism,
) -> bool {
    {
        let _ = (header, tile, tile_ctx, hooked, parallelism);
        false
    }
}

/// Where a decoded tile's samples go.
enum TileOutput<'o, 'p> {
    /// The decode's component planes.
    Planes,
    /// A row sink, as the streamed IDWT finishes them; see [`streams_rows`].
    Sink(&'o mut (dyn ComponentRowSink + 'p)),
}

impl<'o, 'p> TileOutput<'o, 'p> {
    /// Where a streamed tile's rows go, or `self` when its samples go to
    /// planes.
    fn into_row_target(self) -> core::result::Result<banded_tier1::RowTarget<'o, 'p>, Self> {
        match self {
            Self::Sink(sink) => Ok(banded_tier1::RowTarget::Sink(sink)),

            output => Err(output),
        }
    }
}

/// Runs Tier-1, the IDWT and store for each component of a parsed tile.
///
/// With [`build::CoefficientLayout::Component`], every component decodes into
/// the same coefficient buffer, so each finishes all three stages before the
/// next is decoded. Otherwise Tier-1 decodes the whole tile first. With
/// [`TileOutput::Rows`], a tile worker stores into its own rows of the
/// planes, and with [`TileOutput::Sink`] or [`TileOutput::Lines`], the
/// tile's rows go to the sink or to the tile's own lines of its region.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "the per-component stages share decode_tile's state, adapter, and profiling explicitly, and the sink routes and the Tier-1, IDWT and store order stay in one place"
)]
fn decode_components<'a>(
    tile: &Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
    output: TileOutput<'_, '_>,
) -> Result<()> {
    let output = match output.into_row_target() {
        Ok(target) => {
            return banded_tier1::decode_tile_rows(
                tile,
                header,
                tile_ctx,
                storage,
                target,
                profile_enabled,
                profile_timings,
            );
        }
        Err(output) => output,
    };
    let per_component = storage.coefficient_layout == build::CoefficientLayout::Component;
    if !per_component {
        decode_tier1_stage(
            tile,
            0..tile.component_infos.len(),
            header,
            tile_ctx,
            storage,
            ht_decoder,
            cpu_decode_parallelism,
            profile_enabled,
            profile_timings,
        )?;
    }

    // A tile whose header doesn't prove its f32 reversible transforms exact
    // checks its decoded coefficients before each whole-window IDWT, which
    // then runs as a whole: it never fuses its last level into the pack.
    // The row-streamed region IDWT checks each level as it reads its rows
    // instead, and the planes record what it wrote for the colour transform.
    let needs_check = reversible_exact::tile_needs_data_check(tile);
    let streamed_check = needs_check && storage.line_region_idwt;
    let data_check = needs_check && !streamed_check && !tile_ctx.stream_rows;
    let mut sample_bounds = reversible_exact::TileSampleBounds::default();
    // Unlike before, we interleave the apply_idwt and store stages
    // for each component tile so we can reuse allocations better.
    tile_ctx.fused_last_level = (matches!(output, TileOutput::Planes) && !data_check)
        .then(|| fused_last_level(tile, header, tile_ctx, storage, ht_decoder.is_some()))
        .flatten();
    let fused = tile_ctx.fused_last_level.is_some();
    if !fused {
        tile_ctx.prepare_deferred_plane()?;
    }
    // A tile-part COD or COC can give the tile its own coding style.
    for (idx, component_info) in tile.component_infos.iter().enumerate() {
        storage.line_check = if streamed_check {
            reversible_exact::line_check(tile, idx)
        } else {
            reversible_exact::LineCheck::default()
        };
        tile_ctx.checked_line_samples = None;
        if decode_component_bands(
            tile,
            idx,
            header,
            tile_ctx,
            storage,
            component_info.wavelet_transform(),
            profile_enabled,
            profile_timings,
        )? {
            record_workspace(tile_ctx, storage, 0)?;
        } else {
            if per_component {
                // Code-blocks the decode skips leave their samples untouched, so
                // Tier-1 clears the previous component's coefficients first.
                storage.stale_coefficients = idx > 0;
                decode_tier1_stage(
                    tile,
                    idx..idx + 1,
                    header,
                    tile_ctx,
                    storage,
                    ht_decoder,
                    cpu_decode_parallelism,
                    profile_enabled,
                    profile_timings,
                )?;
            }
            // Next, we apply the inverse discrete wavelet transform. A last level
            // left to the pack ends at its LL band.
            let stage_start = profile::profile_now(profile_enabled);
            let parallel = cpu_decode_parallelism == CpuDecodeParallelism::Auto;
            if data_check {
                reversible_exact::apply_idwt(
                    tile,
                    idx,
                    header,
                    tile_ctx,
                    storage,
                    ht_decoder,
                    parallel,
                    &mut sample_bounds,
                )?;
            } else {
                let idwt_final_shift = if !tile.mct
                    && tile_ctx.output_region.is_none()
                    && tile_ctx.fused_last_level.is_none()
                    && ht_decoder.is_none()
                    && matches!(output, TileOutput::Planes)
                    && component_info.size_info.horizontal_resolution == 1
                    && component_info.size_info.vertical_resolution == 1
                {
                    mct::SampleShift::for_transform(
                        component_info.unsigned_level_shift(),
                        component_info.wavelet_transform(),
                        tile_ctx.round_irreversible_output,
                    )
                } else {
                    mct::SampleShift::Copy
                };
                idwt::apply(
                    storage,
                    tile_ctx,
                    idx,
                    header,
                    component_info.wavelet_transform(),
                    ht_decoder,
                    parallel,
                    idwt_final_shift,
                )?;
            }
            record_workspace(tile_ctx, storage, 0)?;
            profile_timings.idwt_us += profile::elapsed_us(stage_start);
        }
        if let Some(samples) = tile_ctx.checked_line_samples.take() {
            sample_bounds.record_streamed(samples, tile, header, tile_ctx, storage)?;
        }
        // Finally, we store the raw samples for the tile area in the correct
        // location. Note that in case we have MCT, we are not applying it yet.
        // It will be applied in the very end once all tiles have been processed.
        // The reason we do this is that applying MCT requires access to the
        // data from _all_ components. If we didn't defer this until the end
        // we would have to collect the IDWT outputs of all components before
        // applying it. By not applying MCT here, we can get away with doing
        // IDWT and store on a per-component basis. Thus, we only need to
        // store one IDWT output at a time, allowing for better reuse of
        // allocations.
        let stage_start = profile::profile_now(profile_enabled);
        let parallel = cpu_decode_parallelism == CpuDecodeParallelism::Auto;
        if let Some(level) = tile_ctx.fused_last_level {
            store_last_level_bands(tile_ctx, storage, idx, &level)?;
        } else {
            store(
                tile,
                header,
                tile_ctx,
                component_info,
                idx,
                ht_decoder,
                parallel,
            )?
        }
        record_workspace(tile_ctx, storage, 0)?;
        profile_timings.store_us += profile::elapsed_us(stage_start);
    }
    storage.line_check = reversible_exact::LineCheck::default();
    if data_check || streamed_check {
        sample_bounds.finish(tile, header, tile_ctx, storage)?;
    }

    Ok(())
}

/// Decode component `component_idx` of a tile that decodes in bands as the
/// streamed IDWT reads them, on the pool or serially. Returns `false` when it
/// takes the whole-window path instead.
#[allow(
    clippy::too_many_arguments,
    reason = "the banded stage shares decode_tile's state and profiling explicitly"
)]
fn decode_component_bands<'a>(
    tile: &Tile<'a>,
    component_idx: usize,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    transform: WaveletTransform,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<bool> {
    // Unless the route declines and the sub-bands hold whole windows again.

    if !storage.banded_tier1 {
        return Ok(false);
    }
    banded_tier1::decode_component(
        tile,
        component_idx,
        header,
        tile_ctx,
        storage,
        transform,
        profile_enabled,
        profile_timings,
    )?;
    Ok(true)
}

/// Decode the code-blocks of `components` and sample the workspace after.
#[allow(
    clippy::too_many_arguments,
    reason = "the Tier-1 stage shares decode_tile's state, adapter, and profiling explicitly"
)]
fn decode_tier1_stage<'a>(
    tile: &Tile<'a>,
    components: Range<usize>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<()> {
    // We decode the bitplanes of each code block, yielding the (possibly
    // dequantized) coefficients of each code block.
    let stage_start = profile::profile_now(profile_enabled);
    decode_component_tile_bit_planes_budgeted(
        tile,
        components,
        tile_ctx,
        storage,
        header,
        ht_decoder,
        cpu_decode_parallelism,
        profile_enabled,
    )?;
    record_workspace(tile_ctx, storage, 0)?;
    profile_timings.codeblock_us += profile::elapsed_us(stage_start);
    Ok(())
}

#[allow(
    clippy::too_many_arguments,
    reason = "this codec boundary keeps geometry, state buffers, and validated options explicit without allocation or indirection"
)]
pub(crate) fn decode_component_tile_bit_planes_budgeted<'a>(
    tile: &Tile<'a>,
    components: Range<usize>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    header: &Header<'_>,
    ht_decoder: &mut Option<&mut dyn HtCodeBlockDecoder>,
    cpu_decode_parallelism: CpuDecodeParallelism,
    profile_enabled: bool,
) -> Result<()> {
    let tier1_workspace_bytes =
        tier1::prepare_tier1_workspace(tile, components.clone(), header, tile_ctx, storage)?;
    let decode_result = decode_component_tile_bit_planes(
        tile,
        components,
        tile_ctx,
        storage,
        header,
        ht_decoder,
        cpu_decode_parallelism,
        profile_enabled,
    );
    tier1::release_tier1_workspace(tile_ctx, storage, &tier1_workspace_bytes)?;
    decode_result
}

fn tile_requires_exact_integer_decode(tile: &Tile<'_>) -> bool {
    tile.component_infos
        .iter()
        .any(ComponentInfo::requires_exact_integer_decode)
}

fn validate_exact_integer_decode_tile(tile: &Tile<'_>) -> Result<()> {
    for component in &tile.component_infos {
        if component.size_info.precision > crate::types::MAX_JPEG2000_PART1_SAMPLE_BIT_DEPTH {
            bail!(DecodingError::UnsupportedFeature(
                "JPEG 2000 Part 1 component precision is limited to 38 bits"
            ));
        }
        if component.wavelet_transform() != WaveletTransform::Reversible53 {
            bail!(DecodingError::UnsupportedFeature(
                "a tile with reversible samples deeper than 20 bits needs reversible 5/3 coding in every component"
            ));
        }
        if component.quantization_info.quantization_style != QuantizationStyle::NoQuantization {
            bail!(DecodingError::UnsupportedFeature(
                "a tile with reversible samples deeper than 20 bits needs no quantization in every component"
            ));
        }
    }
    Ok(())
}

#[derive(Default)]
#[allow(
    clippy::struct_field_names,
    reason = "the repeated _us suffix makes every profiling unit explicit"
)]
struct DecodeProfileTimings {
    parse_tiles_us: u128,
    build_us: u128,
    segment_us: u128,
    codeblock_us: u128,
    idwt_us: u128,
    store_us: u128,
    mct_us: u128,
}

#[cold]
#[inline(never)]
fn emit_decode_profile_row(
    tile_ctx: &TileDecodeContext,
    profile_timings: &DecodeProfileTimings,
    total_start: Option<profile::ProfileInstant>,
) {
    let peak = tile_ctx.debug_counters.workspace_peak.bytes();
    let widen = |bytes: usize| bytes as u128;
    profile::emit_profile_row(
        "decode",
        "cpu",
        &[
            ("parse_tiles_us", profile_timings.parse_tiles_us),
            ("build_us", profile_timings.build_us),
            ("segment_us", profile_timings.segment_us),
            ("codeblock_us", profile_timings.codeblock_us),
            ("ht_blocks", tile_ctx.debug_counters.ht_phase_stats.blocks),
            (
                "ht_refinement_blocks",
                tile_ctx.debug_counters.ht_phase_stats.refinement_blocks,
            ),
            (
                "ht_cleanup_bytes",
                tile_ctx.debug_counters.ht_phase_stats.cleanup_bytes,
            ),
            (
                "ht_refinement_bytes",
                tile_ctx.debug_counters.ht_phase_stats.refinement_bytes,
            ),
            (
                "ht_cleanup_us",
                tile_ctx.debug_counters.ht_phase_stats.ht_cleanup_us,
            ),
            (
                "ht_mag_sgn_us",
                tile_ctx.debug_counters.ht_phase_stats.ht_mag_sgn_us,
            ),
            (
                "ht_sigma_us",
                tile_ctx.debug_counters.ht_phase_stats.ht_sigma_us,
            ),
            (
                "ht_sigprop_us",
                tile_ctx.debug_counters.ht_phase_stats.ht_sigprop_us,
            ),
            (
                "ht_magref_us",
                tile_ctx.debug_counters.ht_phase_stats.ht_magref_us,
            ),
            ("idwt_us", profile_timings.idwt_us),
            ("store_us", profile_timings.store_us),
            ("mct_us", profile_timings.mct_us),
            ("total_us", profile::elapsed_us(total_start)),
            ("peak_workspace_bytes", widen(peak.total())),
            ("peak_coefficient_bytes", widen(peak.coefficients)),
            ("peak_channel_bytes", widen(peak.channels)),
            ("peak_idwt_bytes", widen(peak.idwt)),
            ("peak_tier1_bytes", widen(peak.tier1)),
            ("peak_structure_bytes", widen(peak.structure)),
        ],
    );
}

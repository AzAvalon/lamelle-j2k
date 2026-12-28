// SPDX-License-Identifier: MIT OR Apache-2.0

//! Banded Tier-1 for the row-streamed region IDWT.
//!
//! The streamed IDWT reads each stored sub-band one row at a time, top to
//! bottom, and never returns to a row it has read. So Tier-1 can decode a
//! sub-band one band at a time, the code-blocks of one code-block row, just
//! before the IDWT reads the band's first row, and keep only that band.
//!
//! Every band of every sub-band is decoded once and in order, including bands
//! the IDWT never reads, so a decode visits, decodes and rejects the same
//! code-blocks as the whole-window path. Only the order differs, so when a
//! banded decode fails, Tier-1 reruns over whole windows to report the error
//! the whole-window path would.

use alloc::vec::Vec;
use core::ops::Range;

use super::subband::{
    code_block_required_by_index, decode_sub_band_bitplanes, stored_placement, tier1_code_blocks,
};
use super::{
    ComponentInfo, CpuDecodeParallelism, DecodeAllocationBudget, DecodeProfileTimings,
    DecompositionStorage, Header, Result, Tile, TileDecodeContext,
    decode_component_tile_bit_planes_budgeted, tier1,
};
use super::{record_workspace, reversible_exact, store};
use crate::native::error::{DecodeError, DecodingError, ValidationError};
use crate::native::j2c::build;
use crate::native::j2c::codestream::WaveletTransform;
use crate::native::j2c::idwt::{ComponentLines, LinePlan, LineReconstruction, SubBandRows};
use crate::native::j2c::mct::DeferredMct;
use crate::native::j2c::rect::IntRect;
use crate::native::profile;
use crate::native::{ComponentPlane, ComponentRowSink, try_zero_fill_decode_elements};

/// Whether a tile's Tier-1 decodes in bands, given that it feeds the
/// streamed IDWT: in stored windows clipped to it, on the calling thread
/// alone, so banding costs it no parallelism, and every component has a level
/// to reconstruct. Everything here is known before the tile is laid out, so
/// `streams_rows` can require it of every tile up front.
pub(super) fn applies(
    header: &Header<'_>,
    tile: &Tile<'_>,
    parallelism: CpuDecodeParallelism,
    clip_to_idwt_windows: bool,
) -> bool {
    clip_to_idwt_windows
        && tier1_runs_serially(parallelism)
        && tile.component_infos.iter().all(|component| {
            component.num_decomposition_levels() > header.skipped_resolution_levels
        })
}

pub(super) fn tier1_runs_serially(parallelism: CpuDecodeParallelism) -> bool {
    {
        let _ = parallelism;
        true
    }
}

/// Decode component `component_idx` of a banded tile: run the streamed IDWT,
/// decoding each band of its sub-bands as the IDWT reaches it, then the bands
/// it never reached.
#[allow(
    clippy::too_many_arguments,
    reason = "the banded stage shares decode_tile's state and profiling explicitly"
)]
pub(super) fn decode_component<'a>(
    tile: &Tile<'a>,
    component_idx: usize,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    transform: WaveletTransform,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<()> {
    let stage_start = profile::profile_now(profile_enabled);
    let workspace = tier1::prepare_tier1_workspace(
        tile,
        component_idx..component_idx + 1,
        header,
        tile_ctx,
        storage,
    )?;
    let mut tier1_us = 0;
    let result = decode_bands(
        tile,
        component_idx,
        header,
        tile_ctx,
        storage,
        transform,
        profile_enabled,
        &mut tier1_us,
    );
    tier1::release_tier1_workspace(tile_ctx, storage, &workspace)?;
    let elapsed = profile::elapsed_us(stage_start);
    profile_timings.codeblock_us += tier1_us;
    profile_timings.idwt_us += elapsed.saturating_sub(tier1_us);
    result.map_err(|banded_error| {
        whole_window_error(tile, component_idx, header, tile_ctx, storage, banded_error)
    })
}

/// Decode every component of a banded tile together and hand the region's
/// rows to `target` as they are finished: each output row of every
/// component, transformed as [`store::transform_streamed_rows`] transforms
/// the planes, then the bands the IDWT never reached.
pub(super) fn decode_tile_rows<'a>(
    tile: &Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    target: RowTarget<'_, '_>,
    profile_enabled: bool,
    profile_timings: &mut DecodeProfileTimings,
) -> Result<()> {
    // `streams_rows` required every tile to band, by the same `tile_bands`
    // check that laid this one out.
    debug_assert!(storage.banded_tier1, "a streamed tile must band");
    if !storage.banded_tier1 {
        return Err(
            DecodingError::UnsupportedFeature("row streaming for a tile without bands").into(),
        );
    }
    let stage_start = profile::profile_now(profile_enabled);
    let components = tile.component_infos.len();
    let workspace = tier1::prepare_tier1_workspace(tile, 0..components, header, tile_ctx, storage)?;
    let mut tier1_us = 0;
    let result = stream_rows(
        tile,
        header,
        tile_ctx,
        storage,
        target,
        profile_enabled,
        &mut tier1_us,
    );
    tier1::release_tier1_workspace(tile_ctx, storage, &workspace)?;
    let elapsed = profile::elapsed_us(stage_start);
    profile_timings.codeblock_us += tier1_us;
    profile_timings.idwt_us += elapsed.saturating_sub(tier1_us);
    result.map_err(|banded_error| {
        whole_window_tile_error(tile, header, tile_ctx, storage, banded_error)
    })?;
    record_workspace(tile_ctx, storage, 0)
}

fn stream_rows<'a>(
    tile: &Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    target: RowTarget<'_, '_>,
    profile_enabled: bool,
    tier1_us: &mut u128,
) -> Result<()> {
    let mut bands = Vec::new();
    let active_levels = (0..tile.component_infos.len())
        .map(|component| push_component_bands(storage, header, component, &mut bands));
    let line_plans = plan_tile_lines(tile, header, tile_ctx, storage, active_levels)?;
    let band_of = band_lookup(&bands)?;
    let empty = IntRect::from_xywh(0, 0, 0, 0);
    let (copy, region) = line_plans
        .first()
        .map_or((empty, empty), |plan| (plan.copy, plan.region));
    // The index first: once the ring buffer is out of `tile_ctx`, every
    // error path below must put it back.
    let (precinct_rows, index_bytes) = index_bands(storage, tile_ctx, &bands)?;
    let (mut buffer, ring_lens) = match take_line_buffer(tile_ctx, storage, &line_plans, 0) {
        Ok(taken) => taken,
        Err(error) => {
            storage.structural_workspace_bytes -= index_bytes;
            return Err(error);
        }
    };
    let mut output = RowOutput::new(tile, target, tile_ctx, copy, region);
    let mut output_samples = 0usize;
    let result = (|| {
        let mut lines = line_reconstructions(&line_plans, &ring_lens, &mut buffer)?;
        let mut rows = BandedRows {
            header,
            component_infos: &tile.component_infos,
            tile_ctx: &mut *tile_ctx,
            storage: &mut *storage,
            bands,
            band_of,
            precinct_rows,
            profile_enabled,
            tier1_us: 0,
        };
        let result = output
            .write(&mut lines, &mut rows)
            .and_then(|()| rows.decode_remaining_bands());
        *tier1_us = rows.tier1_us;
        output_samples = lines.iter().map(LineReconstruction::output_samples).sum();

        result
    })();
    storage.structural_workspace_bytes -= index_bytes;
    tile_ctx.idwt_line_rings = buffer;
    tile_ctx.streamed_samples = tile_ctx.streamed_samples.saturating_add(output.streamed);

    tile_ctx.debug_counters.idwt_output_samples = tile_ctx
        .debug_counters
        .idwt_output_samples
        .saturating_add(output_samples);
    result
}

/// Plan every component's streamed reconstruction of its active levels.
/// No plans when no component has rows to reconstruct; every component of
/// a 1x1-sampled tile reconstructs the same rows.
/// Pull each component's active levels before constructing its line plan,
/// preserving the serial caller's band-push and error order.
pub(super) fn plan_tile_lines(
    tile: &Tile<'_>,
    header: &Header<'_>,
    tile_ctx: &TileDecodeContext,
    storage: &DecompositionStorage<'_>,
    active_levels: impl ExactSizeIterator<Item = Result<usize>>,
) -> Result<Vec<LinePlan>> {
    let mut line_plans = Vec::new();
    line_plans
        .try_reserve_exact(active_levels.len())
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for (component_idx, (component_info, levels)) in
        tile.component_infos.iter().zip(active_levels).enumerate()
    {
        let check = reversible_exact::line_check(tile, component_idx);
        if let Some(plan) = LinePlan::new(
            storage,
            tile_ctx,
            component_idx,
            levels?,
            header,
            (component_info.wavelet_transform(), check.checked.as_ref()),
        )? {
            line_plans.push(plan);
        }
    }
    if line_plans.is_empty() {
        return Ok(line_plans);
    }
    if line_plans.len() != tile.component_infos.len()
        || line_plans
            .iter()
            .any(|plan| plan.copy != line_plans[0].copy || plan.region != line_plans[0].region)
    {
        return Err(DecodingError::CodeBlockDecodeFailure.into());
    }
    Ok(line_plans)
}

/// Build every component's reconstruction in its own slice of the ring buffer.
pub(super) fn line_reconstructions<'a>(
    plans: &[LinePlan],
    ring_lens: &[usize],
    mut rings: &'a mut [f32],
) -> Result<Vec<LineReconstruction<'a>>> {
    let mut lines = Vec::new();
    lines
        .try_reserve_exact(plans.len())
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for (plan, len) in plans.iter().zip(ring_lens) {
        let (ring, tail) = core::mem::take(&mut rings).split_at_mut(*len);
        rings = tail;
        lines.push(plan.reconstruction(ring)?);
    }
    Ok(lines)
}

/// Take the context's ring buffer, grown to hold every plan's rings and
/// `scratch_len` more samples, and return it with each plan's ring length.
pub(super) fn take_line_buffer(
    tile_ctx: &mut TileDecodeContext,
    storage: &DecompositionStorage<'_>,
    line_plans: &[LinePlan],
    scratch_len: usize,
) -> Result<(Vec<f32>, Vec<usize>)> {
    let mut ring_lens = Vec::new();
    ring_lens
        .try_reserve_exact(line_plans.len())
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for plan in line_plans {
        ring_lens.push(plan.ring_len()?);
    }
    let total = ring_lens
        .iter()
        .try_fold(scratch_len, |total, len| total.checked_add(*len))
        .ok_or(ValidationError::ImageTooLarge)?;
    debug_assert!(
        total <= storage.roi_idwt_charge_elements,
        "the ROI plan charged {} IDWT samples for {total}",
        storage.roi_idwt_charge_elements
    );
    let mut buffer = core::mem::take(&mut tile_ctx.idwt_line_rings);
    let resized = if buffer.len() < total {
        try_zero_fill_decode_elements(&mut buffer, total)
    } else {
        Ok(())
    };
    tile_ctx.idwt_line_rings = buffer;
    resized?;
    record_workspace(tile_ctx, storage, 0)?;
    let mut buffer = core::mem::take(&mut tile_ctx.idwt_line_rings);
    buffer.truncate(total);
    Ok((buffer, ring_lens))
}

/// Where a streamed tile hands its rows over.
pub(super) enum RowTarget<'o, 'l> {
    /// The decode's row sink.
    Sink(&'o mut (dyn ComponentRowSink + 'l)),
    /// A tile worker's own lines of the RGB8 region the decode's sink
    /// offers (see `tile_workers::decode_region_tiles`).
    #[allow(dead_code, reason = "only tile workers hand a tile its own lines")]
    Lines(&'o mut TileLines<'l>),
}

impl RowTarget<'_, '_> {
    /// Hand rows of component samples to the sink. Lines take only packed
    /// RGB8 rows, so they refuse samples.
    fn write_rows(&mut self, x: u32, y: u32, planes: &[ComponentPlane<'_>]) -> Result<()> {
        match self {
            Self::Sink(sink) => {
                sink.write_rows(x, y, planes);
                Ok(())
            }
            Self::Lines(_) => Err(DecodingError::CodeBlockDecodeFailure.into()),
        }
    }

    fn stopped(&self) -> bool {
        match self {
            Self::Sink(sink) => sink.stopped(),
            Self::Lines(_) => false,
        }
    }
}

/// One tile's own lines of the RGB8 region a row sink offers (see
/// `ComponentRowSink::rgb8_region`): for each row the tile reconstructs, the
/// bytes of exactly its columns, which no other tile's lines hold.
pub(super) struct TileLines<'l> {
    /// The rows and columns the tile reconstructs, relative to the region.
    pub(super) rect: IntRect,
    /// A line of `3 * rect.width()` bytes for each of `rect`'s rows.
    pub(super) lines: Vec<&'l mut [u8]>,
}

/// Where a tile's reconstructed rows go: transformed, then to the target.
pub(super) struct RowOutput<'o, 't, 'l> {
    tile: &'o Tile<'t>,
    target: RowTarget<'o, 'l>,
    round_irreversible_output: bool,
    control: crate::native::DecodeOperationControl,
    /// Each component's bit depth and signedness.
    depths: [(u8, bool); 4],
    /// The rows, in the coordinates of `region`, that the tile reconstructs.
    copy: IntRect,
    region: IntRect,
    /// The inverse MCT of three 8-bit components, which finishes their rows
    /// for an RGB8 destination (see [`DeferredMct::pack_rgb8_row`]).
    mct: Option<DeferredMct>,
    /// Whether the three components are Y, Cb and Cr, turned to RGB as
    /// their rows are packed as RGB8 (see `crate::native::ycbcr`).
    ycbcr: bool,
    /// Whether the tile's inverse RCT follows reconstructions that run the
    /// data check (see `reversible_exact`), so that a row whose bounds
    /// don't show the `f32` transform exact runs it in integers.
    pub(super) checked_rct: bool,
    /// Samples handed to the sink.
    pub(super) streamed: usize,
}

impl<'o, 't, 'l> RowOutput<'o, 't, 'l> {
    /// The output of `tile`'s rows `copy`, in the coordinates of `region`,
    /// to `target`.
    pub(super) fn new(
        tile: &'o Tile<'t>,
        target: RowTarget<'o, 'l>,
        tile_ctx: &TileDecodeContext,
        copy: IntRect,
        region: IntRect,
    ) -> Self {
        let depths: [(u8, bool); 4] = core::array::from_fn(|index| {
            tile_ctx
                .channel_data
                .get(index)
                .map_or((0, false), |component| {
                    (component.bit_depth, component.signed)
                })
        });
        let rgb8 =
            tile.component_infos.len() == 3 && depths[..3].iter().all(|(depth, _)| *depth == 8);
        Self {
            tile,
            target,
            round_irreversible_output: tile_ctx.round_irreversible_output,
            control: tile_ctx.operation_control.clone(),
            depths,
            copy,
            region,
            mct: (rgb8 && tile.mct).then(|| {
                DeferredMct::for_rows(&tile.component_infos, tile_ctx.round_irreversible_output)
                    .with_ycbcr(tile_ctx.ycbcr)
            }),
            ycbcr: tile_ctx.ycbcr,
            checked_rct: reversible_exact::line_check(tile, 0).colour,

            streamed: 0,
        }
    }

    /// The target's RGB8 rows for `rows` rows of the tile from row `y`,
    /// when it has a destination for three 8-bit components. A tile's own
    /// lines must be the rows and columns it reconstructs, and only take
    /// three 8-bit components.
    fn rgb8_rows(&mut self, y: u32, rows: usize) -> Result<Option<Rgb8Rows<'_, 'l>>> {
        let (copy, region) = (self.copy, self.region);
        let rgb8 = self.depths.len() >= 3
            && self.tile.component_infos.len() == 3
            && self.depths[..3].iter().all(|(depth, _)| *depth == 8);
        match &mut self.target {
            RowTarget::Sink(sink) => {
                if !rgb8 {
                    return Ok(None);
                }
                let Some(out) = sink.rgb8_region(region.width(), region.height()) else {
                    return Ok(None);
                };
                let stride = region.width() as usize * 3;
                let start = (y - region.y0) as usize * stride;
                let out = out
                    .get_mut(start..start + rows * stride)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                Ok(Some(Rgb8Rows {
                    lines: Rgb8Lines::Strided { out, stride },
                    x: (copy.x0 - region.x0) as usize * 3,
                }))
            }
            RowTarget::Lines(tile) => {
                let own = IntRect::from_ltrb(
                    copy.x0 - region.x0,
                    copy.y0 - region.y0,
                    copy.x1 - region.x0,
                    copy.y1 - region.y0,
                );
                // A mismatch fails the tile, and the region decodes again on
                // the serial loop.
                if !rgb8 || tile.rect != own {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                let first = (y - copy.y0) as usize;
                let lines = tile
                    .lines
                    .get_mut(first..first + rows)
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                Ok(Some(Rgb8Rows {
                    lines: Rgb8Lines::Lines(lines),
                    x: 0,
                }))
            }
        }
    }

    /// Advance every component's reconstruction a row at a time and finish
    /// each row in the IDWT's ring once no lifting step reads it: transformed
    /// in place and packed into the sink's RGB8 rows when it has them, the
    /// inverse MCT fused into the pack where [`DeferredMct::pack_rgb8_row`]
    /// fuses it, else handed to `write_rows`.
    pub(super) fn write(
        &mut self,
        lines: &mut [LineReconstruction<'_>],
        rows: &mut dyn SubBandRows,
    ) -> Result<()> {
        let (copy, components) = (self.copy, lines.len());
        let width = copy.width() as usize;
        if lines.is_empty() || width == 0 {
            return Ok(());
        }
        let (tile, round_irreversible_output, mct) =
            (self.tile, self.round_irreversible_output, self.mct);
        let pack = crate::native::color::rgb8_pack(self.ycbcr);
        for y in copy.y0..copy.y1 {
            self.control.check()?;
            // Every component's row final before any takes the arrival that
            // frees it, so the bands decode in the order rows handed over
            // final read them, and a failing tile meets the same band first.
            for line in lines.iter_mut() {
                line.finish_next_row(rows)?;
            }
            // The bounds cover every row handed over so far, this one too.
            let mut bounds = [None; 3];
            if self.checked_rct {
                for (bound, line) in bounds.iter_mut().zip(lines.iter()) {
                    *bound = line.output_bound();
                }
            }
            let mut outputs: [&mut [f32]; 4] = Default::default();
            let mut integers: [Option<&[i32]>; 4] = Default::default();
            for ((line, output), row_integers) in lines
                .iter_mut()
                .zip(outputs.iter_mut())
                .zip(integers.iter_mut())
            {
                let row = line
                    .next_row_unread(rows)?
                    .ok_or(DecodingError::CodeBlockDecodeFailure)?;
                if row.y != y || row.samples.len() != width {
                    return Err(DecodingError::CodeBlockDecodeFailure.into());
                }
                *output = row.samples;
                *row_integers = row.integers;
            }
            let outputs = &mut outputs[..components];
            let exact = self.checked_rct
                && match &*outputs {
                    [red, green, blue, ..] => reversible_exact::streamed_rct_needs_integers(
                        [red, green, blue],
                        [integers[0], integers[1], integers[2]],
                        bounds,
                    ),
                    _ => false,
                };
            let transform_rows = |outputs: &mut [&mut [f32]]| {
                if exact {
                    store::transform_streamed_rows_exact(
                        tile,
                        round_irreversible_output,
                        outputs,
                        &integers[..components],
                    )
                } else {
                    store::transform_streamed_rows(tile, round_irreversible_output, outputs)
                }
            };

            if let Some(mut rgb8) = self.rgb8_rows(y, 1)? {
                let pixels = rgb8.pixels(0, width)?;
                match (mct.filter(|_| !exact), outputs) {
                    (Some(mct), [red, green, blue]) => {
                        mct.pack_rgb8_row([red, green, blue], pixels, pack);
                    }
                    (_, outputs) => {
                        transform_rows(outputs)?;
                        let [red, green, blue, ..] = outputs else {
                            return Err(DecodingError::CodeBlockDecodeFailure.into());
                        };
                        pack([red, green, blue], pixels);
                    }
                }
                self.streamed = self.streamed.saturating_add(width * components);
                continue;
            }
            transform_rows(outputs)?;
            let component_rows: [ComponentPlane<'_>; 4] =
                core::array::from_fn(|index| ComponentPlane {
                    samples: outputs.get(index).map_or(&[][..], |row| &**row),
                    dimensions: (copy.width(), 1),
                    bit_depth: self.depths[index].0,
                    signed: self.depths[index].1,
                    sampling: (1, 1),
                });
            self.target.write_rows(
                copy.x0 - self.region.x0,
                y - self.region.y0,
                &component_rows[..components],
            )?;
            self.streamed = self.streamed.saturating_add(width * components);
            if self.target.stopped() {
                return Err(DecodingError::SinkStopped.into());
            }
        }
        Ok(())
    }
}

/// Output rows that take three 8-bit components packed as RGB8.
struct Rgb8Rows<'o, 'l> {
    /// One output line per reconstructed row.
    lines: Rgb8Lines<'o, 'l>,
    /// Where the reconstructed samples start in each output line, in bytes.
    x: usize,
}

/// The lines of [`Rgb8Rows`].
enum Rgb8Lines<'o, 'l> {
    /// Whole output rows, `stride` bytes each.
    Strided { out: &'o mut [u8], stride: usize },
    /// A tile worker's own lines (see [`TileLines`]).
    Lines(&'o mut [&'l mut [u8]]),
}

impl Rgb8Rows<'_, '_> {
    /// The pixels of line `index` that `width` reconstructed samples fill.
    fn pixels(&mut self, index: usize, width: usize) -> Result<&mut [u8]> {
        let line = match &mut self.lines {
            Rgb8Lines::Strided { out, stride } => index
                .checked_mul(*stride)
                .and_then(|start| out.get_mut(start..start.checked_add(*stride)?)),
            Rgb8Lines::Lines(lines) => lines.get_mut(index).map(|line| &mut **line),
        };
        line.and_then(|line| line.get_mut(self.x..self.x.checked_add(width.checked_mul(3)?)?))
            .ok_or_else(|| DecodingError::CodeBlockDecodeFailure.into())
    }
}

/// When a lockstep decode fails, rerun Tier-1 over whole windows one
/// component at a time, in the order the planes path decodes them, and
/// return the first error. If the whole windows don't fit the cap, or the
/// rerun succeeds, keep the banded error.
pub(super) fn whole_window_tile_error<'a>(
    tile: &Tile<'a>,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    banded_error: DecodeError,
) -> DecodeError {
    if matches!(
        banded_error,
        DecodeError::Decoding(DecodingError::Cancelled | DecodingError::SinkStopped)
    ) {
        return banded_error;
    }

    storage.coefficient_layout = build::CoefficientLayout::Component;
    if build::lay_out_whole_region_coefficients(storage).is_err() {
        return banded_error;
    }
    for component_idx in 0..tile.component_infos.len() {
        storage.stale_coefficients = true;
        if let Err(error) = decode_component_tile_bit_planes_budgeted(
            tile,
            component_idx..component_idx + 1,
            tile_ctx,
            storage,
            header,
            &mut None,
            CpuDecodeParallelism::Serial,
            false,
        ) {
            return error;
        }
    }
    banded_error
}

#[allow(
    clippy::too_many_arguments,
    reason = "the banded stage shares decode_tile's state and profiling explicitly"
)]
fn decode_bands<'a>(
    tile: &Tile<'a>,
    component_idx: usize,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    transform: WaveletTransform,
    profile_enabled: bool,
    tier1_us: &mut u128,
) -> Result<()> {
    let mut bands = Vec::new();
    let active_levels = push_component_bands(storage, header, component_idx, &mut bands)?;
    let band_of = band_lookup(&bands)?;
    let (precinct_rows, index_bytes) = index_bands(storage, tile_ctx, &bands)?;

    tile_ctx.idwt_output.placement = crate::native::j2c::idwt::IdwtPlacement::Coefficients;
    tile_ctx.idwt_output.coefficients = Vec::new();
    tile_ctx.idwt_output.rect = IntRect::from_xywh(0, 0, 0, 0);
    let mut lines = match ComponentLines::prepare(
        storage,
        tile_ctx,
        component_idx,
        active_levels,
        header,
        transform,
        None,
    ) {
        Ok(lines) => lines,
        Err(error) => {
            storage.structural_workspace_bytes -= index_bytes;
            return Err(error);
        }
    };

    let mut rows = BandedRows {
        header,
        component_infos: &tile.component_infos,
        tile_ctx: &mut *tile_ctx,
        storage: &mut *storage,
        bands,
        band_of,
        precinct_rows,
        profile_enabled,
        tier1_us: 0,
    };
    let result = lines.as_mut().map_or(Ok(()), |lines| lines.run(&mut rows));
    let result = result.and_then(|()| rows.decode_remaining_bands());
    *tier1_us = rows.tier1_us;
    drop(rows);
    let result = lines.map_or(result, |lines| lines.finish(tile_ctx, result));
    storage.structural_workspace_bytes -= index_bytes;
    result
}

/// Add the bands of each active resolution's sub-bands of `component_idx`,
/// in the order the whole-window path decodes them, and return how many
/// levels the component reconstructs.
fn push_component_bands(
    storage: &DecompositionStorage<'_>,
    header: &Header<'_>,
    component_idx: usize,
    bands: &mut Vec<SubBandBands>,
) -> Result<usize> {
    let tile_decompositions = &storage.tile_decompositions[component_idx];
    let active_levels = tile_decompositions
        .decompositions
        .len()
        .checked_sub(usize::from(header.skipped_resolution_levels))
        .filter(|levels| *levels > 0)
        .ok_or(DecodingError::CodeBlockDecodeFailure)?;
    bands
        .try_reserve(1 + 3 * active_levels)
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    for resolution in 0..=active_levels {
        let resolution =
            u8::try_from(resolution).map_err(|_| DecodingError::CodeBlockDecodeFailure)?;
        for sub_band in tile_decompositions.sub_band_iter(resolution, &storage.decompositions) {
            let stored = storage.sub_bands[sub_band].storage_rect;
            bands.push(SubBandBands {
                sub_band,
                component: component_idx,
                resolution,
                stored,
                slot: IntRect::from_ltrb(stored.x0, stored.y0, stored.x1, stored.y0),
                last_band: None,
            });
        }
    }
    Ok(active_levels)
}

/// Build the row index of `bands` and charge it to the structural
/// workspace, returning it with its bytes, which the caller releases.
fn index_bands(
    storage: &mut DecompositionStorage<'_>,
    tile_ctx: &TileDecodeContext,
    bands: &[SubBandBands],
) -> Result<(Option<Vec<Vec<PrecinctRow>>>, usize)> {
    // The row index is optional. If building it fails, use the original scans.
    // A built index stays charged while the bands decode and allocate scratch.
    let mut index_budget = DecodeAllocationBudget::for_storage(storage)?;
    let baseline_bytes = index_budget.live_bytes();

    let precinct_rows = {
        let _ = tile_ctx;
        build_precinct_rows(storage, bands, &mut index_budget).ok()
    };
    let index_bytes = if precinct_rows.is_some() {
        index_budget.live_bytes() - baseline_bytes
    } else {
        0
    };
    storage.structural_workspace_bytes = storage
        .structural_workspace_bytes
        .checked_add(index_bytes)
        .ok_or(ValidationError::ImageTooLarge)?;
    Ok((precinct_rows, index_bytes))
}

/// When a banded decode fails, rerun the component's Tier-1 over whole
/// windows, the old way, and return its error, which is the one the
/// whole-window path reports. If the whole windows don't fit the cap, or the
/// rerun succeeds, keep the banded error.
pub(super) fn whole_window_error<'a>(
    tile: &Tile<'a>,
    component_idx: usize,
    header: &Header<'_>,
    tile_ctx: &mut TileDecodeContext,
    storage: &mut DecompositionStorage<'a>,
    banded_error: DecodeError,
) -> DecodeError {
    if matches!(
        banded_error,
        DecodeError::Decoding(DecodingError::Cancelled | DecodingError::SinkStopped)
    ) {
        return banded_error;
    }
    if build::lay_out_whole_region_coefficients(storage).is_err() {
        return banded_error;
    }
    storage.stale_coefficients = true;
    match decode_component_tile_bit_planes_budgeted(
        tile,
        component_idx..component_idx + 1,
        tile_ctx,
        storage,
        header,
        &mut None,
        CpuDecodeParallelism::Serial,
        false,
    ) {
        Err(error) => error,
        Ok(()) => banded_error,
    }
}

/// The bands of one sub-band.
struct SubBandBands {
    sub_band: usize,
    component: usize,
    resolution: u8,
    /// The sub-band's stored rectangle.
    stored: IntRect,
    /// The stored rows of the band its coefficients hold.
    slot: IntRect,
    /// The first row of the last band decoded.
    last_band: Option<u32>,
}

/// The [`band_lookup`] entry of a sub-band id without bands.
const NO_BAND: usize = usize::MAX;

/// For every sub-band id up to the largest in `bands`, the index of its
/// first entry there, or [`NO_BAND`]: the IDWT looks its sub-bands up
/// several times a row.
fn band_lookup(bands: &[SubBandBands]) -> Result<Vec<usize>> {
    let len = bands
        .iter()
        .map(|bands| bands.sub_band + 1)
        .max()
        .unwrap_or(0);
    let mut band_of = Vec::new();
    band_of
        .try_reserve_exact(len)
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    band_of.resize(len, NO_BAND);
    // From the last, so that the first entry of a sub-band wins.
    for (index, bands) in bands.iter().enumerate().rev() {
        band_of[bands.sub_band] = index;
    }
    Ok(band_of)
}

struct PrecinctRow {
    first_y: u32,
    last_y: u32,
    precincts: Range<usize>,
}

fn build_precinct_rows(
    storage: &DecompositionStorage<'_>,
    bands: &[SubBandBands],
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<Vec<PrecinctRow>>> {
    let mut indexed = Vec::new();
    budget.reserve_new(&mut indexed, bands.len())?;
    for band in bands {
        indexed.push(collect_precinct_rows(storage, band.sub_band, budget)?);
    }
    Ok(indexed)
}

fn collect_precinct_rows(
    storage: &DecompositionStorage<'_>,
    sub_band: usize,
    budget: &mut DecodeAllocationBudget,
) -> Result<Vec<PrecinctRow>> {
    let mut rows: Vec<PrecinctRow> = Vec::new();
    for index in storage.sub_bands[sub_band].precincts.clone() {
        let precinct = &storage.precincts[index];
        let blocks = &storage.code_blocks[precinct.code_blocks.clone()];
        let Some((first, last)) = blocks.first().zip(blocks.last()) else {
            continue;
        };
        if let Some(row) = rows.last_mut().filter(|row| row.first_y == first.rect.y0) {
            row.last_y = row.last_y.max(last.rect.y0);
            row.precincts.end = index + 1;
        } else {
            budget.reserve_additional(&mut rows, 1)?;
            rows.push(PrecinctRow {
                first_y: first.rect.y0,
                last_y: last.rect.y0,
                precincts: index..index + 1,
            });
        }
    }
    Ok(rows)
}

/// Whether the code-blocks of the current band that are decoded cover its stored rows. A block
/// without coding passes, or that the region does not need, leaves its samples as they are. The
/// blocks of a band do not overlap, so their areas add up.
fn blocks_write_every_sample(storage: &DecompositionStorage<'_>, index: usize) -> bool {
    let sub_band = &storage.sub_bands[index];
    let mut area = 0_u64;
    for precinct in &storage.precincts[sub_band.precincts.clone()] {
        let blocks = &storage.code_blocks[precinct.code_blocks.clone()];
        for block in tier1_code_blocks(blocks, storage.tier1_band).1 {
            if block.coding.is_none()
                || block.number_of_coding_passes == 0
                || !code_block_required_by_index(storage, index, block)
            {
                return false;
            }
            let placement = stored_placement(block, sub_band);
            area += u64::from(placement.width) * u64::from(placement.height);
        }
    }
    let slot = sub_band.storage_rect;
    area == u64::from(slot.width()) * u64::from(slot.height())
}

/// Decodes the bands of a component's sub-bands as the streamed IDWT asks
/// for their rows.
struct BandedRows<'r, 'a> {
    header: &'r Header<'r>,
    component_infos: &'r [ComponentInfo],
    tile_ctx: &'r mut TileDecodeContext,
    storage: &'r mut DecompositionStorage<'a>,
    bands: Vec<SubBandBands>,
    /// [`band_lookup`] of `bands`.
    band_of: Vec<usize>,
    precinct_rows: Option<Vec<Vec<PrecinctRow>>>,
    profile_enabled: bool,
    tier1_us: u128,
}

impl BandedRows<'_, '_> {
    fn position(&self, sub_band: usize) -> Result<usize> {
        self.band_of
            .get(sub_band)
            .copied()
            .filter(|&index| index != NO_BAND)
            .ok_or(DecodingError::CodeBlockDecodeFailure.into())
    }

    /// The precincts whose code-block rows can contain `y`. Build visits
    /// precincts from top to bottom, then left to right within a row.
    fn band_precincts(&self, index: usize, y: u32) -> Result<Range<usize>> {
        let rows = self
            .precinct_rows
            .as_ref()
            .and_then(|indexed| indexed.get(index))
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let at = rows.partition_point(|row| row.last_y < y);
        rows.get(at)
            .filter(|row| row.first_y <= y)
            .map(|row| row.precincts.clone())
            .ok_or(DecodingError::CodeBlockDecodeFailure.into())
    }

    /// The rows of the sub-band's first band below `last_band`, or `None`
    /// when no code-block starts below it. A code-block row of a sub-band
    /// starts and ends on the same rows for all of its code-blocks.
    fn next_band(&self, index: usize) -> Option<Range<u32>> {
        let bands = &self.bands[index];
        let Some(indexed) = self.precinct_rows.as_ref() else {
            let sub_band = &self.storage.sub_bands[bands.sub_band];
            return self.storage.precincts[sub_band.precincts.clone()]
                .iter()
                .flat_map(|precinct| &self.storage.code_blocks[precinct.code_blocks.clone()])
                .map(|block| block.rect)
                .filter(|rect| bands.last_band.is_none_or(|last| rect.y0 > last))
                .min_by_key(|rect| rect.y0)
                .map(|rect| rect.y0..rect.y1);
        };
        let rows = &indexed[index];
        let start = bands
            .last_band
            .map_or(0, |last| rows.partition_point(|row| row.last_y <= last));
        for row in &rows[start..] {
            let mut next: Option<IntRect> = None;
            for index in row.precincts.clone() {
                let precinct = &self.storage.precincts[index];
                let blocks = &self.storage.code_blocks[precinct.code_blocks.clone()];
                let at = blocks.partition_point(|block| {
                    bands.last_band.is_some_and(|last| block.rect.y0 <= last)
                });
                if let Some(block) = blocks.get(at)
                    && next.is_none_or(|rect| block.rect.y0 < rect.y0)
                {
                    next = Some(block.rect);
                }
            }
            if let Some(rect) = next {
                return Some(rect.y0..rect.y1);
            }
        }
        None
    }

    /// Decode the code-blocks that start at `rows.start` into the
    /// sub-band's coefficients, which then hold the band's stored rows.
    fn decode_band(&mut self, index: usize, rows: Range<u32>) -> Result<()> {
        let start = profile::profile_now(self.profile_enabled);
        let bands = &self.bands[index];
        let (sub_band, resolution, stored) = (bands.sub_band, bands.resolution, bands.stored);
        let component_info = self
            .component_infos
            .get(bands.component)
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        let top = rows.start.clamp(stored.y0, stored.y1);
        let bottom = rows.end.clamp(top, stored.y1);
        let slot = IntRect::from_ltrb(stored.x0, top, stored.x1, bottom);
        let original_precincts = self.storage.sub_bands[sub_band].precincts.clone();
        let band_precincts = self
            .precinct_rows
            .as_ref()
            .map(|_| self.band_precincts(index, rows.start))
            .transpose()?;
        self.storage.sub_bands[sub_band].storage_rect = slot;
        if let Some(precincts) = band_precincts {
            self.storage.sub_bands[sub_band].precincts = precincts;
        }
        self.storage.tier1_band = Some(rows.start);
        if !blocks_write_every_sample(self.storage, sub_band) {
            let coefficients = self.storage.sub_bands[sub_band].coefficients.clone();
            self.storage
                .coefficients
                .get_mut(coefficients)
                .ok_or(DecodingError::CodeBlockDecodeFailure)?
                .fill(0.0);
        }
        let result = decode_sub_band_bitplanes(
            sub_band,
            resolution,
            component_info,
            self.tile_ctx,
            self.storage,
            self.header,
            &mut None,
            CpuDecodeParallelism::Serial,
            self.profile_enabled,
        );
        self.storage.tier1_band = None;
        self.storage.sub_bands[sub_band].storage_rect = stored;
        self.storage.sub_bands[sub_band].precincts = original_precincts;
        let bands = &mut self.bands[index];
        bands.slot = slot;
        bands.last_band = Some(rows.start);
        self.tier1_us += profile::elapsed_us(start);
        result
    }

    /// Decode every band the IDWT left, so that each code-block the
    /// whole-window path decodes is decoded here too.
    fn decode_remaining_bands(&mut self) -> Result<()> {
        for index in 0..self.bands.len() {
            while let Some(rows) = self.next_band(index) {
                self.decode_band(index, rows)?;
            }
        }
        Ok(())
    }
}

impl SubBandRows for BandedRows<'_, '_> {
    fn prepare_row(&mut self, sub_band: usize, y: u32) -> Result<()> {
        let index = self.position(sub_band)?;
        let stored = self.bands[index].stored;
        if y < stored.y0 || y >= stored.y1 {
            // Outside the stored rows the sub-band reads as zero.
            return Ok(());
        }
        while self.bands[index].slot.y1 <= y {
            match self.next_band(index) {
                Some(rows) if rows.start <= y => self.decode_band(index, rows)?,
                // No code-block covers the row, so it reads as zero.
                _ => {
                    let bands = &mut self.bands[index];
                    bands.slot = IntRect::from_ltrb(stored.x0, y, stored.x1, y);
                    break;
                }
            }
        }
        if y < self.bands[index].slot.y0 {
            // Rows are read in order, so a band already left can't be read
            // again.
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        Ok(())
    }

    fn samples(&self, sub_band: usize) -> (&[f32], IntRect, u32) {
        let Ok(index) = self.position(sub_band) else {
            return (&[], IntRect::from_xywh(0, 0, 0, 0), 0);
        };
        let bands = &self.bands[index];
        let coefficients = self.storage.sub_bands[sub_band].coefficients.clone();
        (
            &self.storage.coefficients[coefficients],
            bands.slot,
            bands.stored.width(),
        )
    }

    fn reserve_wide_samples(
        &mut self,
        wide: &mut Vec<i64>,
        count: usize,
        _captured: &mut DecodeAllocationBudget,
    ) -> Result<bool> {
        let mut budget = DecodeAllocationBudget::for_storage(self.storage)?;
        budget.reserve_new(wide, count)?;
        let bytes = wide
            .capacity()
            .checked_mul(size_of::<i64>())
            .ok_or(ValidationError::ImageTooLarge)?;
        self.storage.structural_workspace_bytes = self
            .storage
            .structural_workspace_bytes
            .checked_add(bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(true)
    }
}

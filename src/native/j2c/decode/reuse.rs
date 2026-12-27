// SPDX-License-Identifier: MIT OR Apache-2.0

//! Capacity-accounted reuse of decoded component owners across image calls.

use alloc::vec::Vec;
use core::mem::size_of;

use super::{ComponentData, DecoderContext, Header, Tile, TileDecodeContext};
use crate::native::error::{DecodeError, DecodingError, Result, ValidationError};
use crate::native::math::{SIMD_WIDTH, SimdBuffer};
use crate::native::{
    DEFAULT_MAX_DECODE_BYTES, checked_decode_sample_count, try_reserve_decode_elements,
    try_resize_decode_elements,
};

const CONTEXT_ALLOCATION_WHAT: &str = "native decoder context retained components";

#[derive(Clone, Copy)]
pub(super) struct ReusedDecodeBaseline {
    pub(super) parser_live: usize,
    pub(super) channel_capacity: usize,
    pub(super) scratch_capacity: usize,
}

impl DecoderContext<'_> {
    pub(super) fn prepare_reused_decode_baseline(
        &mut self,
        retained_image_bytes: usize,
    ) -> Result<ReusedDecodeBaseline> {
        self.prepare_reused_decode_baseline_with_cap(retained_image_bytes, DEFAULT_MAX_DECODE_BYTES)
    }

    fn prepare_reused_decode_baseline_with_cap(
        &mut self,
        retained_image_bytes: usize,
        cap: usize,
    ) -> Result<ReusedDecodeBaseline> {
        // Parsed graphs borrow the previous input and are never reused.
        // Component, Tier-1, IDWT and decomposition owners are lifetime-free
        // and their exact capacities can be carried explicitly across
        // unrelated inputs: the decomposition owners wait in the tile context,
        // charged as retained scratch, until `reset` hands them to storage.
        self.storage.release_all_allocations();

        let retained_channel_bytes = match self.tile_decode_context.retained_channel_bytes() {
            Ok(bytes) => bytes,
            Err(error) if is_capacity_error(&error) => {
                self.tile_decode_context.release_channel_allocations();
                0
            }
            Err(error) => return Err(error),
        };
        let retained_scratch_bytes = self.tile_decode_context.retained_scratch_bytes()?;
        let retained_workspace_bytes =
            checked_combined_context_bytes(retained_channel_bytes, retained_scratch_bytes, cap)?;
        match checked_combined_context_bytes(retained_image_bytes, retained_workspace_bytes, cap) {
            Ok(parser_live) => Ok(ReusedDecodeBaseline {
                parser_live,
                channel_capacity: retained_channel_bytes,
                scratch_capacity: retained_scratch_bytes,
            }),
            Err(error) if retained_scratch_bytes != 0 => Err(error),
            Err(_) if retained_channel_bytes != 0 => {
                // Reuse is optional. A stale cache must never make a decode
                // fail when the same request fits with a fresh context.
                self.tile_decode_context.release_channel_allocations();
                Ok(ReusedDecodeBaseline {
                    parser_live: checked_combined_context_bytes(retained_image_bytes, 0, cap)?,
                    channel_capacity: 0,
                    scratch_capacity: 0,
                })
            }
            Err(error) => Err(error),
        }
    }

    pub(super) fn retry_without_retained_scratch_on_capacity<T>(
        &mut self,
        retained_scratch_bytes: usize,
        first_result: Result<T>,
        retry: impl FnOnce(&mut Self) -> Result<T>,
    ) -> Result<T> {
        // A decode that streams rows gave up its retained scratch before the
        // first row (`release_retained_before_streaming`), so once rows have
        // reached the sink a fresh context fails the same way, and a rerun
        // would only send them again.
        if retained_scratch_bytes == 0 || self.tile_decode_context.streamed_samples > 0 {
            return first_result;
        }
        match first_result {
            Err(error) if is_capacity_error(&error) => {
                // A retained cache is never allowed to turn a request that
                // fits a fresh decoder into a resource-cap failure.
                self.storage.release_all_allocations();
                self.tile_decode_context.release_tile_scratch_allocations();
                self.record_scratch_capacity_retry();
                retry(self)
            }
            result => result,
        }
    }

    /// After a decode: release the parsed graphs, which borrow the input,
    /// and keep the decomposition buffers of a decode that `succeeded` for
    /// the next one, unless this operation runs without them (see
    /// [`Self::without_kept_buffers_on_capacity`]). A failed decode keeps
    /// none.
    pub(super) fn release_storage_after_decode(&mut self, succeeded: bool) {
        if succeeded && self.keep_decomposition_buffers {
            self.storage
                .release_into(&mut self.tile_decode_context.decomposition_owners);
        } else {
            self.storage.release_all_allocations();
            core::mem::take(&mut self.tile_decode_context.decomposition_owners);
        }
    }

    /// Run `operation`: a decode and what it then builds beside the decoded
    /// planes. The decode keeps its decomposition buffers for the next one,
    /// charged as retained scratch, so a later step near the memory limit can
    /// be refused for them alone; a failed decode keeps none. Then they are
    /// released and the operation runs once more without keeping them:
    /// buffers kept for reuse never refuse a request that fits without them.
    pub(crate) fn without_kept_buffers_on_capacity<T>(
        &mut self,
        mut operation: impl FnMut(&mut Self) -> Result<T>,
    ) -> Result<T> {
        match operation(self) {
            Err(error)
                if is_capacity_error(&error)
                    && !matches!(
                        self.tile_decode_context
                            .decomposition_owners
                            .capacity_bytes(),
                        Ok(0)
                    ) =>
            {
                core::mem::take(&mut self.tile_decode_context.decomposition_owners);
                let keep = core::mem::replace(&mut self.keep_decomposition_buffers, false);
                let retried = operation(self);
                self.keep_decomposition_buffers = keep;
                retried
            }
            result => result,
        }
    }

    /// A decode that streams rows can't be rerun once a row has reached the
    /// sink, so before the first row it gives up the retained scratch, and the
    /// retained component planes it never uses. From then on its budget is a
    /// fresh context's, and a capacity failure is one a fresh context hits
    /// too. Returns the structural bytes and baseline without them.
    pub(super) fn release_retained_before_streaming(
        &mut self,
        structural_workspace_bytes: usize,
        baseline: ReusedDecodeBaseline,
    ) -> Result<(usize, ReusedDecodeBaseline)> {
        let retained = baseline
            .channel_capacity
            .checked_add(baseline.scratch_capacity)
            .ok_or(ValidationError::ImageTooLarge)?;
        self.tile_decode_context.release_channel_allocations();
        self.tile_decode_context.release_tile_scratch_allocations();
        let without = |bytes: usize| {
            bytes
                .checked_sub(retained)
                .ok_or(DecodeError::from(ValidationError::ImageTooLarge))
        };
        Ok((
            without(structural_workspace_bytes)?,
            ReusedDecodeBaseline {
                parser_live: without(baseline.parser_live)?,
                channel_capacity: 0,
                scratch_capacity: 0,
            },
        ))
    }

    pub(super) fn discard_reused_channels(&mut self) {
        self.tile_decode_context.release_channel_allocations();
    }

    pub(super) fn reset(
        &mut self,
        header: &Header<'_>,
        initial_tile: &Tile<'_>,
        retained_baseline_bytes: usize,
        retained_channel_bytes: usize,
        store_backend: bool,
        last_idwt_level_padding: Option<(u32, u32)>,
    ) -> Result<usize> {
        let retained_decode_baseline = self.tile_decode_context.reset(
            header,
            initial_tile,
            retained_baseline_bytes,
            retained_channel_bytes,
            store_backend,
            last_idwt_level_padding,
        )?;
        self.storage.reset_for_next_tile();
        // The baseline charged the kept decomposition buffers as retained
        // scratch; from here the build charges them by capacity instead.
        self.storage
            .adopt(&mut self.tile_decode_context.decomposition_owners);
        self.tile_decode_context
            .debug_counters
            .decode_baseline_bytes = retained_decode_baseline;
        Ok(retained_decode_baseline)
    }
}

impl TileDecodeContext {
    /// The decode budget the component planes are charged against.
    pub(super) fn planes_budget(&self) -> usize {
        {
            let _ = self;
            DEFAULT_MAX_DECODE_BYTES
        }
    }

    pub(crate) fn retained_channel_bytes(&self) -> Result<usize> {
        retained_channel_bytes_with_cap(&self.channel_data, DEFAULT_MAX_DECODE_BYTES)
    }

    pub(super) fn release_channel_allocations(&mut self) {
        self.channel_data = Vec::new();
    }

    /// Planes reset without zeroing must have been written in full by
    /// `store`; otherwise samples of a previous image would reach the output.
    pub(super) fn ensure_unzeroed_planes_overwritten(&self) -> Result<()> {
        if self.unzeroed_plane_samples != 0
            && self.stored_plane_samples != self.unzeroed_plane_samples
        {
            return Err(DecodingError::IncompletePlaneStore.into());
        }
        Ok(())
    }

    /// With `last_idwt_level_padding`, each component plane also reserves room
    /// for that many samples, so the region IDWT can write its last level
    /// straight into the plane.
    fn reset(
        &mut self,
        header: &Header<'_>,
        initial_tile: &Tile<'_>,
        retained_baseline_bytes: usize,
        retained_channel_bytes: usize,
        store_backend: bool,
        last_idwt_level_padding: Option<(u32, u32)>,
    ) -> Result<usize> {
        self.debug_counters = super::DecodeDebugCounters::default();
        self.last_idwt_level_padding = last_idwt_level_padding;

        let (output_width, output_height) = self.output_region.map_or(
            (
                header.size_data.image_width(),
                header.size_data.image_height(),
            ),
            super::OutputRegion::dimensions,
        );
        // A decode that streams its rows to a sink keeps no planes.
        let sample_count = if self.stream_rows {
            0
        } else {
            checked_decode_sample_count(output_width, output_height)?
        };
        let capacity_samples = match last_idwt_level_padding {
            Some((width, height)) => checked_decode_sample_count(width, height)?,
            None => sample_count,
        };
        let exact_integer_decode = initial_tile
            .component_infos
            .iter()
            .any(super::ComponentInfo::requires_exact_integer_decode);
        let store_overwrites_planes = store_overwrites_every_plane_sample(
            header,
            self.output_region.is_none(),
            exact_integer_decode,
            store_backend,
        );
        self.unzeroed_plane_samples = if store_overwrites_planes {
            sample_count
                .checked_mul(initial_tile.component_infos.len())
                .ok_or(ValidationError::ImageTooLarge)?
        } else {
            0
        };
        self.stored_plane_samples = 0;
        // A fused RGB8 or single-component grayscale decode moves the last
        // component's coefficients into its plane, so a fresh plane allocated
        // now would only be freed unused: leave it to that move, or to
        // `prepare_deferred_plane`.
        let defer_last_plane = store_overwrites_planes
            && header.size_data.num_x_tiles() == 1
            && header.size_data.num_y_tiles() == 1
            && ((self.defer_mct && initial_tile.mct && initial_tile.component_infos.len() == 3)
                || (self.defer_gray_last_level
                    && !initial_tile.mct
                    && initial_tile.component_infos.len() == 1));

        let actual_retained = self.retained_channel_bytes()?;
        if actual_retained != retained_channel_bytes {
            return Err(DecodingError::CodeBlockDecodeFailure.into());
        }
        let fresh_baseline = retained_baseline_bytes
            .checked_sub(retained_channel_bytes)
            .ok_or_else(allocation_overflow)?;
        let cap = self.planes_budget();
        let mut budget = ContextCapacityBudget::with_cap(retained_baseline_bytes, cap)?;
        let reused = reset_channel_data(
            &mut self.channel_data,
            &initial_tile.component_infos,
            (sample_count, capacity_samples),
            exact_integer_decode,
            (store_overwrites_planes, defer_last_plane),
            &mut budget,
        );
        let (deferred, bytes) = match reused {
            Ok(deferred) => (deferred, budget.bytes()),
            Err(error) if retained_channel_bytes != 0 && is_capacity_error(&error) => {
                self.release_channel_allocations();
                let mut fresh_budget = ContextCapacityBudget::with_cap(fresh_baseline, cap)?;
                let deferred = reset_channel_data(
                    &mut self.channel_data,
                    &initial_tile.component_infos,
                    (sample_count, capacity_samples),
                    exact_integer_decode,
                    (store_overwrites_planes, defer_last_plane),
                    &mut fresh_budget,
                )?;
                (deferred, fresh_budget.bytes())
            }
            Err(error) => return Err(error),
        };
        self.deferred_plane = deferred.then_some(sample_count);
        Ok(bytes)
    }

    /// Allocate the last component's plane, zeroed, when `reset` deferred it
    /// and the decode stores samples into it. Its bytes were charged then.
    pub(super) fn prepare_deferred_plane(&mut self) -> Result<()> {
        let Some(samples) = self.deferred_plane.take() else {
            return Ok(());
        };
        let component = self
            .channel_data
            .last_mut()
            .ok_or(DecodingError::CodeBlockDecodeFailure)?;
        component.container = SimdBuffer::try_zeros_with_capacity(samples, samples)
            .map_err(|_| DecodingError::HostAllocationFailed)?;
        Ok(())
    }
}

/// Whether `store` writes every sample of every image-sized component plane,
/// so a retained plane needs no zeroing before the decode: a full-image CPU
/// decode (no output region, no store backend, no exact-integer sidecar) at
/// full resolution where every component is sampled 1x1. The tiles then
/// partition the image and each tile stores its whole rectangle. Resolution
/// reduction with odd image offsets and mixed subsampling leave edge samples
/// unwritten, so those keep the zero initialization.
fn store_overwrites_every_plane_sample(
    header: &Header<'_>,
    full_image: bool,
    exact_integer_decode: bool,
    store_backend: bool,
) -> bool {
    full_image
        && !exact_integer_decode
        && !store_backend
        && header.skipped_resolution_levels == 0
        && header
            .size_data
            .component_sizes
            .iter()
            .all(|size| size.horizontal_resolution == 1 && size.vertical_resolution == 1)
}

/// Prepare one plane of `sample_count` samples per component, whose
/// float allocation holds at least `capacity_samples`. Planes are zeroed
/// unless `store_overwrites_planes`. With `defer_last_plane`, a last plane
/// that needs a fresh allocation is only charged; returns whether it was.
fn reset_channel_data(
    components: &mut Vec<ComponentData>,
    component_infos: &[super::ComponentInfo],
    (sample_count, capacity_samples): (usize, usize),
    exact_integer_decode: bool,
    (store_overwrites_planes, defer_last_plane): (bool, bool),
    budget: &mut ContextCapacityBudget,
) -> Result<bool> {
    let component_count = component_infos.len();
    if components.capacity() < component_count {
        let released = retained_channel_bytes_with_cap(components, DEFAULT_MAX_DECODE_BYTES)?;
        *components = Vec::new();
        budget.release_bytes(released)?;
        budget.include_elements::<ComponentData>(component_count)?;
        try_reserve_decode_elements(components, component_count)?;
        if let Err(error) =
            budget.include_capacity_overage::<ComponentData>(component_count, components.capacity())
        {
            *components = Vec::new();
            return Err(error);
        }
    } else if components.len() > component_count {
        for component in &components[component_count..] {
            budget.release_bytes(component_nested_bytes(component)?)?;
        }
        components.truncate(component_count);
    }

    while components.len() < component_count {
        let info = &component_infos[components.len()];
        components.push(ComponentData {
            container: SimdBuffer::empty(),
            integer_container: None,
            bit_depth: info.size_info.precision,
            signed: info.size_info.signed,
        });
    }

    if !exact_integer_decode {
        // Release every now-unneeded exact sidecar before growing any SIMD
        // owner. A high-bit-depth image followed by a larger low-bit-depth
        // image should not discard otherwise reusable component allocations
        // merely because soon-to-be-released i64 capacity occupied the cap.
        for component in components.iter_mut() {
            if let Some(values) = component.integer_container.take() {
                budget.release_elements::<i64>(values.capacity())?;
            }
        }
    }

    let mut deferred = false;
    let last = component_count.saturating_sub(1);
    for (idx, (component, info)) in components.iter_mut().zip(component_infos).enumerate() {
        deferred |= reset_simd_samples(
            component,
            sample_count,
            capacity_samples,
            store_overwrites_planes,
            defer_last_plane && idx == last,
            budget,
        )?;
        if exact_integer_decode {
            reset_integer_samples(component, sample_count, budget)?;
        }
        component.bit_depth = info.size_info.precision;
        component.signed = info.size_info.signed;
    }
    Ok(deferred)
}

/// Reset one component plane. A retained plane that `store` will overwrite in
/// full skips zeroing; see [`store_overwrites_every_plane_sample`]. With
/// `defer`, a plane that needs a fresh allocation is charged but left empty;
/// returns whether it was.
fn reset_simd_samples(
    component: &mut ComponentData,
    sample_count: usize,
    capacity_samples: usize,
    store_overwrites_planes: bool,
    defer: bool,
    budget: &mut ContextCapacityBudget,
) -> Result<bool> {
    let planned_capacity = SimdBuffer::<SIMD_WIDTH>::padded_len(capacity_samples.max(sample_count))
        .ok_or(ValidationError::ImageTooLarge)?;
    if component.container.capacity() >= planned_capacity {
        let reset = if store_overwrites_planes {
            component.container.try_reset_for_overwrite(sample_count)
        } else {
            component.container.try_reset_zeros(sample_count)
        };
        reset.map_err(|_| DecodingError::HostAllocationFailed)?;
        return Ok(false);
    }

    let released_capacity = component.container.capacity();
    component.container = SimdBuffer::empty();
    budget.release_elements::<f32>(released_capacity)?;
    budget.include_elements::<f32>(planned_capacity)?;
    if defer {
        return Ok(true);
    }
    let prepared = SimdBuffer::try_zeros_with_capacity(sample_count, capacity_samples)
        .map_err(|_| DecodingError::HostAllocationFailed)?;
    budget.include_capacity_overage::<f32>(planned_capacity, prepared.capacity())?;
    component.container = prepared;
    Ok(false)
}

fn reset_integer_samples(
    component: &mut ComponentData,
    sample_count: usize,
    budget: &mut ContextCapacityBudget,
) -> Result<()> {
    if let Some(values) = component.integer_container.as_mut()
        && values.capacity() >= sample_count
    {
        try_resize_decode_elements(values, sample_count, 0_i64)?;
        values.fill(0);
        return Ok(());
    }

    if let Some(values) = component.integer_container.take() {
        budget.release_elements::<i64>(values.capacity())?;
    }
    budget.include_elements::<i64>(sample_count)?;
    let mut values = Vec::new();
    try_resize_decode_elements(&mut values, sample_count, 0_i64)?;
    budget.include_capacity_overage::<i64>(sample_count, values.capacity())?;
    component.integer_container = Some(values);
    Ok(())
}

fn retained_channel_bytes_with_cap(components: &Vec<ComponentData>, cap: usize) -> Result<usize> {
    let mut budget = ContextCapacityBudget::with_cap(0, cap)?;
    budget.include_elements::<ComponentData>(components.capacity())?;
    for component in components {
        budget.include_bytes(component_nested_bytes(component)?)?;
    }
    Ok(budget.bytes())
}

fn component_nested_bytes(component: &ComponentData) -> Result<usize> {
    let float_bytes = component
        .container
        .capacity()
        .checked_mul(size_of::<f32>())
        .ok_or_else(allocation_overflow)?;
    let integer_bytes = component
        .integer_container
        .as_ref()
        .map_or(Ok(0), |values| {
            values
                .capacity()
                .checked_mul(size_of::<i64>())
                .ok_or_else(allocation_overflow)
        })?;
    float_bytes
        .checked_add(integer_bytes)
        .ok_or_else(allocation_overflow)
}

fn checked_combined_context_bytes(left: usize, right: usize, cap: usize) -> Result<usize> {
    let requested = left.checked_add(right).ok_or_else(allocation_overflow)?;
    if requested > cap {
        return Err(DecodeError::AllocationTooLarge {
            what: CONTEXT_ALLOCATION_WHAT,
            requested,
            cap,
        });
    }
    Ok(requested)
}

/// Whether a decode that holds less memory could succeed. The budget of the packet structure is
/// not such an error: a second decode would build the same structure.
pub(crate) fn is_capacity_error(error: &DecodeError) -> bool {
    matches!(
        error,
        DecodeError::AllocationTooLarge { .. }
            | DecodeError::Validation(ValidationError::ImageTooLarge)
    )
}

fn allocation_overflow() -> DecodeError {
    DecodeError::AllocationTooLarge {
        what: CONTEXT_ALLOCATION_WHAT,
        requested: usize::MAX,
        cap: DEFAULT_MAX_DECODE_BYTES,
    }
}

struct ContextCapacityBudget {
    bytes: usize,
    cap: usize,
}

impl ContextCapacityBudget {
    const fn with_cap(bytes: usize, cap: usize) -> Result<Self> {
        if bytes > cap {
            return Err(DecodeError::AllocationTooLarge {
                what: CONTEXT_ALLOCATION_WHAT,
                requested: bytes,
                cap,
            });
        }
        Ok(Self { bytes, cap })
    }

    fn include_elements<T>(&mut self, count: usize) -> Result<()> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or_else(allocation_overflow)?;
        self.include_bytes(bytes)
    }

    fn include_capacity_overage<T>(
        &mut self,
        planned_count: usize,
        actual_capacity: usize,
    ) -> Result<()> {
        if actual_capacity > planned_count {
            self.include_elements::<T>(actual_capacity - planned_count)?;
        }
        Ok(())
    }

    fn include_bytes(&mut self, additional: usize) -> Result<()> {
        let requested = self
            .bytes
            .checked_add(additional)
            .ok_or_else(allocation_overflow)?;
        if requested > self.cap {
            return Err(DecodeError::AllocationTooLarge {
                what: CONTEXT_ALLOCATION_WHAT,
                requested,
                cap: self.cap,
            });
        }
        self.bytes = requested;
        Ok(())
    }

    fn release_elements<T>(&mut self, count: usize) -> Result<()> {
        let bytes = count
            .checked_mul(size_of::<T>())
            .ok_or_else(allocation_overflow)?;
        self.release_bytes(bytes)
    }

    fn release_bytes(&mut self, released: usize) -> Result<()> {
        self.bytes = self
            .bytes
            .checked_sub(released)
            .ok_or_else(allocation_overflow)?;
        Ok(())
    }

    const fn bytes(&self) -> usize {
        self.bytes
    }
}

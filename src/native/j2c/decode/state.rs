// SPDX-License-Identifier: MIT OR Apache-2.0

//! Owned tile decode state and its allocation accounting.

use alloc::vec::Vec;
use core::mem::size_of;
use core::ops::Range;

use super::{DecodeDebugCounters, OutputRegion};
use crate::native::error::{DecodeError, Result, ValidationError};
use crate::native::j2c::ComponentData;
use crate::native::j2c::bitplane::{BitPlaneDecodeBuffers, BitPlaneDecodeContext};
use crate::native::j2c::build::{
    self, CodeBlock, Decomposition, Layer, Precinct, Segment, SubBand,
};
use crate::native::j2c::ht_block_decode::HtBlockDecodeContext;
use crate::native::j2c::idwt::{self, IDWTOutput};
use crate::native::j2c::mct;
use crate::native::j2c::roi::RoiPlan;
use crate::native::j2c::tag_tree::TagNode;
use crate::native::j2c::work::StructureWork;

/// All decompositions for a single tile.
#[derive(Clone)]
pub(crate) struct TileDecompositions {
    pub(crate) first_ll_sub_band: usize,
    pub(crate) decompositions: Range<usize>,
}

impl TileDecompositions {
    pub(crate) fn sub_band_iter(
        &self,
        resolution: u8,
        decompositions: &[Decomposition],
    ) -> SubBandIter {
        let indices = if resolution == 0 {
            [
                self.first_ll_sub_band,
                self.first_ll_sub_band,
                self.first_ll_sub_band,
            ]
        } else {
            decompositions[self.decompositions.clone()][resolution as usize - 1].sub_bands
        };

        SubBandIter {
            next_idx: 0,
            indices,
            resolution,
        }
    }
}

#[derive(Clone)]
pub(crate) struct SubBandIter {
    resolution: u8,
    next_idx: usize,
    indices: [usize; 3],
}

impl Iterator for SubBandIter {
    type Item = usize;

    fn next(&mut self) -> Option<Self::Item> {
        let value = if self.resolution == 0 {
            if self.next_idx > 0 {
                None
            } else {
                Some(self.indices[0])
            }
        } else if self.next_idx >= self.indices.len() {
            None
        } else {
            Some(self.indices[self.next_idx])
        };

        self.next_idx += 1;

        value
    }
}

/// Owned decomposition workspace for one active tile.
///
/// Within an image, reset retains capacities and the next build counts them in
/// its live baseline. Crossing to a new image drops every retained allocation.
#[derive(Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "the integer, data-checked integer workspace, stale-plane, deferred-zeroing, in-channel last level, row-streamed IDWT and banded Tier-1 switches are independent"
)]
pub(crate) struct DecompositionStorage<'a> {
    /// The packet structure all tiles of this decode have built, kept from tile to tile.
    pub(crate) structure_work: StructureWork,
    pub(crate) segments: Vec<Segment<'a>>,
    pub(crate) layers: Vec<Layer>,
    pub(crate) code_blocks: Vec<CodeBlock>,
    pub(crate) precincts: Vec<Precinct>,
    pub(crate) tag_tree_nodes: Vec<TagNode>,
    pub(crate) coefficients: Vec<f32>,
    pub(crate) coefficients_i64: Vec<i64>,
    pub(crate) sub_bands: Vec<SubBand>,
    pub(crate) decompositions: Vec<Decomposition>,
    pub(crate) tile_decompositions: Vec<TileDecompositions>,
    pub(crate) roi_plan: Option<RoiPlan>,
    pub(crate) exact_integer_decode: bool,
    /// Whether a data-dependent exact decode has widened this tile's planned
    /// IDWT workspace charge from `f32` to `i64`.
    pub(crate) data_checked_integer_idwt_charged: bool,
    /// How the built sub-bands' coefficient ranges share `coefficients`.
    pub(crate) coefficient_layout: build::CoefficientLayout,
    /// Whether `coefficients` still holds the previous component's samples.
    /// Tier-1 must zero what it does not decode before the IDWT reads it.
    pub(crate) stale_coefficients: bool,
    /// Whether `build` may only reserve `coefficients`, leaving the tile
    /// decode to zero the `unzeroed_coefficients` it reserved on another pool
    /// thread while this one parses the packets, which never read them.
    pub(crate) defer_coefficient_zeroing: bool,
    pub(crate) unzeroed_coefficients: usize,
    /// Whether the region IDWT writes each component's last level into the
    /// padding of its `channel_data` plane, for `store` to compact in place.
    pub(crate) last_idwt_level_in_channels: bool,
    /// Whether the region IDWT streams this tile's levels a row at a time.
    pub(crate) line_region_idwt: bool,
    /// Whether Tier-1 decodes each component in bands of code-block rows as
    /// the streamed IDWT reaches them. Each sub-band's `coefficients` then
    /// hold one band of its stored rectangle's rows.
    pub(crate) banded_tier1: bool,
    /// Whether Tier-1 decodes each component's bands ahead of the streamed
    /// IDWT on the worker pool (see [`parallel_bands`]). Each sub-band's
    /// `coefficients` then hold a ring of bands.
    pub(crate) parallel_bands: bool,
    /// Whether the band rings of `parallel_bands` hold one band more at
    /// every level, for a classic tile that streams whole rows at full
    /// resolution from a reader per component (see
    /// [`parallel_bands::deep_rings`] and [`parallel_bands::reads_whole_rows`]).
    pub(crate) deep_band_rings: bool,
    /// Whether the finest level's band rings of `parallel_bands` hold one
    /// band fewer, for a classic tile that streams full-width rows from a
    /// reader per component without deep rings (see
    /// [`parallel_bands::shallow_rings`]).
    pub(crate) shallow_band_rings: bool,
    /// Whether the band rings of `parallel_bands` hold two bands at every
    /// level and their bands stay whole, for a decode whose pool other images
    /// share, on a pool too small for deep rings (see
    /// [`parallel_bands::shared_rings`]).
    pub(crate) shared_pool_band_rings: bool,
    /// Whether a tile streaming its rows from `parallel_bands` reconstructs
    /// them through one reader whatever its pool's workers (see
    /// [`parallel_bands::one_reader`]), which finishes each row in the IDWT's
    /// rings and holds no batch of rows.
    pub(crate) one_synthesis_reader: bool,
    /// Whether every component's IDWT rings are live at once, because the
    /// tile streams its rows to a sink, finishing them in the rings.
    pub(crate) lockstep_lines: bool,
    /// How the component the streamed IDWT reconstructs next, one component
    /// at a time, checks its transform values (see `reversible_exact`).
    pub(crate) line_check: super::reversible_exact::LineCheck,
    /// IDWT workspace elements charged for this tile, in its active sample type.
    pub(crate) roi_idwt_charge_elements: usize,
    /// While a band is decoded, the first row of its code-blocks: Tier-1
    /// decodes only the code-blocks that start there, into the rows the
    /// sub-band's `storage_rect` then names.
    pub(crate) tier1_band: Option<u32>,
    /// Planned non-segment live bytes for the active tile and future decode scratch.
    pub(crate) structural_workspace_bytes: usize,
    /// Set when region decode deferred coefficient storage until the ROI
    /// plan is known. Holds the whole-plane IDWT workspace the plan left out,
    /// which must be charged if decode falls back to the whole tile.
    pub(crate) deferred_idwt_workspace_elements: Option<usize>,
    /// Allocation/cap failure raised from the option-based packet parser.
    pub(crate) packet_workspace_error: Option<DecodeError>,
    /// The scratch precincts parsed-only precincts borrow during parsing.
    pub(crate) parse_scratch: Option<build::ParseScratch>,
}

impl DecompositionStorage<'_> {
    pub(crate) fn reset_for_next_tile(&mut self) {
        self.segments.clear();
        self.layers.clear();
        self.code_blocks.clear();
        self.precincts.clear();
        self.tag_tree_nodes.clear();
        self.coefficients.clear();
        self.coefficients_i64.clear();
        self.sub_bands.clear();
        self.decompositions.clear();
        self.tile_decompositions.clear();
        self.roi_plan = None;
        self.exact_integer_decode = false;
        self.data_checked_integer_idwt_charged = false;
        self.coefficient_layout = build::CoefficientLayout::Tile;
        self.stale_coefficients = false;
        self.defer_coefficient_zeroing = false;
        self.unzeroed_coefficients = 0;
        self.last_idwt_level_in_channels = false;
        self.line_region_idwt = false;
        self.banded_tier1 = false;
        self.parallel_bands = false;
        self.deep_band_rings = false;
        self.shallow_band_rings = false;
        self.shared_pool_band_rings = false;
        self.one_synthesis_reader = false;
        self.lockstep_lines = false;
        self.line_check = super::reversible_exact::LineCheck::default();
        self.roi_idwt_charge_elements = 0;
        self.tier1_band = None;
        self.structural_workspace_bytes = 0;
        self.deferred_idwt_workspace_elements = None;
        self.packet_workspace_error = None;
        self.parse_scratch = None;
    }

    pub(crate) fn release_all_allocations(&mut self) {
        *self = Self {
            structure_work: core::mem::take(&mut self.structure_work),
            ..Self::default()
        };
    }

    /// Release everything, keeping the lifetime-free owners' capacity in
    /// `owners` for the next image. Segments, which borrow the input, and the
    /// per-image ROI plan and parse scratch are dropped.
    pub(crate) fn release_into(&mut self, owners: &mut DecompositionOwners) {
        let storage = core::mem::take(self);
        owners.keep_larger(storage);
    }

    /// Take over `owners`' cleared buffers wherever they hold more capacity
    /// than this storage. Called once the decode's baseline has charged
    /// them, before the first tile is built; the build then counts them by
    /// capacity, as it counts a previous tile's buffers.
    pub(crate) fn adopt(&mut self, owners: &mut DecompositionOwners) {
        let owned = core::mem::take(owners);
        adopt_larger(&mut self.layers, owned.layers);
        adopt_larger(&mut self.code_blocks, owned.code_blocks);
        adopt_larger(&mut self.precincts, owned.precincts);
        adopt_larger(&mut self.tag_tree_nodes, owned.tag_tree_nodes);
        adopt_larger(&mut self.coefficients, owned.coefficients);
        adopt_larger(&mut self.coefficients_i64, owned.coefficients_i64);
        adopt_larger(&mut self.sub_bands, owned.sub_bands);
        adopt_larger(&mut self.decompositions, owned.decompositions);
        adopt_larger(&mut self.tile_decompositions, owned.tile_decompositions);
    }

    pub(crate) fn retained_capacity_bytes(&self) -> Result<usize> {
        let mut bytes = 0_usize;
        include_capacity::<Segment<'_>>(&mut bytes, self.segments.capacity())?;
        include_capacity::<Layer>(&mut bytes, self.layers.capacity())?;
        include_capacity::<CodeBlock>(&mut bytes, self.code_blocks.capacity())?;
        include_capacity::<Precinct>(&mut bytes, self.precincts.capacity())?;
        include_capacity::<TagNode>(&mut bytes, self.tag_tree_nodes.capacity())?;
        include_capacity::<f32>(&mut bytes, self.coefficients.capacity())?;
        include_capacity::<i64>(&mut bytes, self.coefficients_i64.capacity())?;
        include_capacity::<SubBand>(&mut bytes, self.sub_bands.capacity())?;
        include_capacity::<Decomposition>(&mut bytes, self.decompositions.capacity())?;
        include_capacity::<TileDecompositions>(&mut bytes, self.tile_decompositions.capacity())?;
        Ok(bytes)
    }
}

/// The lifetime-free buffers of [`DecompositionStorage`], kept between
/// images by a reusable decoder workspace so that a batch of similar images
/// does not allocate, zero-fill and page-fault its coefficient storage and
/// code-block records again for every image.
///
/// Every buffer is empty; only capacity is kept. A decode charges it as
/// retained scratch until the storage adopts it, and a capacity retry or a
/// decode that streams rows releases it like the other retained scratch.
#[derive(Default)]
pub(crate) struct DecompositionOwners {
    layers: Vec<Layer>,
    code_blocks: Vec<CodeBlock>,
    precincts: Vec<Precinct>,
    tag_tree_nodes: Vec<TagNode>,
    coefficients: Vec<f32>,
    coefficients_i64: Vec<i64>,
    sub_bands: Vec<SubBand>,
    decompositions: Vec<Decomposition>,
    tile_decompositions: Vec<TileDecompositions>,
}

impl DecompositionOwners {
    /// Keep `storage`'s buffers, cleared, where they hold more capacity than
    /// the ones already kept.
    fn keep_larger(&mut self, storage: DecompositionStorage<'_>) {
        adopt_larger(&mut self.layers, storage.layers);
        adopt_larger(&mut self.code_blocks, storage.code_blocks);
        adopt_larger(&mut self.precincts, storage.precincts);
        adopt_larger(&mut self.tag_tree_nodes, storage.tag_tree_nodes);
        adopt_larger(&mut self.coefficients, storage.coefficients);
        adopt_larger(&mut self.coefficients_i64, storage.coefficients_i64);
        adopt_larger(&mut self.sub_bands, storage.sub_bands);
        adopt_larger(&mut self.decompositions, storage.decompositions);
        adopt_larger(&mut self.tile_decompositions, storage.tile_decompositions);
    }

    /// The bytes of capacity kept, checked against the decode cap.
    pub(crate) fn capacity_bytes(&self) -> Result<usize> {
        let mut bytes = 0_usize;
        include_capacity::<Layer>(&mut bytes, self.layers.capacity())?;
        include_capacity::<CodeBlock>(&mut bytes, self.code_blocks.capacity())?;
        include_capacity::<Precinct>(&mut bytes, self.precincts.capacity())?;
        include_capacity::<TagNode>(&mut bytes, self.tag_tree_nodes.capacity())?;
        include_capacity::<f32>(&mut bytes, self.coefficients.capacity())?;
        include_capacity::<i64>(&mut bytes, self.coefficients_i64.capacity())?;
        include_capacity::<SubBand>(&mut bytes, self.sub_bands.capacity())?;
        include_capacity::<Decomposition>(&mut bytes, self.decompositions.capacity())?;
        include_capacity::<TileDecompositions>(&mut bytes, self.tile_decompositions.capacity())?;
        Ok(bytes)
    }
}

/// Replace `kept` with `offered`, cleared, when `offered` has more capacity;
/// the smaller buffer is freed. Stale values are never kept: both are empty
/// afterwards.
fn adopt_larger<T>(kept: &mut Vec<T>, mut offered: Vec<T>) {
    if offered.capacity() > kept.capacity() {
        offered.clear();
        *kept = offered;
    } else {
        kept.clear();
    }
}

fn include_capacity<T>(bytes: &mut usize, capacity: usize) -> Result<()> {
    let additional = capacity
        .checked_mul(size_of::<T>())
        .ok_or(ValidationError::ImageTooLarge)?;
    *bytes = bytes
        .checked_add(additional)
        .ok_or(ValidationError::ImageTooLarge)?;
    if *bytes > crate::native::DEFAULT_MAX_DECODE_BYTES {
        return Err(ValidationError::ImageTooLarge.into());
    }
    Ok(())
}

/// A reusable context used during the decoding of a single tile.
///
/// Some of the fields are temporary in nature and reset after moving on to the
/// next tile, some contain global state.
#[derive(Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "the rounding, deferred-MCT and row-streamed IDWT switches are independent, and test builds add switches that pin the per-sub-band HT, whole-code-block storage, separate last-level IDWT and staged RGB8 pack paths"
)]
pub(crate) struct TileDecodeContext {
    /// Current operation policy; it is cleared before retaining a workspace.
    pub(crate) operation_control: crate::native::DecodeOperationControl,
    /// A reusable buffer for the IDWT output.
    pub(crate) idwt_output: IDWTOutput,
    /// A scratch buffer used during IDWT.
    pub(crate) idwt_scratch_buffer: Vec<f32>,
    /// Per-worker band buffers for the row-banded IDWT.
    pub(crate) idwt_band_scratch: Vec<f32>,
    /// A scratch buffer used during exact reversible integer IDWT.
    pub(crate) idwt_scratch_buffer_i64: Vec<i64>,
    /// The rings of rows the row-streamed region IDWT keeps for each level.
    pub(crate) idwt_line_rings: Vec<f32>,
    /// A reusable context for decoding code blocks.
    pub(crate) bit_plane_decode_context: BitPlaneDecodeContext,
    /// Reusable buffers for decoding bitplanes.
    pub(crate) bit_plane_decode_buffers: BitPlaneDecodeBuffers,
    /// The code-blocks of the current tile that the AVX-512 lanes decoded.
    pub(crate) tier1_lanes: super::tier1_lanes::Tier1Lanes,
    /// A reusable context for decoding HTJ2K code blocks.
    pub(crate) ht_block_decode_context: HtBlockDecodeContext,
    /// Scratch an HTJ2K code-block that the sub-band stores only part of
    /// decodes into before its stored part is copied out, sized with the
    /// serial Tier-1 workspace.
    pub(crate) ht_clipped_block_scratch: Vec<f32>,

    /// The raw, decoded samples for each channel.
    pub(crate) channel_data: Vec<ComponentData>,
    /// Optional output window for region-local decode storage.
    pub(crate) output_region: Option<OutputRegion>,
    /// Whether irreversible samples are being decoded for an integer output.
    pub(crate) round_irreversible_output: bool,
    /// Whether the inverse MCT is left to the caller's RGB8 pack, set
    /// around a decode like `round_irreversible_output`.
    pub(crate) defer_mct: bool,
    /// Whether the three components are Y, Cb and Cr that the RGB8 packs
    /// turn to RGB (see `crate::native::ycbcr`), set around a decode.
    pub(crate) ycbcr: bool,
    /// Whether a single-component grayscale decode may leave its final IDWT
    /// level to the caller's native sample pack.
    pub(crate) defer_gray_last_level: bool,
    /// Whether this context's decodes share their pool with other images
    /// decoding at the same time (see `DecoderContext::set_shared_pool`).
    pub(crate) shared_pool: bool,
    /// The inverse MCT this decode left to the caller.
    pub(crate) deferred_mct: Option<mct::DeferredMct>,
    /// The final IDWT level and shift a single-component grayscale decode left
    /// to the caller's native sample pack.
    pub(crate) deferred_gray_last_level: Option<(idwt::LastLevel, mct::SampleShift)>,
    /// Tiles whose inverse RCT runs in integers: their samples' bounds
    /// don't show the `f32` transform exact (see `reversible_exact`).
    pub(crate) exact_rct_tiles: Vec<super::reversible_exact::ExactRctTile>,
    /// What the last checked component's streamed IDWT wrote into its
    /// plane, for the tile's colour transform (see `reversible_exact`).
    pub(crate) checked_line_samples: Option<super::reversible_exact::StreamedSamples>,
    /// The last IDWT level this decode leaves to the RGB8 pack with the
    /// deferred MCT: the IDWT stops one level short, at the level's LL band,
    /// and each plane receives the level's other sub-bands instead of samples.
    pub(crate) fused_last_level: Option<idwt::LastLevel>,
    /// Samples, over all components, that `store` must write because the
    /// planes were reused without zeroing; zero when the planes were zeroed.
    pub(crate) unzeroed_plane_samples: usize,
    /// Component-plane samples `store` wrote during the current decode.
    pub(crate) stored_plane_samples: usize,
    /// The sample count of the last component's plane when `reset` left it
    /// unallocated for a fused RGB8 decode to fill with its coefficients.
    pub(crate) deferred_plane: Option<usize>,
    /// Set for a region decode whose component planes reserve room for this
    /// padded size, so a tile covering the whole region can write its last
    /// IDWT level into them.
    pub(crate) last_idwt_level_padding: Option<(u32, u32)>,
    /// Whether the current call may use the row-streamed region IDWT. Set
    /// around a decode by the outputs that allow it, like `output_region`.
    pub(crate) line_region_idwt_permitted: bool,
    /// Whether this decode streams the region IDWT a row at a time.
    pub(crate) line_region_idwt: bool,
    /// Whether this decode hands the region's samples to a row sink as the
    /// streamed IDWT finishes them, with no component planes.
    pub(crate) stream_rows: bool,
    /// Whether decoded output undoes premultiplied alpha in source code
    /// values before colour conversion, scoped around one decode.
    pub(crate) straight_alpha_output: bool,
    /// Samples, over all components, handed to the row sink this decode.
    pub(crate) streamed_samples: usize,
    /// Debug counters for tests and ROI instrumentation.
    pub(crate) debug_counters: DecodeDebugCounters,
    /// Decomposition buffers kept from the previous image, charged as
    /// retained scratch until the next decode's storage adopts them.
    pub(crate) decomposition_owners: DecompositionOwners,
}

impl TileDecodeContext {
    pub(super) fn release_all_allocations(&mut self) {
        let operation_control = core::mem::take(&mut self.operation_control);
        let output_region = self.output_region;
        let round_irreversible_output = self.round_irreversible_output;
        let defer_mct = self.defer_mct;
        let ycbcr = self.ycbcr;
        let defer_gray_last_level = self.defer_gray_last_level;
        let line_region_idwt_permitted = self.line_region_idwt_permitted;

        *self = Self::default();
        self.operation_control = operation_control;
        self.output_region = output_region;
        self.round_irreversible_output = round_irreversible_output;
        self.defer_mct = defer_mct;
        self.ycbcr = ycbcr;
        self.defer_gray_last_level = defer_gray_last_level;
        self.line_region_idwt_permitted = line_region_idwt_permitted;
    }

    pub(super) fn release_tile_scratch_allocations(&mut self) {
        self.release_idwt_allocations();
        self.release_tier1_allocations();
    }

    pub(super) fn release_tier1_allocations(&mut self) {
        self.decomposition_owners = DecompositionOwners::default();
        self.bit_plane_decode_context = BitPlaneDecodeContext::default();
        self.bit_plane_decode_buffers = BitPlaneDecodeBuffers::default();
        self.tier1_lanes = super::tier1_lanes::Tier1Lanes::default();
        self.ht_block_decode_context = HtBlockDecodeContext::default();
        self.ht_clipped_block_scratch = Vec::new();
    }

    pub(crate) fn serial_tier1_capacity_bytes(&self) -> Result<usize> {
        let classic_bytes = self.bit_plane_decode_context.allocated_bytes()?;
        let buffer_bytes = self.bit_plane_decode_buffers.allocated_bytes()?;
        let ht_bytes = self.ht_block_decode_context.allocated_bytes()?;
        let clipped_bytes = self
            .ht_clipped_block_scratch
            .capacity()
            .checked_mul(size_of::<f32>())
            .ok_or(ValidationError::ImageTooLarge)?;
        classic_bytes
            .checked_add(buffer_bytes)
            .and_then(|bytes| bytes.checked_add(ht_bytes))
            .and_then(|bytes| bytes.checked_add(clipped_bytes))
            .and_then(|bytes| bytes.checked_add(self.tier1_lanes.allocated_bytes()))
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    pub(crate) fn tier1_capacity_bytes(&self) -> Result<usize> {
        let serial_bytes = self.serial_tier1_capacity_bytes()?;

        Ok(serial_bytes)
    }

    pub(crate) fn idwt_capacity_bytes(&self) -> Result<usize> {
        let mut bytes = 0_usize;
        include_capacity::<f32>(&mut bytes, self.idwt_output.coefficients.capacity())?;
        include_capacity::<i64>(&mut bytes, self.idwt_output.coefficients_i64.capacity())?;
        include_capacity::<f32>(&mut bytes, self.idwt_scratch_buffer.capacity())?;
        include_capacity::<f32>(&mut bytes, self.idwt_band_scratch.capacity())?;
        include_capacity::<i64>(&mut bytes, self.idwt_scratch_buffer_i64.capacity())?;
        include_capacity::<f32>(&mut bytes, self.idwt_line_rings.capacity())?;
        bytes
            .checked_add(super::reversible_exact::retained_capacity_bytes(
                &self.exact_rct_tiles,
                self.checked_line_samples.as_ref(),
            )?)
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    /// Tier-1 scratch, and the decomposition buffers (sub-band coefficients
    /// and code-block records) kept from the previous image, which a decode
    /// moves into its storage before the first tile: what a workspace
    /// reports as its retained Tier-1 bytes.
    pub(crate) fn retained_tier1_bytes(&self) -> Result<usize> {
        self.tier1_capacity_bytes()?
            .checked_add(self.decomposition_owners.capacity_bytes()?)
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    pub(crate) fn retained_scratch_bytes(&self) -> Result<usize> {
        self.retained_tier1_bytes()?
            .checked_add(self.idwt_capacity_bytes()?)
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    fn release_idwt_allocations(&mut self) {
        self.idwt_output = IDWTOutput::default();
        self.idwt_scratch_buffer = Vec::new();
        self.idwt_band_scratch = Vec::new();
        self.idwt_scratch_buffer_i64 = Vec::new();
        self.idwt_line_rings = Vec::new();
        self.exact_rct_tiles = Vec::new();
        self.checked_line_samples = None;
    }
}

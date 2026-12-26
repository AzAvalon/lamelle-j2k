// SPDX-License-Identifier: MIT OR Apache-2.0

//! Reusable decoder workspace ownership, policy, and diagnostics.

use super::{DecompositionStorage, OutputRegion, TileDecodeContext};

/// CPU parallelism policy for native JPEG 2000 decode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CpuDecodeParallelism {
    /// Allow concurrent tile decode and internal code-block parallelism.
    #[default]
    Auto,
    /// Keep code-block decode serial for callers that already parallelize tiles.
    Serial,
}

/// Observable counters and retained ownership for a reusable decoder workspace.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecoderWorkspaceStats {
    decode_calls: u64,
    component_owner_reuses: u64,
    tier1_owner_reuses: u64,
    idwt_owner_reuses: u64,
    scratch_capacity_retries: u64,
    retained_component_bytes: usize,
    retained_tier1_bytes: usize,
    retained_idwt_bytes: usize,
}

impl DecoderWorkspaceStats {
    /// Total retained lifetime-free decode scratch after the most recent call.
    #[must_use]
    pub const fn retained_scratch_bytes(self) -> usize {
        self.retained_tier1_bytes
            .saturating_add(self.retained_idwt_bytes)
    }
}

/// Lifetime-free allocation owner that can be moved between borrowing decoder contexts.
///
/// Parsed packet and tile graphs remain in [`DecoderContext`] and are always
/// released before this value is recovered. Decoded component, Tier-1
/// (including sub-band coefficient storage), and IDWT allocations are
/// retained for reuse with unrelated encoded inputs. A decode charges them
/// against its memory limit and drops them first when the limit would
/// otherwise reject a request a fresh workspace could decode.
#[derive(Default)]
pub struct DecoderWorkspace {
    tile_decode_context: TileDecodeContext,
    pub(super) cpu_decode_parallelism: CpuDecodeParallelism,
    stats: DecoderWorkspaceStats,
}

impl DecoderWorkspace {
    /// Bytes this workspace keeps for the next decode, as of the last one.
    #[must_use]
    pub const fn retained_bytes(&self) -> usize {
        self.stats
            .retained_component_bytes
            .saturating_add(self.stats.retained_scratch_bytes())
    }
}

/// A decoder context for decoding JPEG2000 images.
pub struct DecoderContext<'a> {
    pub(crate) tile_decode_context: TileDecodeContext,
    pub(crate) storage: DecompositionStorage<'a>,

    pub(super) cpu_decode_parallelism: CpuDecodeParallelism,
    /// Whether region decodes may use the row-streamed region IDWT. On by
    /// default; it applies only to region decodes without a hook, of images
    /// without palette, component-definition or sYCC/CIELab post-processing.
    /// Tests turn it off to compare against the whole-window IDWT.
    pub(crate) line_region_idwt: bool,
    /// Whether a decode keeps its decomposition buffers for the next one.
    /// Contexts created from a reusable workspace keep them; default contexts
    /// release them so a one-shot decode does not hold coefficient storage
    /// beside its output. Also off while an operation runs again without them
    /// (see `DecoderContext::without_kept_buffers_on_capacity`).
    pub(super) keep_decomposition_buffers: bool,
    workspace_stats: DecoderWorkspaceStats,
}

impl Default for DecoderContext<'_> {
    fn default() -> Self {
        Self {
            tile_decode_context: TileDecodeContext::default(),
            storage: DecompositionStorage::default(),

            cpu_decode_parallelism: CpuDecodeParallelism::Auto,
            line_region_idwt: true,
            keep_decomposition_buffers: false,
            workspace_stats: DecoderWorkspaceStats::default(),
        }
    }
}

struct OperationControlScope<'context, 'data> {
    context: &'context mut DecoderContext<'data>,
    previous: crate::native::DecodeOperationControl,
}

impl Drop for OperationControlScope<'_, '_> {
    fn drop(&mut self) {
        self.context.tile_decode_context.operation_control = core::mem::take(&mut self.previous);
    }
}

impl DecoderContext<'_> {
    /// Current operation policy, independent of reusable allocation owners.
    #[doc(hidden)]
    #[must_use]
    pub fn operation_control(&self) -> &crate::native::DecodeOperationControl {
        &self.tile_decode_context.operation_control
    }

    /// Run one operation with scoped policy, restoring it even during unwinding.
    #[doc(hidden)]
    pub fn with_operation_control<T>(
        &mut self,
        control: crate::native::DecodeOperationControl,
        operation: impl FnOnce(&mut Self) -> T,
    ) -> T {
        let previous = core::mem::replace(&mut self.tile_decode_context.operation_control, control);
        let scope = OperationControlScope {
            context: self,
            previous,
        };
        operation(&mut *scope.context)
    }

    /// Discard scratch while preserving the current operation's policy and pool choice.
    #[doc(hidden)]
    #[must_use]
    pub fn fresh_for_operation(&self) -> Self {
        Self {
            cpu_decode_parallelism: self.cpu_decode_parallelism,
            line_region_idwt: self.line_region_idwt,
            tile_decode_context: TileDecodeContext {
                shared_pool: self.tile_decode_context.shared_pool,
                ycbcr: self.tile_decode_context.ycbcr,
                operation_control: self.operation_control().clone(),
                ..TileDecodeContext::default()
            },
            ..Self::default()
        }
    }
    /// Create a borrowing decoder context from a lifetime-free reusable workspace.
    #[must_use]
    pub fn from_workspace(mut workspace: DecoderWorkspace) -> Self {
        workspace.tile_decode_context.shared_pool = false;
        Self {
            tile_decode_context: workspace.tile_decode_context,
            storage: DecompositionStorage::default(),

            cpu_decode_parallelism: workspace.cpu_decode_parallelism,
            line_region_idwt: true,
            keep_decomposition_buffers: true,
            workspace_stats: workspace.stats,
        }
    }

    /// Release input-borrowing graph owners and recover the reusable workspace.
    #[must_use]
    pub fn into_workspace(mut self) -> DecoderWorkspace {
        self.storage
            .release_into(&mut self.tile_decode_context.decomposition_owners);
        self.tile_decode_context.shared_pool = false;
        self.tile_decode_context.operation_control =
            crate::native::DecodeOperationControl::default();
        self.tile_decode_context.straight_alpha_output = false;
        self.tile_decode_context.ycbcr = false;
        DecoderWorkspace {
            tile_decode_context: self.tile_decode_context,
            cpu_decode_parallelism: self.cpu_decode_parallelism,
            stats: self.workspace_stats,
        }
    }

    pub(super) fn record_decode_start(
        &mut self,
        retained_component_bytes: usize,
        retained_tier1_bytes: usize,
        retained_idwt_bytes: usize,
    ) {
        self.workspace_stats.decode_calls = self.workspace_stats.decode_calls.saturating_add(1);
        if retained_component_bytes != 0 {
            self.workspace_stats.component_owner_reuses = self
                .workspace_stats
                .component_owner_reuses
                .saturating_add(1);
        }
        if retained_tier1_bytes != 0 {
            self.workspace_stats.tier1_owner_reuses =
                self.workspace_stats.tier1_owner_reuses.saturating_add(1);
        }
        if retained_idwt_bytes != 0 {
            self.workspace_stats.idwt_owner_reuses =
                self.workspace_stats.idwt_owner_reuses.saturating_add(1);
        }
    }

    pub(super) fn record_scratch_capacity_retry(&mut self) {
        self.workspace_stats.scratch_capacity_retries = self
            .workspace_stats
            .scratch_capacity_retries
            .saturating_add(1);
    }

    pub(super) fn record_decode_complete(
        &mut self,
        retained_component_bytes: usize,
        retained_tier1_bytes: usize,
        retained_idwt_bytes: usize,
    ) {
        self.workspace_stats.retained_component_bytes = retained_component_bytes;
        self.workspace_stats.retained_tier1_bytes = retained_tier1_bytes;
        self.workspace_stats.retained_idwt_bytes = retained_idwt_bytes;
    }

    /// Whether the last decode left the memory of the Tier-1 lanes.
    pub(crate) fn holds_lane_memory(&self) -> bool {
        self.tile_decode_context.tier1_lanes.allocated_bytes() > 0
    }

    pub(crate) fn retained_decode_bytes(&self) -> crate::native::Result<usize> {
        self.retained_allocation_bytes()
    }

    /// Allocator capacities still owned by this decoder context.
    ///
    /// # Errors
    /// Returns an error if retained allocation arithmetic exceeds the decode cap.
    #[doc(hidden)]
    pub fn retained_allocation_bytes(&self) -> crate::native::Result<usize> {
        let channels = self.tile_decode_context.retained_channel_bytes()?;
        let scratch = self.tile_decode_context.retained_scratch_bytes()?;
        self.storage
            .retained_capacity_bytes()?
            .checked_add(channels)
            .and_then(|bytes| bytes.checked_add(scratch))
            .ok_or(crate::native::ValidationError::ImageTooLarge.into())
    }

    /// Release optional retained allocations while preserving policy and reuse counters.
    #[doc(hidden)]
    pub fn release_reusable_allocations(&mut self) {
        self.tile_decode_context.release_all_allocations();
        self.storage.release_all_allocations();
        self.workspace_stats.retained_component_bytes = 0;
        self.workspace_stats.retained_tier1_bytes = 0;
        self.workspace_stats.retained_idwt_bytes = 0;
    }

    pub(crate) fn set_output_region(&mut self, output_region: Option<(u32, u32, u32, u32)>) {
        self.tile_decode_context.output_region = output_region.map(OutputRegion::from_tuple);
    }

    pub(crate) fn set_round_irreversible_output(&mut self, enabled: bool) {
        self.tile_decode_context.round_irreversible_output = enabled;
    }

    pub(crate) fn set_defer_mct(&mut self, enabled: bool) {
        self.tile_decode_context.defer_mct = enabled;
    }

    /// Whether the RGB8 packs of the next decodes turn Y, Cb, Cr into RGB.
    pub(crate) fn set_ycbcr(&mut self, enabled: bool) {
        self.tile_decode_context.ycbcr = enabled;
    }

    pub(crate) const fn ycbcr(&self) -> bool {
        self.tile_decode_context.ycbcr
    }

    /// Return the native CPU decode parallelism policy.
    #[must_use]
    pub fn cpu_decode_parallelism(&self) -> CpuDecodeParallelism {
        self.cpu_decode_parallelism
    }

    /// Set the native CPU decode parallelism policy.
    pub fn set_cpu_decode_parallelism(&mut self, parallelism: CpuDecodeParallelism) {
        self.cpu_decode_parallelism = parallelism;
    }

    /// Allow the current call to use the row-streamed region IDWT.
    pub(crate) fn permit_line_region_idwt(&mut self, permitted: bool) {
        self.tile_decode_context.line_region_idwt_permitted = permitted;
    }
}

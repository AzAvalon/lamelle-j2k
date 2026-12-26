// SPDX-License-Identifier: MIT OR Apache-2.0

//! The code-blocks of a tile that the AVX-512 lanes of `crate::simd::tier1` (feature `avx512`)
//! decode together, before the sub-bands are decoded one code-block at a time. Only blocks that the scalar
//! Tier-1 would decode without an error, in the plain code-block style, go to the lanes; the
//! rest, and every block when the lanes are not worth it or their memory does not fit, stay
//! with the scalar passes.
//!
//! The lanes keep their memory beside every later stage of the decode, and from tile to tile, so
//! a stage may miss the memory limit for them alone. [`LaneMemory`] records that they held some:
//! a decode refused after that runs once more without them (see `crate::Decoder`), and the scalar
//! code alone decides whether the image fits.

#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
pub(crate) use lanes::{LaneMemory, Tier1Lanes, decode_tile};

#[cfg(not(all(feature = "avx512", target_arch = "x86_64")))]
pub(crate) use none::{LaneMemory, Tier1Lanes, decode_tile};

#[cfg(all(test, feature = "avx512", target_arch = "x86_64"))]
mod tests;

/// One block the lanes decoded.
pub(crate) struct LaneBlock<'a> {
    pub(crate) bitplanes: u8,
    width: usize,
    values: &'a [u32],
}

impl<'a> LaneBlock<'a> {
    /// The rows: sign in bit 31, magnitude below.
    pub(crate) fn rows(&self) -> impl Iterator<Item = &'a [u32]> {
        self.values.chunks_exact(self.width)
    }
}

#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
mod lanes {
    use alloc::boxed::Box;
    use alloc::sync::Arc;
    use alloc::vec::Vec;
    use core::mem::size_of;
    use core::sync::atomic::{AtomicBool, Ordering};

    use super::LaneBlock;
    use crate::native::error::{Result, ValidationError};
    use crate::native::j2c::build::{CodeBlock, CodeBlockCoding, SubBandType};
    use crate::native::j2c::codestream::CodeBlockStyle;
    use crate::native::j2c::decode::subband::code_block_required_by_index;
    use crate::native::j2c::decode::subband_params::sub_band_decode_parameters;
    use crate::native::j2c::decode::{
        DecodeAllocationBudget, DecompositionStorage, Header, Tile, TileDecodeContext,
    };
    use crate::native::j2c::segment::MAX_BITPLANE_COUNT;
    use crate::native::{add_roi_shift_to_bitplanes, try_resize_decode_elements};
    use crate::simd::Isa;
    use crate::simd::tier1::{Band, Batch, Engine};

    /// Fewer blocks than this are not worth the lanes.
    const MIN_BLOCKS: usize = 12;
    /// A block with more than this share of the bytes left (one in `DOMINANT`) would keep its
    /// lane running long after the others: it stays with the scalar passes.
    const DOMINANT: usize = 8;
    /// The budget keeps this many times the lanes' memory free for the stages after them.
    const HEADROOM: usize = 4;
    const NONE: u32 = u32::MAX;

    #[cfg(test)]
    std::thread_local! {
        /// The blocks the lanes decoded on this thread, for the tests.
        pub(super) static BLOCKS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
        /// The bytes last charged on this thread for what the lanes grew by.
        pub(super) static CHARGED: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
    }

    #[derive(Clone, Copy)]
    struct Candidate {
        block: u32,
        bytes: u32,
        bitplanes: u8,
        passes: u8,
        band: Band,
    }

    /// Whether a decode may use the lanes (not by default) and, shared by its clones, whether
    /// they held memory during it.
    #[derive(Debug, Clone, Default)]
    pub struct LaneMemory(Option<Arc<AtomicBool>>);

    impl LaneMemory {
        /// The scalar code decodes alone.
        pub(crate) fn forbidden() -> Self {
            Self(None)
        }

        /// The lanes may run.
        pub(crate) fn allowed() -> Self {
            Self(Some(Arc::default()))
        }

        /// The lanes take memory, or hold some.
        pub(crate) fn record(&self) {
            if let Some(used) = &self.0 {
                used.store(true, Ordering::Relaxed);
            }
        }

        /// Whether they held some.
        pub(crate) fn was_used(&self) -> bool {
            self.0
                .as_ref()
                .is_some_and(|used| used.load(Ordering::Relaxed))
        }
    }

    #[derive(Default)]
    pub(crate) struct Tier1Lanes {
        engine: Option<Box<Engine>>,
        batch: Batch,
        candidates: Vec<Candidate>,
        /// The batch's block of each of the tile's code-blocks, or `NONE`.
        of_block: Vec<u32>,
        /// Width and bit-planes of the batch's blocks.
        shapes: Vec<(u32, u8)>,
        data: Vec<u8>,
    }

    impl Tier1Lanes {
        /// Forgets the last tile's blocks.
        pub(crate) fn clear(&mut self) {
            self.of_block.clear();
        }

        /// The coefficients of code-block `index`, if the lanes decoded it.
        pub(crate) fn block(&self, index: usize) -> Option<LaneBlock<'_>> {
            let at = *self.of_block.get(index)?;
            if at == NONE {
                return None;
            }
            let (width, bitplanes) = self.shapes[at as usize];
            Some(LaneBlock {
                bitplanes,
                width: width as usize,
                values: self.batch.coefficients(at as usize)?,
            })
        }

        pub(crate) fn allocated_bytes(&self) -> usize {
            self.engine.as_ref().map_or(0, |e| e.allocated_bytes())
                + self.batch.allocated_bytes()
                + self.candidates.capacity() * size_of::<Candidate>()
                + self.of_block.capacity() * size_of::<u32>()
                + self.shapes.capacity() * size_of::<(u32, u8)>()
                + self.data.capacity()
        }
    }

    fn plain(style: CodeBlockStyle) -> bool {
        !(style.selective_arithmetic_coding_bypass
            || style.reset_context_probabilities
            || style.termination_on_each_pass
            || style.vertically_causal_context
            || style.segmentation_symbols
            || style.high_throughput_block_coding
            || style.mixed_block_coding)
    }

    /// The bytes of a block that the scalar Tier-1 would decode as one codeword segment
    /// without an error, or `None`.
    fn payload(block: &CodeBlock, storage: &DecompositionStorage<'_>) -> Option<usize> {
        let mut segment_index = 0u8;
        let mut passes = 0u8;
        let mut bytes = 0usize;
        for layer in storage.layers.get(block.layers.clone())? {
            let Some(range) = layer.segments() else {
                continue;
            };
            for segment in storage.segments.get(range)? {
                if segment.idx != segment_index {
                    if segment_index.checked_add(1) != Some(segment.idx) {
                        return None;
                    }
                    segment_index += 1;
                }
                passes = passes.checked_add(segment.coding_pases)?;
                bytes = bytes.checked_add(segment.data.len())?;
            }
        }
        (passes == block.number_of_coding_passes).then_some(bytes)
    }

    /// Lists the tile's blocks that the lanes can decode.
    fn collect(
        candidates: &mut Vec<Candidate>,
        tile: &Tile<'_>,
        header: &Header<'_>,
        storage: &DecompositionStorage<'_>,
    ) {
        candidates.clear();
        for (component, info) in tile.component_infos.iter().enumerate() {
            if !plain(info.coding_style.parameters.code_block_style) {
                continue;
            }
            let Some(decompositions) = storage.tile_decompositions.get(component) else {
                return;
            };
            let resolutions = info
                .num_resolution_levels()
                .saturating_sub(header.skipped_resolution_levels);
            for resolution in 0..resolutions {
                for index in decompositions.sub_band_iter(resolution, &storage.decompositions) {
                    let sub_band = &storage.sub_bands[index];
                    let Ok(parameters) = sub_band_decode_parameters(sub_band, resolution, info)
                    else {
                        continue;
                    };
                    let Ok(total) = add_roi_shift_to_bitplanes(
                        parameters.num_bitplanes,
                        info.roi_shift,
                        MAX_BITPLANE_COUNT,
                    ) else {
                        continue;
                    };
                    let band = match sub_band.sub_band_type {
                        SubBandType::LowLow | SubBandType::LowHigh => Band::LowLow,
                        SubBandType::HighLow => Band::HighLow,
                        SubBandType::HighHigh => Band::HighHigh,
                    };
                    for precinct in &storage.precincts[sub_band.precincts.clone()] {
                        for at in precinct.code_blocks.clone() {
                            let block = &storage.code_blocks[at];
                            if block.coding != Some(CodeBlockCoding::Classic)
                                || block.number_of_coding_passes == 0
                                || block.rect.width() == 0
                                || block.rect.height() == 0
                                || !code_block_required_by_index(storage, index, block)
                            {
                                continue;
                            }
                            let bitplanes = total.saturating_sub(block.missing_bit_planes);
                            if bitplanes == 0
                                || bitplanes > 31
                                || header.strict && total < block.missing_bit_planes
                            {
                                continue;
                            }
                            let most = 1 + 3 * (bitplanes - 1);
                            if header.strict && block.number_of_coding_passes > most {
                                continue;
                            }
                            let Some(bytes) =
                                payload(block, storage).and_then(|bytes| u32::try_from(bytes).ok())
                            else {
                                continue;
                            };
                            let Ok(at) = u32::try_from(at) else {
                                continue;
                            };
                            candidates.push(Candidate {
                                block: at,
                                bytes,
                                bitplanes,
                                passes: block.number_of_coding_passes.min(most),
                                band,
                            });
                        }
                    }
                }
            }
        }
    }

    /// Leaves the lanes empty-handed and without memory: the scalar passes decode the tile. The
    /// structural plan no longer counts the `held` bytes that they brought to the tile.
    fn give_up(
        tile_ctx: &mut TileDecodeContext,
        storage: &mut DecompositionStorage<'_>,
        held: usize,
    ) -> Result<()> {
        tile_ctx.tier1_lanes = Tier1Lanes::default();
        storage.structural_workspace_bytes = storage
            .structural_workspace_bytes
            .checked_sub(held)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(())
    }

    /// Charges what the lanes grew by to the structural plan, which already counts the `held`
    /// bytes that they brought to the tile.
    fn charge_growth(
        tile_ctx: &TileDecodeContext,
        storage: &mut DecompositionStorage<'_>,
        held: usize,
    ) -> Result<()> {
        let grown = tile_ctx.tier1_lanes.allocated_bytes().saturating_sub(held);
        #[cfg(test)]
        CHARGED.set(grown);
        storage.structural_workspace_bytes = storage
            .structural_workspace_bytes
            .checked_add(grown)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(())
    }

    /// Decodes in the lanes what they can of the parsed tile's code-blocks. Never fails for
    /// the tile's data: what the lanes leave is decoded, and judged, by the scalar passes.
    pub(crate) fn decode_tile(
        tile: &Tile<'_>,
        header: &Header<'_>,
        tile_ctx: &mut TileDecodeContext,
        storage: &mut DecompositionStorage<'_>,
    ) -> Result<()> {
        tile_ctx.tier1_lanes.clear();
        if !Isa::avx512()
            || tile_ctx.operation_control.lanes().0.is_none()
            || storage.exact_integer_decode
            || storage.code_blocks.len() < MIN_BLOCKS
        {
            return Ok(());
        }
        tile_ctx.operation_control.check()?;
        let held = tile_ctx.tier1_lanes.allocated_bytes();
        let lanes = &mut tile_ctx.tier1_lanes;
        tile_ctx.operation_control.lanes().record();
        lanes.candidates.clear();
        if lanes
            .candidates
            .try_reserve(storage.code_blocks.len())
            .is_err()
        {
            return give_up(tile_ctx, storage, held);
        }
        collect(&mut lanes.candidates, tile, header, storage);
        // longest first; the blocks that would dominate are the scalar passes'
        lanes
            .candidates
            .sort_unstable_by_key(|c| (core::cmp::Reverse(c.bytes), c.block));
        let mut left: usize = lanes.candidates.iter().map(|c| c.bytes as usize).sum();
        let mut first = 0;
        while let Some(candidate) = lanes.candidates.get(first) {
            let bytes = candidate.bytes as usize;
            if bytes.saturating_mul(DOMINANT) <= left {
                break;
            }
            left -= bytes;
            first += 1;
        }
        let chosen = lanes.candidates.len() - first;
        if chosen < MIN_BLOCKS {
            return charge_growth(tile_ctx, storage, held);
        }

        let (mut samples, mut units, mut planes) = (0usize, 0usize, 0usize);
        let mut longest = 0usize;
        for candidate in &lanes.candidates[first..] {
            let block = &storage.code_blocks[candidate.block as usize];
            let (width, height) = (block.rect.width(), block.rect.height());
            samples += width as usize * height as usize;
            let (u, p) = Batch::lane_state(width, height, candidate.bitplanes);
            units = units.max(u);
            planes = planes.max(p);
            longest = longest.max(candidate.bytes as usize);
        }
        let planned = Batch::reserved_bytes(chosen, left, samples)
            + 16 * (units * 64 + planes * 16)
            + storage.code_blocks.len() * size_of::<u32>()
            + chosen * size_of::<(u32, u8)>()
            + longest;
        let fits = DecodeAllocationBudget::for_storage(storage).is_ok_and(|mut budget| {
            budget
                .include_bytes(planned.saturating_mul(HEADROOM))
                .is_ok()
        });
        if !fits {
            return give_up(tile_ctx, storage, held);
        }

        if lanes.engine.is_none() {
            lanes.engine = Some(Box::new(Engine::new()));
        }
        lanes.shapes.clear();
        lanes.data.clear();
        let reserved = lanes
            .engine
            .as_mut()
            .is_some_and(|e| e.reserve(units, planes))
            && lanes.batch.reserve(chosen, left, samples)
            && lanes.shapes.try_reserve_exact(chosen).is_ok()
            && lanes.data.try_reserve_exact(longest).is_ok()
            && try_resize_decode_elements(&mut lanes.of_block, storage.code_blocks.len(), NONE)
                .is_ok();
        if !reserved {
            return give_up(tile_ctx, storage, held);
        }
        for candidate in &lanes.candidates[first..] {
            let block = &storage.code_blocks[candidate.block as usize];
            lanes.data.clear();
            for layer in &storage.layers[block.layers.clone()] {
                if let Some(range) = layer.segments() {
                    for segment in &storage.segments[range] {
                        lanes.data.extend_from_slice(segment.data);
                    }
                }
            }
            #[allow(
                clippy::cast_possible_truncation,
                reason = "fewer blocks than `u32::MAX`"
            )]
            let at = lanes.shapes.len() as u32;
            lanes.of_block[candidate.block as usize] = at;
            lanes.shapes.push((block.rect.width(), candidate.bitplanes));
            lanes.batch.push(
                &lanes.data,
                block.rect.width(),
                block.rect.height(),
                candidate.bitplanes,
                candidate.passes,
                candidate.band,
            );
        }
        let decoded = lanes
            .engine
            .as_mut()
            .is_some_and(|engine| engine.decode(&mut lanes.batch));
        if !decoded {
            return give_up(tile_ctx, storage, held);
        }
        #[cfg(test)]
        BLOCKS.set(BLOCKS.get() + chosen);
        charge_growth(tile_ctx, storage, held)
    }
}

#[cfg(not(all(feature = "avx512", target_arch = "x86_64")))]
mod none {
    use super::LaneBlock;
    use crate::native::error::Result;
    use crate::native::j2c::decode::{DecompositionStorage, Header, Tile, TileDecodeContext};

    /// Nothing to allow or to record.
    #[derive(Debug, Clone, Default)]
    pub struct LaneMemory;

    impl LaneMemory {
        pub(crate) fn forbidden() -> Self {
            Self
        }

        pub(crate) fn allowed() -> Self {
            Self
        }

        #[allow(clippy::unused_self, reason = "as the lanes of x86-64")]
        pub(crate) fn record(&self) {}

        #[allow(clippy::unused_self, reason = "as the lanes of x86-64")]
        pub(crate) fn was_used(&self) -> bool {
            false
        }
    }

    /// No lanes on this target, or without the feature.
    #[derive(Default)]
    pub(crate) struct Tier1Lanes {}

    impl Tier1Lanes {
        #[allow(clippy::unused_self, reason = "as the lanes of x86-64")]
        pub(crate) fn clear(&mut self) {}

        #[allow(clippy::unused_self, reason = "as the lanes of x86-64")]
        pub(crate) fn block(&self, _: usize) -> Option<LaneBlock<'_>> {
            None
        }

        #[allow(clippy::unused_self, reason = "as the lanes of x86-64")]
        pub(crate) fn allocated_bytes(&self) -> usize {
            0
        }
    }

    #[allow(clippy::unnecessary_wraps, reason = "as the lanes of x86-64")]
    pub(crate) fn decode_tile(
        _: &Tile<'_>,
        _: &Header<'_>,
        tile_ctx: &mut TileDecodeContext,
        _: &mut DecompositionStorage<'_>,
    ) -> Result<()> {
        tile_ctx.tier1_lanes.clear();
        Ok(())
    }
}

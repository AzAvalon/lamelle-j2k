// SPDX-License-Identifier: MIT OR Apache-2.0

//! The coding passes of a code-block, segment by segment.

use super::super::arithmetic_decoder::ArithmeticDecoder;
use super::super::build::{CodeBlock, SubBandType};
use super::super::decode::DecompositionStorage;
use super::neighbours::INITIAL;
use super::passes::{PassKind, coding_pass};
use super::planes::assemble;
use super::state::{
    BitPlaneDecodeBuffers, BitPlaneDecodeContext, extend_preallocated, push_preallocated,
};
use super::symbols::{Arithmetic, Raw};
use crate::native::J2kCodeBlockSegment;
use crate::native::math::{Level, dispatch};

/// The segmentation symbol of D.5.
const SEGMENTATION_SYMBOL: u32 = 0b1010;

/// The passes `start..end` of a codeword segment.
struct Segment<'a> {
    data: &'a [u8],
    start: u8,
    end: u8,
    arithmetic: bool,
}

pub(super) fn decode_inner(
    code_block: &CodeBlock,
    storage: &DecompositionStorage<'_>,
    ctx: &mut BitPlaneDecodeContext,
    bp_buffers: &mut BitPlaneDecodeBuffers,
) -> Option<()> {
    bp_buffers.reset()?;

    let mut last_segment_idx = 0;
    let mut coding_passes = 0;

    // Build a list so that we can associate coding passes with their segments
    // and data more easily.
    for layer in storage.layers.get(code_block.layers.clone())? {
        if let Some(range) = layer.segments() {
            let layer_segments = storage.segments.get(range)?;
            for segment in layer_segments {
                if segment.idx != last_segment_idx {
                    if last_segment_idx.checked_add(1) != Some(segment.idx) {
                        return None;
                    }

                    push_preallocated(
                        &mut bp_buffers.segment_ranges,
                        bp_buffers.combined_layers.len(),
                    )?;
                    push_preallocated(&mut bp_buffers.segment_coding_passes, coding_passes)?;
                    last_segment_idx += 1;
                }

                extend_preallocated(&mut bp_buffers.combined_layers, segment.data)?;
                coding_passes = coding_passes.checked_add(segment.coding_pases)?;
            }
        }
    }

    if coding_passes != code_block.number_of_coding_passes {
        return None;
    }

    push_preallocated(
        &mut bp_buffers.segment_ranges,
        bp_buffers.combined_layers.len(),
    )?;
    push_preallocated(&mut bp_buffers.segment_coding_passes, coding_passes)?;

    if ctx.style.single_codeword_segment() {
        // Only one termination per code block, so we can just decode the
        // whole range in one single go, processing all coding passes at once.
        decode_segment(
            ctx,
            &Segment {
                data: &bp_buffers.combined_layers,
                start: 0,
                end: code_block.number_of_coding_passes,
                arithmetic: true,
            },
        )?;
    } else {
        // Otherwise, each segment introduces a termination. For "termination on
        // each pass", each segment only covers one coding pass
        // and a termination is introduced every time. Otherwise, for only
        // arithmetic coding bypass, terminations are introduced based on the
        // exact index of the covered coding passes (see Table D.9).
        for (passes, range) in bp_buffers
            .segment_coding_passes
            .windows(2)
            .zip(bp_buffers.segment_ranges.windows(2))
        {
            let start = passes[0];
            decode_segment(
                ctx,
                &Segment {
                    data: &bp_buffers.combined_layers[range[0]..range[1]],
                    start,
                    end: passes[1],
                    // With bypass, only the cleanup passes from the fifth bit-plane on.
                    arithmetic: !ctx.style.selective_arithmetic_coding_bypass
                        || start <= 9
                        || start.is_multiple_of(3),
                },
            )?;
        }
    }
    finish(ctx);
    Some(())
}

/// The passes run inside the runtime dispatch, so on x86-64 the MQ decoder compiles with LZCNT
/// and BMI2 where present: on baseline x86-64 every decision's `leading_zeros` is a BSR plus a
/// zero fixup on the per-symbol dependency chain, and the renormalizing shifts go through CL.
/// ARM64 has CLZ in its baseline.
fn decode_segment(ctx: &mut BitPlaneDecodeContext, segment: &Segment<'_>) -> Option<()> {
    dispatch!(Level::new(), simd => {
        let _ = simd;
        run_segment(ctx, segment)
    })
}

/// The decoded bits as coefficients, once every pass has run.
fn finish(ctx: &mut BitPlaneDecodeContext) {
    dispatch!(Level::new(), simd => {
        let _ = simd;
        assemble(
            &ctx.grid,
            &ctx.planes,
            ctx.lowest_plane,
            &mut ctx.coefficients,
        );
    });
}

/// A local that makes its function realign the stack pointer to 4 KiB; see [`run_segment`].
#[cfg(target_arch = "aarch64")]
#[repr(align(4096))]
struct PageAlignedFrame(u8);

#[cfg_attr(
    target_arch = "x86_64",
    expect(
        clippy::inline_always,
        reason = "the passes must inline into the caller's x86-64 dispatch target"
    ),
    inline(always)
)]
fn run_segment(ctx: &mut BitPlaneDecodeContext, segment: &Segment<'_>) -> Option<()> {
    // On AArch64 the pass loops reload spilled registers in pairs (`ldp`, 16
    // bytes, 8-byte aligned), some once per symbol. Wherever the stack put
    // such a pair across a page boundary (16 KiB pages on Apple silicon),
    // every reload was a page-split load and the passes ran ~45% slower, at
    // stack depths set by the caller or, on pool threads, by the build. A
    // 4 KiB-aligned local realigns this frame to 4 KiB, which fixes where
    // the spills sit within a page instead of leaving it to the caller's
    // stack depth; they sit below the anchor, inside one 4 KiB block. The
    // frame grows by up to 12 KiB of stack, so bare-metal builds keep the
    // old frame. x86-64 spills single aligned registers, which cannot split.
    #[cfg(target_arch = "aarch64")]
    let frame_anchor = PageAlignedFrame(0);
    #[cfg(target_arch = "aarch64")]
    core::hint::black_box(&frame_anchor.0);

    let causal = ctx.style.vertically_causal_context;
    let words = ctx.grid.shape.words();
    let passes = segment.start..segment.end.min(ctx.max_coding_passes);
    if segment.arithmetic {
        let mut symbols = Arithmetic {
            decoder: ArithmeticDecoder::new(segment.data),
            contexts: ctx.contexts,
        };
        for pass in passes {
            let kind = PassKind::of(pass);
            let first = usize::from(pass.div_ceil(3)) * words;
            let plane = ctx.planes.get_mut(first..first + words)?;
            symbols = coding_pass(
                kind,
                ctx.sub_band_type,
                &mut ctx.grid,
                causal,
                plane,
                symbols,
            );
            if kind == PassKind::Cleanup
                && ctx.style.segmentation_symbols
                && symbols.segmentation_symbol() != SEGMENTATION_SYMBOL
                && ctx.strict
            {
                return None;
            }
            if ctx.style.reset_context_probabilities {
                symbols.contexts = INITIAL;
            }
        }
        ctx.contexts = symbols.contexts;
    } else {
        let mut symbols = Raw::new(segment.data, ctx.strict);
        for pass in passes {
            let kind = PassKind::of(pass);
            let first = usize::from(pass.div_ceil(3)) * words;
            let plane = ctx.planes.get_mut(first..first + words)?;
            // No contexts, so any sub-band does.
            symbols = coding_pass(
                kind,
                SubBandType::LowLow,
                &mut ctx.grid,
                causal,
                plane,
                symbols,
            );
            if kind == PassKind::Cleanup
                && ctx.style.segmentation_symbols
                && symbols.segmentation_symbol() != SEGMENTATION_SYMBOL
                && ctx.strict
            {
                return None;
            }
            if symbols.failed {
                return None;
            }
            if ctx.style.reset_context_probabilities {
                ctx.contexts = INITIAL;
            }
        }
    }
    Some(())
}

pub(super) fn decode_code_block_segments_inner(
    data: &[u8],
    segments: &[J2kCodeBlockSegment],
    number_of_coding_passes: u8,
    ctx: &mut BitPlaneDecodeContext,
) -> Option<()> {
    let mut expected_start = 0u8;

    for segment in segments {
        if segment.start_coding_pass != expected_start
            || segment.start_coding_pass > segment.end_coding_pass
        {
            return None;
        }
        expected_start = segment.end_coding_pass;

        let data_start = usize::try_from(segment.data_offset).ok()?;
        let data_length = usize::try_from(segment.data_length).ok()?;
        let data_end = data_start.checked_add(data_length)?;
        decode_segment(
            ctx,
            &Segment {
                data: data.get(data_start..data_end)?,
                start: segment.start_coding_pass,
                end: segment.end_coding_pass,
                arithmetic: segment.use_arithmetic,
            },
        )?;
    }

    if expected_start != number_of_coding_passes {
        return None;
    }
    finish(ctx);
    Some(())
}

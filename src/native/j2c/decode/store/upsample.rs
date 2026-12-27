// SPDX-License-Identifier: MIT OR Apache-2.0

//! Full-resolution placement of a subsampled component: every sample is
//! replicated over its `scale_x` x `scale_y` footprint on the reference grid,
//! clipped to the image. Footprints tile the grid without overlap, so each
//! output row of a footprint row is a copy of the first.

use core::ops::Range;

pub(super) struct SubsampledPlacement<'a> {
    /// IDWT output, indexed relative to `component_origin` with row stride
    /// `input_stride`.
    pub(super) input: &'a [f32],
    pub(super) input_stride: usize,
    pub(super) component_origin: (u32, u32),
    /// Component-grid columns and rows to place.
    pub(super) columns: Range<u32>,
    pub(super) rows: Range<u32>,
    pub(super) scale: (u32, u32),
    /// Reference-grid position of the image origin.
    pub(super) image_offset: (u32, u32),
    /// The image columns and rows the output plane holds; the plane is
    /// `window.0.len()` wide.
    pub(super) window: (Range<u32>, Range<u32>),
}

/// Place the samples into `output`, a row-major plane of the window.
pub(super) fn place_subsampled(placement: &SubsampledPlacement<'_>, output: &mut [f32]) {
    let (scale_x, scale_y) = placement.scale;
    let (x_offset, y_offset) = placement.image_offset;
    let (window_x, window_y) = &placement.window;
    // Reference-grid columns and rows of the window.
    let (lo_x, hi_x) = (window_x.start + x_offset, window_x.end + x_offset);
    let (lo_y, hi_y) = (window_y.start + y_offset, window_y.end + y_offset);
    // Only the samples whose footprint meets the window.
    let x0 = placement.columns.start.max(lo_x / scale_x);
    let x1 = placement.columns.end.min(hi_x.div_ceil(scale_x));
    let y0 = placement.rows.start.max(lo_y / scale_y);
    let y1 = placement.rows.end.min(hi_y.div_ceil(scale_y));
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let first_column = (scale_x * x0).max(lo_x);
    // The end of the last footprint can be past 32 bits, which is past the window too
    let end_column = scale_x.saturating_mul(x1).min(hi_x);
    if first_column >= end_column {
        return;
    }
    let width = window_x.len();
    let written = (first_column - lo_x) as usize..(end_column - lo_x) as usize;
    let input_columns =
        (x0 - placement.component_origin.0) as usize..(x1 - placement.component_origin.0) as usize;
    for y in y0..y1 {
        let first_row = (scale_y * y).max(lo_y);
        let end_row = (scale_y * y).saturating_add(scale_y).min(hi_y);
        if first_row >= end_row {
            continue;
        }
        let input_row = &placement.input
            [(y - placement.component_origin.1) as usize * placement.input_stride..];
        let out_row = (first_row - lo_y) as usize;
        fill_row(
            &input_row[input_columns.clone()],
            &mut output[out_row * width..][..width],
            scale_x,
            x0..x1,
            lo_x..hi_x,
        );
        for row in out_row + 1..(end_row - lo_y) as usize {
            output.copy_within(
                out_row * width + written.start..out_row * width + written.end,
                row * width + written.start,
            );
        }
    }
}

/// Replicates the samples of columns `x0..x1` over their footprints in
/// `out_row`, which holds the reference-grid columns `grid`; every
/// footprint meets `grid`, and only the first and the last can be clipped.
fn fill_row(
    samples: &[f32],
    out_row: &mut [f32],
    scale_x: u32,
    columns: Range<u32>,
    grid: Range<u32>,
) {
    let (x0, x1) = (columns.start, columns.end);
    let footprint = |x: u32| {
        let first = (scale_x * x).max(grid.start);
        let end = (scale_x * x).saturating_add(scale_x).min(grid.end);
        (first - grid.start) as usize..(end - grid.start) as usize
    };
    let (Some(&head), Some(&tail)) = (samples.first(), samples.last()) else {
        return;
    };
    out_row[footprint(x0)].fill(head);
    if x1 - x0 == 1 {
        return;
    }
    out_row[footprint(x1 - 1)].fill(tail);
    // The whole footprints between.
    let middle = &samples[1..samples.len() - 1];
    let start = (scale_x * (x0 + 1) - grid.start) as usize;
    let out = &mut out_row[start..start + middle.len() * scale_x as usize];
    match scale_x {
        1 => out.copy_from_slice(middle),
        2 => {
            for (pair, &sample) in out.as_chunks_mut::<2>().0.iter_mut().zip(middle) {
                *pair = [sample; 2];
            }
        }
        _ => {
            for (footprint, &sample) in out.chunks_exact_mut(scale_x as usize).zip(middle) {
                footprint.fill(sample);
            }
        }
    }
}

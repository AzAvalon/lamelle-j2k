// SPDX-License-Identifier: MIT OR Apache-2.0
// j2k-coverage: shared-accelerator-host

use crate::base::Rect;
use crate::codec::J2kReferenceGrid;

/// The samples of `grid`'s image reduced by `denominator` that a decode of
/// region `rect` of the full-resolution image covers, in reduced image
/// coordinates: those whose footprints overlap the samples `rect` holds on
/// the grid decodes write.
///
/// That grid is the reference grid itself when `grid.output_sampling` is
/// `(1, 1)`. Otherwise it is the grid of the components that all share that
/// sampling `r` (ITU-T T.800 B.2): on an axis, `rect` holds the component
/// samples `[ceil((origin + x) / r), ceil((origin + x + w) / r))`, which can
/// be none, and the image spans `[ceil(origin / r), ceil((origin + size) /
/// r))`. A reduction by `s` spans `[ceil(o / s), ceil(e / s))` of that grid's
/// `[o, e)` (B.5). For an image of sampling `(1, 1)` whose origin is a
/// multiple of `denominator` this is [`Rect::scaled_covering`].
pub(crate) fn reference_grid_covering(
    grid: J2kReferenceGrid,
    rect: Rect,
    denominator: u32,
) -> Rect {
    let axis = |start, length, origin, size, sampling| Axis {
        start,
        length,
        origin,
        size,
        sampling,
    };
    let (x, w) = axis(
        rect.x,
        rect.w,
        grid.image_origin.0,
        grid.image_size.0,
        grid.output_sampling.0,
    )
    .covering(denominator);
    let (y, h) = axis(
        rect.y,
        rect.h,
        grid.image_origin.1,
        grid.image_size.1,
        grid.output_sampling.1,
    )
    .covering(denominator);
    Rect { x, y, w, h }
}

/// One axis of a region of an image on the reference grid.
struct Axis {
    start: u32,
    length: u32,
    origin: u32,
    size: u32,
    sampling: u8,
}

impl Axis {
    /// [`reference_grid_covering`] on this axis: the first reduced sample,
    /// counted from the reduced image's first, and the count.
    fn covering(&self, denominator: u32) -> (u32, u32) {
        let sampling = u64::from(self.sampling.max(1));
        let denominator = u64::from(denominator.max(1));
        let origin = u64::from(self.origin);
        let start = origin + u64::from(self.start);
        // The image and the region on the grid decodes write.
        let grid_first = origin.div_ceil(sampling);
        let grid_end = (origin + u64::from(self.size)).div_ceil(sampling);
        let grid_start = start.div_ceil(sampling);
        let grid_stop = (start + u64::from(self.length)).div_ceil(sampling);
        let first = grid_first.div_ceil(denominator);
        let end = grid_end.div_ceil(denominator);
        let low = (grid_start / denominator).clamp(first, end);
        let high = if grid_stop > grid_start {
            grid_stop.div_ceil(denominator).clamp(low, end)
        } else {
            low
        };
        // Both lie within the reduced size, which is at most `size`.
        let offset = u32::try_from(low - first).unwrap_or(u32::MAX);
        let count = u32::try_from(high - low).unwrap_or(u32::MAX);
        (offset, count)
    }
}

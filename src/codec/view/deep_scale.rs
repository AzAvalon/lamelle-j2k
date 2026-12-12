// SPDX-License-Identifier: MIT OR Apache-2.0

use super::J2kDecoder;
use crate::base::{Rect, Unsupported};
use crate::codec::{
    J2kError, J2kReferenceGrid, adapter::device_plan::reference_grid_covering, backend::Image,
};

const UNREPRESENTABLE_REDUCTION: &str = "requested reduction exceeds supported image geometry";
const INEXACT_REDUCTION: &str = "native backend did not honor the requested reduction level";

fn unsupported(what: &'static str) -> J2kError {
    J2kError::Unsupported(Unsupported { what })
}

pub(super) fn reduction_denominator(levels: u8) -> Result<u32, J2kError> {
    1_u32
        .checked_shl(u32::from(levels))
        .ok_or_else(|| unsupported(UNREPRESENTABLE_REDUCTION))
}

/// Check that `image` is the reduction by `denominator` of the image
/// `grid` places: the native decoder honoured the reduction exactly.
pub(super) fn validate_reduced_image_dimensions(
    image: &Image<'_>,
    grid: J2kReferenceGrid,
    denominator: u32,
) -> Result<(), J2kError> {
    let expected = reference_grid_covering(grid, Rect::full(grid.image_size), denominator);
    if (image.width(), image.height()) != (expected.w, expected.h) {
        return Err(unsupported(INEXACT_REDUCTION));
    }
    Ok(())
}

impl J2kDecoder<'_> {}

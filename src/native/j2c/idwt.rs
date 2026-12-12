//! Performing the inverse discrete wavelet transform, as specified in Annex F.

use alloc::vec::Vec;

use crate::native::{Result, try_zero_fill_decode_elements};

mod banded;
mod direct;
mod filter_common;
mod horizontal;
mod interleave;
mod interleave_i64;
mod lines;
mod lines_exact;
mod model;
mod orchestrate;
mod roi;
mod vertical;

pub(crate) use banded::{LastLevel, pack_last_level};
pub(crate) use lines::{LineReconstruction, StreamedRow, SubBandRows};
pub(crate) use lines_exact::{largest_integer_magnitude, largest_magnitude, past_f32};
pub(crate) use model::{IDWTOutput, IdwtPlacement};
pub(crate) use orchestrate::{apply, planned_workspace_elements};
pub(crate) use roi::{ComponentLines, LinePlan, last_level_fits_channels, roi_idwt_peak_elements};

// Decoded high-pass sub-bands include JPEG 2000's orientation gain. OpenJPEG's
// synthesis constant is therefore halved at this internal codestream boundary.
const OPENJPEG_NORMALIZED_HIGH_PASS_F32: f32 =
    crate::math::dwt::IDWT97_OPENJPEG_TWO_INV_KAPPA_F32 * 0.5;

/// Make the first `len` samples of an IDWT level or band-scratch buffer
/// addressable; callers use `buffer[..len]`.
///
/// The buffer never shrinks. Every level and band writes all `len` samples
/// before reading any of them, so samples a previous level or component left
/// behind need no zeroing; only newly grown samples are initialized.
fn try_grow_level_buffer(buffer: &mut Vec<f32>, len: usize) -> Result<()> {
    if buffer.len() >= len {
        return Ok(());
    }

    if buffer.capacity() < len {
        // Nothing left behind is read, so a buffer that must grow is replaced
        // by a zeroed one rather than copied into a larger allocation.
        buffer.clear();
    }
    try_zero_fill_decode_elements(buffer, len)
}

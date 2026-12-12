// SPDX-License-Identifier: MIT OR Apache-2.0

//! Plan-time choice of how a full-image decode into owned native-bit-depth
//! component planes runs, and the planes route's charge for packing them.

use crate::base::Rect;
use crate::codec::backend::{ColorSpace, Image};

/// The bytes the planes route holds at least when it packs `image`'s output
/// from its component planes at `bytes_per_sample` native bytes per sample:
/// every `f32` plane and the packed samples, both at once. The decode's
/// other buffers are released by then, except those the decoder keeps for
/// its next decode, which it gives up, decoding again without them, when
/// the decode budget would otherwise refuse the pack. A 16-bit decode's
/// packed samples are working memory, which the decode budget charges and
/// refuses past it; native component planes are the decode's output, which
/// it does not charge. Counts the components of `image`'s color space and
/// alpha only, so it is at most the real amount.
pub(in crate::codec::decode) fn planes_pack_floor(
    image: &Image<'_>,
    bytes_per_sample: usize,
) -> usize {
    region_pack_floor(
        image,
        Rect::full((image.width(), image.height())),
        bytes_per_sample,
    )
}

/// [`planes_pack_floor`] for the planes of `roi` of `image`.
fn region_pack_floor(image: &Image<'_>, roi: Rect, bytes_per_sample: usize) -> usize {
    let components = usize::from(image.color_space().num_channels())
        .saturating_add(usize::from(image.has_alpha()));
    (roi.w as usize)
        .saturating_mul(roi.h as usize)
        .saturating_mul(components)
        .saturating_mul(bytes_per_sample.saturating_add(size_of::<f32>()))
}

/// Whether a region decode of `roi` of `image`, whose rows carry its native
/// samples of `bytes_per_sample` bytes, streams them rather than packing
/// region-sized planes: always for an RGB image, whose streamed rows finish
/// first; for others when the planes and their packed samples (see
/// [`planes_pack_floor`]) would pass the native decode budget. One component
/// gives the streamed rows' Tier-1 too little work per row on a large pool,
/// so a gray region within the budget keeps the planes.
pub(in crate::codec::decode) fn region_rows_preferred(
    image: &Image<'_>,
    roi: Rect,
    bytes_per_sample: usize,
) -> bool {
    matches!(image.color_space(), ColorSpace::RGB)
        || region_pack_floor(image, roi, bytes_per_sample) > crate::native::DEFAULT_MAX_DECODE_BYTES
}

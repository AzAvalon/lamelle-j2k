// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decoded component-plane owners and named facade handoff contracts.

use alloc::vec::Vec;

use super::ColorSpace;

#[allow(dead_code)]
/// A borrowed decoded component plane.
pub struct ComponentPlane<'a> {
    pub(crate) samples: &'a [f32],
    pub(crate) dimensions: (u32, u32),
    pub(crate) bit_depth: u8,
    pub(crate) signed: bool,
    pub(crate) sampling: (u8, u8),
}

impl<'a> ComponentPlane<'a> {
    /// Component samples in row-major order.
    #[must_use]
    pub fn samples(&self) -> &'a [f32] {
        self.samples
    }

    /// Width and height of this decoded plane in output samples.
    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        self.dimensions
    }

    /// Bit depth of this component plane.
    #[must_use]
    pub fn bit_depth(&self) -> u8 {
        self.bit_depth
    }

    /// Whether this component plane stores signed sample values.
    #[must_use]
    pub fn signed(&self) -> bool {
        self.signed
    }
}

/// Receives a region decode's samples as they are finished, instead of as
/// whole component planes.
///
/// Each call gives one rectangle of the region, at `(x, y)` in region
/// coordinates, as one plane per component whose dimensions are the
/// rectangle's. The samples are those the component planes would hold:
/// rounded for integer output, with the inverse multi-component transform
/// and level shift applied. Rectangles never overlap, and together they cover
/// the region once. A decode that fails may already have delivered some.
#[doc(hidden)]
pub trait ComponentRowSink {
    /// Receive the samples of one rectangle of the region.
    fn write_rows(&mut self, x: u32, y: u32, planes: &[ComponentPlane<'_>]);

    /// The sink's destination for a `width` x `height` region of three 8-bit
    /// components, when it is interleaved RGB8 rows of `3 * width` bytes back
    /// to back that the sink would fill from such planes by rounding and
    /// saturating each sample. A decode may then pack its rows straight into
    /// this buffer instead of calling [`Self::write_rows`]. The default,
    /// `None`, always uses `write_rows`.
    fn rgb8_region(&mut self, width: u32, height: u32) -> Option<&mut [u8]> {
        let _ = (width, height);
        None
    }

    /// Whether the decode should stop instead of decoding the rest of the
    /// region, such as after the sink failed to take rows. A decode checks
    /// after each hand-over and returns `DecodingError::SinkStopped` once it
    /// holds; rows already handed over stay with the sink. The default,
    /// `false`, decodes the whole region.
    fn stopped(&self) -> bool {
        false
    }
}

#[allow(dead_code)]
/// Borrowed decoded component planes for an image.
pub struct DecodedComponents<'a> {
    pub(crate) dimensions: (u32, u32),
    pub(crate) color_space: ColorSpace,
    pub(crate) has_alpha: bool,
    pub(crate) planes: Vec<ComponentPlane<'a>>,
    pub(crate) live_bytes: usize,
}

impl<'a> DecodedComponents<'a> {}

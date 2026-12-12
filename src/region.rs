//! A part of an image.

use crate::base::Rect;

/// A rectangle of the image, in pixels of the full-resolution image. At a reduced resolution,
/// the decoded picture covers the reduced pixels that this rectangle touches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Region {
    /// Left column.
    pub x: u32,
    /// Top row.
    pub y: u32,
    /// Width.
    pub width: u32,
    /// Height.
    pub height: u32,
}

impl From<Region> for Rect {
    fn from(region: Region) -> Self {
        Self {
            x: region.x,
            y: region.y,
            w: region.width,
            h: region.height,
        }
    }
}

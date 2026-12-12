//! What an image is, read from its main header without decoding it.

use crate::base::Info;
use crate::codec::J2kDecoder;
use crate::error::Result;

/// The size and layout of an image.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    /// Width in pixels, at full resolution.
    pub width: u32,
    /// Height in pixels, at full resolution.
    pub height: u32,
    /// Number of components (1 gray, 3 colour, 4 with alpha).
    pub components: u16,
    /// Bits per sample of the first component.
    pub bit_depth: u8,
    /// Number of resolution levels below full size that can be decoded (`reduce` up to this).
    pub reductions: u8,
}

impl Header {
    pub(crate) fn of(info: &Info) -> Self {
        Self {
            width: info.dimensions.0,
            height: info.dimensions.1,
            components: info.components,
            bit_depth: info.bit_depth,
            reductions: info.resolution_levels.saturating_sub(1),
        }
    }
}

/// Reads the headers of a JPEG 2000 codestream (J2C) or JP2 file: the main header and the header
/// of the first tile-part, no packet. An image can have a good header and still not decode.
///
/// # Errors
/// When the data is not a JPEG 2000 image or its header is invalid.
pub fn read_header(data: &[u8]) -> Result<Header> {
    match J2kDecoder::inspect(data) {
        Ok(info) => Ok(Header::of(&info)),
        Err(error) => Err(crate::decoder::refine(data, error.into())),
    }
}

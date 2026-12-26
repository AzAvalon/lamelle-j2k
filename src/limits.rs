//! The bounds a decode keeps to.

/// Bounds on what a decode may take. The size of the image is checked from its header, before
/// the decode allocates for it; the memory bounds hold through the decode.
///
/// Reading a header takes memory in proportion to the input, before these are checked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    /// Widest image, in pixels at full resolution.
    pub max_width: u32,
    /// Tallest image, in pixels at full resolution.
    pub max_height: u32,
    /// Most pixels of the full image (width times height).
    pub max_pixels: u64,
    /// Most bytes of working memory a decode may hold at once: wavelet coefficients, the
    /// component planes, scratch rows. The output buffer, which the caller owns, is not
    /// counted. The decoder has a ceiling of its own, 512 MiB, which this cannot raise.
    ///
    /// With the feature `avx512`, on a processor that has it, the classic code-blocks that a tile
    /// (or the region of it) needs are held decoded at once, about 4 bytes a sample and 4 a coded
    /// byte. This memory never makes a decode fail: one refused at the limit while it was held
    /// runs once more without it, so it may take about twice the time.
    pub max_memory: u64,
    /// Most bytes of working memory a [`crate::Decoder`] keeps after a decode, for the next one.
    /// A decode that used more frees it all when it ends ([`crate::Decoder::shrink`] frees it on
    /// demand). 0 keeps nothing. The code-blocks held with the feature `avx512` count too.
    pub max_retained: u64,
}

impl Default for Limits {
    /// 1 048 576 pixels wide and tall, 1 Gpx, 512 MiB of working memory, 256 MiB kept.
    fn default() -> Self {
        Self {
            max_width: 1 << 20,
            max_height: 1 << 20,
            max_pixels: 1 << 30,
            max_memory: 512 << 20,
            max_retained: 256 << 20,
        }
    }
}

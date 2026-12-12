//! What a decode does to the colour of the decoded components.

/// A conversion of the decoded components' colour, applied as the decoder writes the pixels.
/// The default, [`ColorConversion::None`], writes the components as the codestream gives them
/// (after its own colour transform, if it has one).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorConversion {
    /// The components as they are.
    #[default]
    None,
    /// The three components are Y, Cb and Cr, with no colour transform in the codestream: the
    /// convention of Aperio JPEG 2000 tiles (TIFF compression 33003). Each pixel is turned to RGB
    /// as the decoder writes it, on its rounded integer samples, with no pass over the picture
    /// after the decode.
    ///
    /// At 8 bits it gives exactly OpenSlide's bytes (its tables, which lamelle copies): Y plus
    /// `round(1.402 (Cr - 128))` for red, `round(1.772 (Cb - 128))` for blue, and for green
    /// `(round(65536 (0.5 - 0.34414 (Cb - 128))) + round(65536 (-0.71414 (Cr - 128)))) >> 16`,
    /// each clamped to 0..=255. [`crate::Decoder::decode_into`] converts the 8-bit samples it
    /// writes (those of a deeper image after their scaling to 8 bits); the 8-bit pack runs the
    /// conversion in its vector registers.
    ///
    /// The 16-bit decodes ([`crate::Decoder::decode_into_u16`]), whose samples keep their
    /// native range, convert at the image's depth `b`: the same formula with
    /// the offset `2^(b - 1)` in place of 128, clamped to `0..=2^b - 1`. There is no reference
    /// implementation to match there: this is OpenSlide's formula scaled, in exact integer
    /// arithmetic (a product exactly halfway between two integers rounds away from zero).
    /// At 8 bits that is again OpenSlide's bytes, 0..=255 in 16-bit samples. They refuse signed
    /// components, components of different depths or deeper than 16 bits, with
    /// [`crate::Error::Unsupported`].
    ///
    /// Every decode refuses it for images without three components
    /// ([`crate::Error::Unsupported`]).
    YcbcrToRgb,
}

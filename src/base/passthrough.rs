// SPDX-License-Identifier: MIT OR Apache-2.0

#[allow(dead_code)]
/// Compressed syntax carried by a source frame or accepted by a destination.
///
/// The enum intentionally names codec profiles rather than container-specific
/// UIDs. Container integrations can map these variants to their local transfer
/// syntax identifiers and keep that policy outside the codec crates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub(crate) enum CompressedTransferSyntax {
    /// Baseline 8-bit JPEG interchange format.
    JpegBaseline8,
    /// Sequential JPEG beyond the baseline profile.
    JpegExtendedSequential,
    /// Progressive Huffman-coded JPEG.
    JpegProgressive,
    /// Lossless Huffman-coded JPEG using predictive coding.
    JpegLossless,
    /// Lossless Huffman-coded JPEG restricted to selection value 1.
    ///
    /// This is the bitstream subset used by the DICOM JPEG Lossless SV1
    /// transfer syntax.
    JpegLosslessSv1,
    /// Classic JPEG 2000 codestream using reversible coding.
    Jpeg2000Lossless,
    /// Classic JPEG 2000 codestream using irreversible coding.
    Jpeg2000Lossy,
    /// High-throughput JPEG 2000 codestream using reversible coding.
    HtJpeg2000Lossless,
    /// High-throughput JPEG 2000 codestream using irreversible coding.
    HtJpeg2000Lossy,
}

impl CompressedTransferSyntax {}

#[allow(dead_code)]
/// Encapsulation shape of the compressed bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub(crate) enum CompressedPayloadKind {
    /// Complete JPEG interchange byte stream.
    JpegInterchange,
    /// Raw JPEG 2000 / HTJ2K codestream bytes.
    Jpeg2000Codestream,
    /// JP2 file-format wrapper around a JPEG 2000 codestream.
    Jp2File,
    /// JPH file-format wrapper around an HTJ2K codestream.
    JphFile,
}

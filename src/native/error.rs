//! Error types for JPEG 2000 codec operations.

use core::fmt;

/// The main error type for JPEG 2000 decoding operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeError {
    /// Errors related to JP2 file format and box parsing.
    Format(FormatError),
    /// Errors related to codestream markers.
    Marker(MarkerError),
    /// Errors related to tile processing.
    Tile(TileError),
    /// Errors related to image dimensions and validation.
    Validation(ValidationError),
    /// Errors related to decoding operations.
    Decoding(DecodingError),
    /// Errors related to color space and component handling.
    Color(ColorError),
    /// Simultaneously live decode/container allocations exceed the shared cap.
    AllocationTooLarge {
        /// Allocation family or phase being checked.
        what: &'static str,
        /// Requested live bytes, saturated on arithmetic overflow.
        requested: usize,
        /// Maximum permitted live bytes.
        cap: usize,
    },
    /// The host allocator rejected a checked, cap-valid decode allocation.
    HostAllocationFailed {
        /// Allocation being attempted.
        what: &'static str,
        /// Requested allocation bytes, saturated on arithmetic overflow.
        bytes: usize,
    },
}

/// Backend-neutral classification used by codec adapters.
///
/// This preserves the small amount of structured information that adapters
/// need without requiring each adapter to match the complete native error
/// hierarchy independently.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeErrorClass {
    /// Input ended before a required fixed-size read.
    InputTooShort {
        /// Required byte count.
        need: usize,
        /// Available byte count.
        have: usize,
    },
    /// Input ended while reading a named segment.
    InputTruncatedAt {
        /// Byte offset where truncation was detected.
        offset: usize,
        /// Stable segment label.
        segment: &'static str,
    },
    /// The codestream or container uses an unsupported feature.
    Unsupported {
        /// Stable user-facing feature label.
        what: &'static str,
    },
    /// All other native decoder failures.
    Backend,
    /// The decode would exceed a resource limit: its live working memory
    /// would pass the decode cap, or the image is too large to size.
    ///
    /// The input may be valid; a smaller request (region, reduced
    /// resolution) or a larger limit can succeed where this one failed.
    ResourceLimit {
        /// Requested live bytes at the rejected boundary, when known.
        requested: Option<usize>,
        /// The cap the request exceeded, when known.
        cap: Option<usize>,
    },
    /// The operation's cooperative cancellation flag was set.
    Cancelled,
    /// A partial codestream does not yet hold every packet the requested
    /// decode needs. More of the codestream, or a deeper reduction, can
    /// succeed.
    IncompleteCodestream,
}

impl DecodeError {
    /// Classify this error for a facade or accelerator adapter.
    #[must_use]
    pub const fn classify(&self) -> DecodeErrorClass {
        match *self {
            Self::Decoding(DecodingError::Cancelled) => DecodeErrorClass::Cancelled,
            Self::Decoding(DecodingError::IncompleteCodestream) => {
                DecodeErrorClass::IncompleteCodestream
            }
            Self::Format(FormatError::TooShort { need, have }) => {
                DecodeErrorClass::InputTooShort { need, have }
            }
            Self::Format(FormatError::TruncatedAt { offset, segment }) => {
                DecodeErrorClass::InputTruncatedAt { offset, segment }
            }
            Self::Format(FormatError::Unsupported) => DecodeErrorClass::Unsupported {
                what: "JP2 image format",
            },
            Self::Marker(MarkerError::Unsupported) => DecodeErrorClass::Unsupported {
                what: "JPEG 2000 marker",
            },
            Self::Decoding(DecodingError::DirectPlanUnsupported(reason)) => {
                DecodeErrorClass::Unsupported {
                    what: direct_plan_unsupported_what(reason),
                }
            }
            Self::Decoding(DecodingError::UnsupportedFeature(what)) => {
                DecodeErrorClass::Unsupported { what }
            }
            Self::Decoding(DecodingError::UnexpectedEof) => DecodeErrorClass::InputTruncatedAt {
                offset: 0,
                segment: "JPEG 2000 entropy data",
            },
            Self::AllocationTooLarge { requested, cap, .. } => DecodeErrorClass::ResourceLimit {
                requested: Some(requested),
                cap: Some(cap),
            },
            Self::Validation(
                ValidationError::ImageTooLarge | ValidationError::TooMuchStructure,
            ) => DecodeErrorClass::ResourceLimit {
                requested: None,
                cap: None,
            },
            _ => DecodeErrorClass::Backend,
        }
    }
}

/// Errors related to JP2 file format and box parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FormatError {
    /// Input ended before a required fixed-size box read.
    TooShort {
        /// Required byte count.
        need: usize,
        /// Available byte count.
        have: usize,
    },
    /// Input ended while reading a named box segment.
    TruncatedAt {
        /// Byte offset where truncation was detected.
        offset: usize,
        /// Name of the segment being read.
        segment: &'static str,
    },
    /// Invalid JP2 signature.
    InvalidSignature,
    /// Invalid JP2 file type.
    InvalidFileType,
    /// Invalid or malformed JP2 box.
    InvalidBox,
    /// Required JP2 box is absent.
    MissingRequiredBox(&'static str),
    /// Missing codestream data.
    MissingCodestream,
    /// Unsupported JP2 image format.
    Unsupported,
}

/// Errors related to codestream markers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MarkerError {
    /// Invalid marker encountered.
    Invalid,
    /// Unsupported marker encountered.
    Unsupported,
    /// Expected a specific marker.
    Expected(&'static str),
    /// Missing a required marker.
    Missing(&'static str),
    /// Failed to read or parse a marker.
    ParseFailure(&'static str),
}

/// Errors related to tile processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum TileError {
    /// Invalid image tile was encountered.
    Invalid,
    /// Invalid tile index in tile-part header.
    InvalidIndex,
    /// Invalid tile or image offsets.
    InvalidOffsets,
    /// PPT marker present when PPM marker exists in main header.
    PpmPptConflict,
}

/// Errors related to image dimensions and validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ValidationError {
    /// Invalid image dimensions.
    InvalidDimensions,
    /// Image dimensions exceed supported limits.
    ImageTooLarge,
    /// The packet structure is out of proportion with the image and its data: see
    /// `j2c::work`. Unlike a lack of memory, no other way to decode the image can help.
    TooMuchStructure,
    /// Image has too many channels.
    TooManyChannels,
    /// The SIZ tile grid implies more tiles than any conforming codestream can address.
    TooManyTiles,
    /// Invalid component metadata.
    InvalidComponentMetadata,
    /// Invalid JP2 channel definition metadata.
    InvalidChannelDefinition,
    /// Invalid progression order.
    InvalidProgressionOrder,
    /// Invalid transformation type.
    InvalidTransformation,
    /// Invalid quantization style.
    InvalidQuantizationStyle,
    /// Missing exponents for precinct sizes.
    MissingPrecinctExponents,
    /// Not enough exponents provided in header.
    InsufficientExponents,
    /// Missing exponent step size.
    MissingStepSize,
    /// Invalid quantization exponents.
    InvalidExponents,
}

#[allow(dead_code)]
/// Errors related to decoding operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodingError {
    /// An error occurred while decoding a code-block.
    CodeBlockDecodeFailure,
    /// A backend-specific code-block decode failure with user-visible context.
    CodeBlockDecodeFailureWithContext(&'static str),
    /// A direct-plan builder rejected an unsupported image or codestream shape.
    DirectPlanUnsupported(DirectPlanUnsupportedReason),
    /// The codestream uses a feature that this decoder does not implement yet.
    UnsupportedFeature(&'static str),
    /// Number of bitplanes in a code-block is too large.
    TooManyBitplanes,
    /// A code-block contains too many coding passes.
    TooManyCodingPasses,
    /// Invalid number of bitplanes in a code-block.
    InvalidBitplaneCount,
    /// A precinct was invalid.
    InvalidPrecinct,
    /// A packet header or its declared body could not be parsed completely.
    PacketParseFailure(&'static str),
    /// A progression iterator ver invalid.
    InvalidProgressionIterator,
    /// Unexpected end of data.
    UnexpectedEof,
    /// Caller-provided output buffer is too small for the decoded image.
    OutputBufferTooSmall,
    /// A bounded host decode workspace could not be allocated.
    HostAllocationFailed,
    /// Component planes reused without zeroing were not written in full, so
    /// samples from a previous image would have reached the output.
    IncompletePlaneStore,
    /// The row sink of a streamed region decode asked it to stop (see
    /// `ComponentRowSink::stopped`), so the rest of the region was not
    /// decoded. The sink holds the reason.
    SinkStopped,
    /// The current decode operation was cooperatively cancelled.
    Cancelled,
    /// A partial codestream (see
    /// [`crate::native::DecodeSettings::partial_codestream`]) does not yet hold
    /// every packet this decode needs.
    IncompleteCodestream,
}

/// Errors related to color space and component handling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ColorError {
    /// Multi-component transform failed.
    Mct,
    /// Failed to resolve palette indices.
    PaletteResolutionFailed,
    /// Failed to convert from sYCC to RGB.
    SyccConversionFailed,
    /// Failed to convert from LAB to RGB.
    LabConversionFailed,
}

#[allow(dead_code)]
/// Structured reasons why a direct JPEG 2000 device plan cannot be built.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum DirectPlanUnsupportedReason {
    /// Grayscale direct plans require grayscale images without alpha.
    GrayscaleImageWithoutAlpha,
    /// Grayscale direct plans require a single-tile codestream.
    GrayscaleSingleTileCodestream,
    /// Grayscale direct plans require a single-component codestream.
    GrayscaleSingleComponentCodestream,
    /// Color direct plans require RGB images without alpha.
    ColorRgbImageWithoutAlpha,
    /// Color direct plans require a single-tile codestream.
    ColorSingleTileCodestream,
    /// Color direct plans require three RGB components.
    ColorThreeComponentRgbCodestream,
    /// RGBA direct plans require an RGB image with explicit alpha.
    RgbaRgbImageWithAlpha,
    /// RGBA direct plans require four components in semantic R, G, B, A order.
    RgbaFourComponentRgbCodestream,
    /// A direct component plan index did not exist.
    ComponentIndexOutOfRange,
    /// Direct component plans require unit-sampled components.
    ComponentUnitSampled,
    /// A direct component decomposition index did not exist.
    ComponentDecompositionIndexOutOfRange,
    /// Direct device plans do not yet represent classic and HT code-blocks in one sub-band.
    MixedCodeBlockCoding,
    /// Component-grid plans require a full unsigned origin-zero image without MCT.
    ComponentGridFullImage,
}

impl fmt::Display for DecodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Format(e) => write!(f, "{e}"),
            Self::Marker(e) => write!(f, "{e}"),
            Self::Tile(e) => write!(f, "{e}"),
            Self::Validation(e) => write!(f, "{e}"),
            Self::Decoding(e) => write!(f, "{e}"),
            Self::Color(e) => write!(f, "{e}"),
            Self::AllocationTooLarge {
                what,
                requested,
                cap,
            } => write!(
                f,
                "{what} requires {requested} live host bytes, exceeding the {cap}-byte cap"
            ),
            Self::HostAllocationFailed { what, bytes } => {
                write!(
                    f,
                    "host allocation failed for {bytes} bytes while allocating {what}"
                )
            }
        }
    }
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooShort { need, have } => {
                write!(f, "input too short: need {need} bytes, have {have}")
            }
            Self::TruncatedAt { offset, segment } => {
                write!(
                    f,
                    "input truncated at offset {offset} while reading {segment}"
                )
            }
            Self::InvalidSignature => write!(f, "invalid JP2 signature"),
            Self::InvalidFileType => write!(f, "invalid JP2 file type"),
            Self::InvalidBox => write!(f, "invalid JP2 box"),
            Self::MissingRequiredBox(box_type) => write!(f, "missing required JP2 box {box_type}"),
            Self::MissingCodestream => write!(f, "missing codestream data"),
            Self::Unsupported => write!(f, "unsupported JP2 image"),
        }
    }
}

impl fmt::Display for MarkerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid => write!(f, "invalid marker"),
            Self::Unsupported => write!(f, "unsupported marker"),
            Self::Expected(marker) => write!(f, "expected {marker} marker"),
            Self::Missing(marker) => write!(f, "missing {marker} marker"),
            Self::ParseFailure(marker) => write!(f, "failed to parse {marker} marker"),
        }
    }
}

impl fmt::Display for TileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid => write!(f, "image contains no tiles"),
            Self::InvalidIndex => write!(f, "invalid tile index in tile-part header"),
            Self::InvalidOffsets => write!(f, "invalid tile offsets"),
            Self::PpmPptConflict => {
                write!(
                    f,
                    "PPT marker present when PPM marker exists in main header"
                )
            }
        }
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions => write!(f, "invalid image dimensions"),
            Self::ImageTooLarge => write!(f, "image is too large"),
            Self::TooMuchStructure => write!(f, "packet structure is too large for the image"),
            Self::TooManyChannels => write!(f, "image has too many channels"),
            Self::TooManyTiles => write!(f, "image has too many tiles"),
            Self::InvalidComponentMetadata => write!(f, "invalid component metadata"),
            Self::InvalidChannelDefinition => write!(f, "invalid channel definition"),
            Self::InvalidProgressionOrder => write!(f, "invalid progression order"),
            Self::InvalidTransformation => write!(f, "invalid transformation type"),
            Self::InvalidQuantizationStyle => write!(f, "invalid quantization style"),
            Self::MissingPrecinctExponents => {
                write!(f, "missing exponents for precinct sizes")
            }
            Self::InsufficientExponents => {
                write!(f, "not enough exponents provided in header")
            }
            Self::MissingStepSize => write!(f, "missing exponent step size"),
            Self::InvalidExponents => write!(f, "invalid quantization exponents"),
        }
    }
}

impl fmt::Display for DecodingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CodeBlockDecodeFailure => write!(f, "failed to decode code-block"),
            Self::CodeBlockDecodeFailureWithContext(context) => {
                write!(f, "failed to decode code-block: {context}")
            }
            Self::DirectPlanUnsupported(reason) => {
                write!(f, "unsupported decoding feature: {reason}")
            }
            Self::UnsupportedFeature(feature) => {
                write!(f, "unsupported decoding feature: {feature}")
            }
            Self::TooManyBitplanes => write!(f, "number of bitplanes is too large"),
            Self::TooManyCodingPasses => {
                write!(f, "code-block contains too many coding passes")
            }
            Self::InvalidBitplaneCount => write!(f, "invalid number of bitplanes"),
            Self::InvalidPrecinct => write!(f, "a precinct was invalid"),
            Self::PacketParseFailure(context) => {
                write!(f, "failed to parse JPEG 2000 packet data: {context}")
            }
            Self::InvalidProgressionIterator => {
                write!(f, "a progression iterator was invalid")
            }
            Self::UnexpectedEof => write!(f, "unexpected end of data"),
            Self::OutputBufferTooSmall => write!(f, "output buffer is too small"),
            Self::HostAllocationFailed => write!(f, "host decode workspace allocation failed"),
            Self::IncompletePlaneStore => {
                write!(
                    f,
                    "component planes reused without zeroing were not fully written"
                )
            }
            Self::SinkStopped => write!(f, "the row sink stopped the region decode"),
            Self::Cancelled => write!(f, "decode operation was cancelled"),
            Self::IncompleteCodestream => write!(
                f,
                "partial codestream does not yet hold the packets this decode needs"
            ),
        }
    }
}

impl fmt::Display for DirectPlanUnsupportedReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(direct_plan_unsupported_what(*self))
    }
}

const fn direct_plan_unsupported_what(reason: DirectPlanUnsupportedReason) -> &'static str {
    match reason {
        DirectPlanUnsupportedReason::GrayscaleImageWithoutAlpha => {
            "direct grayscale plan only supports grayscale images without alpha"
        }
        DirectPlanUnsupportedReason::GrayscaleSingleTileCodestream => {
            "direct grayscale plan only supports single-tile codestreams"
        }
        DirectPlanUnsupportedReason::GrayscaleSingleComponentCodestream => {
            "direct grayscale plan only supports single-component codestreams"
        }
        DirectPlanUnsupportedReason::ColorRgbImageWithoutAlpha => {
            "direct color plan only supports RGB images without alpha"
        }
        DirectPlanUnsupportedReason::ColorSingleTileCodestream => {
            "direct color plan only supports single-tile codestreams"
        }
        DirectPlanUnsupportedReason::ColorThreeComponentRgbCodestream => {
            "direct color plan only supports three-component RGB codestreams"
        }
        DirectPlanUnsupportedReason::RgbaRgbImageWithAlpha => {
            "direct RGBA plan only supports RGB images with explicit alpha"
        }
        DirectPlanUnsupportedReason::RgbaFourComponentRgbCodestream => {
            "direct RGBA plan only supports four-component RGB-alpha codestreams"
        }
        DirectPlanUnsupportedReason::ComponentIndexOutOfRange => {
            "direct component plan index is out of range"
        }
        DirectPlanUnsupportedReason::ComponentGridFullImage => {
            "component-grid plans require a full unsigned origin-zero image without MCT"
        }
        DirectPlanUnsupportedReason::ComponentUnitSampled => {
            "direct component plan only supports unit-sampled components"
        }
        DirectPlanUnsupportedReason::ComponentDecompositionIndexOutOfRange => {
            "direct component decomposition index is out of range"
        }
        DirectPlanUnsupportedReason::MixedCodeBlockCoding => {
            "direct device plan does not support mixed classic and HT code-block coding in one sub-band"
        }
    }
}

impl fmt::Display for ColorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Mct => write!(f, "multi-component transform failed"),
            Self::PaletteResolutionFailed => write!(f, "failed to resolve palette indices"),
            Self::SyccConversionFailed => write!(f, "failed to convert from sYCC to RGB"),
            Self::LabConversionFailed => write!(f, "failed to convert from LAB to RGB"),
        }
    }
}

impl core::error::Error for DecodeError {}

impl core::error::Error for FormatError {}
impl core::error::Error for MarkerError {}
impl core::error::Error for TileError {}
impl core::error::Error for ValidationError {}
impl core::error::Error for DecodingError {}
impl core::error::Error for DirectPlanUnsupportedReason {}
impl core::error::Error for ColorError {}

impl From<FormatError> for DecodeError {
    fn from(e: FormatError) -> Self {
        Self::Format(e)
    }
}

impl From<MarkerError> for DecodeError {
    fn from(e: MarkerError) -> Self {
        Self::Marker(e)
    }
}

impl From<TileError> for DecodeError {
    fn from(e: TileError) -> Self {
        Self::Tile(e)
    }
}

impl From<ValidationError> for DecodeError {
    fn from(e: ValidationError) -> Self {
        Self::Validation(e)
    }
}

impl From<DecodingError> for DecodeError {
    fn from(e: DecodingError) -> Self {
        Self::Decoding(e)
    }
}

impl From<ColorError> for DecodeError {
    fn from(e: ColorError) -> Self {
        Self::Color(e)
    }
}

/// Result type for JPEG 2000 decoding operations.
pub type Result<T> = core::result::Result<T, DecodeError>;

macro_rules! bail {
    ($err:expr) => {
        return Err($err.into())
    };
}

macro_rules! err {
    ($err:expr) => {
        Err($err.into())
    };
}

pub(crate) use bail;
pub(crate) use err;

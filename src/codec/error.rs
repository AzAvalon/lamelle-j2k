// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{BufferError, CodecError, InputError, NotImplemented, Unsupported};
use crate::native::{DecodeError as NativeDecodeError, DecodeErrorClass as NativeDecodeErrorClass};

mod native_source;
pub(crate) use native_source::NativeBackendError;

/// Machine-readable class for backend failures surfaced by the facade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackendErrorKind {
    /// Backend failure has no shared codec classification.
    Other,
    /// Backend failure indicates truncated input.
    Truncated,
    /// Backend failure indicates a planned but unimplemented feature.
    NotImplemented,
    /// Backend failure indicates unsupported input, options, or host capability.
    Unsupported,
    /// Backend failure indicates caller buffer sizing or layout problems.
    Buffer,
    /// Backend failure happened while validating a backend-produced codestream.
    Validation,
    /// Failure indicates an internal facade/cache invariant violation.
    InternalInvariant,
    /// Backend execution failed while decoding accepted input.
    Decode,
}

impl core::fmt::Display for BackendErrorKind {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Other => f.write_str("other"),
            Self::Truncated => f.write_str("truncated"),
            Self::NotImplemented => f.write_str("not-implemented"),
            Self::Unsupported => f.write_str("unsupported"),
            Self::Buffer => f.write_str("buffer"),
            Self::Validation => f.write_str("validation"),
            Self::InternalInvariant => f.write_str("internal-invariant"),
            Self::Decode => f.write_str("decode"),
        }
    }
}

/// Structured backend failure details.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("backend failed ({kind}): {message}")]
pub struct BackendError {
    kind: BackendErrorKind,
    message: String,
}

impl BackendError {
    /// Construct a backend failure with an explicit class.
    pub fn new(kind: BackendErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// Construct a truncated backend failure.
    pub fn truncated(message: impl Into<String>) -> Self {
        Self::new(BackendErrorKind::Truncated, message)
    }

    /// Construct an unimplemented backend failure.
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self::new(BackendErrorKind::NotImplemented, message)
    }

    /// Construct an unsupported backend failure.
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self::new(BackendErrorKind::Unsupported, message)
    }

    /// Construct a backend buffer/layout failure.
    pub fn buffer(message: impl Into<String>) -> Self {
        Self::new(BackendErrorKind::Buffer, message)
    }

    /// Construct a backend decode-execution failure.
    pub fn decode(message: impl Into<String>) -> Self {
        Self::new(BackendErrorKind::Decode, message)
    }

    /// Return the machine-readable failure class.
    pub const fn kind(&self) -> BackendErrorKind {
        self.kind
    }

    /// Return the human-readable backend failure message.
    pub fn message(&self) -> &str {
        &self.message
    }
}

/// Error returned by JPEG 2000 inspect, decode, encode, and recode APIs.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum J2kError {
    /// Caller-owned buffers were too small or malformed.
    #[error(transparent)]
    Buffer(#[from] BufferError),

    /// Input was too short or truncated while parsing.
    #[error(transparent)]
    Input(#[from] InputError),

    /// Requested feature is planned but not implemented.
    #[error(transparent)]
    NotImplemented(#[from] NotImplemented),

    /// Requested input feature or option is unsupported.
    #[error(transparent)]
    Unsupported(#[from] Unsupported),

    /// Native backend, accelerator adapter, or backend-output validation failed.
    #[error(transparent)]
    Backend(#[from] BackendError),

    /// Heap-free native decoder failure with stable operation context.
    #[error("{context}: {source}")]
    NativeDecode {
        /// Decode operation that failed.
        context: &'static str,
        /// Structured native decoder failure.
        #[source]
        source: NativeBackendError,
    },

    /// Native decoder failure while validating generated encoder output.
    ///
    /// The structured source is retained for diagnostics, but this phase is
    /// deliberately not classified as truncated caller input or an
    /// unsupported caller request.
    #[error("{context}: {source}")]
    NativeValidation {
        /// Validation operation that failed.
        context: &'static str,
        /// Structured native decoder failure.
        #[source]
        source: NativeBackendError,
    },

    /// Typed native encoder failure with stable operation context.
    #[error("{context}: {source}")]
    NativeEncode {
        /// Encode operation that failed.
        context: &'static str,
        /// Structured native encoder failure.
        #[source]
        source: NativeBackendError,
    },

    /// Native resident-encode failure not represented by the shared encoder taxonomy.
    ///
    /// Current native variants map to the narrower facade categories above.
    /// This source-preserving fallback keeps future variants of the
    /// non-exhaustive resident boundary from being reduced to display text.
    #[error("{context}: {source}")]
    NativeResidentEncode {
        /// Resident encode operation that failed.
        context: &'static str,
        /// Structured resident-boundary failure.
        #[source]
        source: NativeBackendError,
    },

    /// Heap-free codestream-header inspection failure.
    #[error("{context}: {source}")]
    CodestreamHeader {
        /// Header operation that failed.
        context: &'static str,
        /// Structured header parser failure.
        #[source]
        source: NativeBackendError,
    },

    /// A native component plane was shorter than its declared image geometry.
    #[error(
        "backend component plane {component} has {samples} samples, expected at least {expected}"
    )]
    BackendComponentPlaneTooShort {
        /// Zero-based component index.
        component: usize,
        /// Samples actually returned by the backend.
        samples: usize,
        /// Minimum samples required by the output geometry.
        expected: usize,
    },

    /// The primary JP2 restricted ICC profile is malformed.
    #[error("invalid JP2 restricted ICC profile")]
    InvalidIccProfile,

    /// A facade/cache invariant failed with a static diagnostic.
    #[error("internal JPEG 2000 invariant failed: {what}")]
    InternalInvariant {
        /// Stable description of the violated invariant.
        what: &'static str,
    },

    /// Caller-provided encode samples were malformed.
    #[error("invalid JPEG 2000 samples: {what}")]
    InvalidSamples {
        /// Description of the invalid sample condition.
        what: String,
    },

    /// Lossy rate-control search could not satisfy the requested target.
    #[error("JPEG 2000 lossy rate target unreachable: {target}, best {best}")]
    RateTargetUnreachable {
        /// Requested rate target.
        target: String,
        /// Best achievable result observed by the search.
        best: String,
    },

    /// Requested region lies outside image bounds.
    #[error("region ({x},{y} {w}x{h}) is outside image bounds {image_w}x{image_h}")]
    InvalidRegion {
        /// Region left coordinate.
        x: u32,
        /// Region top coordinate.
        y: u32,
        /// Region width.
        w: u32,
        /// Region height.
        h: u32,
        /// Image width.
        image_w: u32,
        /// Image height.
        image_h: u32,
    },

    /// JP2 box structure was invalid.
    #[error("invalid JP2 box at offset {offset}: {what}")]
    InvalidBox {
        /// Byte offset of the invalid box.
        offset: usize,
        /// Description of the invalid box condition.
        what: &'static str,
    },

    /// Required JP2 box was absent.
    #[error("missing required JP2 box {box_type}")]
    MissingRequiredBox {
        /// Missing box type.
        box_type: &'static str,
    },

    /// Codestream marker was invalid.
    #[error("invalid codestream marker FF{marker:02X} at offset {offset}")]
    InvalidMarker {
        /// Byte offset of the invalid marker.
        offset: usize,
        /// Marker byte following the `0xFF` prefix.
        marker: u8,
    },

    /// Required codestream marker was absent.
    #[error("missing required codestream marker {marker}")]
    MissingRequiredMarker {
        /// Missing marker name.
        marker: &'static str,
    },

    /// SIZ segment was invalid.
    #[error("invalid SIZ segment: {what}")]
    InvalidSiz {
        /// Description of the invalid SIZ condition.
        what: &'static str,
    },

    /// COD segment was invalid.
    #[error("invalid COD segment: {what}")]
    InvalidCod {
        /// Description of the invalid COD condition.
        what: &'static str,
    },

    /// Image dimensions overflowed a size computation.
    #[error("dimension overflow: {width}x{height}")]
    DimensionOverflow {
        /// Image width.
        width: u32,
        /// Image height.
        height: u32,
    },

    /// Native decode would exceed a resource limit: its live working memory
    /// would pass the decode cap, or the image is too large to size.
    ///
    /// Unlike invalid or unsupported input, the same codestream may decode
    /// through a smaller request, such as a region or a reduced resolution.
    #[error("decode resource limit exceeded: {}", ResourceLimitDisplay(.requested, .cap, .source))]
    ResourceLimit {
        /// Requested live bytes at the rejected boundary, when known.
        requested: Option<usize>,
        /// The cap the request exceeded, when known.
        cap: Option<usize>,
        /// Structured native decoder failure.
        #[source]
        source: NativeBackendError,
    },
    /// The operation's cooperative cancellation token was cancelled.
    #[error("decode operation was cancelled")]
    Cancelled,

    /// A partial codestream (see [`crate::codec::DecodeSettings::with_partial_codestream`])
    /// does not yet hold every packet this decode needs. More of the
    /// codestream, or a deeper reduction, can succeed;
    /// [`crate::codec::J2kDecoder::codestream_completeness`] says which.
    #[error("partial codestream does not yet hold the packets this decode needs")]
    IncompleteCodestream,
}

// Operation limits can be projected without a trustworthy requested byte count.
// Keep the raw engine reservation in the typed source, not the caller's message.
struct ResourceLimitDisplay<'a>(&'a Option<usize>, &'a Option<usize>, &'a NativeBackendError);

impl core::fmt::Display for ResourceLimitDisplay<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match (*self.0, *self.1) {
            (None, Some(cap)) if cap < crate::native::DEFAULT_MAX_DECODE_BYTES => {
                write!(f, "working memory limit {cap} bytes")
            }
            _ => core::fmt::Display::fmt(self.2, f),
        }
    }
}

impl J2kError {
    /// Construct an internal facade/cache invariant failure.
    pub(crate) const fn internal_backend(what: &'static str) -> Self {
        Self::InternalInvariant { what }
    }

    /// Whether a decode that holds less memory could succeed.
    pub(crate) fn is_capacity_error(&self) -> bool {
        matches!(self, Self::ResourceLimit { source, .. } if source.is_capacity_error())
    }

    /// Translate a native decoder failure into the facade error taxonomy.
    ///
    /// This hidden SPI exists for sibling accelerator adapters. Applications
    /// should receive [`J2kError`] through the public codec APIs instead.
    #[cold]
    #[inline(never)]
    pub(crate) fn from_native_decode_error(error: NativeDecodeError) -> Self {
        Self::from_native_decode_error_with_context(error, "native JPEG 2000 backend failed")
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn from_native_decode_error_with_context(
        error: NativeDecodeError,
        context: &'static str,
    ) -> Self {
        match error.classify() {
            NativeDecodeErrorClass::Cancelled => Self::Cancelled,
            NativeDecodeErrorClass::IncompleteCodestream => Self::IncompleteCodestream,
            NativeDecodeErrorClass::InputTooShort { need, have } => {
                Self::Input(InputError::TooShort { need, have })
            }
            NativeDecodeErrorClass::InputTruncatedAt { offset, segment } => {
                Self::Input(InputError::TruncatedAt { offset, segment })
            }
            NativeDecodeErrorClass::Unsupported { what } => Self::Unsupported(Unsupported { what }),
            NativeDecodeErrorClass::ResourceLimit { requested, cap } => Self::ResourceLimit {
                requested,
                cap,
                source: NativeBackendError::decode(error),
            },
            _ => Self::NativeDecode {
                context,
                source: NativeBackendError::decode(error),
            },
        }
    }
}

#[doc(hidden)]
impl CodecError for J2kError {
    fn is_truncated(&self) -> bool {
        matches!(
            self,
            Self::Input(InputError::TooShort { .. } | InputError::TruncatedAt { .. })
                | Self::IncompleteCodestream
        ) || matches!(
            self,
            Self::Backend(error) if error.kind() == BackendErrorKind::Truncated
        ) || matches!(
            self,
            Self::NativeDecode { source, .. } if source.is_decode_truncated()
        ) || matches!(
            self,
            Self::CodestreamHeader { source, .. } if source.is_codestream_header_truncated()
        )
    }

    fn is_not_implemented(&self) -> bool {
        matches!(self, Self::NotImplemented(_))
            || matches!(
                self,
                Self::Backend(error) if error.kind() == BackendErrorKind::NotImplemented
            )
    }

    fn is_unsupported(&self) -> bool {
        matches!(self, Self::Unsupported(_))
            || matches!(
                self,
                Self::Backend(error) if error.kind() == BackendErrorKind::Unsupported
            )
            || matches!(
                self,
                Self::NativeDecode { source, .. }
                    | Self::NativeEncode { source, .. }
                    | Self::CodestreamHeader { source, .. }
                    if source.is_unsupported()
            )
    }

    fn is_buffer_error(&self) -> bool {
        matches!(self, Self::Buffer(_))
            || matches!(
                self,
                Self::Backend(error) if error.kind() == BackendErrorKind::Buffer
            )
    }
}

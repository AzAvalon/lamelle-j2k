//! What can go wrong.

use core::fmt;

use crate::base::CodecError;
use crate::codec::J2kError;

/// Why a decode failed. Every input, however malformed, gives one of these, never a panic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Error {
    /// Not JPEG 2000: neither a codestream (`FF4F`) nor a JP2 file.
    InvalidSignature,
    /// The data ends before what its headers announce.
    TruncatedData,
    /// The headers or the coded data break the syntax of the standard.
    CorruptData,
    /// A valid stream this decoder does not decode (a number of components, a profile).
    Unsupported,
    /// The request asks for what the image cannot give (a region outside it, a reduction deeper
    /// than its levels).
    InvalidRequest,
    /// The output buffer or its stride is too small.
    InvalidBufferSize,
    /// The image, or the working memory it needs, is larger than [`crate::Limits`] allow, or its
    /// headers declare far more tiles, precincts, code-blocks or progression changes than its data
    /// and its size explain.
    LimitExceeded,
    /// An allocation failed.
    OutOfMemory,
    /// A bug: an invariant of the decoder does not hold.
    Internal,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidSignature => "not a JPEG 2000 file",
            Self::TruncatedData => "data ends early",
            Self::CorruptData => "corrupt data",
            Self::Unsupported => "unsupported kind of JPEG 2000",
            Self::InvalidRequest => "invalid decode request",
            Self::InvalidBufferSize => "invalid buffer size",
            Self::LimitExceeded => "image larger than the limits",
            Self::OutOfMemory => "out of memory",
            Self::Internal => "internal error",
        })
    }
}

impl std::error::Error for Error {}

/// The result of the functions of this crate.
pub type Result<T> = core::result::Result<T, Error>;

impl From<J2kError> for Error {
    fn from(error: J2kError) -> Self {
        match error {
            J2kError::ResourceLimit { .. } | J2kError::DimensionOverflow { .. } => {
                Self::LimitExceeded
            }
            J2kError::InvalidRegion { .. } => Self::InvalidRequest,
            J2kError::Cancelled | J2kError::InternalInvariant { .. } => Self::Internal,
            error if error.is_truncated() => Self::TruncatedData,
            error if error.is_unsupported() || error.is_not_implemented() => Self::Unsupported,
            error if error.is_buffer_error() => Self::InvalidBufferSize,
            _ => Self::CorruptData,
        }
    }
}

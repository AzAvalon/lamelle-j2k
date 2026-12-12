//! What the decoder shares: pixel formats, rectangles, image information.

/// Backend selection and capability discovery.
mod backend;
mod buffer;
/// Reusable codec context wrappers.
mod context;
/// Common error classifications and helper error types.
mod error;
mod host_allocation;
mod host_memory;
mod passthrough;
/// Pixel layout and format descriptors.
mod pixel;
mod row_sink;
/// Integer sample type descriptors.
mod sample;
/// Decode downscale options.
mod scale;
mod scratch;
/// Facade traits implemented by codec crates.
mod traits;
/// Shared metadata and geometry types.
mod types;

pub(crate) use buffer::{
    DEFAULT_MAX_HOST_ALLOCATION_BYTES, checked_surface_len, ensure_allocation_within_cap,
    strided_output_len_capped, validate_strided_output_buffer,
};
pub(crate) use context::CacheStats;
pub(crate) use error::{BufferError, CodecError, InputError, NotImplemented, Unsupported};
#[doc(hidden)]
pub(crate) use host_allocation::try_host_vec_with_capacity;
pub(crate) use passthrough::{CompressedPayloadKind, CompressedTransferSyntax};
pub(crate) use pixel::PixelFormat;
pub(crate) use scale::Downscale;
pub(crate) use types::{Colorspace, DecodeOutcome, Info, Rect, TileLayout};

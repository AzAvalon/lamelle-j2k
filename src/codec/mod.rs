// SPDX-License-Identifier: MIT OR Apache-2.0

//! The layer between the decoder and the engine: parsing of the JP2 boxes and the codestream
//! headers, the choice of a route (whole image, tiles, stripes, regions), the conversion of the
//! components to interleaved samples.

mod backend;
mod decode;
mod metadata;
mod parallelism;

mod context;

mod error;
pub(crate) use error::{J2kError, NativeBackendError};

mod scratch;

/// Adapter-facing encode-stage contracts shared with GPU crates.
mod adapter;

mod view;
pub(crate) use view::reuse::Request;
pub(crate) use view::{J2kDecodeControl, J2kDecoder};

pub(crate) use decode::DecodeSettings;

pub(crate) use metadata::{
    J2kChannelAssociation, J2kChannelDefinition, J2kChannelType, J2kColorSpec, J2kComponentInfo,
    J2kComponentMapping, J2kComponentMappingType, J2kFileMetadata, J2kPaletteColumn,
    J2kPaletteMetadata, J2kReferenceGrid, J2kSupportInfo,
};

pub(crate) use crate::base::{PixelFormat, Rect};

pub(crate) mod parse;

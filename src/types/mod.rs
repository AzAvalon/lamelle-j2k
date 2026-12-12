//! Value types the engine and the layer above share.

#![forbid(unsafe_code)]

mod decode_payload;

mod decode_plan;
pub(crate) use decode_plan::{DEFAULT_MAX_DECODE_BYTES, J2kRect, J2kWaveletTransform};

#[doc(hidden)]
mod limits;
#[doc(hidden)]
pub(crate) use limits::{
    MAX_F32_PLANE_SAMPLE_BIT_DEPTH, MAX_JPEG2000_PART1_COMPONENTS,
    MAX_JPEG2000_PART1_SAMPLE_BIT_DEPTH, reversible_coding_needs_integers,
};
mod move_only;

mod tier1;
pub(crate) use tier1::{J2kCodeBlockSegment, J2kCodeBlockStyle, J2kSubBandType};

mod wavelet;

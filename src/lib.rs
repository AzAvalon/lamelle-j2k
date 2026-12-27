#![doc = include_str!("../README.md")]
// All `unsafe` will be in the `simd` module; without the feature, there is none.
#![cfg_attr(not(feature = "simd"), forbid(unsafe_code))]
#![cfg_attr(feature = "simd", deny(unsafe_code))]
#![warn(dead_code, unused_imports)]

extern crate alloc;

mod base;
mod boxes;
mod codec;
mod color;
mod decoder;
mod error;
#[cfg(feature = "fuzzing")]
pub mod fuzzing;
mod header;
mod icc;
mod limits;
mod math;
mod native;
mod region;
#[cfg(feature = "simd")]
#[allow(unsafe_code)]
mod simd;
mod types;

pub use color::ColorConversion;
pub use decoder::{Decoded, Decoder};
pub use error::{Error, Result};
pub use header::{Header, read_header};
pub use icc::icc_profile;
pub use limits::Limits;
pub use region::Region;

/// The instruction set of the kernels in this process: `scalar`, `avx2`, `avx512`, `neon`
/// or `simd128`. For the benchmarks: not part of
/// the API.
#[doc(hidden)]
#[must_use]
pub fn simd_level() -> &'static str {
    #[cfg(feature = "simd")]
    return simd::Isa::current().name();
    #[cfg(not(feature = "simd"))]
    "scalar"
}

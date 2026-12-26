//! The eight-lane `f32` vectors of each instruction set, and the sixteen-lane AVX-512 kernels
//! (feature `avx512`).

// In the backends, one `unsafe` block is one vector operation: the precondition of every call in
// it is the same, that the processor has the instruction set, which the module's `cfg` (or the
// `Avx2` value) guarantees. Loads and stores, which also need their bounds, are blocks of their own.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[allow(clippy::multiple_unsafe_ops_per_block)]
mod avx2;
#[cfg(all(feature = "avx512", any(target_arch = "x86", target_arch = "x86_64")))]
#[allow(clippy::multiple_unsafe_ops_per_block)]
mod avx512;
#[cfg(target_arch = "aarch64")]
#[allow(clippy::multiple_unsafe_ops_per_block)]
mod neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[allow(clippy::multiple_unsafe_ops_per_block)]
mod wasm;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) use avx2::Avx2;
#[cfg(target_arch = "aarch64")]
pub(crate) use neon::Neon;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) use wasm::Simd128;

//! Vector kernels: the only code of the crate with `unsafe` (feature `simd`). Each backend runs
//! the eight-lane operations of `crate::native::math::Simd` (the wavelet lifting, the inverse
//! colour transforms, the 8-bit pack) on `core::arch` vectors and gives the scalar code's values,
//! which stays the reference and the fallback: AVX2 with FMA on x86 (chosen at run time),
//! NEON on aarch64, `simd128` on wasm32.
//! The feature `avx512` adds, on an x86 processor with AVX-512 (checked at run time too), sixteen
//! lanes for the hottest kernels and, on x86-64, `tier1`, which decodes the classic code-blocks
//! of a tile sixteen at a time.
// On a target without vector kernels the dispatch always picks the scalar code.
#![cfg_attr(
    not(any(
        target_arch = "x86",
        target_arch = "x86_64",
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128"),
    )),
    allow(dead_code, unused_imports)
)]

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
pub(crate) mod frame;
mod isa;
#[cfg(all(feature = "avx512", target_arch = "x86_64"))]
pub(crate) mod tier1;
mod vector;

pub(crate) use isa::Isa;
#[cfg(feature = "fuzzing")]
pub(crate) use isa::available as available_isas;
#[cfg(any(
    feature = "fuzzing",
    all(test, feature = "avx512", target_arch = "x86_64")
))]
pub(crate) use isa::with as with_isa;

#[cfg(test)]
mod tests;

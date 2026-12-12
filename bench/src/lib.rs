//! The JPEG 2000 decoders under test, behind one interface (`j2k` module).

/// A failed step of the benchmark.
pub type Error = Box<dyn std::error::Error>;

pub mod j2k;
#[cfg(not(target_family = "wasm"))]
pub mod ycbcr;

//! Classic Tier-1 with sixteen code-blocks decoded in lockstep, one a 32-bit AVX-512 lane.

mod block;
mod lanes;

pub(crate) use block::{Band, Batch};
pub(crate) use lanes::{Engine, available};

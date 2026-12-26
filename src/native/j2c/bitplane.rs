//! Classic JPEG 2000 Tier-1 bitplane decoding.

mod arithmetic;
mod bypass;
mod context;
mod facade;
mod flag_passes;
pub(super) mod flags;
mod observer;
mod reconstruction;
mod scan;
mod schedule;
mod state;

pub(crate) use facade::{decode, decode_code_block_segments_validated};
pub(crate) use reconstruction::MidpointReconstructor;
pub(crate) use state::{
    BITPLANE_BIT_SIZE, BitPlaneDecodeBuffers, BitPlaneDecodeContext, Coefficient,
    classic_decode_workspace_bytes,
};

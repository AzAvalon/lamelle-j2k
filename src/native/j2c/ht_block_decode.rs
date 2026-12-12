//! Scalar HTJ2K block decoding.

mod benchmark;
mod cleanup;
mod direct;
mod facade;
mod magnitude;
mod pipeline;
mod quad_pairs;
mod readers;
mod refinement;
mod segments;
mod significance;
mod state;
mod stats;
mod validation;

pub(crate) use direct::{decode_to_f32, load_segments, takes_direct_decode};
pub(crate) use facade::decode_with_stats;
pub(crate) use pipeline::{PHASE_LIMIT_MAGREF, ht_decode_workspace_bytes};
pub(crate) use segments::{
    CombinedCodeBlockData, HtCodeBlockSegments, collect_code_block_data,
    collect_code_block_data_into, selected_code_block_segment_lengths,
};
pub(crate) use state::{
    HtBlockDecodeContext, HtBlockDecodeScratch, coefficient_to_i32, store_coefficient_row,
};
pub(crate) use stats::HtBlockDecodeStats;
pub(crate) use validation::decode_segments_validated_with_scratch_for_phase;

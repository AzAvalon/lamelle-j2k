// SPDX-License-Identifier: MIT OR Apache-2.0

//! HTJ2K Tier-1 coding values.

use alloc::vec::Vec;

#[allow(dead_code)]
/// Encoded HTJ2K cleanup/refinement code-block payload.
#[derive(Debug)]
pub struct EncodedHtJ2kCodeBlock {
    /// Combined cleanup/refinement bytes for this code block.
    pub data: Vec<u8>,
    /// Cleanup segment length in bytes.
    pub cleanup_length: u32,
    /// Refinement segment length in bytes.
    pub refinement_length: u32,
    /// Number of coding passes present for this code block.
    pub num_coding_passes: u8,
    /// Number of zero most-significant bitplanes before first inclusion.
    pub num_zero_bitplanes: u8,
}

#[allow(dead_code)]
/// Encoded payload and exact pass boundaries for one expert HT set candidate.
#[doc(hidden)]
#[derive(Debug)]
pub struct EncodedHtJ2kCodeBlockSet {
    /// Combined cleanup, `SigProp`, and `MagRef` bytes.
    pub data: Vec<u8>,
    /// Cleanup segment length in bytes.
    pub cleanup_length: u32,
    /// `SigProp` prefix length within the refinement segment.
    pub sigprop_length: u32,
    /// `MagRef` suffix length within the refinement segment.
    pub magref_length: u32,
    /// Number of passes present from this set.
    pub num_coding_passes: u8,
    /// Missing most-significant planes for this cleanup pass.
    pub num_zero_bitplanes: u8,
}

crate::types::move_only::assert_move_only!(EncodedHtJ2kCodeBlock);
crate::types::move_only::assert_move_only!(EncodedHtJ2kCodeBlockSet);

// SPDX-License-Identifier: MIT OR Apache-2.0

//! Bounded parsing of PLM/PLT packet-length metadata.

use alloc::vec::Vec;
use core::mem::size_of;

use super::super::PacketLengthMarker;
use crate::native::error::{MarkerError, Result, ValidationError};
use crate::native::reader::BitReader;
use crate::native::try_reserve_decode_elements;

pub(crate) fn plm_marker(
    reader: &mut BitReader<'_>,
    max_owned_bytes: usize,
) -> Result<PacketLengthMarker> {
    let segment_len = reader
        .read_u16()
        .and_then(|length| length.checked_sub(2))
        .ok_or(MarkerError::ParseFailure("PLM"))? as usize;
    let segment = reader
        .read_bytes(segment_len)
        .ok_or(MarkerError::ParseFailure("PLM"))?;
    let sequence_idx = segment
        .first()
        .copied()
        .ok_or(MarkerError::ParseFailure("PLM"))?;
    let payload = &segment[1..];

    let mut packet_count = 0_usize;
    visit_plm_chunks(payload, |chunk| {
        packet_count = packet_count
            .checked_add(count_packet_lengths(chunk, "PLM")?)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(())
    })?;
    validate_output_bytes(packet_count, max_owned_bytes)?;

    let mut packet_lengths = Vec::new();
    try_reserve_decode_elements(&mut packet_lengths, packet_count)?;
    visit_plm_chunks(payload, |chunk| {
        visit_packet_lengths(chunk, "PLM", |length| packet_lengths.push(length))?;
        Ok(())
    })?;

    Ok(PacketLengthMarker {
        sequence_idx,
        packet_lengths,
    })
}

pub(crate) fn plt_marker(
    reader: &mut BitReader<'_>,
    max_owned_bytes: usize,
) -> Result<PacketLengthMarker> {
    let segment_len = reader
        .read_u16()
        .and_then(|length| length.checked_sub(2))
        .ok_or(MarkerError::ParseFailure("PLT"))? as usize;
    let segment = reader
        .read_bytes(segment_len)
        .ok_or(MarkerError::ParseFailure("PLT"))?;
    let (&sequence_idx, payload) = segment
        .split_first()
        .ok_or(MarkerError::ParseFailure("PLT"))?;
    let packet_lengths = decode_packet_lengths_with_limit(payload, max_owned_bytes, "PLT")?;

    Ok(PacketLengthMarker {
        sequence_idx,
        packet_lengths,
    })
}

fn decode_packet_lengths_with_limit(
    data: &[u8],
    max_owned_bytes: usize,
    marker: &'static str,
) -> Result<Vec<u32>> {
    let packet_count = count_packet_lengths(data, marker)?;
    validate_output_bytes(packet_count, max_owned_bytes)?;

    let mut packet_lengths = Vec::new();
    try_reserve_decode_elements(&mut packet_lengths, packet_count)?;
    visit_packet_lengths(data, marker, |length| packet_lengths.push(length))?;
    Ok(packet_lengths)
}

fn validate_output_bytes(packet_count: usize, max_owned_bytes: usize) -> Result<()> {
    let output_bytes = packet_count
        .checked_mul(size_of::<u32>())
        .ok_or(ValidationError::ImageTooLarge)?;
    if output_bytes > max_owned_bytes {
        return Err(ValidationError::ImageTooLarge.into());
    }
    Ok(())
}

/// Pass `visit` the lengths of each tile-part: one byte (Nplm) counts their bytes (A.7.2).
///
/// Up to 0.15.0, j2k wrote one count of four bytes for the lengths of all tile-parts instead. Up to
/// 255 bytes, its three zero bytes read as tile-parts without lengths and the result is the same.
/// Above that, a segment whose first four bytes count exactly the others is taken for j2k's.
fn visit_plm_chunks(payload: &[u8], mut visit: impl FnMut(&[u8]) -> Result<()>) -> Result<()> {
    if let Some((count, run)) = payload.split_first_chunk::<4>()
        && run.len() > usize::from(u8::MAX)
        && u32::from_be_bytes(*count) as usize == run.len()
    {
        return visit(run);
    }
    let mut reader = BitReader::new(payload);
    while !reader.at_end() {
        let length = usize::from(reader.read_byte().ok_or(MarkerError::ParseFailure("PLM"))?);
        visit(
            reader
                .read_bytes(length)
                .ok_or(MarkerError::ParseFailure("PLM"))?,
        )?;
    }
    Ok(())
}

/// The lengths in `data`, as [`visit_packet_lengths`] counts them: each ends
/// at a byte with a clear high bit, and the last byte must end one.
/// [`visit_packet_lengths`] refuses the lengths that are too large.
fn count_packet_lengths(data: &[u8], marker: &'static str) -> Result<usize> {
    if data.last().is_some_and(|byte| byte & 0x80 != 0) {
        return Err(MarkerError::ParseFailure(marker).into());
    }
    Ok(data.iter().filter(|&&byte| byte & 0x80 == 0).count())
}

fn visit_packet_lengths(
    data: &[u8],
    marker: &'static str,
    mut visit: impl FnMut(u32),
) -> Result<usize> {
    let mut packet_count = 0_usize;
    let mut value = 0_u32;
    let mut in_progress = false;

    for byte in data {
        // No packet is longer than a tile-part, whose length has 32 bits.
        if value > u32::MAX >> 7 {
            return Err(MarkerError::ParseFailure(marker).into());
        }
        value = value << 7 | u32::from(byte & 0x7F);
        in_progress = true;

        if byte & 0x80 == 0 {
            visit(value);
            packet_count = packet_count
                .checked_add(1)
                .ok_or(ValidationError::ImageTooLarge)?;
            value = 0;
            in_progress = false;
        }
    }

    if in_progress {
        return Err(MarkerError::ParseFailure(marker).into());
    }
    Ok(packet_count)
}

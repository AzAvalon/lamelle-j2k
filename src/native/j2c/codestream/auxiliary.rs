// SPDX-License-Identifier: MIT OR Apache-2.0

use super::progression::read_component_index;
use super::{PpmMarkerData, RgnMarkerData, component_index_bytes};
use crate::native::error::{MarkerError, Result};
use crate::native::reader::BitReader;

mod packet_lengths;

pub(super) use packet_lengths::plm_marker;
pub(crate) use packet_lengths::plt_marker;

/// COM Marker (A.9.2).
pub(super) fn com_marker(reader: &mut BitReader<'_>) -> Option<()> {
    skip_marker_segment(reader)
}

/// TLM marker (A.7.1).
pub(super) fn tlm_marker(reader: &mut BitReader<'_>) -> Option<()> {
    skip_marker_segment(reader)
}

/// PPM marker (A.7.4).
pub(super) fn ppm_marker<'a>(reader: &mut BitReader<'a>) -> Result<PpmMarkerData<'a>> {
    let segment_len = reader
        .read_u16()
        .and_then(|length| length.checked_sub(2))
        .ok_or(MarkerError::ParseFailure("PPM"))? as usize;
    let ppm_data = reader
        .read_bytes(segment_len)
        .ok_or(MarkerError::ParseFailure("PPM"))?;
    let sequence_idx = ppm_data
        .first()
        .copied()
        .ok_or(MarkerError::ParseFailure("PPM"))?;

    Ok(PpmMarkerData {
        sequence_idx,
        data: &ppm_data[1..],
    })
}

/// RGN marker (A.6.3).
pub(crate) fn rgn_marker(reader: &mut BitReader<'_>, csiz: u16) -> Option<RgnMarkerData> {
    let length = reader.read_u16()?;
    if length != 4 + component_index_bytes(csiz) {
        return None;
    }

    let component_index = read_component_index(reader, csiz)?;
    if component_index >= csiz {
        return None;
    }

    let style = reader.read_byte()?;
    let shift = reader.read_byte()?;

    Some(RgnMarkerData {
        component_index,
        style,
        shift,
    })
}

/// CRG marker (A.6.2).
pub(crate) fn crg_marker(reader: &mut BitReader<'_>, csiz: u16) -> Option<()> {
    let length = reader.read_u16()?;
    let payload_length = usize::from(csiz).checked_mul(4)?;
    if usize::from(length) != payload_length.checked_add(2)? {
        return None;
    }
    reader.skip_bytes(payload_length)
}

pub(crate) fn skip_marker_segment(reader: &mut BitReader<'_>) -> Option<()> {
    marker_segment_payload(reader).map(|_| ())
}

pub(crate) fn marker_segment_payload<'a>(reader: &mut BitReader<'a>) -> Option<&'a [u8]> {
    let length = reader.read_u16()?.checked_sub(2)?;
    reader.read_bytes(length as usize)
}

/// What `parse` reads from the marker segment at `reader`, whose fields must fill the length it
/// gives: they neither run into the segment that follows nor leave bytes.
pub(crate) fn parse_marker_segment<'a, T>(
    reader: &mut BitReader<'a>,
    marker: &'static str,
    parse: impl FnOnce(&mut BitReader<'a>) -> Result<T>,
) -> Result<T> {
    let payload = marker_segment_payload(reader).ok_or(MarkerError::ParseFailure(marker))?;
    let mut fields = BitReader::new(payload);
    let parsed = parse(&mut fields)?;
    if !fields.at_end() {
        return Err(MarkerError::ParseFailure(marker).into());
    }
    Ok(parsed)
}

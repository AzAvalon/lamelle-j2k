// SPDX-License-Identifier: MIT OR Apache-2.0

//! Telling a cut-off partial codestream from a malformed one.

use super::codestream::markers;

/// Whether a partial codestream holds a header in full: walking its marker
/// segments from `start` reaches `terminator` before the data ends.
///
/// A header that is present but malformed (a byte that is not a marker, a
/// segment length below two, an EOC) counts as present, so the parser
/// reports it as the error it is rather than as missing data.
pub(crate) fn header_is_present(data: &[u8], start: usize, terminator: u8) -> bool {
    let mut pos = start;
    loop {
        let Some(&[prefix, marker]) = data.get(pos..pos.saturating_add(2)) else {
            return false;
        };
        if prefix != 0xff || marker == terminator || marker == markers::EOC {
            return true;
        }
        if (0x30..=0x3f).contains(&marker) {
            // Reserved marker codes without marker segment parameters.
            pos += 2;
            continue;
        }
        let Some(&[high, low]) = data.get(pos + 2..pos.saturating_add(4)) else {
            return false;
        };
        let length = usize::from(u16::from_be_bytes([high, low]));
        if length < 2 {
            return true;
        }
        pos = pos.saturating_add(2 + length);
        if pos > data.len() {
            return false;
        }
    }
}

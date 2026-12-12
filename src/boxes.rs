//! The boxes of a JP2 file: a length, a four-letter type, then the contents.

use crate::error::{Error, Result};

/// The box signature that opens a JP2 file, length and contents included.
pub(crate) const JP2_SIGNATURE: [u8; 12] =
    [0, 0, 0, 12, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A];

/// One box: its type and its contents, borrowed from the file.
pub(crate) struct JpxBox<'a> {
    pub(crate) kind: [u8; 4],
    pub(crate) contents: &'a [u8],
}

/// The boxes that follow one another in `data`, one at a time as they are asked for. A box that
/// ends past `data`, or whose length cannot hold its own header, is an error, and the walk
/// stops there.
pub(crate) struct Boxes<'a> {
    rest: &'a [u8],
}

impl<'a> Boxes<'a> {
    pub(crate) const fn new(data: &'a [u8]) -> Self {
        Self { rest: data }
    }
}

impl<'a> Iterator for Boxes<'a> {
    type Item = Result<JpxBox<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.rest.is_empty() {
            return None;
        }
        let result = read_box(self.rest);
        self.rest = match &result {
            Ok((_, after)) => after,
            Err(_) => &[],
        };
        Some(result.map(|(found, _)| found))
    }
}

/// The box at the start of `data`, and what follows it.
fn read_box(data: &[u8]) -> Result<(JpxBox<'_>, &[u8])> {
    let header = data.get(..8).ok_or(Error::TruncatedData)?;
    let length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let kind = [header[4], header[5], header[6], header[7]];
    let (header_len, total) = match length {
        // the box runs to the end of the file
        0 => (8, data.len()),
        // the real length follows the type, on 8 bytes
        1 => {
            let long = data.get(8..16).ok_or(Error::TruncatedData)?;
            let total = u64::from_be_bytes([
                long[0], long[1], long[2], long[3], long[4], long[5], long[6], long[7],
            ]);
            (
                16,
                usize::try_from(total).map_err(|_| Error::TruncatedData)?,
            )
        }
        2..=7 => return Err(Error::CorruptData),
        _ => (
            8,
            usize::try_from(length).map_err(|_| Error::TruncatedData)?,
        ),
    };
    if total < header_len {
        return Err(Error::CorruptData);
    }
    let whole = data.get(..total).ok_or(Error::TruncatedData)?;
    Ok((
        JpxBox {
            kind,
            contents: &whole[header_len..],
        },
        &data[total..],
    ))
}

//! The ICC profile of a JP2 file, looked up only when asked for.

use crate::boxes::{Boxes, JP2_SIGNATURE};
use crate::error::{Error, Result};

/// The ICC profile of a JP2 file: the bytes of its first colour box that holds one (method 2,
/// restricted, or 3, any ICC profile), borrowed from `data`. Nothing is copied and the profile is
/// never applied: the pixels of a decode are the samples of the image.
///
/// This walks the boxes of `data` when called, up to the header box and no further; opening or
/// decoding an image never does. It gives `None` for a bare codestream and for a file whose
/// colour boxes name an enumerated colour space or hold no profile. A box whose length does not
/// fit the data, or the box that holds it, is an error.
///
/// # Errors
/// [`Error::InvalidSignature`] when `data` is neither a JP2 file nor a codestream,
/// [`Error::TruncatedData`] or [`Error::CorruptData`] for a box whose length is wrong.
pub fn icc_profile(data: &[u8]) -> Result<Option<&[u8]>> {
    if data.starts_with(&[0xFF, 0x4F]) {
        return Ok(None);
    }
    let Some(boxes) = data.strip_prefix(&JP2_SIGNATURE) else {
        return Err(Error::InvalidSignature);
    };
    for found in Boxes::new(boxes) {
        let found = found?;
        match &found.kind {
            // the header box: the colour boxes are in it
            b"jp2h" => return profile_in_header(found.contents),
            // the codestream: the header box came before it, or there is none
            b"jp2c" => return Ok(None),
            _ => {}
        }
    }
    Ok(None)
}

/// The profile of the first colour box of `header` that holds one.
fn profile_in_header(header: &[u8]) -> Result<Option<&[u8]>> {
    for found in Boxes::new(header) {
        let found = found?;
        if &found.kind != b"colr" {
            continue;
        }
        // method, precedence, approximation, then the enumerated colour space or the profile
        let [method, _precedence, _approximation, profile @ ..] = found.contents else {
            return Err(Error::CorruptData);
        };
        if matches!(method, 2 | 3) && !profile.is_empty() {
            return Ok(Some(profile));
        }
    }
    Ok(None)
}

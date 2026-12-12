// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{error::BufferError, pixel::PixelFormat};

/// Default cap for host-side codec-owned allocations.
pub(crate) const DEFAULT_MAX_HOST_ALLOCATION_BYTES: usize = 512 * 1024 * 1024;

/// Returns `len` if it is at or below `cap`.
#[doc(hidden)]
pub(crate) fn ensure_allocation_within_cap(
    len: usize,
    cap: usize,
    what: &'static str,
) -> Result<usize, BufferError> {
    if len > cap {
        return Err(BufferError::AllocationTooLarge {
            requested: len,
            cap,
            what,
        });
    }
    Ok(len)
}

/// Returns the number of bytes required for a strided image output buffer.
///
/// The returned length covers the last written byte of the final row and does
/// not include trailing padding after that row.
#[doc(hidden)]
pub(crate) fn strided_output_len(
    dimensions: (u32, u32),
    stride: usize,
    fmt: PixelFormat,
) -> Result<usize, BufferError> {
    if dimensions.0 == 0 || dimensions.1 == 0 {
        return Ok(0);
    }

    let row_bytes = row_bytes(dimensions.0, fmt)?;
    stride
        .checked_mul(dimensions.1 as usize - 1)
        .and_then(|prefix| prefix.checked_add(row_bytes))
        .ok_or(BufferError::SizeOverflow {
            what: "strided output size",
        })
}

/// Returns the strided output byte length, rejecting requests over `cap`.
#[doc(hidden)]
pub(crate) fn strided_output_len_capped(
    dimensions: (u32, u32),
    stride: usize,
    fmt: PixelFormat,
    cap: usize,
    what: &'static str,
) -> Result<usize, BufferError> {
    let len = strided_output_len(dimensions, stride, fmt)?;
    ensure_allocation_within_cap(len, cap, what)
}

/// Returns the tight row stride and allocation length for a codec-owned surface.
#[doc(hidden)]
pub(crate) fn checked_surface_len(
    dimensions: (u32, u32),
    bytes_per_pixel: usize,
    cap: usize,
    what: &'static str,
) -> Result<(usize, usize), BufferError> {
    let stride =
        (dimensions.0 as usize)
            .checked_mul(bytes_per_pixel)
            .ok_or(BufferError::SizeOverflow {
                what: "surface row byte count",
            })?;
    let len = stride
        .checked_mul(dimensions.1 as usize)
        .ok_or(BufferError::SizeOverflow {
            what: "surface byte count",
        })?;
    ensure_allocation_within_cap(len, cap, what)?;
    Ok((stride, len))
}

/// Validates that `out_len` and `stride` can hold an image output.
#[doc(hidden)]
pub(crate) fn validate_strided_output_buffer(
    dimensions: (u32, u32),
    out_len: usize,
    stride: usize,
    fmt: PixelFormat,
) -> Result<(), BufferError> {
    if dimensions.0 == 0 || dimensions.1 == 0 {
        return Ok(());
    }

    let row_bytes = row_bytes(dimensions.0, fmt)?;
    if stride < row_bytes {
        return Err(BufferError::StrideTooSmall { row_bytes, stride });
    }
    let required = strided_output_len(dimensions, stride, fmt)?;
    if out_len < required {
        return Err(BufferError::OutputTooSmall {
            required,
            have: out_len,
        });
    }
    Ok(())
}

fn row_bytes(width: u32, fmt: PixelFormat) -> Result<usize, BufferError> {
    (width as usize)
        .checked_mul(fmt.bytes_per_pixel())
        .ok_or(BufferError::SizeOverflow {
            what: "row byte count",
        })
}

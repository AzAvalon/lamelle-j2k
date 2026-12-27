// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{DecodeOutcome, PixelFormat, Rect, Unsupported, validate_strided_output_buffer};
use crate::codec::J2kError;
use crate::codec::backend::Image;
use alloc::vec::Vec;
use core::fmt;

mod component_handoff;
mod output;
pub(crate) use output::resolve_u8_color_space;
mod route;
mod settings;
mod stripes;
use output::{
    U8RowSink, U16RowSink, can_decode_u8_directly, expand_rgb8_to_rgba8, region_rows_preferred_u16,
    rows_match_native_u16, write_u8_output, write_u16_output,
};
pub(crate) use route::{
    FullImageRoute, PlanesBudget, RouteRequest, full_image_route, full_image_route_beside,
};
pub(crate) use settings::DecodeSettings;

/// Non-fatal JPEG 2000 decode warning surfaced through decode outcomes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum J2kDecodeWarning {
    /// Parsing used one of [`DecodeSettings::lenient`]'s documented JP2/JPH
    /// metadata recoveries.
    LenientMetadataRecovery,
}

// A successful batch can produce at most one warning. Keep that owner
// allocation-free until warning construction is made explicitly fallible and
// the batch metadata planner is updated for non-zero warning storage.
const _: [(); 0] = [(); size_of::<J2kDecodeWarning>()];

impl fmt::Display for J2kDecodeWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LenientMetadataRecovery => f.write_str("lenient JP2/JPH metadata recovery used"),
        }
    }
}

pub(crate) type J2kDecodeOutcome = DecodeOutcome<J2kDecodeWarning>;

pub(crate) fn decode_warnings_for_recovery(
    used_lenient_metadata_recovery: bool,
) -> Vec<J2kDecodeWarning> {
    let mut warnings = Vec::new();
    if used_lenient_metadata_recovery {
        // `J2kDecodeWarning` is statically constrained to a ZST above, so this
        // push cannot enter the allocator.
        warnings.push(J2kDecodeWarning::LenientMetadataRecovery);
    }
    warnings
}

pub(crate) fn decode_warnings_for_image(image: &Image<'_>) -> Vec<J2kDecodeWarning> {
    decode_warnings_for_recovery(image.used_lenient_metadata_recovery())
}

/// Decode the full `image` into `out` on `route`, which
/// [`full_image_route`] chose for it.
pub(crate) fn decode_full_image_into_with_native_context<'a>(
    image: &Image<'a>,
    native_context: &mut crate::native::DecoderContext<'a>,
    out: &mut [u8],
    stride: usize,
    fmt: PixelFormat,
    route: &FullImageRoute,
) -> Result<(), J2kError> {
    match route {
        FullImageRoute::Planes => {
            decode_image_into_with_native_context(image, native_context, out, stride, fmt)
        }
        FullImageRoute::StreamedRegion => decode_image_region_rows_into_with_native_context(
            image,
            native_context,
            out,
            stride,
            fmt,
            Rect::full((image.width(), image.height())),
        ),
        FullImageRoute::StreamedTiles { tiles, workers } => {
            route::tiles::decode_tiles_into_with_control(
                image,
                tiles,
                *workers,
                (out, stride, fmt),
                native_context.operation_control(),
                native_context.ycbcr(),
            )
        }
    }
}

/// Decode the full `image` into `out` on `route`, which [`full_image_route`]
/// chose for `request`. A stream the budget refuses runs on the planes
/// instead, from a fresh context, when they fit the budget (see
/// `route::planes_fit`); the planes write every row, including rows the
/// stream wrote before it was refused.
pub(crate) fn decode_full_image_on_route<'a>(
    image: &Image<'a>,
    native_context: &mut crate::native::DecoderContext<'a>,
    out: &mut [u8],
    stride: usize,
    request: RouteRequest,
    route: &FullImageRoute,
) -> Result<(), J2kError> {
    let fmt = request.fmt;
    match decode_full_image_into_with_native_context(image, native_context, out, stride, fmt, route)
    {
        Err(error)
            if error.is_capacity_error()
                && route.streams()
                && route::planes_fit(image, request, native_context) =>
        {
            *native_context = native_context.fresh_for_operation();
            let planes = FullImageRoute::Planes;
            decode_full_image_into_with_native_context(
                image,
                native_context,
                out,
                stride,
                fmt,
                &planes,
            )
        }
        decoded => decoded,
    }
}

pub(crate) fn decode_image_into_with_native_context<'a>(
    image: &Image<'a>,
    native_context: &mut crate::native::DecoderContext<'a>,
    out: &mut [u8],
    stride: usize,
    fmt: PixelFormat,
) -> Result<(), J2kError> {
    let dims = (image.width(), image.height());
    match fmt {
        PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Gray8 => {
            if can_decode_u8_directly(image.color_space(), image.has_alpha(), dims, stride, fmt) {
                image
                    .decode_into(out, native_context)
                    .map_err(J2kError::from_native_decode_error)?;
                return Ok(());
            }
            if fmt == PixelFormat::Rgba8
                && stride == dims.0 as usize * 4
                && can_decode_u8_directly(
                    image.color_space(),
                    image.has_alpha(),
                    dims,
                    dims.0 as usize * 3,
                    PixelFormat::Rgb8,
                )
            {
                // The caller's validated tight RGBA buffer also fits RGB.
                // Keep the fused RGB route, then expand within that allocation.
                let pixels = dims.0 as usize * dims.1 as usize;
                image
                    .decode_into(&mut out[..pixels * 3], native_context)
                    .map_err(J2kError::from_native_decode_error)?;
                expand_rgb8_to_rgba8(&mut out[..pixels * 4]);
                return Ok(());
            }
            let decoded = image
                .decode_with_context(native_context)
                .map_err(J2kError::from_native_decode_error)?;
            write_u8_output(
                image.color_space(),
                image.has_alpha(),
                dims,
                &decoded.data,
                out,
                stride,
                fmt,
            )
        }
        PixelFormat::Rgb16 | PixelFormat::Rgba16 | PixelFormat::Gray16 => {
            let ycbcr = native_context.ycbcr();
            let raw = image
                .decode_native_with_context(native_context)
                .map_err(J2kError::from_native_decode_error)?;
            write_u16_output(
                image.color_space(),
                image.has_alpha(),
                &raw,
                out,
                stride,
                (fmt, ycbcr),
            )
        }
        _ => Err(Unsupported {
            what: "pixel format is not yet supported by j2k",
        }
        .into()),
    }
}

pub(crate) fn decode_image_region_into_with_native_context<'a>(
    image: &Image<'a>,
    native_context: &mut crate::native::DecoderContext<'a>,
    out: &mut [u8],
    stride: usize,
    fmt: PixelFormat,
    roi: Rect,
) -> Result<(), J2kError> {
    if region_decode_uses_rows(image, fmt, roi)? {
        decode_image_region_rows_into_with_native_context(
            image,
            native_context,
            out,
            stride,
            fmt,
            roi,
        )
    } else {
        let ycbcr = native_context.ycbcr();
        let raw = image
            .decode_native_region_with_context((roi.x, roi.y, roi.w, roi.h), native_context)
            .map_err(J2kError::from_native_decode_error)?;
        write_u16_output(
            image.color_space(),
            image.has_alpha(),
            &raw,
            out,
            stride,
            (fmt, ycbcr),
        )
    }
}

/// Region execution policy shared with the public planning query, which also plans images that
/// only a decode of the whole takes.
pub(crate) fn region_decode_prefers_rows(
    image: &Image<'_>,
    fmt: PixelFormat,
    roi: Rect,
) -> Result<bool, J2kError> {
    match fmt {
        PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Gray8 => Ok(true),
        PixelFormat::Rgb16 | PixelFormat::Rgba16 | PixelFormat::Gray16 => {
            Ok(region_rows_preferred_u16(image, fmt, roi))
        }
        _ => Err(Unsupported {
            what: "pixel format is not yet supported by j2k",
        }
        .into()),
    }
}

/// Whether a decode of `roi` goes by rows, or why it takes no region of `image`.
fn region_decode_uses_rows(
    image: &Image<'_>,
    fmt: PixelFormat,
    roi: Rect,
) -> Result<bool, J2kError> {
    let rows = region_decode_prefers_rows(image, fmt, roi)?;
    image
        .validate_region_sample_layout(rows)
        .map_err(J2kError::from_native_decode_error)?;
    Ok(rows)
}

/// Decode `roi` of `image` into `out` through a row sink, which writes
/// rows as they are finished instead of holding the region's component
/// planes: always at 8 bits, and at 16 bits when the rows carry the native
/// samples (see `rows_match_native_u16`), whose conversion the sink then
/// matches. A decode that fails may have written some rows.
pub(crate) fn decode_image_region_rows_into_with_native_context<'a>(
    image: &Image<'a>,
    native_context: &mut crate::native::DecoderContext<'a>,
    out: &mut [u8],
    stride: usize,
    fmt: PixelFormat,
    roi: Rect,
) -> Result<(), J2kError> {
    decode_image_region_rows_into_beside(image, native_context, (out, stride, fmt), roi, 0)
}

/// [`decode_image_region_rows_into_with_native_context`] whose decode
/// charges `baseline_bytes` the caller holds beside it to the decode budget.
pub(crate) fn decode_image_region_rows_into_beside<'a>(
    image: &Image<'a>,
    native_context: &mut crate::native::DecoderContext<'a>,
    (out, stride, fmt): (&mut [u8], usize, PixelFormat),
    roi: Rect,
    baseline_bytes: usize,
) -> Result<(), J2kError> {
    let roi = (roi.x, roi.y, roi.w, roi.h);
    match fmt {
        PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Gray8 => {
            let ycbcr = native_context.ycbcr();
            let mut sink = U8RowSink::new(
                image.color_space(),
                image.has_alpha(),
                out,
                stride,
                (fmt, ycbcr),
            );
            let decoded = image.decode_region_rows_for_integer_output_with_retained_baseline(
                roi,
                native_context,
                &mut sink,
                baseline_bytes,
            );
            sink.finish_decode(decoded)
        }
        PixelFormat::Rgb16 | PixelFormat::Rgba16 | PixelFormat::Gray16
            if rows_match_native_u16(image, fmt) =>
        {
            let mut sink = U16RowSink::new(
                image.color_space(),
                image.has_alpha(),
                out,
                stride,
                (fmt, native_context.ycbcr()),
            );
            let decoded = image.decode_region_rows_for_integer_output_with_retained_baseline(
                roi,
                native_context,
                &mut sink,
                baseline_bytes,
            );
            sink.finish_decode(decoded)
        }
        _ => Err(Unsupported {
            what: "pixel format cannot stream its rows for this image",
        }
        .into()),
    }
}

pub(crate) fn validate_buffer(
    dims: (u32, u32),
    out_len: usize,
    stride: usize,
    fmt: PixelFormat,
) -> Result<(), J2kError> {
    validate_strided_output_buffer(dims, out_len, stride, fmt).map_err(Into::into)
}

pub(crate) fn validate_region(roi: Rect, dims: (u32, u32)) -> Result<(), J2kError> {
    if roi.w != 0 && roi.h != 0 && roi.is_within(dims) {
        return Ok(());
    }
    Err(J2kError::InvalidRegion {
        x: roi.x,
        y: roi.y,
        w: roi.w,
        h: roi.h,
        image_w: dims.0,
        image_h: dims.1,
    })
}

// SPDX-License-Identifier: MIT OR Apache-2.0

//! Header-planned decode routes, queryable before decoding.

use super::{J2kDecoder, validate_region};
use crate::base::{PixelFormat, Rect, Unsupported};
use crate::codec::{
    J2kError, J2kReferenceGrid,
    backend::{ColorSpace, Image},
    decode::{region_decode_prefers_rows, resolve_u8_color_space},
};
use crate::native::RegionRowsBlocker;

#[allow(dead_code)]
/// How a decode is planned to run, from the image's headers and the decoder's
/// settings, before anything is decoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum J2kDecodeRoute {
    /// Components are reconstructed into planes before packing. Full-image
    /// work grows with image area. Region output normally holds region-sized
    /// planes and the native reconstruction support window. Unit-sampled
    /// exact-integer regions use bounded windows; subsampled ones reconstruct
    /// the tiles they touch and keep only the region's samples.
    Planes,
    /// One region decode of the whole image hands rows to the output as
    /// they are finished, holding a band of rows rather than planes.
    StreamedRows,
    /// Several tiles decode at once, each handing its rows over as they are
    /// finished; `workers` tiles are in flight.
    StreamedTiles {
        /// Tiles decoding at once.
        workers: usize,
    },
    /// Each stripe of rows decodes as a region of its own: output scratch
    /// is bounded by the stripe, and code-blocks a stripe overlaps are
    /// decoded again for the next.
    StripeRegions,
    /// The whole image decodes once at native precision, and its rows are
    /// handed over a stripe at a time: working memory includes the whole
    /// image's samples.
    WholeImageThenRows,
}

#[allow(dead_code)]
/// What keeps a decode's rows from streaming, as the image's headers say.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum J2kStreamingBlocker {
    /// A JP2 palette maps the samples.
    Palette,
    /// A JP2 channel-definition box reorders or interprets the channels.
    ChannelDefinitions,
    /// An sYCC or `CIELab` colour space is converted after decoding.
    ColorConversion,
    /// A component is deeper than 24 bits.
    PrecisionAbove24Bits,
    /// A component is subsampled.
    SubsampledComponents,
    /// The image or its tile grid is offset from the reference grid's origin.
    GridOffset,
    /// The image has more than four components.
    ComponentCount,
    /// The image has no wavelet decomposition levels to stream through.
    NoDecompositionLevels,
    /// The image's tiles lie side by side, so a row spans several tiles.
    TilesSideBySide,
    /// A tile's own coding, such as an inverse colour transform over fewer
    /// than three components, keeps its decode on component planes.
    TileCoding,
    /// The requested output cannot be written from streamed rows.
    OutputFormat,
}

/// A decode's planned route and, when its rows cannot stream, the first
/// reason the headers give.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub struct J2kDecodePlan {
    /// How the decode is planned to run.
    pub route: J2kDecodeRoute,
    /// Why the rows cannot stream, when they cannot. `None` when they can,
    /// including a [`J2kDecodeRoute::Planes`] decode chosen because the
    /// planes fit the decode budget and run faster for this image.
    pub blocker: Option<J2kStreamingBlocker>,
}

/// How packed output samples represent the decoded component values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum J2kSampleInterpretation {
    /// Unsigned eight-bit samples normalized from the component precision.
    /// This uses ordinary codec colour handling, without ICC normalization.
    NormalizedU8,
    /// Eight-bit sRGB colour, including restricted ICC conversion, with
    /// straight alpha when the output has an alpha channel.
    Srgb8,
    /// Sixteen-bit samples in native-endian bytes. Signed components, and
    /// unsigned ones of more than eight bits, hold their integer values
    /// clamped to sixteen bits (two's complement when signed). Unsigned
    /// components of at most eight bits are widened across the 16-bit range
    /// from their precision.
    Native16,
}

/// Geometry, packed layout and expected reconstruction route for one region.
///
/// Geometry and byte lengths are exact. Route information is derived from main
/// and tile headers; deeper validation can still reject data or require the
/// component-plane fallback, as with [`J2kDecodePlan`]. Planning parses bounded
/// metadata and allocates no decoded image or output buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct J2kRegionDecodePlan {
    /// Full-resolution reference grid, including the image origin.
    pub reference_grid: J2kReferenceGrid,
    /// Requested rectangle relative to the full-resolution image's origin.
    pub source_region: Rect,
    /// Covered rectangle relative to the reduced image's origin, on the grid
    /// decodes write (see [`J2kReferenceGrid::reduced_region`]).
    pub output_region: Rect,
    /// Complete image dimensions at the requested reduction: of the
    /// component grid when every component shares one sampling other than
    /// `(1, 1)`.
    pub reduced_image_dimensions: (u32, u32),
    /// Exact number of discarded JPEG 2000 resolution levels.
    pub reduction_levels: u8,
    /// Interleaved output channel layout and storage width.
    pub format: PixelFormat,
    /// Interpretation of the packed sample values.
    pub sample_interpretation: J2kSampleInterpretation,
    /// Interpretation of the packed alpha channel. Layouts without alpha
    /// report [`BatchAlpha::None`]; opaque RGBA fill and explicit sRGB RGBA
    /// report [`BatchAlpha::Straight`]. Ordinary RGBA preserves the source's
    /// straight or premultiplied convention. Dropping alpha leaves colour
    /// values unchanged; it does not unassociate premultiplied colour.
    pub alpha: BatchAlpha,
    /// Bytes written per row, without padding.
    pub row_bytes: usize,
    /// Bytes required for tightly packed output.
    pub buffer_bytes: usize,
    /// Expected reconstruction route and any header-derived streaming blocker.
    pub decode: J2kDecodePlan,
}

impl J2kRegionDecodePlan {
    /// Checked buffer span for a caller-selected stride, excluding final padding.
    ///
    /// # Errors
    /// Returns a buffer error for a short stride, overflow or an unaddressable span.
    pub fn buffer_len(&self, stride: usize) -> Result<usize, J2kError> {
        let dimensions = (self.output_region.w, self.output_region.h);
        crate::base::validate_strided_output_buffer(dimensions, usize::MAX, stride, self.format)?;
        Ok(crate::base::strided_output_len_capped(
            dimensions,
            stride,
            self.format,
            isize::MAX as usize,
            "planned region output",
        )?)
    }
}

impl J2kDecoder<'_> {
    pub(super) fn region_decode_plan_with_interpretation_and_control(
        &mut self,
        fmt: Option<PixelFormat>,
        roi: Rect,
        reduction_levels: u8,
        control: &crate::codec::J2kDecodeControl,
    ) -> Result<J2kRegionDecodePlan, J2kError> {
        control.check_cancelled()?;
        validate_region(roi, self.info.dimensions)?;
        let grid = self.reference_grid();
        let output = grid
            .reduced_region(roi, reduction_levels)
            .ok_or(Unsupported {
                what: "requested reduction exceeds supported image geometry",
            })?;
        if output.w == 0 || output.h == 0 {
            return Err(Unsupported {
                what: "region has no samples at the requested reduction",
            }
            .into());
        }
        if reduction_levels > self.source_max_reduction_levels_with_control(control)? {
            return Err(Unsupported {
                what: "requested reduction exceeds a component or tile resolution ladder",
            }
            .into());
        }
        self.ensure_image_at_reduction_with_control(reduction_levels, control)?;
        let image = self.cached_image()?;
        super::deep_scale::validate_reduced_image_dimensions(
            image,
            grid,
            super::deep_scale::reduction_denominator(reduction_levels)?,
        )?;
        plan_packed_region(
            image,
            grid,
            roi,
            output,
            fmt,
            reduction_levels,
            (&self.native_context, &control.to_native()),
        )
        .map_err(|error| control.normalize_error(error))
    }
}

/// The packed layout determines whether source association survives or an
/// opaque/normalized straight alpha channel is produced.
fn packed_output_alpha(
    image: &Image<'_>,
    format: PixelFormat,
    normalized: bool,
) -> Result<BatchAlpha, J2kError> {
    if !matches!(format, PixelFormat::Rgba8 | PixelFormat::Rgba16) {
        return Ok(BatchAlpha::None);
    }
    if !normalized
        && image.has_alpha()
        && image
            .alpha_is_premultiplied()
            .map_err(J2kError::from_native_decode_error)?
    {
        Ok(BatchAlpha::Premultiplied)
    } else {
        Ok(BatchAlpha::Straight)
    }
}

fn plan_packed_region(
    image: &Image<'_>,
    grid: J2kReferenceGrid,
    source: Rect,
    output: Rect,
    requested_format: Option<PixelFormat>,
    reduction_levels: u8,
    (context, control): (
        &crate::native::DecoderContext<'_>,
        &crate::native::DecodeOperationControl,
    ),
) -> Result<J2kRegionDecodePlan, J2kError> {
    let normalized = requested_format.is_none();
    let fmt = requested_format.ok_or(Unsupported {
        what: "a region plan needs an output format",
    })?;
    let uses_rows = if normalized {
        image
            .validate_region_bitmap_layout_with_operation_control(
                context
                    .retained_allocation_bytes()
                    .map_err(J2kError::from_native_decode_error)?,
                control,
            )
            .map_err(J2kError::from_native_decode_error)?;
        false
    } else {
        // The size of a picture does not depend on the route, and a decode of the whole image
        // takes samples too deep for rows: they are no error here.
        region_decode_prefers_rows(image, fmt, output)?
            && image.validate_region_sample_layout(true).is_ok()
    };
    let supported = normalized
        || matches!(
            (
                resolve_u8_color_space(image.color_space(), fmt),
                image.has_alpha(),
                fmt
            ),
            (
                ColorSpace::Gray,
                false,
                PixelFormat::Gray8 | PixelFormat::Gray16
            ) | (
                ColorSpace::RGB,
                _,
                PixelFormat::Rgb8 | PixelFormat::Rgba8 | PixelFormat::Rgb16 | PixelFormat::Rgba16
            )
        );
    if !supported {
        return Err(Unsupported {
            what: "backend color space cannot be mapped to requested pixel format",
        }
        .into());
    }
    let alpha = packed_output_alpha(image, fmt, normalized)?;
    let (row_bytes, buffer_bytes) = crate::base::checked_surface_len(
        (output.w, output.h),
        fmt.bytes_per_pixel(),
        isize::MAX as usize,
        "planned region output",
    )?;
    let mut blocker = image.region_rows_blocker().map(native_blocker).or_else(|| {
        (normalized
            && (image.primary_icc_profile().is_some()
                || matches!(image.color_space(), ColorSpace::Icc { .. })
                || (matches!(image.color_space(), ColorSpace::Gray) && image.has_alpha())))
        .then_some(J2kStreamingBlocker::ColorConversion)
    });
    let streams = uses_rows
        && blocker.is_none()
        && image
            .region_rows_plan_with_operation_control(
                (output.x, output.y, output.w, output.h),
                context.cpu_decode_parallelism(),
                context
                    .retained_allocation_bytes()
                    .map_err(J2kError::from_native_decode_error)?,
                control,
            )
            .map_err(J2kError::from_native_decode_error)?;
    if uses_rows && !streams && blocker.is_none() {
        blocker = Some(J2kStreamingBlocker::TileCoding);
    }
    Ok(J2kRegionDecodePlan {
        reference_grid: grid,
        source_region: source,
        output_region: output,
        reduced_image_dimensions: (image.width(), image.height()),
        reduction_levels,
        format: fmt,
        sample_interpretation: if normalized {
            J2kSampleInterpretation::Srgb8
        } else if matches!(
            fmt,
            PixelFormat::Gray8 | PixelFormat::Rgb8 | PixelFormat::Rgba8
        ) {
            J2kSampleInterpretation::NormalizedU8
        } else {
            J2kSampleInterpretation::Native16
        },
        alpha,
        row_bytes,
        buffer_bytes,
        decode: J2kDecodePlan {
            route: if streams {
                J2kDecodeRoute::StreamedRows
            } else {
                J2kDecodeRoute::Planes
            },
            blocker,
        },
    })
}

fn native_blocker(blocker: RegionRowsBlocker) -> J2kStreamingBlocker {
    match blocker {
        RegionRowsBlocker::Palette => J2kStreamingBlocker::Palette,
        RegionRowsBlocker::ChannelDefinitions => J2kStreamingBlocker::ChannelDefinitions,
        RegionRowsBlocker::ColorConversion => J2kStreamingBlocker::ColorConversion,
        RegionRowsBlocker::PrecisionAbove24Bits => J2kStreamingBlocker::PrecisionAbove24Bits,
        RegionRowsBlocker::SubsampledComponents => J2kStreamingBlocker::SubsampledComponents,
        RegionRowsBlocker::GridOffset => J2kStreamingBlocker::GridOffset,
        // `ComponentCount`, and any later native reason, which this facade
        // names by the condition it extends.
        _ => J2kStreamingBlocker::ComponentCount,
    }
}

/// Interpretation of an output alpha channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BatchAlpha {
    /// The group has no alpha channel.
    None,
    /// Color samples are independent of straight opacity.
    Straight,
    /// Color samples are premultiplied by opacity.
    Premultiplied,
}

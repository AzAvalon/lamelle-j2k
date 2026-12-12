// SPDX-License-Identifier: MIT OR Apache-2.0

//! Sixteen-bit channel-layout conversion for native decoded samples.

use crate::base::{PixelFormat, Unsupported};
use crate::codec::J2kError;
use crate::codec::backend::{ColorSpace, Image, RawBitmap};
use core::ops::Range;

use super::u8::{component_sample_count, output_rows, validate_component_planes};

/// Whether a region decode of `image` to `fmt` may stream its rows through
/// [`super::U16RowSink`]: they carry the samples `decode_native_region` packs (see
/// `Image::streamed_rows_native_precision`: every component has one
/// precision of at most 24 bits), which `U16Conversion` converts to the
/// bytes [`write_u16_output`] writes from those packed samples, and
/// `fmt` is a layout the image's color space maps to. Images that fail any
/// of these keep the native-bit-depth planes, with their output or error.
pub(in crate::codec::decode) fn rows_match_native_u16(image: &Image<'_>, fmt: PixelFormat) -> bool {
    image.streamed_rows_native_precision().is_some()
        && matches!(
            (image.color_space(), image.has_alpha(), fmt),
            (ColorSpace::Gray, false, PixelFormat::Gray16)
                | (ColorSpace::RGB, _, PixelFormat::Rgb16 | PixelFormat::Rgba16)
        )
}

/// The bytes the planes route charges at least when it packs `image`'s
/// native samples for a 16-bit `fmt` (see [`super::planes_pack_floor`]),
/// when a region decode of `image` may stream its rows to `fmt` instead
/// (see [`rows_match_native_u16`]).
pub(in crate::codec::decode) fn u16_rows_pack_floor(
    image: &Image<'_>,
    fmt: PixelFormat,
) -> Option<usize> {
    let precision = image.streamed_rows_native_precision()?;
    rows_match_native_u16(image, fmt)
        .then(|| super::planes_pack_floor(image, usize::from(precision).div_ceil(8)))
}

/// Whether a 16-bit region decode of `roi` of `image` to `fmt` streams its
/// rows (see [`rows_match_native_u16`] and [`super::region_rows_preferred`])
/// rather than packing the region's native samples.
pub(in crate::codec::decode) fn region_rows_preferred_u16(
    image: &Image<'_>,
    fmt: PixelFormat,
    roi: crate::base::Rect,
) -> bool {
    image
        .streamed_rows_native_precision()
        .is_some_and(|precision| {
            rows_match_native_u16(image, fmt)
                && super::region_rows_preferred(image, roi, usize::from(precision).div_ceil(8))
        })
}

/// Write `planes`, each `dims` in size, to `out` from its first byte. `format` is the pixel
/// format and whether three planes are Y, Cb and Cr to write as RGB (see
/// `crate::native::ycbcr::ycbcr_to_rgb_deep`).
#[allow(
    clippy::too_many_arguments,
    reason = "the writer keeps the planes' layout and the output layout explicit"
)]
pub(super) fn write_planes_u16(
    color_space: &ColorSpace,
    has_alpha: bool,
    planes: &[crate::native::ComponentPlane<'_>],
    dims: (u32, u32),
    out: &mut [u8],
    stride: usize,
    format: (PixelFormat, bool),
) -> Result<(), J2kError> {
    let rows = 0..dims.1 as usize;
    write_plane_rows_u16(
        color_space,
        has_alpha,
        planes,
        dims,
        rows,
        out,
        stride,
        format,
    )
}

/// Write rows `rows` of `planes`, each `dims` in size, to `out` from its
/// first byte, as [`write_planes_u16`] writes those rows of whole planes.
#[allow(
    clippy::too_many_arguments,
    reason = "the row-range writer keeps the planes' layout, the rows and the output layout explicit"
)]
pub(in crate::codec::decode) fn write_plane_rows_u16(
    color_space: &ColorSpace,
    has_alpha: bool,
    planes: &[crate::native::ComponentPlane<'_>],
    dims: (u32, u32),
    rows: Range<usize>,
    out: &mut [u8],
    stride: usize,
    (fmt, ycbcr): (PixelFormat, bool),
) -> Result<(), J2kError> {
    let expected_samples = component_sample_count(dims)?;
    let width = dims.0 as usize;
    if rows.start > rows.end || rows.end > dims.1 as usize {
        return Err(J2kError::internal_backend(
            "component rows outside their planes",
        ));
    }
    let depth = planes.first().map(crate::native::ComponentPlane::bit_depth);
    if planes.iter().any(|plane| Some(plane.bit_depth()) != depth) {
        // Native samples of different ranges in one pixel: refused, as the native route refuses them
        return Err(Unsupported {
            what: "16-bit output needs components of one depth",
        }
        .into());
    }
    if ycbcr {
        if !matches!(
            (color_space, has_alpha, planes.len(), fmt),
            (ColorSpace::RGB, false, 3, PixelFormat::Rgb16)
        ) {
            return Err(YCBCR_UNSUPPORTED.into());
        }
        validate_component_planes(&planes[..3], expected_samples)?;
        return write_ycbcr_component_rows_u16(planes, out, stride, width, rows);
    }
    match (color_space, has_alpha, planes.len(), fmt) {
        (ColorSpace::Gray, false, 1, PixelFormat::Gray16) => {
            validate_component_planes(&planes[..1], expected_samples)?;
            write_component_rows_u16(&planes[0], out, stride, width, rows);
            Ok(())
        }
        (ColorSpace::RGB, false, 3, PixelFormat::Rgb16)
        | (ColorSpace::RGB, true, 4, PixelFormat::Rgb16) => {
            validate_component_planes(&planes[..3], expected_samples)?;
            write_rgb_component_rows_u16(planes, out, stride, width, rows);
            Ok(())
        }
        (ColorSpace::RGB, false, 3, PixelFormat::Rgba16) => {
            validate_component_planes(&planes[..3], expected_samples)?;
            write_rgba_component_rows_u16(planes, out, stride, width, rows, true);
            Ok(())
        }
        (ColorSpace::RGB, true, 4, PixelFormat::Rgba16) => {
            validate_component_planes(&planes[..4], expected_samples)?;
            write_rgba_component_rows_u16(planes, out, stride, width, rows, false);
            Ok(())
        }
        _ => Err(Unsupported {
            what: "backend color space cannot be mapped to requested 16-bit pixel format",
        }
        .into()),
    }
}

/// Rows `rows` of `plane`, `width` samples each, written from the first row
/// of `out` on, at the CPU's SIMD level, as the conversion rounds every
/// sample (see [`crate::native::at_simd_level`]).
fn write_component_rows_u16(
    plane: &crate::native::ComponentPlane<'_>,
    out: &mut [u8],
    stride: usize,
    width: usize,
    rows: Range<usize>,
) {
    let conversion = U16Conversion::new(plane.bit_depth(), plane.signed());
    crate::native::at_simd_level(
        #[inline(always)]
        || {
            for (index, y) in rows.enumerate() {
                conversion.visit(ChannelWriter {
                    src: &plane.samples()[y * width..(y + 1) * width],
                    dst: &mut out[index * stride..index * stride + width * 2],
                    channels: 1,
                    channel: 0,
                });
            }
        },
    );
}

fn write_rgb_component_rows_u16(
    planes: &[crate::native::ComponentPlane<'_>],
    out: &mut [u8],
    stride: usize,
    width: usize,
    rows: Range<usize>,
) {
    write_color_component_rows_u16(planes, out, stride, width, rows, 3, false);
}

/// What a YCbCr conversion to 16-bit output refuses: components that are signed, of different
/// depths or deeper than 16 bits, or other than three.
const YCBCR_UNSUPPORTED: Unsupported = Unsupported {
    what: "YCbCr to RGB needs three unsigned components of one depth up to 16 bits",
};

/// Three planes of Y, Cb and Cr, written as interleaved RGB: each sample rounded and clamped as
/// [`U16Conversion`] does, then the pixel turned to RGB at the components' depth.
fn write_ycbcr_component_rows_u16(
    planes: &[crate::native::ComponentPlane<'_>],
    out: &mut [u8],
    stride: usize,
    width: usize,
    rows: Range<usize>,
) -> Result<(), J2kError> {
    let bits = planes[0].bit_depth();
    if bits > 16
        || planes[..3]
            .iter()
            .any(|plane| plane.signed() || plane.bit_depth() != bits)
    {
        return Err(YCBCR_UNSUPPORTED.into());
    }
    let conversion = U16Conversion::new(bits, false);
    crate::native::at_simd_level(
        #[inline(always)]
        || {
            for (index, y) in rows.enumerate() {
                let row = y * width..(y + 1) * width;
                let [luma, cb, cr] =
                    [0, 1, 2].map(|channel| &planes[channel].samples()[row.clone()]);
                let destination = &mut out[index * stride..index * stride + width * 6];
                let samples = luma.iter().zip(cb).zip(cr);
                for (pixel, ((&luma, &cb), &cr)) in
                    destination.as_chunks_mut::<6>().0.iter_mut().zip(samples)
                {
                    let ycc = [luma, cb, cr].map(|sample| conversion.native(sample));
                    let rgb = crate::native::ycbcr::ycbcr_to_rgb_deep(ycc, bits);
                    for (channel, value) in rgb.into_iter().enumerate() {
                        pixel[2 * channel..2 * channel + 2]
                            .copy_from_slice(&native_u16(value).to_le_bytes());
                    }
                }
            }
        },
    );
    Ok(())
}

fn write_rgba_component_rows_u16(
    planes: &[crate::native::ComponentPlane<'_>],
    out: &mut [u8],
    stride: usize,
    width: usize,
    rows: Range<usize>,
    synthesize_alpha: bool,
) {
    write_color_component_rows_u16(planes, out, stride, width, rows, 4, synthesize_alpha);
}

fn write_color_component_rows_u16(
    planes: &[crate::native::ComponentPlane<'_>],
    out: &mut [u8],
    stride: usize,
    width: usize,
    rows: Range<usize>,
    output_channels: usize,
    synthesize_alpha: bool,
) {
    let color = [0, 1, 2]
        .map(|channel| U16Conversion::new(planes[channel].bit_depth(), planes[channel].signed()));
    let fused = color[1] == color[0] && color[2] == color[0];
    let alpha = (output_channels == 4 && !synthesize_alpha)
        .then(|| U16Conversion::new(planes[3].bit_depth(), planes[3].signed()));
    let opaque = opaque_alpha_u16(planes[0].bit_depth()).to_le_bytes();
    // At the CPU's SIMD level, as the conversions round every sample (see
    // `crate::native::at_simd_level`).
    crate::native::at_simd_level(
        #[inline(always)]
        || {
            for (index, y) in rows.enumerate() {
                let row = y * width..(y + 1) * width;
                let destination =
                    &mut out[index * stride..index * stride + width * output_channels * 2];
                if fused {
                    color[0].visit(PixelWriter {
                        src: [0, 1, 2].map(|channel| &planes[channel].samples()[row.clone()]),
                        dst: destination,
                        channels: output_channels,
                    });
                } else {
                    for (channel, conversion) in color.iter().enumerate() {
                        conversion.visit(ChannelWriter {
                            src: &planes[channel].samples()[row.clone()],
                            dst: destination,
                            channels: output_channels,
                            channel,
                        });
                    }
                }
                match &alpha {
                    Some(conversion) => conversion.visit(ChannelWriter {
                        src: &planes[3].samples()[row],
                        dst: destination,
                        channels: 4,
                        channel: 3,
                    }),
                    None if output_channels == 4 => {
                        for pixel in destination.as_chunks_mut::<8>().0 {
                            pixel[6..8].copy_from_slice(&opaque);
                        }
                    }
                    None => {}
                }
            }
        },
    );
}

/// Converts the decoded samples of one component of `bit_depth` bits to
/// 16-bit output in the component's native range: rounded and clamped to its
/// signed or unsigned range (to 16 bits past 16), through
/// [`crate::native::round_clamped_native`], whose low bits hold the clamped
/// value's two's complement. An unsigned component of `b` bits gives
/// `0..=2^b - 1`; nothing is scaled.
#[derive(Debug, PartialEq)]
struct U16Conversion {
    /// The component's range.
    bounds: (f32, f32),
}

impl U16Conversion {
    fn new(bit_depth: u8, signed: bool) -> Self {
        let bounds = if signed {
            crate::native::signed_native_bounds(bit_depth)
        } else {
            (0.0, crate::native::unsigned_native_max(bit_depth))
        };
        Self { bounds }
    }

    /// `sample` rounded and clamped as [`Self::visit`] writes it, for an unsigned component of
    /// at most 16 bits.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "the low bits of `round_clamped_native` hold the clamped value; inlined into the pixel loop"
    )]
    #[inline(always)]
    fn native(&self, sample: f32) -> i32 {
        let (min, max) = self.bounds;
        i32::from(crate::native::round_clamped_native(sample, min, max) as u16)
    }

    /// Hand `writer` this conversion as a closure.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::inline_always,
        reason = "decoded samples are rounded and clamped to the component's declared integer representation; the conversion is inlined into the writer's fixed-size pixel loop"
    )]
    #[inline(always)]
    fn visit(&self, writer: impl U16Writer) {
        let (min, max) = self.bounds;
        writer.write(
            #[inline(always)]
            |sample: f32| crate::native::round_clamped_native(sample, min, max) as u16,
        );
    }
}

/// Writes rows of samples with a [`U16Conversion`]'s closure.
trait U16Writer {
    fn write(self, convert: impl Fn(f32) -> u16);
}

/// One component's samples into one channel of interleaved pixels.
struct ChannelWriter<'s, 'd> {
    src: &'s [f32],
    dst: &'d mut [u8],
    channels: usize,
    channel: usize,
}

impl U16Writer for ChannelWriter<'_, '_> {
    #[allow(
        clippy::inline_always,
        reason = "the conversion closure is inlined into the fixed-size pixel loop it runs in"
    )]
    #[inline(always)]
    fn write(self, convert: impl Fn(f32) -> u16) {
        let Self {
            src,
            dst,
            channels,
            channel,
        } = self;
        // Whole pixels of a constant size, which the compiler vectorizes.
        match channels {
            1 => write_channel::<2>(src, dst, channel, convert),
            3 => write_channel::<6>(src, dst, channel, convert),
            _ => write_channel::<8>(src, dst, channel, convert),
        }
    }
}

#[allow(
    clippy::inline_always,
    reason = "the conversion closure is inlined into the fixed-size pixel loop it runs in"
)]
#[inline(always)]
fn write_channel<const PIXEL: usize>(
    src: &[f32],
    dst: &mut [u8],
    channel: usize,
    convert: impl Fn(f32) -> u16,
) {
    for (pixel, &sample) in dst.as_chunks_mut::<PIXEL>().0.iter_mut().zip(src) {
        pixel[channel * 2..channel * 2 + 2].copy_from_slice(&convert(sample).to_le_bytes());
    }
}

/// Three components' samples into the first three channels of interleaved
/// pixels, one pixel at a time.
struct PixelWriter<'s, 'd> {
    src: [&'s [f32]; 3],
    dst: &'d mut [u8],
    channels: usize,
}

impl U16Writer for PixelWriter<'_, '_> {
    #[allow(
        clippy::inline_always,
        reason = "the conversion closure is inlined into the fixed-size pixel loop it runs in"
    )]
    #[inline(always)]
    fn write(self, convert: impl Fn(f32) -> u16) {
        let Self { src, dst, channels } = self;
        match channels {
            3 => write_pixels::<6>(src, dst, convert),
            _ => write_pixels::<8>(src, dst, convert),
        }
    }
}

#[allow(
    clippy::inline_always,
    reason = "the conversion closure is inlined into the fixed-size pixel loop it runs in"
)]
#[inline(always)]
fn write_pixels<const PIXEL: usize>(
    [red, green, blue]: [&[f32]; 3],
    dst: &mut [u8],
    convert: impl Fn(f32) -> u16,
) {
    let samples = red.iter().zip(green).zip(blue);
    for (pixel, ((&red, &green), &blue)) in dst.as_chunks_mut::<PIXEL>().0.iter_mut().zip(samples) {
        pixel[..2].copy_from_slice(&convert(red).to_le_bytes());
        pixel[2..4].copy_from_slice(&convert(green).to_le_bytes());
        pixel[4..6].copy_from_slice(&convert(blue).to_le_bytes());
    }
}

pub(in crate::codec::decode) fn write_u16_output(
    color_space: &ColorSpace,
    has_alpha: bool,
    raw: &RawBitmap,
    out: &mut [u8],
    stride: usize,
    format: (PixelFormat, bool),
) -> Result<(), J2kError> {
    let rows = 0..raw.height as usize;
    write_u16_output_rows(color_space, has_alpha, raw, rows, out, stride, format)
}

/// Write rows `rows` of `raw` to `out` from its first row, as
/// [`write_u16_output`] writes those rows of the whole bitmap.
pub(in crate::codec::decode) fn write_u16_output_rows(
    color_space: &ColorSpace,
    has_alpha: bool,
    raw: &RawBitmap,
    rows: Range<usize>,
    out: &mut [u8],
    stride: usize,
    (fmt, ycbcr): (PixelFormat, bool),
) -> Result<(), J2kError> {
    let width = raw.width as usize;
    if rows.start > rows.end || rows.end > raw.height as usize {
        return Err(J2kError::internal_backend("bitmap rows outside the bitmap"));
    }
    let height = rows.len();
    let row_bytes = width
        .checked_mul(usize::from(raw.num_components))
        .and_then(|samples| samples.checked_mul(usize::from(raw.bytes_per_sample)))
        .ok_or(J2kError::DimensionOverflow {
            width: raw.width,
            height: raw.height,
        })?;
    let data = raw
        .data
        .get(rows.start * row_bytes..rows.end * row_bytes)
        .ok_or_else(|| J2kError::internal_backend("bitmap shorter than its rows"))?;
    let signed = channel_signedness(raw);
    if ycbcr {
        if !matches!(
            (color_space, has_alpha, raw.num_components, fmt),
            (ColorSpace::RGB, false, 3, PixelFormat::Rgb16)
        ) || signed[..3].contains(&true)
            || raw.bytes_per_sample > 2
            || raw.bit_depth > 16
        {
            return Err(YCBCR_UNSUPPORTED.into());
        }
        write_ycbcr_u16(data, raw, out, stride, (width, height));
        return Ok(());
    }
    match (color_space, has_alpha, raw.num_components, fmt) {
        (ColorSpace::RGB, false, 3, PixelFormat::Rgb16) => {
            convert_or_copy_u16(
                data,
                raw.bytes_per_sample,
                &signed[..3],
                out,
                stride,
                (width, height),
            );
            Ok(())
        }
        (ColorSpace::RGB, true, 4, PixelFormat::Rgb16) => {
            write_u16_channel_rows(U16ChannelRows {
                src: data,
                bytes_per_sample: raw.bytes_per_sample,
                bit_depth: raw.bit_depth,
                signed,
                source_channels: 4,
                layout: U16ChannelLayout::Drop,
                out,
                stride,
                dims: (width, height),
            });
            Ok(())
        }
        (ColorSpace::RGB, false, 3, PixelFormat::Rgba16) => {
            write_u16_channel_rows(U16ChannelRows {
                src: data,
                bytes_per_sample: raw.bytes_per_sample,
                bit_depth: raw.bit_depth,
                signed,
                source_channels: 3,
                layout: U16ChannelLayout::Synthesize,
                out,
                stride,
                dims: (width, height),
            });
            Ok(())
        }
        (ColorSpace::RGB, true, 4, PixelFormat::Rgba16) => {
            write_u16_channel_rows(U16ChannelRows {
                src: data,
                bytes_per_sample: raw.bytes_per_sample,
                bit_depth: raw.bit_depth,
                signed,
                source_channels: 4,
                layout: U16ChannelLayout::Preserve,
                out,
                stride,
                dims: (width, height),
            });
            Ok(())
        }
        (ColorSpace::Gray, false, 1, PixelFormat::Gray16) => {
            convert_or_copy_u16(
                data,
                raw.bytes_per_sample,
                &signed[..1],
                out,
                stride,
                (width, height),
            );
            Ok(())
        }
        _ => Err(Unsupported {
            what: "backend color space cannot be mapped to requested 16-bit pixel format",
        }
        .into()),
    }
}

/// Native unsigned Y, Cb, Cr pixels of `raw` (one or two bytes a sample), turned to RGB at
/// their depth as they are written as 16-bit samples.
fn write_ycbcr_u16(
    src: &[u8],
    raw: &RawBitmap,
    out: &mut [u8],
    stride: usize,
    (width, height): (usize, usize),
) {
    let wide = raw.bytes_per_sample == 2;
    let bits = raw.bit_depth;
    let src_row_bytes = width * 3 * usize::from(raw.bytes_per_sample);
    let dst_rows = output_rows(out, stride, width * 6, height);
    for (src_row, dst_row) in src.chunks_exact(src_row_bytes).zip(dst_rows) {
        for (x, pixel) in dst_row.as_chunks_mut::<6>().0.iter_mut().enumerate() {
            let ycc: [i32; 3] = core::array::from_fn(|channel| {
                let at = 3 * x + channel;
                if wide {
                    i32::from(u16::from_le_bytes([src_row[2 * at], src_row[2 * at + 1]]))
                } else {
                    i32::from(src_row[at])
                }
            });
            let rgb = crate::native::ycbcr::ycbcr_to_rgb_deep(ycc, bits);
            for (channel, value) in rgb.into_iter().enumerate() {
                pixel[2 * channel..2 * channel + 2]
                    .copy_from_slice(&native_u16(value).to_le_bytes());
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum U16ChannelLayout {
    Drop,
    Synthesize,
    Preserve,
}

struct U16ChannelRows<'src, 'out> {
    src: &'src [u8],
    bytes_per_sample: u8,
    bit_depth: u8,
    /// Whether each source channel is signed.
    signed: [bool; 4],
    source_channels: usize,
    layout: U16ChannelLayout,
    out: &'out mut [u8],
    stride: usize,
    dims: (usize, usize),
}

fn write_u16_channel_rows(job: U16ChannelRows<'_, '_>) {
    let U16ChannelRows {
        src,
        bytes_per_sample,
        bit_depth,
        signed,
        source_channels,
        layout,
        out,
        stride,
        dims,
    } = job;
    let (width, height) = dims;
    let dst_channels = match layout {
        U16ChannelLayout::Drop => 3,
        U16ChannelLayout::Synthesize | U16ChannelLayout::Preserve => 4,
    };
    let bytes_per_sample = usize::from(bytes_per_sample);
    let src_row_bytes = width * source_channels * bytes_per_sample;
    let dst_row_bytes = width * dst_channels * 2;
    let alpha = opaque_alpha_u16(bit_depth);

    let dst_rows = output_rows(out, stride, dst_row_bytes, height);
    for (src_row, dst_row) in src.chunks_exact(src_row_bytes).zip(dst_rows) {
        for x in 0..width {
            let src_pixel = &src_row[x * source_channels * bytes_per_sample..];
            let dst_pixel = &mut dst_row[x * dst_channels * 2..(x + 1) * dst_channels * 2];
            for channel in 0..3 {
                let sample =
                    output_u16_sample(src_pixel, channel, bytes_per_sample, signed[channel]);
                dst_pixel[channel * 2..channel * 2 + 2].copy_from_slice(&sample.to_le_bytes());
            }
            match layout {
                U16ChannelLayout::Drop => {}
                U16ChannelLayout::Synthesize => {
                    dst_pixel[6..8].copy_from_slice(&alpha.to_le_bytes());
                }
                U16ChannelLayout::Preserve => {
                    let sample = output_u16_sample(src_pixel, 3, bytes_per_sample, signed[3]);
                    dst_pixel[6..8].copy_from_slice(&sample.to_le_bytes());
                }
            }
        }
    }
}

/// The opaque alpha of `bit_depth` bits: the largest value of its native range.
fn opaque_alpha_u16(bit_depth: u8) -> u16 {
    u16::try_from(((1_u32 << bit_depth.clamp(1, 16)) - 1).max(1)).unwrap_or(u16::MAX)
}

/// A converted sample, in its unsigned range of at most 16 bits, as the 16-bit output.
fn native_u16(value: i32) -> u16 {
    u16::try_from(value).unwrap_or(u16::MAX)
}

/// Whether each channel of `raw`'s pixels is signed (the first four).
fn channel_signedness(raw: &RawBitmap) -> [bool; 4] {
    core::array::from_fn(|channel| {
        raw.component_signed
            .get(channel)
            .copied()
            .unwrap_or(raw.signed)
    })
}

/// The 16-bit output of the native sample of `channel` in `src_pixel`.
fn output_u16_sample(
    src_pixel: &[u8],
    channel: usize,
    bytes_per_sample: usize,
    signed: bool,
) -> u16 {
    let offset = channel * bytes_per_sample;
    match bytes_per_sample {
        1 => byte_sample_as_u16(src_pixel[offset], signed),
        2 => u16::from_le_bytes([src_pixel[offset], src_pixel[offset + 1]]),
        _ => clamped_wide_sample(&src_pixel[offset..offset + bytes_per_sample], signed),
    }
}

/// The 16-bit output of a native sample of more than two little-endian
/// bytes, from an image deeper than 16 bits: its value clamped to the
/// 16-bit range, as two's complement when `signed`. This is what
/// [`U16Conversion`] writes for the sample's decoded value, and what scaled
/// decodes, which convert component planes, always wrote.
fn clamped_wide_sample(bytes: &[u8], signed: bool) -> u16 {
    let len = bytes.len().min(8);
    let mut le = [0_u8; 8];
    le[..len].copy_from_slice(&bytes[..len]);
    if signed {
        // Sign-extend from the sample's top byte.
        let unused = 64 - 8 * len;
        let value = (i64::from_le_bytes(le) << unused) >> unused;
        let clamped = value.clamp(i64::from(i16::MIN), i64::from(i16::MAX));
        return u16::from_le_bytes(i16::try_from(clamped).unwrap_or(i16::MAX).to_le_bytes());
    }
    u16::try_from(u64::from_le_bytes(le)).unwrap_or(u16::MAX)
}

/// The 16-bit output of a one-byte native sample: a signed sample's value
/// as 16-bit two's complement, as [`U16Conversion`] writes it, an unsigned
/// one as it is.
fn byte_sample_as_u16(sample: u8, signed: bool) -> u16 {
    if signed {
        return u16::from_le_bytes(i16::from(i8::from_le_bytes([sample])).to_le_bytes());
    }
    u16::from(sample)
}

/// `signed` holds whether each of the pixels' channels is signed.
fn convert_or_copy_u16(
    src: &[u8],
    bytes_per_sample: u8,
    signed: &[bool],
    out: &mut [u8],
    stride: usize,
    dims: (usize, usize),
) {
    let (width, height) = dims;
    let channels = signed.len();
    let dst_row_bytes = width * channels * 2;
    let src_row_bytes = width * channels * usize::from(bytes_per_sample);
    let dst_rows = output_rows(out, stride, dst_row_bytes, height);
    for (src_row, dst_row) in src.chunks_exact(src_row_bytes).zip(dst_rows) {
        if bytes_per_sample == 2 {
            dst_row.copy_from_slice(src_row);
            continue;
        }
        if bytes_per_sample > 2 {
            let samples = src_row.chunks_exact(usize::from(bytes_per_sample));
            for (index, (sample, dst_sample)) in
                samples.zip(dst_row.as_chunks_mut::<2>().0).enumerate()
            {
                *dst_sample = clamped_wide_sample(sample, signed[index % channels]).to_le_bytes();
            }
            continue;
        }
        if signed.contains(&true) {
            for (index, (sample, dst_sample)) in src_row
                .iter()
                .zip(dst_row.as_chunks_mut::<2>().0)
                .enumerate()
            {
                *dst_sample = byte_sample_as_u16(*sample, signed[index % channels]).to_le_bytes();
            }
            continue;
        }
        for (sample, dst_sample) in src_row.iter().zip(dst_row.as_chunks_mut::<2>().0) {
            *dst_sample = u16::from(*sample).to_le_bytes();
        }
    }
}

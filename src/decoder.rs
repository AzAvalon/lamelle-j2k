//! The decoder: pixels into the caller's buffer, from working memory kept between images.

use core::num::NonZeroUsize;

use crate::base::{PixelFormat, Rect};
use crate::codec::{J2kDecodeControl, J2kDecoder, Request};
use crate::color::ColorConversion;
use crate::error::{Error, Result};
use crate::header::Header;
use crate::limits::Limits;
use crate::native::{DecoderWorkspace, LaneMemory};
use crate::region::Region;

/// A JPEG 2000 decoder. It keeps its working memory from one decode to the next, up to
/// [`Limits::max_retained`]: decoding many tiles with one `Decoder` allocates little after the
/// first. It never starts a thread: tiles are independent, so a caller decodes them in parallel
/// with one `Decoder` per thread.
#[derive(Default)]
pub struct Decoder {
    workspace: DecoderWorkspace,
    limits: Limits,
    conversion: ColorConversion,
}

/// What a decode wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decoded {
    /// Width of the decoded picture (after reduction and region).
    pub width: u32,
    /// Height of the decoded picture.
    pub height: u32,
    /// Samples of each pixel: 1 gray, 3 colour, 4 with alpha.
    pub components: u16,
}

#[cfg(test)]
std::thread_local! {
    /// The decodes started on this thread, for the tests.
    pub(crate) static DECODES: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// Why a decode with some memory for its lanes failed.
struct Failure {
    error: Error,
    /// A decode that holds less memory could succeed.
    out_of_memory: bool,
}

impl From<Error> for Failure {
    fn from(error: Error) -> Self {
        Self {
            error,
            out_of_memory: false,
        }
    }
}

/// The output buffer of a decode.
enum Out<'a> {
    U8(&'a mut [u8]),
    U16(&'a mut [u16]),
}

impl Decoder {
    /// A decoder with the default [`Limits`] and no working memory yet.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A decoder with `limits`.
    #[must_use]
    pub fn with_limits(limits: Limits) -> Self {
        Self {
            limits,
            ..Self::default()
        }
    }

    /// The limits of this decoder.
    #[must_use]
    pub const fn limits(&self) -> &Limits {
        &self.limits
    }

    /// Replaces the limits, for the next decodes.
    pub fn set_limits(&mut self, limits: Limits) {
        self.limits = limits;
    }

    /// The colour conversion of this decoder's decodes ([`ColorConversion::None`] by default).
    #[must_use]
    pub const fn color_conversion(&self) -> ColorConversion {
        self.conversion
    }

    /// Sets the colour conversion of the next decodes: full size, reduced and regions alike.
    pub fn set_color_conversion(&mut self, conversion: ColorConversion) {
        self.conversion = conversion;
    }

    /// Frees the working memory kept from earlier decodes. The next decode allocates again.
    pub fn shrink(&mut self) {
        self.workspace = DecoderWorkspace::default();
    }

    /// Bytes of working memory kept for the next decode, as of the last one.
    #[must_use]
    pub const fn retained_bytes(&self) -> usize {
        self.workspace.retained_bytes()
    }

    /// Reads the headers of `data` ([`crate::read_header`]) and checks it against the limits.
    ///
    /// # Errors
    /// As [`crate::read_header`], and [`Error::LimitExceeded`] for an image the limits refuse.
    pub fn read_header(&self, data: &[u8]) -> Result<Header> {
        let header = crate::read_header(data)?;
        self.check_size(header.width, header.height)?;
        Ok(header)
    }

    /// The size of the picture that a decode of `data` at `reduce`, of `region` or all of the
    /// image, writes, and the samples of each pixel.
    ///
    /// # Errors
    /// As the decode functions, but for the buffer. An image with a size can still be
    /// [`Error::Unsupported`] for some of them: a region of samples deeper than 24 bits, or 16-bit
    /// output of components of different depths.
    pub fn output_size(
        &mut self,
        data: &[u8],
        reduce: u8,
        region: Option<Region>,
    ) -> Result<Decoded> {
        let mut decoder = self.open(data)?;
        let (header, format) = self.header_and_format(&decoder, false)?;
        if reduce > header.reductions {
            return Err(Error::InvalidRequest);
        }
        let roi = region.map_or_else(|| Rect::full(decoder.info().dimensions), Rect::from);
        let control = self.control()?;
        let plan = decoder.region_decode_plan_with_control(format, roi, reduce, &control)?;
        Ok(Decoded {
            width: plan.output_region.w,
            height: plan.output_region.h,
            components: header.components,
        })
    }

    /// Decodes `data` at full size (`reduce` 0) or at 1/2^`reduce` into `out`, as interleaved
    /// 8-bit samples (gray, RGB or RGBA after the components), rows `stride` bytes apart. Samples
    /// deeper than 8 bits are scaled down; subsampled components are replicated. The bytes
    /// between rows are left as they are; after an error, `out` may hold part of the picture.
    ///
    /// # Errors
    /// When the image is invalid or unsupported, larger than the [`Limits`], `reduce` is deeper
    /// than the image's levels ([`Header::reductions`]), or `out` or `stride` is too small;
    /// [`Error::Unsupported`] for a [`ColorConversion`] the image cannot take, or a reduction that
    /// leaves no sample (an image of one pixel between those of the reduced picture).
    pub fn decode_into(
        &mut self,
        data: &[u8],
        reduce: u8,
        out: &mut [u8],
        stride: usize,
    ) -> Result<Decoded> {
        self.decode(data, reduce, None, Out::U8(out), stride)
    }

    /// As [`Self::decode_into`], into 16-bit samples (`stride` in samples) in the components'
    /// native range, nothing scaled: a `b`-bit unsigned component gives `0..=2^b - 1` (an 8-bit
    /// one 0..=255), a signed one its value as two's complement; deeper than 16 bits, the value
    /// is clamped to 16 bits.
    ///
    /// # Errors
    /// As [`Self::decode_into`]; [`Error::Unsupported`] for components of different depths, and
    /// with [`ColorConversion::YcbcrToRgb`] for signed components or deeper than 16 bits.
    pub fn decode_into_u16(
        &mut self,
        data: &[u8],
        reduce: u8,
        out: &mut [u16],
        stride: usize,
    ) -> Result<Decoded> {
        self.decode(data, reduce, None, Out::U16(out), stride)
    }

    /// As [`Self::decode_into`], for `region` of the image only (full-resolution pixels; at a
    /// reduced resolution, the picture covers the reduced pixels it touches).
    ///
    /// # Errors
    /// As [`Self::decode_into`], and [`Error::InvalidRequest`] for a region that is empty or
    /// leaves the image.
    pub fn decode_region_into(
        &mut self,
        data: &[u8],
        reduce: u8,
        region: Region,
        out: &mut [u8],
        stride: usize,
    ) -> Result<Decoded> {
        self.decode(data, reduce, Some(region), Out::U8(out), stride)
    }

    /// As [`Self::decode_region_into`], into 16-bit samples (`stride` in samples).
    ///
    /// # Errors
    /// As [`Self::decode_region_into`].
    pub fn decode_region_into_u16(
        &mut self,
        data: &[u8],
        reduce: u8,
        region: Region,
        out: &mut [u16],
        stride: usize,
    ) -> Result<Decoded> {
        self.decode(data, reduce, Some(region), Out::U16(out), stride)
    }

    fn decode(
        &mut self,
        data: &[u8],
        reduce: u8,
        region: Option<Region>,
        out: Out<'_>,
        stride: usize,
    ) -> Result<Decoded> {
        let mut out = out;
        let lanes = LaneMemory::allowed();
        let mut result =
            self.decode_with_lanes(data, reduce, region, &mut out, stride, lanes.clone());
        // The lanes only make a decode faster: one refused with their memory runs without it, in
        // a workspace that the failure has emptied. Other limits would refuse it again.
        if lanes.was_used() && result.as_ref().is_err_and(|it| it.out_of_memory) {
            let scalar = LaneMemory::forbidden();
            result = self.decode_with_lanes(data, reduce, region, &mut out, stride, scalar);
        }
        result.map_err(|failure| failure.error)
    }

    /// [`Self::decode`] with the Tier-1 lanes that `lanes` allows.
    fn decode_with_lanes(
        &mut self,
        data: &[u8],
        reduce: u8,
        region: Option<Region>,
        out: &mut Out<'_>,
        stride: usize,
        lanes: LaneMemory,
    ) -> core::result::Result<Decoded, Failure> {
        #[cfg(test)]
        DECODES.set(DECODES.get() + 1);
        let mut decoder = self.open(data)?;
        let (header, format) = self.header_and_format(&decoder, matches!(out, Out::U16(_)))?;
        if reduce > header.reductions {
            return Err(Error::InvalidRequest.into());
        }
        let ycbcr = self.conversion == ColorConversion::YcbcrToRgb;
        if ycbcr && header.components != 3 {
            return Err(Error::Unsupported.into());
        }
        let request = Request {
            levels: reduce,
            region: region.map(Rect::from),
            ycbcr,
        };
        let control = J2kDecodeControl {
            lanes,
            ..self.control()?
        };
        let retain = usize::try_from(self.limits.max_retained).unwrap_or(usize::MAX);
        let (bytes, stride): (&mut [u8], usize) = match out {
            Out::U8(out) => (out, stride),
            Out::U16(out) => (
                bytemuck::cast_slice_mut(out),
                stride.checked_mul(2).ok_or(Error::InvalidBufferSize)?,
            ),
        };
        let written = decoder
            .decode_reusing(
                &mut self.workspace,
                request,
                bytes,
                stride,
                format,
                &control,
                retain,
            )
            .map_err(|error| Failure {
                out_of_memory: error.is_capacity_error(),
                error: refine(data, error.into()),
            })?;
        Ok(Decoded {
            width: written.w,
            height: written.h,
            components: header.components,
        })
    }

    /// Parses `data` and checks its size against the limits.
    fn open<'a>(&self, data: &'a [u8]) -> Result<J2kDecoder<'a>> {
        let decoder = J2kDecoder::new(data).map_err(|error| refine(data, error.into()))?;
        let (width, height) = decoder.info().dimensions;
        self.check_size(width, height)?;
        Ok(decoder)
    }

    fn check_size(&self, width: u32, height: u32) -> Result<()> {
        let limits = &self.limits;
        if width > limits.max_width
            || height > limits.max_height
            || u64::from(width) * u64::from(height) > limits.max_pixels
        {
            return Err(Error::LimitExceeded);
        }
        Ok(())
    }

    /// What the limits ask of one decode operation.
    fn control(&self) -> Result<J2kDecodeControl> {
        let memory = usize::try_from(self.limits.max_memory).unwrap_or(usize::MAX);
        Ok(J2kDecodeControl {
            max_working_memory_bytes: Some(NonZeroUsize::new(memory).ok_or(Error::LimitExceeded)?),
            ..J2kDecodeControl::default()
        })
    }

    /// The header of what `decoder` holds, and the pixel format its samples decode to.
    fn header_and_format(
        &self,
        decoder: &J2kDecoder<'_>,
        wide: bool,
    ) -> Result<(Header, PixelFormat)> {
        let header = Header::of(decoder.info());
        let format = match (header.components, wide) {
            (1, false) => PixelFormat::Gray8,
            (3, false) => PixelFormat::Rgb8,
            (4, false) => PixelFormat::Rgba8,
            (1, true) => PixelFormat::Gray16,
            (3, true) => PixelFormat::Rgb16,
            (4, true) => PixelFormat::Rgba16,
            _ => return Err(Error::Unsupported),
        };
        Ok((header, format))
    }
}

/// `error`, or [`Error::InvalidSignature`] when `data` is no JPEG 2000 at all.
pub(crate) fn refine(data: &[u8], error: Error) -> Error {
    const CODESTREAM: [u8; 2] = [0xFF, 0x4F];
    let known = data.starts_with(&CODESTREAM) || data.starts_with(&crate::boxes::JP2_SIGNATURE);
    if known || data.len() < CODESTREAM.len() || matches!(error, Error::LimitExceeded) {
        error
    } else {
        Error::InvalidSignature
    }
}

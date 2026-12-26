// SPDX-License-Identifier: MIT OR Apache-2.0

//! Decodes into the working memory of a [`crate::Decoder`], whatever the request.

use super::{J2kDecodeControl, J2kDecoder};
use crate::base::{PixelFormat, Rect};
use crate::codec::J2kError;
use crate::native::{CpuDecodeParallelism, DecoderContext, DecoderWorkspace};

/// What to decode of an image.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Request {
    /// Resolution levels dropped: the picture is 1/2^`levels` of the full size.
    pub(crate) levels: u8,
    /// A part of the image, in full-resolution pixels, or all of it.
    pub(crate) region: Option<Rect>,
    /// Whether the three components are Y, Cb and Cr to write as RGB8.
    pub(crate) ycbcr: bool,
}

impl J2kDecoder<'_> {
    /// Decodes `request` into `out`, with the allocations of `workspace`. The workspace is
    /// handed back with what this decode kept; when that is more than `retain_cap` bytes, or
    /// the decode failed, nothing is kept. Returns the rectangle written, in reduced pixels.
    pub(crate) fn decode_reusing(
        &mut self,
        workspace: &mut DecoderWorkspace,
        request: Request,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
        control: &J2kDecodeControl,
        retain_cap: usize,
    ) -> Result<Rect, J2kError> {
        // A new image replaces the context: select it before the workspace goes in
        if request.levels != 0 || request.region.is_some() {
            self.ensure_image_at_reduction_with_control(request.levels, control)?;
        }
        self.native_context = DecoderContext::from_workspace(core::mem::take(workspace));
        self.native_context
            .set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
        self.native_context.set_ycbcr(request.ycbcr);
        if self.native_context.holds_lane_memory() {
            control.lanes.record();
        }
        let result = self.decode_request(request, out, stride, fmt, control);
        let kept = self.native_context.retained_allocation_bytes();
        if result.is_err() || kept.is_ok_and(|bytes| bytes > retain_cap) || kept.is_err() {
            self.native_context.release_reusable_allocations();
        }
        // Parsed graphs borrow the image; this releases them, even after a failed decode
        *workspace = core::mem::take(&mut self.native_context).into_workspace();
        result
    }

    fn decode_request(
        &mut self,
        request: Request,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
        control: &J2kDecodeControl,
    ) -> Result<Rect, J2kError> {
        // Past an eighth, the picture is the region route's, the whole image as one region
        let region = match request.region {
            None if request.levels > 3 => Some(Rect::full(self.info.dimensions)),
            region => region,
        };
        if let Some(roi) = region {
            return self
                .decode_region_scaled_pow2_into_with_control(
                    out,
                    stride,
                    fmt,
                    roi,
                    request.levels,
                    control,
                )
                .map(|outcome| outcome.decoded);
        }
        if request.levels == 0 {
            return self
                .decode_into_cached_beside(out, stride, fmt, 0, control)
                .map(|outcome| outcome.decoded);
        }
        let image = self.cached_image()?;
        let dimensions = (image.width(), image.height());
        super::validate_buffer(dimensions, out.len(), stride, fmt)?;
        let route_request = crate::codec::decode::RouteRequest {
            fmt,
            budget: self.full_decode_planes_budget(),
            parallelism: self.native_context.cpu_decode_parallelism(),
            components: self.info.components,
            coded_bytes: self.bytes.len(),
            scale: match request.levels {
                1 => crate::base::Downscale::Half,
                2 => crate::base::Downscale::Quarter,
                _ => crate::base::Downscale::Eighth,
            },
        };
        let route = crate::codec::decode::full_image_route(image, route_request);
        let native_control = control.to_native();
        let (Some(image), native_context) = (self.image.as_ref(), &mut self.native_context) else {
            return Err(J2kError::internal_backend("internal image cache missing"));
        };
        native_context
            .with_operation_control(native_control, |context| {
                crate::codec::decode::decode_full_image_on_route(
                    image,
                    context,
                    out,
                    stride,
                    route_request,
                    &route,
                )
            })
            .map_err(|error| control.normalize_error(error))?;
        Ok(Rect::full(dimensions))
    }
}

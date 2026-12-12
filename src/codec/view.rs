// SPDX-License-Identifier: MIT OR Apache-2.0

use crate::base::{
    CompressedPayloadKind, CompressedTransferSyntax, Downscale, Info, PixelFormat, Rect,
};
use crate::codec::{
    DecodeSettings, J2kError, J2kReferenceGrid, J2kSupportInfo,
    backend::{Image, image as backend_image, inspect_info, inspect_info_from_image},
    decode::{
        J2kDecodeOutcome, PlanesBudget, RouteRequest, decode_full_image_on_route,
        decode_warnings_for_image, validate_buffer, validate_region,
    },
    parse::{parse_image_info_with_settings, parse_info},
};

mod completeness;
mod control;
mod deep_scale;
pub(crate) mod reuse;
pub(crate) use control::J2kDecodeControl;
pub(crate) mod plan;
mod rows;
pub(crate) use plan::J2kRegionDecodePlan;

#[allow(dead_code)]
/// Borrowed parse result for a JP2 or raw JPEG 2000 / HTJ2K codestream.
///
/// Use this when a caller wants to inspect metadata once and build a decoder
/// later without copying compressed tile bytes.
pub struct J2kView<'a> {
    bytes: &'a [u8],
    info: Info,
    reference_grid: J2kReferenceGrid,
    support_info: Option<J2kSupportInfo>,
    image: Option<Image<'a>>,
    settings: DecodeSettings,
    passthrough: Option<(CompressedTransferSyntax, CompressedPayloadKind)>,
}

impl<'a> J2kView<'a> {
    /// Parse container/codestream metadata into a borrowed view.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input is not a supported JP2/J2C/HTJ2K
    /// stream or when backend inspection rejects the codestream.
    pub fn parse(input: &'a [u8]) -> Result<Self, J2kError> {
        Self::parse_with_settings(input, DecodeSettings::default())
    }

    /// Parse container/codestream metadata with a per-image validation policy.
    ///
    /// [`DecodeSettings::default`] is strict. Explicit lenient mode is limited
    /// to the JP2/JPH metadata recoveries documented by
    /// [`DecodeSettings::lenient`].
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input is unsupported or malformed outside
    /// the selected policy's documented recovery boundary.
    pub fn parse_with_settings(
        input: &'a [u8],
        settings: DecodeSettings,
    ) -> Result<Self, J2kError> {
        Self::parse_with(input, settings, None)
    }

    fn parse_with(
        input: &'a [u8],
        settings: DecodeSettings,
        control: Option<&J2kDecodeControl>,
    ) -> Result<Self, J2kError> {
        let image = match control {
            None => backend_image(input, settings, None)?,
            Some(control) => {
                crate::codec::backend::image_for_operation(input, settings, 0, 0, Some(control))?
            }
        };
        let parsed = match control {
            None => parse_image_info_with_settings(input, settings),
            Some(control) => {
                crate::codec::parse::parse_image_info_with_control(input, settings, control, 0)
            }
        };
        // The settings' recoveries apply to this parse as to the image's, so
        // a recovered file has the metadata its decodes use. Its bytes are
        // not a passthrough candidate: they hold what was recovered from.
        let (info, support_info, passthrough) = match parsed {
            Ok(parsed) => {
                let support_info = parsed.into_support_info();
                // A partial codestream may be cut off, so its bytes are never
                // copied as a complete one.
                let passthrough = (!image.used_lenient_metadata_recovery()
                    && !settings.is_partial_codestream())
                .then_some((support_info.transfer_syntax, support_info.payload_kind));
                (support_info.info.clone(), Some(support_info), passthrough)
            }
            // A control's own stop is never a reason to fall back.
            Err(error)
                if !matches!(error, J2kError::Cancelled)
                    && should_fallback_to_backend_after_parse_error(
                        &error,
                        image.used_lenient_metadata_recovery(),
                    ) =>
            {
                (inspect_info_from_image(&image), None, None)
            }
            Err(error) => return Err(error),
        };
        Ok(Self {
            bytes: input,
            reference_grid: J2kReferenceGrid::of_native(&image, info.dimensions),
            info,
            support_info,
            image: Some(image),
            settings,
            passthrough,
        })
    }
}

/// JPEG 2000 / HTJ2K decoder with full-frame, ROI, and scaled output methods.
///
/// The decoder borrows compressed tile bytes and owns reusable native decode
/// context so repeated operations can avoid reparsing backend state.
pub struct J2kDecoder<'a> {
    bytes: &'a [u8],
    info: Info,
    reference_grid: J2kReferenceGrid,
    image: Option<Image<'a>>,
    image_reduction_levels: u8,
    source_max_reduction_levels: Option<u8>,
    preparation_cache_limit_bytes: usize,
    preparation_cache_stats: crate::base::CacheStats,
    settings: DecodeSettings,
    native_context: crate::native::DecoderContext<'a>,
    /// Set by [`Self::set_full_decode_planes_budget`]; see
    /// [`Self::full_decode_planes_budget`].
    full_decode_planes_budget: Option<usize>,
}

impl<'a> J2kDecoder<'a> {
    /// Inspect JP2/J2C/HTJ2K metadata without decoding pixels.
    ///
    /// # Errors
    /// Returns [`J2kError`] when the input cannot be parsed or inspected as a
    /// supported JPEG 2000 / HTJ2K image.
    pub fn inspect(input: &'a [u8]) -> Result<Info, J2kError> {
        match parse_info(input) {
            Ok(info) => Ok(info),
            Err(error) if should_retry_with_backend(&error) => inspect_info(input),
            Err(error) => Err(error),
        }
    }

    /// Create a decoder from compressed bytes.
    ///
    /// # Errors
    /// Returns [`J2kError`] for unsupported or malformed input.
    pub fn new(input: &'a [u8]) -> Result<Self, J2kError> {
        Self::from_view(J2kView::parse(input)?)
    }

    /// Create a decoder from a previously parsed [`J2kView`].
    ///
    /// # Errors
    /// Returns [`J2kError`] if the parsed view cannot be promoted to a decoder.
    pub fn from_view(view: J2kView<'a>) -> Result<Self, J2kError> {
        Ok(Self {
            bytes: view.bytes,
            info: view.info,
            reference_grid: view.reference_grid,
            image: view.image,
            image_reduction_levels: 0,
            source_max_reduction_levels: None,
            preparation_cache_limit_bytes: crate::native::DEFAULT_MAX_DECODE_BYTES,
            preparation_cache_stats: crate::base::CacheStats::default(),
            settings: view.settings,
            native_context: crate::native::DecoderContext::default(),
            full_decode_planes_budget: None,
        })
    }

    /// Header-derived image metadata.
    ///
    /// Its dimensions are the image area on the reference grid. When every
    /// component shares one sampling other than `(1, 1)`, decodes of the
    /// whole image produce the smaller grid those components lie on instead
    /// (see [`Self::decode_into`]).
    pub fn info(&self) -> &Info {
        &self.info
    }

    /// Where the image and its tiles lie on the JPEG 2000 reference grid.
    ///
    /// Reduced-resolution decodes cover the reduced samples whose
    /// reference-grid footprints overlap the request; build device plans
    /// with [`crate::codec::DeviceDecodePlan::for_reference_grid`] and this grid.
    #[must_use]
    pub const fn reference_grid(&self) -> J2kReferenceGrid {
        self.reference_grid
    }

    /// Decode the full image on its planned route into `out`, under
    /// `control`, beside `retained_capacity` codec-owned output bytes.
    pub(super) fn decode_into_cached_beside(
        &mut self,
        out: &mut [u8],
        stride: usize,
        fmt: PixelFormat,
        retained_capacity: usize,
        control: &J2kDecodeControl,
    ) -> Result<J2kDecodeOutcome, J2kError> {
        control.check_cancelled()?;
        let dimensions = self.full_image_dimensions()?;
        validate_buffer(dimensions, out.len(), stride, fmt)?;
        let budget = self.full_decode_planes_budget();
        let (Some(image), native_context) = (self.image.as_ref(), &mut self.native_context) else {
            return Err(J2kError::internal_backend("internal image cache missing"));
        };
        let request = RouteRequest {
            fmt,
            budget,
            parallelism: native_context.cpu_decode_parallelism(),
            components: self.info.components,
            coded_bytes: self.bytes.len(),
            scale: Downscale::None,
        };
        let native_control = control
            .to_native()
            .beside_retained_bytes(retained_capacity)
            .map_err(|error| control.native_error(error))?;
        let route = crate::codec::decode::full_image_route_beside(
            image,
            request,
            native_context
                .retained_allocation_bytes()
                .map_err(J2kError::from_native_decode_error)?,
            &native_control,
        );
        let decoded = native_context
            .with_operation_control(native_control, |context| {
                decode_full_image_on_route(image, context, out, stride, request, &route)
            })
            .map_err(|error| control.normalize_error(error));
        let warnings = decode_warnings_for_image(image);
        if route.streams() {
            // As after a region decode, release the decode buffers rather
            // than hold them while the decoder is idle.
            self.native_context = self.fresh_native_context();
        }
        self.trim_preparation_cache();
        decoded?;
        Ok(crate::base::DecodeOutcome::new(
            Rect::full(dimensions),
            warnings,
        ))
    }

    fn ensure_image(&mut self) -> Result<(), J2kError> {
        self.ensure_image_at_reduction(0)
    }

    /// The samples a full-resolution decode of the whole image writes: the
    /// image area, or the smaller grid of components that all share one
    /// sampling other than `(1, 1)`, which the native decoder produces.
    pub(super) fn full_image_dimensions(&mut self) -> Result<(u32, u32), J2kError> {
        self.ensure_image()?;
        let image = self.cached_image()?;
        Ok((image.width(), image.height()))
    }

    /// Select one cached native image at an exact level. Misses release prior
    /// image and execution owners before parsing, so no external live-byte
    /// snapshot is embedded in an image retained for a later operation.
    pub(super) fn ensure_image_at_reduction(&mut self, levels: u8) -> Result<(), J2kError> {
        self.ensure_image_at_reduction_with_control(levels, &J2kDecodeControl::default())
    }

    pub(super) fn ensure_image_at_reduction_with_control(
        &mut self,
        levels: u8,
        control: &J2kDecodeControl,
    ) -> Result<(), J2kError> {
        control.check_cancelled()?;
        let cap = crate::native::DEFAULT_MAX_DECODE_BYTES - control.working_baseline();
        let cached_bytes = self
            .image
            .as_ref()
            .and_then(|image| image.retained_allocation_bytes().ok());
        if self.image_reduction_levels == levels && cached_bytes.is_some_and(|bytes| bytes <= cap) {
            if !self
                .native_context
                .retained_allocation_bytes()
                .is_ok_and(|bytes| bytes.saturating_add(cached_bytes.unwrap_or(0)) <= cap)
            {
                self.native_context = self.fresh_native_context();
            }
            self.preparation_cache_stats.hits = self.preparation_cache_stats.hits.saturating_add(1);
            return Ok(());
        }
        self.native_context = self.fresh_native_context();
        self.clear_preparation_image();
        self.preparation_cache_stats.misses = self.preparation_cache_stats.misses.saturating_add(1);
        self.image = Some(crate::codec::backend::image_for_operation(
            self.bytes,
            self.settings,
            levels,
            0,
            Some(control),
        )?);
        self.image_reduction_levels = levels;
        if levels == 0 && self.info.tile_layout.is_none() {
            self.info = inspect_info_from_image(self.cached_image()?);
        }
        Ok(())
    }

    pub(super) fn cached_image(&self) -> Result<&Image<'a>, J2kError> {
        self.image
            .as_ref()
            .ok_or_else(|| J2kError::internal_backend("internal image cache missing"))
    }

    pub(super) fn source_max_reduction_levels_with_control(
        &mut self,
        control: &J2kDecodeControl,
    ) -> Result<u8, J2kError> {
        control.check_cancelled()?;
        if let Some(levels) = self.source_max_reduction_levels {
            return Ok(levels);
        }
        // Tile-header planning must not overlap a prior decode's retained
        // component or transform scratch outside its controlled baseline.
        self.native_context = self.fresh_native_context();
        self.ensure_image_at_reduction_with_control(0, control)?;
        let levels = self
            .cached_image()?
            .max_reduction_levels_with_operation_control(&control.to_native())
            .map_err(|error| control.native_error(error))?;
        self.source_max_reduction_levels = Some(levels);
        Ok(levels)
    }

    fn clear_preparation_image(&mut self) {
        if self.image.take().is_some() {
            self.preparation_cache_stats.evictions =
                self.preparation_cache_stats.evictions.saturating_add(1);
        }
    }

    pub(super) fn trim_preparation_cache(&mut self) {
        trim_image_cache(
            &mut self.image,
            self.preparation_cache_limit_bytes,
            &mut self.preparation_cache_stats,
        );
    }

    /// What a full-image decode's component planes may charge: the native
    /// decode budget, past which the planes decode is refused, with
    /// streaming wherever it was measured faster, or on one thread nearly as
    /// fast in far less memory, unless a test set a fixed budget.
    fn full_decode_planes_budget(&self) -> PlanesBudget {
        self.full_decode_planes_budget
            .map_or(PlanesBudget::Default, PlanesBudget::Fixed)
    }

    fn fresh_native_context(&self) -> crate::native::DecoderContext<'a> {
        let mut native_context = crate::native::DecoderContext::default();
        native_context.set_cpu_decode_parallelism(self.native_context.cpu_decode_parallelism());
        native_context.set_ycbcr(self.native_context.ycbcr());
        native_context
    }
}

fn trim_image_cache(
    image: &mut Option<Image<'_>>,
    limit: usize,
    stats: &mut crate::base::CacheStats,
) {
    if image.as_ref().is_some_and(|image| {
        image
            .retained_allocation_bytes()
            .map_or(true, |bytes| bytes > limit)
    }) {
        *image = None;
        stats.evictions = stats.evictions.saturating_add(1);
    }
}

fn should_retry_with_backend(error: &J2kError) -> bool {
    matches!(
        error,
        J2kError::InvalidMarker {
            marker: 0x50
                | 0x53
                | 0x55
                | 0x57
                | 0x58
                | 0x59
                | 0x5C
                | 0x5D
                | 0x5E
                | 0x5F
                | 0x60
                | 0x61
                | 0x63
                | 0x64
                | 0x91
                | 0x92,
            ..
        }
    )
}

fn should_fallback_to_backend_after_parse_error(
    error: &J2kError,
    used_lenient_metadata_recovery: bool,
) -> bool {
    should_retry_with_backend(error) || used_lenient_metadata_recovery
}

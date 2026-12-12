// SPDX-License-Identifier: MIT OR Apache-2.0

mod allocation;
mod boxes;
mod codestream;

use self::boxes::parse_jp2;
use self::codestream::{CodestreamInfo, parse_codestream};
use crate::base::{
    Colorspace, CompressedPayloadKind, CompressedTransferSyntax, Info, TileLayout, Unsupported,
};
use crate::codec::{
    DecodeSettings, J2kComponentInfo, J2kDecodeControl, J2kError, J2kFileMetadata, J2kSupportInfo,
};

pub(crate) fn parse_info(input: &[u8]) -> Result<Info, J2kError> {
    Ok(parse_image_info(input)?.info)
}

pub(crate) fn parse_image_info(input: &[u8]) -> Result<ParsedImageInfo, J2kError> {
    parse_image_info_with_settings(input, DecodeSettings::strict())
}

/// [`parse_image_info`] with the JP2/JPH metadata recoveries `settings`
/// allows a decode: the metadata of a lenient decode's recovered container.
/// Raw codestream parsing is strict under every setting.
pub(crate) fn parse_image_info_with_settings(
    input: &[u8],
    settings: DecodeSettings,
) -> Result<ParsedImageInfo, J2kError> {
    parse_image_info_with(input, settings, None)
}

/// [`parse_image_info_with_settings`] within one operation's working
/// allowance beside `live_bytes` it already holds, stopping at container
/// checkpoints when it is cancelled. Inspection allocations beyond the
/// allowance report the operation's cap.
pub(crate) fn parse_image_info_with_control(
    input: &[u8],
    settings: DecodeSettings,
    control: &J2kDecodeControl,
    live_bytes: usize,
) -> Result<ParsedImageInfo, J2kError> {
    control.check_cancelled()?;
    let parsed =
        parse_image_info_with(input, settings, Some((control, live_bytes))).map_err(|error| {
            match error {
                // Facade inspection charges the same default ceiling the working
                // allowance lowers; report it as that operation's resource limit.
                J2kError::Buffer(crate::base::BufferError::AllocationTooLarge {
                    requested,
                    cap: crate::base::DEFAULT_MAX_HOST_ALLOCATION_BYTES,
                    what,
                }) if control.working_baseline() != 0 => {
                    control.native_error(crate::native::DecodeError::AllocationTooLarge {
                        what,
                        requested,
                        cap: crate::native::DEFAULT_MAX_DECODE_BYTES,
                    })
                }
                error => control.normalize_error(error),
            }
        })?;
    control.check_cancelled()?;
    Ok(parsed)
}

fn parse_image_info_with(
    input: &[u8],
    settings: DecodeSettings,
    control: Option<(&J2kDecodeControl, usize)>,
) -> Result<ParsedImageInfo, J2kError> {
    if boxes::looks_like_jp2(input) {
        return parse_jp2(input, settings, control);
    }
    if codestream::looks_like_codestream(input) {
        let live_bytes = control.map_or(0, |(control, live_bytes)| {
            control.working_baseline().saturating_add(live_bytes)
        });
        let parsed = parse_codestream(input, live_bytes)?;
        let (info, transfer_syntax, components) = parsed.into_parts(None);
        return Ok(ParsedImageInfo {
            info,
            transfer_syntax,
            payload_kind: CompressedPayloadKind::Jpeg2000Codestream,
            components,
            file_metadata: None,
        });
    }
    Err(J2kError::Unsupported(Unsupported {
        what: "input is not a JP2 container or raw JPEG 2000 codestream",
    }))
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ParsedImageInfo {
    pub(crate) info: Info,
    pub(crate) transfer_syntax: CompressedTransferSyntax,
    pub(crate) payload_kind: CompressedPayloadKind,
    pub(crate) components: Vec<J2kComponentInfo>,
    pub(crate) file_metadata: Option<J2kFileMetadata>,
}

impl ParsedImageInfo {
    pub(crate) fn into_support_info(self) -> J2kSupportInfo {
        J2kSupportInfo {
            info: self.info,
            transfer_syntax: self.transfer_syntax,
            payload_kind: self.payload_kind,
            components: self.components,
            file_metadata: self.file_metadata,
        }
    }
}

fn infer_colorspace(components: u16, has_mct: bool, reversible: bool) -> Colorspace {
    match (components, has_mct, reversible) {
        (1, _, _) => Colorspace::SGray,
        (3, false, _) => Colorspace::Rgb,
        (3, true, false) => Colorspace::Ict,
        (3, true, true) => Colorspace::Rct,
        _ => Colorspace::IccTagged,
    }
}

#[derive(Debug)]
struct ParsedSiz {
    dimensions: (u32, u32),
    components: u16,
    bit_depth: u8,
    tile_layout: TileLayout,
    component_info: Vec<J2kComponentInfo>,
}

#[derive(Debug, Clone, Copy)]
struct ParsedCod {
    resolution_levels: u8,
    has_mct: bool,
    reversible: bool,
    high_throughput: bool,
}

impl CodestreamInfo {
    fn into_parts(
        self,
        colorspace: Option<Colorspace>,
    ) -> (Info, CompressedTransferSyntax, Vec<J2kComponentInfo>) {
        let Self { siz, cod } = self;
        let ParsedSiz {
            dimensions,
            components,
            bit_depth,
            tile_layout,
            component_info,
        } = siz;
        let info = Info {
            dimensions,
            components,
            colorspace: colorspace
                .unwrap_or_else(|| infer_colorspace(components, cod.has_mct, cod.reversible)),
            bit_depth,
            tile_layout: Some(tile_layout),
            coded_unit_layout: None,
            restart_interval: None,
            resolution_levels: cod.resolution_levels,
        };
        let transfer_syntax = match (cod.high_throughput, cod.reversible) {
            (false, true) => CompressedTransferSyntax::Jpeg2000Lossless,
            (false, false) => CompressedTransferSyntax::Jpeg2000Lossy,
            (true, true) => CompressedTransferSyntax::HtJpeg2000Lossless,
            (true, false) => CompressedTransferSyntax::HtJpeg2000Lossy,
        };
        (info, transfer_syntax, component_info)
    }
}

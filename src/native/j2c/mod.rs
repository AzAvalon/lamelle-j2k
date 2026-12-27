mod arithmetic_decoder;
pub(crate) mod bitplane;
pub(crate) mod build;
pub(crate) mod capabilities;
pub(crate) mod codestream;
mod completeness;
mod decode;
pub(crate) mod ht_block_decode;
pub(crate) mod ht_tables;
pub(crate) mod idwt;
pub(crate) mod mct;
mod mq;
mod partial;
mod progression;
pub(crate) mod quantize;
mod rect;
mod reversible_range;
mod roi;
mod segment;
mod tag_tree;
mod tile;
pub(crate) mod wavelets;
mod work;

use alloc::vec::Vec;

use super::jp2::ImageBoxes;
use super::jp2::colr::{ColorSpace, ColorSpecificationBox, EnumeratedColorspace};
use crate::native::error::{FormatError, MarkerError, Result, bail};
use crate::native::image::{ImageProperties, ImageSource};
use crate::native::j2c::codestream::markers;
use crate::native::reader::BitReader;
use crate::native::{DecodeSettings, Image, resolve_alpha_and_color_space};

use crate::native::math::{SIMD_WIDTH, SimdBuffer};
pub(crate) use codestream::Header;
pub(crate) use decode::LaneMemory;
pub(crate) use decode::is_capacity_error;
pub(crate) use decode::{CpuDecodeParallelism, DecoderContext, DecoderWorkspace};
pub(crate) use decode::{
    decode_rows_with_capacity_retry as decode_rows, full_decode_planes_floor, image_streams_rows,
    prepare_region_tiles, region_rows_plan,
};
pub(crate) use roi::output_grid_offset;
pub(crate) use segment::MAX_BITPLANE_COUNT;
pub(crate) use segment::directory::PacketDirectory;
pub(crate) use tile::{
    ParsedTiles, max_reduction_levels_with_control, tile_rect, validate_region_bitmap_layout,
};

pub(crate) struct ParsedCodestream<'a> {
    pub(crate) header: Header<'a>,
    pub(crate) data: &'a [u8],
}

/// The deepest sample precision at which reversible coding may run in `f32`,
/// the deepest samples an `f32` plane holds as whole numbers, and whether
/// reversible coding of a precision needs integers. They live in `j2k-types`,
/// with the reasoning, so the `j2k` facade routes on the same numbers;
/// `tests/reversible_exactness.rs` holds the reversible limit in place from
/// both sides.
pub(crate) use crate::types::{
    MAX_F32_PLANE_SAMPLE_BIT_DEPTH as MAX_F32_PLANE_PRECISION, reversible_coding_needs_integers,
};

#[derive(Debug)]
pub(crate) struct ComponentData {
    pub(crate) container: SimdBuffer<{ SIMD_WIDTH }>,
    pub(crate) integer_container: Option<Vec<i64>>,
    pub(crate) bit_depth: u8,
    pub(crate) signed: bool,
}

crate::native::move_only::assert_move_only!(ComponentData);

pub(crate) fn parse<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
    exact_reduction_levels: Option<u8>,
) -> Result<Image<'a>> {
    parse_with_retained_baseline(stream, settings, 0, exact_reduction_levels)
}

pub(crate) fn parse_with_retained_baseline<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
) -> Result<Image<'a>> {
    parse_with_control(
        stream,
        settings,
        retained_baseline_bytes,
        exact_reduction_levels,
        &crate::native::DecodeOperationControl::default(),
    )
}

pub(crate) fn parse_with_control<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
    control: &crate::native::DecodeOperationControl,
) -> Result<Image<'a>> {
    control.check()?;
    let mut strict_settings = *settings;
    strict_settings.strict = true;
    let parsed_codestream = parse_raw_with_control(
        stream,
        &strict_settings,
        retained_baseline_bytes,
        exact_reduction_levels,
        control,
    )?;
    let header = &parsed_codestream.header;
    // Raw codestreams do not carry JP2 channel definitions. Keep the
    // conventional grayscale/RGB assumptions for 1- and 3-component images,
    // but preserve two-component data as independent channels instead of
    // forcing it through grayscale validation.
    let (cs, enumerated_value) = match header.component_infos.len() {
        1 => (
            ColorSpace::Enumerated(EnumeratedColorspace::Greyscale),
            Some(17),
        ),
        2 => (ColorSpace::Unknown, None),
        _ => (ColorSpace::Enumerated(EnumeratedColorspace::Srgb), Some(16)),
    };

    let color_specification = ColorSpecificationBox {
        method: u8::from(enumerated_value.is_some()),
        enumerated_value,
        color_space: cs,
    };
    let boxes = ImageBoxes::try_with_synthetic_color_specification(
        header,
        color_specification,
        retained_baseline_bytes,
    )?;

    let mut color = resolve_alpha_and_color_space(
        &boxes,
        &parsed_codestream.header,
        &strict_settings,
        retained_baseline_bytes,
        false,
    )?;
    color.used_lenient_metadata_recovery = false;
    let properties = ImageProperties::new(boxes, *settings, color);
    if retained_baseline_bytes == 0 {
        Image::from_parsed_parts(
            ImageSource::new(stream, parsed_codestream.data),
            parsed_codestream.header,
            properties,
        )
    } else {
        Image::from_parsed_parts_with_retained_baseline(
            ImageSource::new(stream, parsed_codestream.data),
            parsed_codestream.header,
            properties,
            retained_baseline_bytes,
        )
    }
}

pub(crate) fn parse_raw_with_control<'a>(
    stream: &'a [u8],
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    exact_reduction_levels: Option<u8>,
    control: &crate::native::DecodeOperationControl,
) -> Result<ParsedCodestream<'a>> {
    control.check()?;
    let mut reader = BitReader::with_cancellation(stream, control.cancellation());

    if settings.partial_codestream && !partial::header_is_present(stream, 2, markers::SOT) {
        // A partial codestream needs its main header in full.
        bail!(FormatError::TruncatedAt {
            offset: stream.len(),
            segment: "codestream main header",
        });
    }
    let marker = reader.read_marker()?;
    if marker != markers::SOC {
        bail!(MarkerError::Expected("SOC"));
    }

    let mut header = codestream::read_header(&mut reader, settings, retained_baseline_bytes, None)?;
    let code_stream_data = reader.tail().ok_or(FormatError::MissingCodestream)?;

    if let Some(levels) = exact_reduction_levels {
        // Tile coding overrides can lengthen the main defaults. Inspect their
        // effective ladders only when the main header cannot admit the request.
        let main_maximum = header
            .component_infos
            .iter()
            .map(codestream::ComponentInfo::num_decomposition_levels)
            .min()
            .ok_or(crate::native::ValidationError::InvalidComponentMetadata)?;
        if levels > main_maximum {
            let retained = retained_baseline_bytes
                .checked_add(codestream::allocation::retained_header_bytes(&header)?)
                .ok_or(crate::native::ValidationError::ImageTooLarge)?;
            if levels
                > max_reduction_levels_with_control(code_stream_data, &header, retained, control)?
            {
                bail!(crate::native::DecodingError::UnsupportedFeature(
                    "requested reduction exceeds the codestream resolution ladder",
                ));
            }
        }
        codestream::apply_reduction_to_size(&mut header.size_data, levels)?;
        header.skipped_resolution_levels = levels;
    }

    Ok(ParsedCodestream {
        header,
        data: code_stream_data,
    })
}

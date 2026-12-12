// SPDX-License-Identifier: MIT OR Apache-2.0

//! Container color metadata and channel-order resolution.

use alloc::vec::Vec;

use super::ColorSpace;
use super::icc::resolve_icc_color_space;
use crate::native::error::bail;
use crate::native::image::DecodeOwnerBudget;
use crate::native::j2c::{ComponentData, Header};
use crate::native::jp2::cdef::{ChannelAssociation, ChannelDefinitionBox, ChannelType};
use crate::native::jp2::colr::EnumeratedColorspace;
use crate::native::jp2::{self, ImageBoxes};
use crate::native::{
    DEFAULT_MAX_DECODE_BYTES, DecodeSettings, FormatError, Result, ValidationError,
    try_reserve_decode_elements, try_resize_decode_elements,
};

const BITS_PER_ASSOCIATION_WORD: usize = 64;

/// The color interpretation of an image's codestream components.
pub(crate) struct ResolvedColor {
    pub(crate) color_space: ColorSpace,
    pub(crate) has_alpha: bool,
    /// Whether one of the documented lenient metadata recoveries was used.
    pub(crate) used_lenient_metadata_recovery: bool,
    /// Trailing codestream components beyond the color (and alpha) channels
    /// that no channel definition describes. ISO/IEC 15444-1 I.5.3.6 leaves
    /// such components to the application; decoded output omits them.
    pub(crate) ignored_components: usize,
}

/// Resolve the color space and alpha channel of `boxes` over `header`'s
/// components. `declared_color` is whether `boxes` carry the file's own
/// color specification rather than one synthesized for a raw codestream.
pub(crate) fn resolve_alpha_and_color_space(
    boxes: &ImageBoxes,
    header: &Header<'_>,
    settings: &DecodeSettings,
    retained_baseline_bytes: usize,
    declared_color: bool,
) -> Result<ResolvedColor> {
    let mut num_components = header.component_infos.len();
    if settings.resolve_palette_indices
        && let Some(palette_box) = &boxes.palette
    {
        num_components = palette_box.columns.len();
    }

    let mut has_alpha = boxes.channel_definition.as_ref().is_some_and(|cdef| {
        cdef.channel_definitions.iter().any(|definition| {
            matches!(
                definition.channel_type,
                ChannelType::Opacity | ChannelType::PremultipliedOpacity
            )
        })
    });

    let mut color_space = if !settings.resolve_palette_indices && boxes.palette.is_some() {
        has_alpha = false;
        ColorSpace::Gray
    } else {
        let retained_container_bytes =
            crate::native::image::retained_container_metadata_bytes(header, boxes)?
                .checked_add(retained_baseline_bytes)
                .ok_or(ValidationError::ImageTooLarge)?;
        if retained_container_bytes > DEFAULT_MAX_DECODE_BYTES {
            return Err(ValidationError::ImageTooLarge.into());
        }
        get_color_space(boxes, num_components, retained_container_bytes)?
    };

    let actual_num_components = header.component_infos.len();
    let mut used_lenient_metadata_recovery = false;
    let mut ignored_components = 0;
    let declared_channels = usize::from(color_space.num_channels()) + usize::from(has_alpha);
    if boxes.palette.is_none() && actual_num_components != declared_channels {
        if !settings.strict
            && actual_num_components == usize::from(color_space.num_channels()) + 1
            && !has_alpha
        {
            has_alpha = true;
            used_lenient_metadata_recovery = true;
        } else if declared_color
            && boxes.channel_definition.is_none()
            && declares_color_space(boxes)
            && actual_num_components > declared_channels
        {
            // Without a channel definition, the components after those of
            // the declared color space are unspecified (ISO/IEC 15444-1
            // I.5.3.6), not a reason to reinterpret the color space.
            ignored_components = actual_num_components - declared_channels;
        } else if actual_num_components == 1 || (actual_num_components == 2 && has_alpha) {
            color_space = ColorSpace::Gray;
        } else if actual_num_components == 3 {
            color_space = ColorSpace::RGB;
        } else if actual_num_components == 4 {
            color_space = if has_alpha {
                ColorSpace::RGB
            } else {
                ColorSpace::CMYK
            };
        } else {
            color_space = ColorSpace::Unknown {
                num_channels: u16::try_from(actual_num_components)
                    .map_err(|_| ValidationError::TooManyChannels)?,
            };
        }
    }

    Ok(ResolvedColor {
        color_space,
        has_alpha,
        used_lenient_metadata_recovery,
        ignored_components,
    })
}

/// Whether the primary color specification names a color space, as an
/// enumerated value or an ICC profile, rather than leaving it unknown.
fn declares_color_space(boxes: &ImageBoxes) -> bool {
    matches!(
        boxes
            .primary_color_specification()
            .map(|specification| &specification.color_space),
        Some(jp2::colr::ColorSpace::Enumerated(_) | jp2::colr::ColorSpace::Icc(_))
    )
}

fn get_color_space(
    boxes: &ImageBoxes,
    num_components: usize,
    retained_container_bytes: usize,
) -> Result<ColorSpace> {
    match boxes
        .primary_color_specification()
        .map_or(&jp2::colr::ColorSpace::Unknown, |specification| {
            &specification.color_space
        }) {
        jp2::colr::ColorSpace::Enumerated(enumerated) => match enumerated {
            EnumeratedColorspace::Cmyk => Ok(ColorSpace::CMYK),
            EnumeratedColorspace::Srgb
            | EnumeratedColorspace::EsRgb
            | EnumeratedColorspace::Sycc => Ok(ColorSpace::RGB),
            // ROMM RGB samples as they are: colour management is the caller's
            EnumeratedColorspace::RommRgb => Ok(ColorSpace::RGB),
            EnumeratedColorspace::Greyscale => Ok(ColorSpace::Gray),
            _ => Err(FormatError::Unsupported.into()),
        },
        jp2::colr::ColorSpace::Icc(profile) => {
            Ok(resolve_icc_color_space(profile, retained_container_bytes)?
                .unwrap_or(ColorSpace::RGB))
        }
        jp2::colr::ColorSpace::Unknown => Ok(match num_components {
            1 => ColorSpace::Gray,
            3 => ColorSpace::RGB,
            4 => ColorSpace::CMYK,
            _ => ColorSpace::Unknown {
                num_channels: u16::try_from(num_components).unwrap_or(u16::MAX),
            },
        }),
    }
}

pub(crate) fn validate_and_reorder_channels(
    cdef: &ChannelDefinitionBox,
    components: &mut Vec<ComponentData>,
    retained_image_bytes: usize,
) -> Result<()> {
    let component_count = components.len();
    if cdef.channel_definitions.len() != component_count {
        bail!(ValidationError::InvalidChannelDefinition);
    }

    let word_count = component_count.div_ceil(BITS_PER_ASSOCIATION_WORD);
    let mut validation_budget =
        DecodeOwnerBudget::for_components(retained_image_bytes, components, components.capacity())?;
    validation_budget.include_elements::<u64>(word_count)?;
    let mut seen = Vec::new();
    try_resize_decode_elements(&mut seen, word_count, 0_u64)?;
    validation_budget.include_capacity_overage::<u64>(word_count, seen.capacity())?;
    for definition in &cdef.channel_definitions {
        let index = usize::from(definition.channel_index);
        if index >= component_count {
            bail!(ValidationError::InvalidChannelDefinition);
        }
        let word = index / BITS_PER_ASSOCIATION_WORD;
        let mask = 1_u64 << (index % BITS_PER_ASSOCIATION_WORD);
        if seen[word] & mask != 0 {
            bail!(ValidationError::InvalidChannelDefinition);
        }
        seen[word] |= mask;
    }
    seen.fill(0);
    for definition in &cdef.channel_definitions {
        if let ChannelAssociation::Colour(association) = definition.association {
            let Some(index) = association.checked_sub(1).map(usize::from) else {
                bail!(ValidationError::InvalidChannelDefinition);
            };
            if index >= component_count {
                bail!(ValidationError::InvalidChannelDefinition);
            }
            let word = index / BITS_PER_ASSOCIATION_WORD;
            let mask = 1_u64 << (index % BITS_PER_ASSOCIATION_WORD);
            if seen[word] & mask != 0 {
                bail!(ValidationError::InvalidChannelDefinition);
            }
            seen[word] |= mask;
        }
    }
    drop(seen);

    let mut reorder_budget =
        DecodeOwnerBudget::for_components(retained_image_bytes, components, components.capacity())?;
    reorder_budget.include_elements::<usize>(component_count)?;
    reorder_budget.include_elements::<usize>(component_count)?;
    let mut source_order = Vec::new();
    let mut destination_by_source = Vec::new();
    try_reserve_decode_elements(&mut source_order, component_count)?;
    reorder_budget.include_capacity_overage::<usize>(component_count, source_order.capacity())?;
    try_resize_decode_elements(&mut destination_by_source, component_count, 0_usize)?;
    reorder_budget
        .include_capacity_overage::<usize>(component_count, destination_by_source.capacity())?;
    source_order.extend(0..component_count);
    source_order.sort_unstable_by_key(|&entry_idx| {
        let definition = &cdef.channel_definitions[entry_idx];
        (
            channel_association_sort_key(definition.association),
            definition.channel_index,
        )
    });
    for entry_idx in &mut source_order {
        *entry_idx = usize::from(cdef.channel_definitions[*entry_idx].channel_index);
    }
    for (destination, &source) in source_order.iter().enumerate() {
        destination_by_source[source] = destination;
    }
    drop(source_order);

    for source in 0..component_count {
        while destination_by_source[source] != source {
            let destination = destination_by_source[source];
            components.swap(source, destination);
            destination_by_source.swap(source, destination);
        }
    }
    Ok(())
}

/// Undo premultiplied alpha in source code values.
///
/// `components` hold the colour channels followed by one whole-image alpha,
/// all unsigned on one sampling grid. Each colour sample is divided by the
/// normalized opacity and clamped to its own range; with `sycc`, chroma is
/// associated about its mid-range zero. At zero opacity the straight colour
/// is zero, which for sYCC chroma is the mid-range value.
pub(crate) fn unassociate_alpha(components: &mut [ComponentData], sycc: bool) -> Result<()> {
    let Some((alpha, colour)) = components.split_last_mut() else {
        bail!(ValidationError::InvalidChannelDefinition);
    };
    if alpha.signed
        || colour
            .iter()
            .any(|component| component.signed || component.container.len() != alpha.container.len())
    {
        bail!(crate::native::DecodingError::UnsupportedFeature(
            "premultiplied alpha unassociation requires unsigned samples on one sampling grid"
        ));
    }
    let alpha_max = component_max(alpha.bit_depth);
    for (index, component) in colour.iter_mut().enumerate() {
        let max = component_max(component.bit_depth);
        // The same chroma offset the sYCC conversion subtracts.
        let zero = if sycc && index > 0 {
            component_max(component.bit_depth.saturating_sub(1)) + 1.0
        } else {
            0.0
        };
        for (sample, &opacity) in component.container.iter_mut().zip(alpha.container.iter()) {
            // Scale before dividing by the raw opacity, so that exact
            // half-way quotients stay exact in f32 and round as expected.
            *sample = if opacity > 0.0 {
                ((*sample - zero) * alpha_max / opacity + zero).clamp(0.0, max)
            } else {
                zero
            };
        }
        // Exact integer shadows hold the associated values; drop them.
        component.integer_container = None;
    }
    Ok(())
}

#[allow(
    clippy::cast_precision_loss,
    reason = "JPEG 2000 colour samples are converted in f32 like the colour transforms"
)]
fn component_max(bit_depth: u8) -> f32 {
    ((1_u64 << u32::from(bit_depth.min(63))) - 1) as f32
}

const fn channel_association_sort_key(association: ChannelAssociation) -> u16 {
    match association {
        ChannelAssociation::Colour(index) => index,
        ChannelAssociation::WholeImage | ChannelAssociation::Unspecified => u16::MAX,
    }
}

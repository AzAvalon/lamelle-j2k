// SPDX-License-Identifier: MIT OR Apache-2.0

//! JPEG 2000 color metadata, conversion, packing, and decoded output values.

mod allocation;
mod cielab;
mod icc;
mod metadata;
mod output_planes;
mod packing;
mod palette;
mod sycc;
mod types;
pub(crate) mod ycbcr;

pub(crate) use metadata::{
    ResolvedColor, resolve_alpha_and_color_space, unassociate_alpha, validate_and_reorder_channels,
};
pub(crate) use output_planes::{ComponentPlane, ComponentRowSink, DecodedComponents};
pub(crate) use packing::{
    interleave_and_convert_after_mct, round_to_u8, validate_interleaved_output_buffer,
};
pub(crate) use packing::{rgb8_pack, rgb8_pixel};
pub(crate) use palette::resolve_palette_indices;
pub(crate) use types::{Bitmap, ColorSpace, RawBitmap};

use crate::native::Result;
use crate::native::jp2::DecodedImage;
use crate::native::jp2::colr::EnumeratedColorspace;
use crate::native::math::{Level, dispatch};

pub(crate) fn convert_color_space(image: &mut DecodedImage<'_, '_>, bit_depth: u8) -> Result<()> {
    if let Some(crate::native::jp2::colr::ColorSpace::Enumerated(enumerated)) = &image
        .boxes
        .primary_color_specification()
        .map(|information| &information.color_space)
    {
        match enumerated {
            EnumeratedColorspace::Sycc => {
                dispatch!(Level::new(), simd => {
                    sycc::sycc_to_rgb(simd, image.decoded_components, bit_depth)
                })?;
            }
            EnumeratedColorspace::CieLab(cielab) => {
                dispatch!(Level::new(), simd => {
                    cielab::cielab_to_rgb(simd, image.decoded_components, bit_depth, cielab)
                })?;
            }
            _ => {}
        }
    }
    Ok(())
}

// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec::Vec;

use super::super::build::Decomposition;
use super::super::codestream::WaveletTransform;
use super::super::decode::DecompositionStorage;
use super::banded::{filter_2d_banded, filter_2d_banded_from_bands, use_banded};
use super::horizontal::filter_horizontal_codestream;
use super::interleave::{interleave_samples, interleave_samples_into};
use super::model::{IDWTInput, IDWTTempOutput};
use super::vertical::filter_vertical_codestream;
use crate::native::error::DecodingError;
use crate::native::{
    HtCodeBlockDecoder, J2kIdwtBand, J2kIdwtNormalization, J2kRect, J2kSingleDecompositionIdwtJob,
    J2kWaveletTransform, Result, checked_decode_usize_product2, try_resize_decode_elements,
};

#[allow(
    clippy::too_many_arguments,
    reason = "the level driver keeps both IDWT buffers, the band scratch, backend hook, and optional fused output shift explicit"
)]
pub(super) fn apply_level(
    input: IDWTInput<'_>,
    target: &mut Vec<f32>,
    band_scratch: &mut Vec<f32>,
    decomposition: &Decomposition,
    transform: WaveletTransform,
    storage: &DecompositionStorage<'_>,
    backend: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
    final_shift: crate::native::j2c::mct::SampleShift,
) -> Result<(IDWTTempOutput, bool)> {
    let handled = if let Some(backend) = backend.as_deref_mut() {
        let required_len = checked_decode_usize_product2(
            decomposition.rect.width() as usize,
            decomposition.rect.height() as usize,
        )?;
        try_resize_decode_elements(target, required_len, 0.0)?;
        let job = single_decomposition_job(input, decomposition, storage, transform);
        let normalization = match transform {
            WaveletTransform::Reversible53 => J2kIdwtNormalization::Standard,
            WaveletTransform::Irreversible97 => J2kIdwtNormalization::OpenJpegCodestream,
        };
        backend
            .decode_single_decomposition_idwt_with_normalization(job, normalization, target)
            .map_err(|_| DecodingError::CodeBlockDecodeFailure)?
    } else {
        false
    };

    if handled {
        Ok((
            IDWTTempOutput {
                rect: decomposition.rect,
            },
            false,
        ))
    } else if use_banded(
        decomposition.rect.width() as usize,
        decomposition.rect.height() as usize,
    ) {
        let output = filter_2d_banded(
            input,
            decomposition,
            target,
            band_scratch,
            transform,
            storage,
            parallel,
            final_shift,
        )?;
        Ok((
            output,
            !matches!(final_shift, crate::native::j2c::mct::SampleShift::Copy),
        ))
    } else {
        Ok((
            filter_2d(input, target, decomposition, transform, storage)?,
            false,
        ))
    }
}

/// CPU reconstruction into a previous component's initialized dead prefix.
/// Keep this separate from the ordinary vector and accelerator path.
pub(super) fn apply_level_into(
    input: IDWTInput<'_>,
    target: &mut [f32],
    band_scratch: &mut Vec<f32>,
    decomposition: &Decomposition,
    transform: WaveletTransform,
    storage: &DecompositionStorage<'_>,
    parallel: bool,
) -> Result<IDWTTempOutput> {
    let rect = decomposition.rect;
    let len = checked_decode_usize_product2(rect.width() as usize, rect.height() as usize)?;
    let target = &mut target[..len];
    if use_banded(rect.width() as usize, rect.height() as usize) {
        let band = |index: usize| {
            &storage.coefficients[storage.sub_bands[decomposition.sub_bands[index]]
                .coefficients
                .clone()]
        };
        filter_2d_banded_from_bands(
            rect,
            [input.coefficients, band(0), band(1), band(2)],
            target,
            band_scratch,
            transform,
            super::OPENJPEG_NORMALIZED_HIGH_PASS_F32,
            parallel,
        )?;
    } else {
        interleave_samples_into(input, decomposition, target, storage);
        if rect.width() > 0 && rect.height() > 0 {
            filter_horizontal_codestream(target, rect, transform);
            filter_vertical_codestream(target, rect, transform);
        }
    }
    Ok(IDWTTempOutput { rect })
}

fn single_decomposition_job<'a>(
    input: IDWTInput<'a>,
    decomposition: &'a Decomposition,
    storage: &'a DecompositionStorage<'a>,
    transform: WaveletTransform,
) -> J2kSingleDecompositionIdwtJob<'a> {
    let hl = &storage.sub_bands[decomposition.sub_bands[0]];
    let lh = &storage.sub_bands[decomposition.sub_bands[1]];
    let hh = &storage.sub_bands[decomposition.sub_bands[2]];
    J2kSingleDecompositionIdwtJob {
        rect: J2kRect::from(decomposition.rect),
        transform: J2kWaveletTransform::from(transform),
        ll: J2kIdwtBand {
            rect: J2kRect::from(input.rect),
            coefficients: input.coefficients,
        },
        hl: J2kIdwtBand {
            rect: J2kRect::from(hl.rect),
            coefficients: &storage.coefficients[hl.coefficients.clone()],
        },
        lh: J2kIdwtBand {
            rect: J2kRect::from(lh.rect),
            coefficients: &storage.coefficients[lh.coefficients.clone()],
        },
        hh: J2kIdwtBand {
            rect: J2kRect::from(hh.rect),
            coefficients: &storage.coefficients[hh.coefficients.clone()],
        },
    }
}

/// The `2D_SR` procedure illustrated in Figure F.6.
pub(super) fn filter_2d(
    // The LL sub band of the given decomposition level.
    input: IDWTInput<'_>,
    coefficients: &mut Vec<f32>,
    decomposition: &Decomposition,
    transform: WaveletTransform,
    storage: &DecompositionStorage<'_>,
) -> Result<IDWTTempOutput> {
    // First interleave all sub-bands into a single buffer.
    interleave_samples(input, decomposition, coefficients, storage)?;

    if decomposition.rect.width() > 0 && decomposition.rect.height() > 0 {
        // The buffer may hold more samples than this level; filter only its own.
        let level_len = checked_decode_usize_product2(
            decomposition.rect.width() as usize,
            decomposition.rect.height() as usize,
        )?;
        let coefficients = &mut coefficients[..level_len];
        filter_horizontal_codestream(coefficients, decomposition.rect, transform);
        filter_vertical_codestream(coefficients, decomposition.rect, transform);
    }

    Ok(IDWTTempOutput {
        rect: decomposition.rect,
    })
}

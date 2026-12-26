// SPDX-License-Identifier: MIT OR Apache-2.0

//! Shared 8-bit sample conversion and interleaved packing policy.

use crate::native::error::{ColorError, bail};
use crate::native::j2c::ComponentData;
use crate::native::j2c::mct::DeferredMct;
use crate::native::jp2::DecodedImage;
use crate::native::math::{self, Level, Simd, dispatch};
use crate::native::{DecodingError, Result, ValidationError};

pub(crate) fn validate_interleaved_output_buffer(
    image: &DecodedImage<'_, '_>,
    buf: &[u8],
) -> Result<()> {
    let required_len = interleaved_output_len(image)?;
    if buf.len() < required_len {
        bail!(DecodingError::OutputBufferTooSmall);
    }
    Ok(())
}

fn interleaved_output_len(image: &DecodedImage<'_, '_>) -> Result<usize> {
    let Some(first) = image.decoded_components.first() else {
        bail!(DecodingError::CodeBlockDecodeFailure);
    };
    first
        .container
        .truncated()
        .len()
        .checked_mul(image.decoded_components.len())
        .ok_or(ValidationError::ImageTooLarge.into())
}

#[derive(Clone, Copy)]
struct SampleConversionPolicy {
    uniform_bit_depth: Option<u8>,
}

impl SampleConversionPolicy {
    fn for_components(components: &[ComponentData]) -> Result<Self> {
        let Some(first) = components.first() else {
            bail!(DecodingError::CodeBlockDecodeFailure);
        };
        let uniform_bit_depth = components
            .iter()
            .all(|component| component.bit_depth == first.bit_depth)
            .then_some(first.bit_depth);
        Ok(Self { uniform_bit_depth })
    }

    const fn uses_direct_8_bit(self) -> bool {
        matches!(self.uniform_bit_depth, Some(8))
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::cast_precision_loss,
        clippy::inline_always,
        reason = "pixel samples are rounded and intentionally quantized to the stable 8-bit output format; inlined into the dispatched packing loops (see `math`)"
    )]
    #[inline(always)]
    fn quantize(self, component: &ComponentData, sample: f32) -> u8 {
        if self.uses_direct_8_bit() {
            return round_to_u8(sample);
        }
        let source_max = ((1_u64 << u32::from(component.bit_depth)) - 1) as f32;
        math::round_f32((sample / source_max) * f32::from(u8::MAX)) as u8
    }
}

#[derive(Clone, Copy)]
struct SampleWindow {
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    row_stride: usize,
}

impl SampleWindow {
    const fn full(sample_count: usize) -> Self {
        Self {
            x: 0,
            y: 0,
            width: sample_count,
            height: 1,
            row_stride: sample_count,
        }
    }

    fn required_output_len(self, channels: usize) -> Result<usize> {
        self.width
            .checked_mul(self.height)
            .and_then(|samples| samples.checked_mul(channels))
            .ok_or(ValidationError::ImageTooLarge.into())
    }

    fn validate(self, components: &[ComponentData], output_len: usize) -> Result<()> {
        if output_len < self.required_output_len(components.len())? {
            bail!(DecodingError::OutputBufferTooSmall);
        }
        let row_end = self
            .y
            .checked_add(self.height)
            .ok_or(ValidationError::ImageTooLarge)?;
        let required_samples = if self.width == 0 || self.height == 0 {
            0
        } else {
            row_end
                .checked_sub(1)
                .and_then(|row| row.checked_mul(self.row_stride))
                .and_then(|base| base.checked_add(self.x))
                .and_then(|start| start.checked_add(self.width))
                .ok_or(ValidationError::ImageTooLarge)?
        };
        if components
            .iter()
            .any(|component| component.container.truncated().len() < required_samples)
        {
            bail!(DecodingError::CodeBlockDecodeFailure);
        }
        Ok(())
    }
}

fn interleave_window(
    components: &[ComponentData],
    policy: SampleConversionPolicy,
    window: SampleWindow,
    buf: &mut [u8],
) -> Result<()> {
    dispatch!(Level::new(), simd => interleave_window_at(simd, components, policy, window, buf))
}

/// [`interleave_window`] at the dispatched SIMD level (see `math`).
#[allow(
    clippy::inline_always,
    reason = "inlined into each SIMD dispatch target"
)]
#[inline(always)]
fn interleave_window_at<S: Simd>(
    _simd: S,
    components: &[ComponentData],
    policy: SampleConversionPolicy,
    window: SampleWindow,
    buf: &mut [u8],
) -> Result<()> {
    window.validate(components, buf.len())?;
    let mut output = buf.iter_mut();
    let row_end = window
        .y
        .checked_add(window.height)
        .ok_or(ValidationError::ImageTooLarge)?;
    let column_end = window
        .x
        .checked_add(window.width)
        .ok_or(ValidationError::ImageTooLarge)?;
    for row in window.y..row_end {
        let row_base = row
            .checked_mul(window.row_stride)
            .ok_or(ValidationError::ImageTooLarge)?;
        for column in window.x..column_end {
            let index = row_base
                .checked_add(column)
                .ok_or(ValidationError::ImageTooLarge)?;
            for component in components {
                let destination = output.next().ok_or(DecodingError::OutputBufferTooSmall)?;
                *destination = policy.quantize(component, component.container[index]);
            }
        }
    }
    Ok(())
}

/// [`interleave_and_convert`] after a decode that left its inverse MCT to
/// the pack: 8-bit RGB fuses it with the pack, other outputs apply it first.
/// With `ycbcr`, the three components are Y, Cb and Cr, turned to RGB as
/// they are packed (see `crate::native::ycbcr`).
pub(crate) fn interleave_and_convert_after_mct(
    image: &mut DecodedImage<'_, '_>,
    buf: &mut [u8],
    mct: Option<DeferredMct>,
    first_ll: &[f32],
    scratch: [&mut [f32]; 2],
    parallel: bool,
    ycbcr: bool,
) -> Result<()> {
    let Some(mct) = mct else {
        return interleave_and_convert(image, buf, ycbcr);
    };
    let components = &mut *image.decoded_components;
    let policy = SampleConversionPolicy::for_components(components)?;
    let fused = components.len() == 3 && policy.uses_direct_8_bit();
    let len = components[0].container.truncated().len();
    if fused {
        SampleWindow::full(len).validate(components, buf.len())?;
    }
    let [s0, s1, s2, ..] = components.as_mut_slice() else {
        bail!(ColorError::Mct);
    };
    if fused {
        let planes = [s0, s1, s2].map(|component| &mut component.container[..len]);
        return mct.pack_rgb8(
            planes,
            first_ll,
            scratch,
            &mut buf[..3 * len],
            parallel,
            rgb8_pack(ycbcr),
        );
    }
    mct.apply(
        (
            &mut s0.container[..],
            &mut s1.container[..],
            &mut s2.container[..],
        ),
        parallel,
    )?;
    interleave_and_convert(image, buf, ycbcr)
}

/// The decoded components interleaved into `buf` as 8-bit samples; with
/// `ycbcr`, three components of Y, Cb and Cr turned to RGB.
pub(crate) fn interleave_and_convert(
    image: &mut DecodedImage<'_, '_>,
    buf: &mut [u8],
    ycbcr: bool,
) -> Result<()> {
    let components = &mut *image.decoded_components;
    let num_components = components.len();
    let policy = SampleConversionPolicy::for_components(components)?;
    let sample_count = components[0].container.truncated().len();
    let window = SampleWindow::full(sample_count);
    window.validate(components, buf.len())?;

    if policy.uses_direct_8_bit() && num_components == 3 {
        let [c0, c1, c2] = [0, 1, 2].map(|index| &components[index].container[..sample_count]);
        rgb8_pack(ycbcr)([c0, c1, c2], buf);
        return Ok(());
    } else if policy.uses_direct_8_bit() && num_components <= 4 {
        dispatch!(Level::new(), simd => pack_direct_8_bit_at(
            simd,
            components,
            policy,
            sample_count,
            buf,
        ))?;
    } else {
        interleave_window(components, policy, window, buf)?;
    }
    if ycbcr && num_components == 3 {
        // Components of other depths than 8 bits: no fused pack for them.
        for pixel in buf[..3 * sample_count].as_chunks_mut::<3>().0 {
            *pixel = super::ycbcr::ycbcr_to_rgb(*pixel);
        }
    }
    Ok(())
}

/// The 8-bit fast path of [`interleave_and_convert`] for one, two or four
/// components, at the dispatched SIMD level (see `math`). RGB packs through
/// [`pack_rgb8`].
#[allow(
    clippy::inline_always,
    reason = "inlined into each SIMD dispatch target"
)]
#[inline(always)]
fn pack_direct_8_bit_at<S: Simd>(
    _simd: S,
    components: &[ComponentData],
    policy: SampleConversionPolicy,
    sample_count: usize,
    buf: &mut [u8],
) -> Result<()> {
    let num_components = components.len();
    let mut output_iter = buf.iter_mut();
    match num_components {
        // Gray-scale. The plane's SIMD padding past its samples is not
        // output: a caller's longer buffer keeps its bytes there.
        1 => {
            for (output, input) in output_iter.zip(
                components[0].container[..sample_count]
                    .iter()
                    .map(|sample| policy.quantize(&components[0], *sample)),
            ) {
                *output = input;
            }
        }
        // Gray-scale with alpha.
        2 => {
            let c0 = &components[0];
            let c1 = &components[1];

            let c0 = &c0.container[..sample_count];
            let c1 = &c1.container[..sample_count];

            for i in 0..sample_count {
                *output_iter.next().unwrap() = policy.quantize(&components[0], c0[i]);
                *output_iter.next().unwrap() = policy.quantize(&components[1], c1[i]);
            }
        }
        // RGBA or CMYK.
        4 => {
            let c0 = &components[0];
            let c1 = &components[1];
            let c2 = &components[2];
            let c3 = &components[3];

            let c0 = &c0.container[..sample_count];
            let c1 = &c1.container[..sample_count];
            let c2 = &c2.container[..sample_count];
            let c3 = &c3.container[..sample_count];

            for i in 0..sample_count {
                *output_iter.next().unwrap() = policy.quantize(&components[0], c0[i]);
                *output_iter.next().unwrap() = policy.quantize(&components[1], c1[i]);
                *output_iter.next().unwrap() = policy.quantize(&components[2], c2[i]);
                *output_iter.next().unwrap() = policy.quantize(&components[3], c3[i]);
            }
        }
        _ => bail!(ValidationError::TooManyChannels),
    }
    Ok(())
}

/// Pack 8-bit RGB planes as interleaved bytes, rounded and saturated.
pub fn pack_rgb8(planes: [&[f32]; 3], output: &mut [u8]) {
    dispatch!(Level::new(), simd => pack_rgb8_at::<false, _>(simd, planes, output));
}

/// [`pack_rgb8`] of Y, Cb and Cr planes, each pixel turned to RGB on its rounded 8-bit samples
/// in the same registers (see `crate::native::ycbcr`).
pub fn pack_ycbcr_rgb8(planes: [&[f32]; 3], output: &mut [u8]) {
    dispatch!(Level::new(), simd => pack_rgb8_at::<true, _>(simd, planes, output));
}

/// [`pack_rgb8`], or [`pack_ycbcr_rgb8`] when `ycbcr`.
pub(crate) fn rgb8_pack(ycbcr: bool) -> fn([&[f32]; 3], &mut [u8]) {
    if ycbcr { pack_ycbcr_rgb8 } else { pack_rgb8 }
}

/// [`pack_rgb8`] (or with `YCBCR` [`pack_ycbcr_rgb8`]) at the dispatched SIMD level (see
/// `math`): an indexed loop over whole pixels, which LLVM vectorizes. On x86-64 whole blocks of
/// eight pixels are packed by hand first, which measured faster there.
#[allow(
    clippy::inline_always,
    reason = "inlined into each SIMD dispatch target"
)]
#[inline(always)]
fn pack_rgb8_at<const YCBCR: bool, S: Simd>(simd: S, [r, g, b]: [&[f32]; 3], output: &mut [u8]) {
    let len = (output.len() / 3).min(r.len()).min(g.len()).min(b.len());
    if simd.wide_pack_rgb8::<YCBCR>([r, g, b], &mut output[..3 * len]) {
        return;
    }
    // Whole blocks of eight pixels on vectors, then the rest.
    let blocks = len / 8;
    for (block, out) in output[..24 * blocks]
        .as_chunks_mut::<24>()
        .0
        .iter_mut()
        .enumerate()
    {
        let at = 8 * block;
        let lanes = [r, g, b].map(|plane| math::f32x8::from_slice(simd, &plane[at..]));
        math::f32x8::store_rgb8_as::<YCBCR>(lanes, out);
    }
    let start = 8 * blocks;
    let pixels = output.as_chunks_mut::<3>().0;
    for i in start..len {
        pixels[i] = rgb8_pixel::<YCBCR>([r[i], g[i], b[i]]);
    }
}

/// One pixel of [`pack_rgb8`], or with `YCBCR` of [`pack_ycbcr_rgb8`]: the scalar reference.
#[allow(
    clippy::inline_always,
    reason = "inlined into the dispatched packing loops"
)]
#[inline(always)]
pub(crate) fn rgb8_pixel<const YCBCR: bool>(samples: [f32; 3]) -> [u8; 3] {
    let bytes = samples.map(round_to_u8);
    if YCBCR {
        super::ycbcr::ycbcr_to_rgb(bytes)
    } else {
        bytes
    }
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::inline_always,
    reason = "8-bit samples are rounded and saturated to the stable 8-bit output format; inlined into the dispatched packing loops"
)]
#[inline(always)]
pub(crate) fn round_to_u8(sample: f32) -> u8 {
    math::round_f32(sample) as u8
}

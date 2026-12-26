//! The irreversible multi-component transformation, as specified in
//! Annex G.2 and G.3.

use super::codestream::{ComponentInfo, Header, WaveletTransform};
use super::decode::TileDecodeContext;
use super::idwt::{LastLevel, pack_last_level};
use crate::math::mct;
use crate::native::color::rgb8_pixel;
use crate::native::error::{ColorError, DecodingError, Result, bail, err};
use crate::native::math::{
    Level, Simd, dispatch, f32x8, floor_f32, mul_add, round_ties_even_then_add,
};
use crate::native::{HtCodeBlockDecoder, J2kInverseMctJob, J2kWaveletTransform};

/// Apply the inverse multi-component transform, as specified in G.2 and G.3.
/// `parallel` lets the CPU transform run on the Rayon pool.
pub(crate) fn apply_inverse(
    tile_ctx: &mut TileDecodeContext,
    component_infos: &[ComponentInfo],
    header: &Header<'_>,
    backend: &mut Option<&mut dyn HtCodeBlockDecoder>,
    parallel: bool,
) -> Result<()> {
    if tile_ctx.channel_data.len() < 3 {
        return if header.strict {
            err!(ColorError::Mct)
        } else {
            Ok(())
        };
    }

    let round_irreversible_output = tile_ctx.round_irreversible_output;
    let (s, _) = tile_ctx.channel_data.split_at_mut(3);
    let [s0, s1, s2] = s else { unreachable!() };

    let transform = component_infos[0].wavelet_transform();

    if transform != component_infos[1].wavelet_transform()
        || component_infos[1].wavelet_transform() != component_infos[2].wavelet_transform()
    {
        bail!(ColorError::Mct);
    }

    if s0.container.len() != s1.container.len() || s1.container.len() != s2.container.len() {
        bail!(ColorError::Mct);
    }

    if s0.integer_container.is_some()
        || s1.integer_container.is_some()
        || s2.integer_container.is_some()
    {
        return apply_inverse_i64(
            transform,
            s0,
            s1,
            s2,
            [
                component_infos[0].unsigned_level_shift_i64(),
                component_infos[1].unsigned_level_shift_i64(),
                component_infos[2].unsigned_level_shift_i64(),
            ],
        );
    }

    let addends = [
        component_infos[0].unsigned_level_shift(),
        component_infos[1].unsigned_level_shift(),
        component_infos[2].unsigned_level_shift(),
    ];
    let output = DeferredMct::new(transform, addends, round_irreversible_output);

    if tile_ctx.defer_mct && backend.is_none() {
        tile_ctx.deferred_mct = Some(DeferredMct {
            last_level: tile_ctx.fused_last_level.take(),
            ycbcr: tile_ctx.ycbcr,
            ..output
        });
        return Ok(());
    }

    let handled = if output.rounding.is_some() {
        false
    } else if let Some(backend) = backend.as_deref_mut() {
        backend.decode_inverse_mct(J2kInverseMctJob {
            transform: J2kWaveletTransform::from(transform),
            plane0: &mut s0.container,
            plane1: &mut s1.container,
            plane2: &mut s2.container,
            addend0: output.addends[0],
            addend1: output.addends[1],
            addend2: output.addends[2],
        })?
    } else {
        false
    };

    let planes = (
        &mut s0.container[..],
        &mut s1.container[..],
        &mut s2.container[..],
    );
    // Centered output never goes to the backend, so its rounding always runs
    // with the CPU transform.
    if !handled {
        transform_planes(transform, planes, output.addends, output.rounding, parallel);
    }

    Ok(())
}

/// The CPU transform [`apply_inverse`] applies to the first three planes,
/// on one row of each: `component_infos` are those it receives.
pub(crate) fn apply_inverse_rows(
    component_infos: &[ComponentInfo],
    round_irreversible_output: bool,
    rows: (&mut [f32], &mut [f32], &mut [f32]),
) {
    DeferredMct::for_rows(component_infos, round_irreversible_output).transform_chunk(rows);
}

/// [`apply_inverse_rows`] for reversible rows whose `f32` inverse RCT the
/// samples' bounds don't show exact: the transform in integers. Each
/// component's samples come from `wide` when given, which holds those `f32`
/// can't, else from its row, whose samples are integers `f32` holds. The
/// outputs, level shift added, round to `f32` once.
pub(crate) fn apply_inverse_rct_rows_exact<T: Copy + Into<i64>>(
    component_infos: &[ComponentInfo],
    (red, green, blue): (&mut [f32], &mut [f32], &mut [f32]),
    wide: [Option<&[T]>; 3],
) {
    let shifts = [
        component_infos[0].unsigned_level_shift_i64(),
        component_infos[1].unsigned_level_shift_i64(),
        component_infos[2].unsigned_level_shift_i64(),
    ];
    #[allow(
        clippy::cast_possible_truncation,
        reason = "the row samples are integers f32 holds"
    )]
    let sample = |row: &[f32], wide: Option<&[T]>, index: usize| {
        wide.and_then(|wide| wide.get(index).copied())
            .map_or(row[index] as i64, Into::into)
    };
    for index in 0..red.len().min(green.len()).min(blue.len()) {
        let luma = sample(red, wide[0], index);
        let blue_difference = sample(green, wide[1], index);
        let red_difference = sample(blue, wide[2], index);
        let g = luma - floor_div_i64(red_difference + blue_difference, 4);
        #[allow(
            clippy::cast_precision_loss,
            reason = "outputs past 2^24 round; every integer output clamps them"
        )]
        {
            red[index] = (red_difference + g + shifts[0]) as f32;
            green[index] = (g + shifts[1]) as f32;
            blue[index] = (blue_difference + g + shifts[2]) as f32;
        }
    }
}

/// Samples per plane in one chunk: three planes' worth stays in cache
/// between the transform and the rounding.
const MCT_CHUNK: usize = 1 << 14;

/// The CPU inverse transform of the first three planes that
/// [`apply_inverse`] left to the RGB8 pack of a plain colour image.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DeferredMct {
    transform: WaveletTransform,
    addends: [f32; 3],
    rounding: Option<[f32; 3]>,
    /// The last IDWT level the decode also left to the pack: each plane
    /// holds its sub-bands rather than samples.
    last_level: Option<LastLevel>,
    /// Whether the fused pack turns the transformed samples, Y, Cb and Cr,
    /// to RGB (see `crate::native::ycbcr`).
    ycbcr: bool,
}

/// Samples per plane in one fused pack chunk: the three planes' scratch
/// stays small on the stack and in L1, and chunks are multiples of the SIMD
/// width (see [`transform_planes`]).
const PACK_CHUNK: usize = 1 << 10;

impl DeferredMct {
    /// The transform [`apply_inverse_rows`] applies to rows of
    /// `component_infos`, for a streamed decode to pack its rows with.
    pub(crate) fn for_rows(
        component_infos: &[ComponentInfo],
        round_irreversible_output: bool,
    ) -> Self {
        let addends = [
            component_infos[0].unsigned_level_shift(),
            component_infos[1].unsigned_level_shift(),
            component_infos[2].unsigned_level_shift(),
        ];
        Self::new(
            component_infos[0].wavelet_transform(),
            addends,
            round_irreversible_output,
        )
    }

    /// The inverse transform of samples decoded with `transform`, then
    /// their level shifts `addends`, rounding centered 9/7 output to whole
    /// numbers before the shift when `round_irreversible_output`.
    pub(crate) fn new(
        transform: WaveletTransform,
        addends: [f32; 3],
        round_irreversible_output: bool,
    ) -> Self {
        let centered_output =
            round_irreversible_output && transform == WaveletTransform::Irreversible97;
        Self {
            transform,
            addends: if centered_output { [0.0; 3] } else { addends },
            rounding: centered_output.then_some(addends),
            last_level: None,
            ycbcr: false,
        }
    }

    /// This transform, its fused pack turning Y, Cb, Cr to RGB when `ycbcr`.
    pub(crate) const fn with_ycbcr(self, ycbcr: bool) -> Self {
        Self { ycbcr, ..self }
    }

    /// Whether [`Self::pack_ict_rgb8_rows`] packs rows: this build fuses the
    /// transform into the RGB8 pack for 9/7 samples (see [`Self::pack_rgb8`]).
    pub(crate) fn fuses_rgb8_pack(self) -> bool {
        self.transform == WaveletTransform::Irreversible97
    }

    /// Transform `rows` and pack them as RGB8 into `output` in one pass,
    /// reading the rows only, as the fused pack of [`Self::pack_rgb8`]
    /// does; with the same expressions as [`Self::transform_chunk`] and the
    /// standard RGB8 pack, so the bytes are theirs. Only where
    /// [`Self::fuses_rgb8_pack`]; otherwise nothing is written.
    pub(crate) fn pack_ict_rgb8_rows(self, rows: [&[f32]; 3], output: &mut [u8]) {
        if self.fuses_rgb8_pack() {
            self.pack_ict_rgb8(rows, output);
        }
    }

    /// Transform one row of each of the three components and pack it as
    /// RGB8 into `output`: through the fused ICT pack where this build has
    /// one (see [`Self::fuses_rgb8_pack`]), which only reads the rows,
    /// otherwise transformed in place and packed by `pack`, which must be
    /// the standard RGB8 pack where the fused one exists. Both routes finish
    /// their rows here: the planes' last level as it reconstructs them (see
    /// [`Self::pack_rgb8`]) and the streamed IDWT's rows.
    #[allow(
        clippy::inline_always,
        reason = "the row finish inlines into the planes' dispatched row streamer"
    )]
    #[inline(always)]
    pub(crate) fn pack_rgb8_row(
        self,
        [r, g, b]: [&mut [f32]; 3],
        output: &mut [u8],
        pack: impl Fn([&[f32]; 3], &mut [u8]),
    ) {
        if self.fuses_rgb8_pack() {
            self.pack_ict_rgb8_rows([r, g, b], output);
        } else {
            self.transform_chunk((&mut *r, &mut *g, &mut *b));
            pack([r, g, b], output);
        }
    }

    /// Transform the planes in place, as [`apply_inverse`] would have. Planes
    /// that hold a last level's sub-bands are left to [`Self::pack_rgb8`].
    pub(crate) fn apply(
        self,
        planes: (&mut [f32], &mut [f32], &mut [f32]),
        parallel: bool,
    ) -> Result<()> {
        if self.last_level.is_some() {
            bail!(DecodingError::IncompletePlaneStore);
        }
        transform_planes(
            self.transform,
            planes,
            self.addends,
            self.rounding,
            parallel,
        );
        Ok(())
    }

    /// Transform the planes chunk by chunk and pack each chunk as RGB8 with
    /// `pack` while it is in cache, where [`Self::apply`] transforms the
    /// whole planes and the pack reads them again. On the pool each chunk is
    /// transformed in scratch, so the planes are not written back: the
    /// workers share memory bandwidth. One thread transforms in place, which
    /// costs less than the copy. With a last level, the planes hold its
    /// high bands and the next component's LL band, with `first_ll` kept
    /// separately. Each reconstructed row is transformed and packed. On
    /// hosted ARM64 and x86-64 with SIMD, 9/7 rows take the fused ICT pack
    /// instead of `pack`, so `pack` must be the standard RGB8 pack there.
    pub(crate) fn pack_rgb8(
        self,
        [r, g, b]: [&mut [f32]; 3],
        first_ll: &[f32],
        scratch: [&mut [f32]; 2],
        output: &mut [u8],
        parallel: bool,
        pack: impl Fn([&[f32]; 3], &mut [u8]) + Sync,
    ) -> Result<()> {
        if let Some(level) = self.last_level {
            let planes = [&*r, &*g, &*b];
            return pack_last_level(
                level,
                planes,
                first_ll,
                scratch,
                output,
                parallel,
                |rows, output| self.pack_rgb8_row(rows, output, &pack),
            );
        }

        let _ = parallel;
        let chunks = r.chunks_mut(PACK_CHUNK).zip(g.chunks_mut(PACK_CHUNK));
        let outputs = output.chunks_mut(3 * PACK_CHUNK);
        for (output, ((s0, s1), s2)) in outputs.zip(chunks.zip(b.chunks_mut(PACK_CHUNK))) {
            self.pack_rgb8_row([s0, s1, s2], output, &pack);
        }
        Ok(())
    }

    /// Retain the transform's FMA and rounding boundaries while writing RGB8
    /// directly, at the dispatched SIMD level (see `math`). A separate
    /// indexed loop lets LLVM combine the conversion and interleaved stores
    /// without the streaming DWT's surrounding control flow. Kept out of line
    /// so the per-row closure of [`Self::pack_rgb8`] stays small enough to
    /// inline into the dispatched row streamer; an outlined closure loses the
    /// dispatch's target features.
    #[inline(never)]
    fn pack_ict_rgb8(self, planes: [&[f32]; 3], output: &mut [u8]) {
        match (self.rounding.is_some(), self.ycbcr) {
            (true, false) => {
                dispatch!(Level::new(), simd => self.pack_ict_rgb8_at::<true, false, _>(simd, planes, output));
            }
            (false, false) => {
                dispatch!(Level::new(), simd => self.pack_ict_rgb8_at::<false, false, _>(simd, planes, output));
            }
            (true, true) => {
                dispatch!(Level::new(), simd => self.pack_ict_rgb8_at::<true, true, _>(simd, planes, output));
            }
            (false, true) => {
                dispatch!(Level::new(), simd => self.pack_ict_rgb8_at::<false, true, _>(simd, planes, output));
            }
        }
    }

    /// The loop of [`Self::pack_ict_rgb8`]: [`apply_inner_impl`]'s 9/7
    /// expressions, then [`round_centered_and_shift`] for centered output,
    /// then the standard RGB8 pack's rounding and saturating cast (and with
    /// `YCBCR` the conversion of `crate::native::ycbcr`).
    #[allow(
        clippy::inline_always,
        reason = "RGB8 samples use the same rounding and saturating cast as the standard pack; inlined into each SIMD dispatch target"
    )]
    #[cfg_attr(not(target_arch = "wasm32"), inline(always))]
    #[cfg_attr(target_arch = "wasm32", inline(never))]
    fn pack_ict_rgb8_at<const CENTERED: bool, const YCBCR: bool, S: Simd>(
        self,
        simd: S,
        [luma, cb, cr]: [&[f32]; 3],
        output: &mut [u8],
    ) {
        let len = (output.len() / 3)
            .min(luma.len())
            .min(cb.len())
            .min(cr.len());
        let shift = self.rounding.unwrap_or([0.0; 3]);
        if simd.wide_ict_rgb8::<CENTERED, YCBCR>(
            [luma, cb, cr],
            self.addends,
            shift,
            &mut output[..3 * len],
        ) {
            return;
        }
        // Whole blocks of eight pixels on vectors, then the rest.
        let start =
            self.pack_ict_rgb8_blocks::<CENTERED, YCBCR, S>(simd, [luma, cb, cr], output, len);
        let pixels = output.as_chunks_mut::<3>().0;
        for index in start..len {
            let mut red = mul_add(cr[index], mct::ICT_INV_R_CR, luma[index]) + self.addends[0];
            let mut green = mul_add(
                cr[index],
                mct::ICT_INV_G_CR,
                mul_add(cb[index], mct::ICT_INV_G_CB, luma[index]),
            ) + self.addends[1];
            let mut blue = mul_add(cb[index], mct::ICT_INV_B_CB, luma[index]) + self.addends[2];
            if CENTERED {
                red = round_ties_even_then_add(red, shift[0]);
                green = round_ties_even_then_add(green, shift[1]);
                blue = round_ties_even_then_add(blue, shift[2]);
            }
            pixels[index] = rgb8_pixel::<YCBCR>([red, green, blue]);
        }
    }

    /// The whole blocks of eight among the first `len` pixels of
    /// [`Self::pack_ict_rgb8_at`], eight at a time, with its expressions.
    /// Returns how many pixels it packed.
    #[allow(
        clippy::inline_always,
        reason = "inlined into each SIMD dispatch target"
    )]
    #[inline(always)]
    fn pack_ict_rgb8_blocks<const CENTERED: bool, const YCBCR: bool, S: Simd>(
        self,
        simd: S,
        [luma, cb, cr]: [&[f32]; 3],
        output: &mut [u8],
        len: usize,
    ) -> usize {
        let splat = |value| f32x8::splat(simd, value);
        let (red_cr, green_cr, green_cb, blue_cb) = (
            splat(mct::ICT_INV_R_CR),
            splat(mct::ICT_INV_G_CR),
            splat(mct::ICT_INV_G_CB),
            splat(mct::ICT_INV_B_CB),
        );
        let level = self.addends.map(splat);
        let shift = self.rounding.unwrap_or([0.0; 3]).map(splat);
        let blocks = len / 8;
        let (luma, cb, cr) = (&luma[..8 * blocks], &cb[..8 * blocks], &cr[..8 * blocks]);
        let outputs = output[..24 * blocks].as_chunks_mut::<24>().0;
        for (block, out) in outputs.iter_mut().enumerate() {
            let at = 8 * block;
            let y = f32x8::from_slice(simd, &luma[at..]);
            let b = f32x8::from_slice(simd, &cb[at..]);
            let r = f32x8::from_slice(simd, &cr[at..]);
            let mut red = r.mul_add(red_cr, y) + level[0];
            let mut green = r.mul_add(green_cr, b.mul_add(green_cb, y)) + level[1];
            let mut blue = b.mul_add(blue_cb, y) + level[2];
            if CENTERED {
                red = red.round_ties_even() + shift[0];
                green = green.round_ties_even() + shift[1];
                blue = blue.round_ties_even() + shift[2];
            }
            f32x8::store_rgb8_as::<YCBCR>([red, green, blue], out);
        }
        8 * blocks
    }

    pub(crate) fn transform_chunk(self, planes: (&mut [f32], &mut [f32], &mut [f32])) {
        transform_planes(self.transform, planes, self.addends, self.rounding, false);
    }
}

/// The CPU inverse transform, then (for centered 9/7 output) the rounding
/// and level shift, chunk by chunk so each chunk makes one trip to memory.
/// Chunks are multiples of the SIMD width, so every sample sees the same
/// operations as a whole-plane pass. `parallel` runs the chunks on the pool.
fn transform_planes(
    transform: WaveletTransform,
    (s0, s1, s2): (&mut [f32], &mut [f32], &mut [f32]),
    addends: [f32; 3],
    rounding: Option<[f32; 3]>,
    parallel: bool,
) {
    let run = |s0: &mut [f32], s1: &mut [f32], s2: &mut [f32]| {
        apply_inner(transform, s0, s1, s2, addends);
        if let Some(shift) = rounding {
            round_centered_and_shift(s0, shift[0]);
            round_centered_and_shift(s1, shift[1]);
            round_centered_and_shift(s2, shift[2]);
        }
    };

    let _ = parallel;
    let chunks = s0.chunks_mut(MCT_CHUNK).zip(s1.chunks_mut(MCT_CHUNK));
    for ((s0, s1), s2) in chunks.zip(s2.chunks_mut(MCT_CHUNK)) {
        run(s0, s1, s2);
    }
}

/// The output step of one decoded component's samples: its level shift,
/// after rounding to whole numbers for centered output.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum SampleShift {
    Copy,
    Add(f32),
    RoundThenAdd(f32),
}

impl SampleShift {
    /// The step that adds `addend`, rounding first when `round`.
    pub(crate) fn new(addend: f32, round: bool) -> Self {
        if round {
            Self::RoundThenAdd(addend)
        } else if addend != 0.0 {
            Self::Add(addend)
        } else {
            Self::Copy
        }
    }

    /// The step for samples decoded with `transform`: centered 9/7 output
    /// rounds when `round_irreversible_output`.
    pub(crate) fn for_transform(
        addend: f32,
        transform: WaveletTransform,
        round_irreversible_output: bool,
    ) -> Self {
        Self::new(
            addend,
            round_irreversible_output && transform == WaveletTransform::Irreversible97,
        )
    }

    /// Transform `samples` in place, as [`Self::copy`] would.
    #[inline]
    pub(crate) fn apply(self, samples: &mut [f32]) {
        match self {
            Self::Copy => {}
            Self::Add(addend) => {
                for sample in samples {
                    *sample += addend;
                }
            }
            Self::RoundThenAdd(addend) => round_centered_and_shift(samples, addend),
        }
    }

    /// Write the transformed `input` to `output`, of the same length.
    pub(crate) fn copy(self, input: &[f32], output: &mut [f32]) {
        match self {
            Self::Copy => output.copy_from_slice(input),
            Self::Add(addend) => {
                for (output, &input) in output.iter_mut().zip(input) {
                    *output = input + addend;
                }
            }
            Self::RoundThenAdd(addend) => dispatch!(Level::new(), _simd => {
                for (output, &input) in output.iter_mut().zip(input) {
                    *output = round_ties_even_then_add(input, addend);
                }
            }),
        }
    }
}

/// Round every sample to the nearest integer, ties to even, then add
/// `addend`: the centered output step of 9/7 samples.
pub(crate) fn round_centered_and_shift(samples: &mut [f32], addend: f32) {
    dispatch!(Level::new(), simd => round_centered_and_shift_at(simd, samples, addend));
}

/// [`round_centered_and_shift`] at the dispatched SIMD level (see `math`).
/// On x86-64 whole blocks of eight are rounded by hand first, which measured
/// faster there than LLVM's vectorization of the loop.
#[allow(
    clippy::inline_always,
    reason = "inlined into each SIMD dispatch target"
)]
#[inline(always)]
fn round_centered_and_shift_at<S: Simd>(simd: S, samples: &mut [f32], addend: f32) {
    let shift = f32x8::splat(simd, addend);
    let (chunks, rest) = samples.as_chunks_mut::<8>();
    for chunk in chunks {
        (f32x8::from_slice(simd, chunk).round_ties_even() + shift).store(chunk);
    }
    for sample in rest {
        *sample = round_ties_even_then_add(*sample, addend);
    }
}

fn apply_inverse_i64(
    transform: WaveletTransform,
    s0: &mut super::ComponentData,
    s1: &mut super::ComponentData,
    s2: &mut super::ComponentData,
    addends: [i64; 3],
) -> Result<()> {
    if transform != WaveletTransform::Reversible53 {
        bail!(ColorError::Mct);
    }

    let (Some(y0), Some(y1), Some(y2)) = (
        s0.integer_container.as_mut(),
        s1.integer_container.as_mut(),
        s2.integer_container.as_mut(),
    ) else {
        bail!(ColorError::Mct);
    };
    if y0.len() != y1.len() || y1.len() != y2.len() {
        bail!(ColorError::Mct);
    }

    for ((y0, y1), y2) in y0.iter_mut().zip(y1.iter_mut()).zip(y2.iter_mut()) {
        let src0 = *y0;
        let src1 = *y1;
        let src2 = *y2;
        let green = src0 - floor_div_i64(src2 + src1, 4);
        *y0 = src2 + green + addends[0];
        *y1 = green + addends[1];
        *y2 = src1 + green + addends[2];
    }

    Ok(())
}

#[allow(
    clippy::inline_always,
    reason = "this scalar primitive is intentionally inlined into the reversible color-transform hot loop"
)]
#[inline(always)]
fn floor_div_i64(numerator: i64, denominator: i64) -> i64 {
    debug_assert!(denominator > 0);
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder != 0 && remainder < 0 {
        quotient - 1
    } else {
        quotient
    }
}

pub(crate) fn apply_inner(
    transform: WaveletTransform,
    s0: &mut [f32],
    s1: &mut [f32],
    s2: &mut [f32],
    addends: [f32; 3],
) {
    dispatch!(Level::new(), simd => apply_inner_impl(simd, transform, s0, s1, s2, addends));
}

#[allow(
    clippy::inline_always,
    reason = "the SIMD implementation is intentionally specialized and inlined at the architecture dispatch boundary"
)]
#[inline(always)]
fn apply_inner_impl<S: Simd>(
    simd: S,
    transform: WaveletTransform,
    s0: &mut [f32],
    s1: &mut [f32],
    s2: &mut [f32],
    addends: [f32; 3],
) {
    match transform {
        // Irreversible MCT, specified in G.3.
        WaveletTransform::Irreversible97 => {
            let red_from_chroma = f32x8::splat(simd, mct::ICT_INV_R_CR);
            let green_from_red_chroma = f32x8::splat(simd, mct::ICT_INV_G_CR);
            let green_from_blue_chroma = f32x8::splat(simd, mct::ICT_INV_G_CB);
            let blue_from_chroma = f32x8::splat(simd, mct::ICT_INV_B_CB);
            let red_level = f32x8::splat(simd, addends[0]);
            let green_level = f32x8::splat(simd, addends[1]);
            let blue_level = f32x8::splat(simd, addends[2]);
            let (s0_chunks, s0_rest) = s0.as_chunks_mut::<8>();
            let (s1_chunks, s1_rest) = s1.as_chunks_mut::<8>();
            let (s2_chunks, s2_rest) = s2.as_chunks_mut::<8>();
            for ((y0, y1), y2) in s0_chunks.iter_mut().zip(s1_chunks).zip(s2_chunks) {
                let y_0 = f32x8::from_slice(simd, y0);
                let y_1 = f32x8::from_slice(simd, y1);
                let y_2 = f32x8::from_slice(simd, y2);

                let i0 = y_2.mul_add(red_from_chroma, y_0) + red_level;
                let i1 = y_2.mul_add(
                    green_from_red_chroma,
                    y_1.mul_add(green_from_blue_chroma, y_0),
                ) + green_level;
                let i2 = y_1.mul_add(blue_from_chroma, y_0) + blue_level;

                i0.store(y0);
                i1.store(y1);
                i2.store(y2);
            }
            for ((y0, y1), y2) in s0_rest.iter_mut().zip(s1_rest).zip(s2_rest) {
                let src0 = *y0;
                let src1 = *y1;
                let src2 = *y2;
                // Same fused expressions as the SIMD body above and Metal.
                *y0 = mul_add(src2, mct::ICT_INV_R_CR, src0) + addends[0];
                *y1 = mul_add(
                    src2,
                    mct::ICT_INV_G_CR,
                    mul_add(src1, mct::ICT_INV_G_CB, src0),
                ) + addends[1];
                *y2 = mul_add(src1, mct::ICT_INV_B_CB, src0) + addends[2];
            }
        }
        // Reversible MCT, specified in G.2.
        WaveletTransform::Reversible53 => {
            let quarter = f32x8::splat(simd, mct::RCT_QUARTER);
            let red_level = f32x8::splat(simd, addends[0]);
            let green_level = f32x8::splat(simd, addends[1]);
            let blue_level = f32x8::splat(simd, addends[2]);
            let (s0_chunks, s0_rest) = s0.as_chunks_mut::<8>();
            let (s1_chunks, s1_rest) = s1.as_chunks_mut::<8>();
            let (s2_chunks, s2_rest) = s2.as_chunks_mut::<8>();
            for ((y0, y1), y2) in s0_chunks.iter_mut().zip(s1_chunks).zip(s2_chunks) {
                let y_0 = f32x8::from_slice(simd, y0);
                let y_1 = f32x8::from_slice(simd, y1);
                let y_2 = f32x8::from_slice(simd, y2);

                let i1 = y_0 - ((y_2 + y_1) * quarter).floor();
                let i0 = y_2 + i1 + red_level;
                let i2 = y_1 + i1 + blue_level;

                i0.store(y0);
                (i1 + green_level).store(y1);
                i2.store(y2);
            }
            for ((y0, y1), y2) in s0_rest.iter_mut().zip(s1_rest).zip(s2_rest) {
                let src0 = *y0;
                let src1 = *y1;
                let src2 = *y2;
                let i1 = src0 - floor_f32((src2 + src1) * mct::RCT_QUARTER);
                *y0 = src2 + i1 + addends[0];
                *y1 = i1 + addends[1];
                *y2 = src1 + i1 + addends[2];
            }
        }
    }
}

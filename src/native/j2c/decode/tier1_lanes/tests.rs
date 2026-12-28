// SPDX-License-Identifier: MIT OR Apache-2.0

//! The lanes against the scalar Tier-1, block by block, and whole decodes with and without
//! them. On a processor without AVX-512, nothing is compared.

use alloc::vec::Vec;

use super::lanes::{BLOCKS, CHARGED};
use crate::native::J2kCodeBlockSegment;
use crate::native::j2c::bitplane::{
    BitPlaneDecodeContext, Row, decode_code_block_segments_validated,
};
use crate::native::j2c::build::SubBandType;
use crate::native::j2c::codestream::CodeBlockStyle;
use crate::simd::tier1::{Band, Batch, Engine, available};
use crate::simd::with_isa;
use crate::{Decoded, Decoder, Error, Limits};

mod memory;

/// SplitMix64.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, bound: usize) -> usize {
        usize::try_from(self.next() % bound as u64).unwrap()
    }

    /// Bytes of one of the kinds that reach different paths: any, mostly ones (markers and
    /// bytes after 0xFF), mostly zeros (long runs of the likely symbol), or none.
    fn data(&mut self, most: usize) -> Vec<u8> {
        let len = self.below(most + 1);
        let kind = self.below(5);
        (0..len)
            .map(|_| {
                let byte = self.next().to_le_bytes();
                match kind {
                    0 => byte[0],
                    1 if byte[1] < 160 => 0xFF,
                    1 => byte[0] | 0x80,
                    2 if byte[1] < 230 => 0,
                    3 if byte[1] < 128 => 0xFF,
                    3 => byte[0] & 0x8F,
                    _ => byte[0],
                }
            })
            .collect()
    }
}

struct Job {
    data: Vec<u8>,
    width: u32,
    height: u32,
    bitplanes: u8,
    passes: u8,
    sub_band: SubBandType,
}

impl Job {
    fn random(random: &mut Random) -> Self {
        let (width, height) = match random.below(8) {
            0 => (1 + random.below(3), 1 + random.below(3)),
            1 => (64, 64),
            2 => (32, 32),
            3 => [(1024, 4), (4, 1024), (128, 32), (31, 33), (61, 3), (3, 61)][random.below(6)],
            _ => (1 + random.below(64), 1 + random.below(64)),
        };
        let most = match random.below(4) {
            0 => 31,
            1 => 2,
            _ => 10,
        };
        let bitplanes = u8::try_from(1 + random.below(most)).unwrap();
        let passes = 1 + random.below(3 * usize::from(bitplanes) - 2);
        let sub_band = [
            SubBandType::LowLow,
            SubBandType::LowHigh,
            SubBandType::HighLow,
            SubBandType::HighHigh,
        ][random.below(4)];
        Self {
            data: random.data(width * height),
            width: u32::try_from(width).unwrap(),
            height: u32::try_from(height).unwrap(),
            bitplanes,
            passes: u8::try_from(passes).unwrap(),
            sub_band,
        }
    }

    fn scalar(&self, context: &mut BitPlaneDecodeContext) -> Vec<u32> {
        let segment = J2kCodeBlockSegment {
            data_offset: 0,
            data_length: u32::try_from(self.data.len()).unwrap(),
            start_coding_pass: 0,
            end_coding_pass: self.passes,
            use_arithmetic: true,
        };
        let style = CodeBlockStyle {
            selective_arithmetic_coding_bypass: false,
            reset_context_probabilities: false,
            termination_on_each_pass: false,
            vertically_causal_context: false,
            segmentation_symbols: false,
            high_throughput_block_coding: false,
            mixed_block_coding: false,
        };
        decode_code_block_segments_validated(
            &self.data,
            &[segment],
            self.width,
            self.height,
            0,
            self.passes,
            self.bitplanes,
            self.sub_band,
            &style,
            true,
            context,
        )
        .unwrap();
        let mut coefficients = Vec::new();
        context
            .for_each_row(0..self.height as usize, |_, row| {
                let (Row::Zero(row) | Row::Narrow(row)) = row else {
                    panic!("more than 31 bit-planes");
                };
                coefficients.extend_from_slice(row);
                Ok(())
            })
            .unwrap();
        coefficients
    }
}

/// The gather reads token indices as `i32`: more tokens are refused before any allocation.
#[test]
fn a_batch_has_no_more_tokens_than_the_gather_can_index() {
    const MOST: usize = i32::MAX as usize;
    let mut batch = Batch::default();
    assert!(!batch.reserve(1, MOST - 1, 1));
    assert_eq!(batch.allocated_bytes(), 0);
    assert!(batch.reserve(1, 100, 1));
}

#[test]
fn the_lanes_give_the_scalar_coefficients() {
    if !available() {
        return;
    }
    let mut random = Random(1);
    let mut engine = Engine::new();
    let mut batch = Batch::default();
    let mut context = BitPlaneDecodeContext::default();
    let (mut decoded, mut left) = (0, 0);
    for round in 0..300 {
        // from fewer blocks than lanes to several turns of each lane
        let jobs: Vec<Job> = (0..1 + random.below(50))
            .map(|_| Job::random(&mut random))
            .collect();
        batch.clear();
        for job in &jobs {
            let band = match job.sub_band {
                SubBandType::LowLow | SubBandType::LowHigh => Band::LowLow,
                SubBandType::HighLow => Band::HighLow,
                SubBandType::HighHigh => Band::HighHigh,
            };
            batch.push(
                &job.data,
                job.width,
                job.height,
                job.bitplanes,
                job.passes,
                band,
            );
        }
        assert!(engine.decode(&mut batch));
        for (index, job) in jobs.iter().enumerate() {
            let Some(coefficients) = batch.coefficients(index) else {
                left += 1;
                continue;
            };
            decoded += 1;
            assert!(
                coefficients == job.scalar(&mut context),
                "round {round}, block {index}: {}x{}, {} bytes, {} passes of {} bit-planes, {:?}",
                job.width,
                job.height,
                job.data.len(),
                job.passes,
                job.bitplanes,
                job.sub_band
            );
        }
    }
    assert!(decoded > 10 * left, "{decoded} decoded, {left} left");
}

/// As many bytes in each block, but one sample in eleven of them and 64x64 in the last, which
/// would be alone in the lanes nearly from its first decision to its last.
#[test]
fn a_block_that_outlasts_the_others_is_left() {
    if !available() {
        return;
    }
    let mut random = Random(3);
    let data: Vec<u8> = (0..4096)
        .map(|_| random.next().to_le_bytes()[0] & 0x7F)
        .collect();
    let mut engine = Engine::new();
    let mut batch = Batch::default();
    for _ in 0..11 {
        batch.push(&data, 1, 1, 10, 28, Band::LowLow);
    }
    batch.push(&data, 64, 64, 10, 28, Band::LowLow);
    assert!(engine.decode(&mut batch));
    assert!((0..11).all(|block| batch.coefficients(block).is_some()));
    assert!(batch.coefficients(11).is_none());

    // sixteen of them keep every lane busy
    batch.clear();
    for _ in 0..16 {
        batch.push(&data, 64, 64, 10, 28, Band::LowLow);
    }
    assert!(engine.decode(&mut batch));
    assert!((0..16).all(|block| batch.coefficients(block).is_some()));
}

/// A 384x256 colour image, enough code-blocks for the lanes.
fn encoded(random: &mut Random, lossy: bool) -> Vec<u8> {
    use j2k::{
        J2kLosslessEncodeOptions, J2kLosslessSamples, J2kLossyEncodeOptions, J2kLossySamples,
        encode_j2k_lossless, encode_j2k_lossy,
    };
    let (width, height) = (384u32, 256u32);
    let pixels: Vec<u8> = (0..width * height * 3)
        .map(|at| {
            let smooth = (at / 3 % width / 7 + at / (3 * width) / 5) % 200;
            u8::try_from(smooth + u32::try_from(random.below(40)).unwrap()).unwrap()
        })
        .collect();
    if lossy {
        let samples = J2kLossySamples::new(&pixels, width, height, 3, 8, false).unwrap();
        encode_j2k_lossy(samples, &J2kLossyEncodeOptions::default())
            .unwrap()
            .codestream
    } else {
        let samples = J2kLosslessSamples::new(&pixels, width, height, 3, 8, false).unwrap();
        encode_j2k_lossless(samples, &J2kLosslessEncodeOptions::default())
            .unwrap()
            .codestream
    }
}

/// The decode of `data` with the instruction set `isa`.
fn decode(
    decoder: &mut Decoder,
    isa: &str,
    data: &[u8],
    reduce: u8,
) -> Result<(Decoded, Vec<u8>), Error> {
    with_isa(isa, || {
        let size = decoder.output_size(data, reduce, None)?;
        let stride = size.width as usize * usize::from(size.components);
        let mut out = alloc::vec![0; stride * size.height as usize];
        let decoded = decoder.decode_into(data, reduce, &mut out, stride)?;
        Ok((decoded, out))
    })
}

/// An image of one colour has code-blocks enough for the lanes, but none with a pass to decode:
/// the list that was made to find that out is charged all the same.
#[test]
fn a_tile_without_enough_blocks_is_charged_for_the_list() {
    use j2k::{J2kLosslessEncodeOptions, J2kLosslessSamples, encode_j2k_lossless};
    if !available() {
        return;
    }
    let pixels = alloc::vec![128; 512 * 384];
    let samples = J2kLosslessSamples::new(&pixels, 512, 384, 1, 8, false).unwrap();
    let data = encode_j2k_lossless(samples, &J2kLosslessEncodeOptions::default())
        .unwrap()
        .codestream;
    BLOCKS.set(0);
    CHARGED.set(0);
    assert!(decode(&mut Decoder::new(), "avx512", &data, 0).is_ok());
    assert_eq!(BLOCKS.get(), 0);
    assert!(CHARGED.get() > 0);
}

/// Blocks whose passes are spread over several layers: the lanes join their bytes.
#[test]
fn blocks_of_several_layers() {
    if !available() {
        return;
    }
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/gray8-layers.j2k");
    let data = std::fs::read(path).unwrap();
    // COD: marker, length, style, progression, then the layers
    let cod = data.windows(2).position(|it| it == [0xFF, 0x52]).unwrap();
    assert_eq!(data[cod + 6..cod + 8], [0, 4]);
    let scalar = decode(&mut Decoder::new(), "scalar", &data, 0);
    assert!(scalar.is_ok());
    BLOCKS.set(0);
    assert!(decode(&mut Decoder::new(), "avx512", &data, 0) == scalar);
    assert!(BLOCKS.get() > 0, "the lanes decoded nothing");
}

/// A region of interest by maxshift: every coefficient that is not zero was coded `shift`
/// bit-planes higher, so a lossless image with that marker added keeps its samples.
#[test]
fn a_region_of_interest_shifts_the_bit_planes() {
    if !available() {
        return;
    }
    let plain = encoded(&mut Random(5), false);
    let first = plain.windows(2).position(|it| it == [0xFF, 0x90]).unwrap();
    let expected = decode(&mut Decoder::new(), "scalar", &plain, 0);
    assert!(expected.is_ok());
    for shift in [2, 9] {
        let mut data = plain[..first].to_vec();
        for component in 0..3 {
            // RGN: marker, length, component, style, shift
            data.extend([0xFF, 0x5E, 0, 5, component, 0, shift]);
        }
        data.extend(&plain[first..]);
        assert!(decode(&mut Decoder::new(), "scalar", &data, 0) == expected);
        BLOCKS.set(0);
        assert!(decode(&mut Decoder::new(), "avx512", &data, 0) == expected);
        assert!(BLOCKS.get() > 0, "the lanes decoded nothing");
    }
}

/// Decodes a good image with and without the lanes, then cut and corrupted copies of it. `reused`
/// decodes them all with the lanes, after an image of the other kind.
fn good_and_bad_files(lossy: bool) {
    if !available() {
        return;
    }
    let mut random = Random(2 + u64::from(lossy));
    let mut reused = Decoder::new();
    let other = encoded(&mut random, !lossy);
    assert!(decode(&mut reused, "avx512", &other, 0).is_ok());
    let data = encoded(&mut random, lossy);
    for reduce in 0..2 {
        BLOCKS.set(0);
        let scalar = decode(&mut Decoder::new(), "scalar", &data, reduce);
        assert_eq!(BLOCKS.get(), 0);
        assert!(scalar.is_ok(), "{reduce} {:?}", scalar.err());
        assert!(decode(&mut reused, "avx512", &data, reduce) == scalar);
        assert!(BLOCKS.get() > 0, "the lanes decoded nothing");
    }
    for round in 0..150 {
        let mut bad = data.clone();
        if round % 3 == 0 {
            bad.truncate(random.below(data.len()));
        }
        for _ in 0..round % 7 {
            if !bad.is_empty() {
                let at = random.below(bad.len());
                bad[at] = random.next().to_le_bytes()[0];
            }
        }
        let scalar = decode(&mut Decoder::new(), "scalar", &bad, 0);
        assert!(
            decode(&mut reused, "avx512", &bad, 0) == scalar,
            "round {round}"
        );
    }
}

#[test]
fn lossless_files_give_the_scalar_results_and_errors() {
    good_and_bad_files(false);
}

#[test]
fn lossy_files_give_the_scalar_results_and_errors() {
    good_and_bad_files(true);
}

/// The same memory limits refuse the same decodes.
fn limits_refuse_the_same(lossy: bool) {
    if !available() {
        return;
    }
    let data = encoded(&mut Random(2), lossy);
    let (mut refused, mut decoded) = (0, 0);
    for shift in 16..28 {
        for part in 0..4u64 {
            let limits = Limits {
                max_memory: (1 << shift) + part * (1 << (shift - 2)),
                ..Limits::default()
            };
            let scalar = decode(&mut Decoder::with_limits(limits), "scalar", &data, 0);
            let lanes = decode(&mut Decoder::with_limits(limits), "avx512", &data, 0);
            assert!(lanes == scalar, "max_memory {}", limits.max_memory);
            *if scalar.is_ok() {
                &mut decoded
            } else {
                &mut refused
            } += 1;
        }
    }
    assert!(
        refused > 0 && decoded > 0,
        "{refused} refused, {decoded} decoded"
    );
}

#[test]
fn limits_refuse_the_same_lossless_decodes() {
    limits_refuse_the_same(false);
}

#[test]
fn limits_refuse_the_same_lossy_decodes() {
    limits_refuse_the_same(true);
}

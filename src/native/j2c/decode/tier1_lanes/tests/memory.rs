// SPDX-License-Identifier: MIT OR Apache-2.0

//! The memory of the lanes never refuses an image: at every `max_memory` around the least that
//! the scalar code needs, a decode with the lanes succeeds when the scalar one does, with the
//! same samples.

use alloc::vec::Vec;

use j2k::{J2kLosslessEncodeOptions, J2kLosslessSamples, encode_j2k_lossless};

use super::{BLOCKS, Random, available, with_isa};
use crate::decoder::DECODES;
use crate::{Decoder, Error, Limits, Region};

/// An image, and how it is decoded: into 16-bit samples or 8-bit ones, all of it or a region.
struct Case {
    name: &'static str,
    data: Vec<u8>,
    wide: bool,
    reduce: u8,
    region: Option<Region>,
}

/// `components` of noise under `mask` at `depth` bits, coded without loss.
fn noise(size: (u32, u32), components: u16, depth: u8, levels: u8, mask: u16) -> Vec<u8> {
    let mut random = Random(u64::from(size.0) << 32 | u64::from(size.1));
    let samples = size.0 as usize * size.1 as usize * usize::from(components);
    let pixels: Vec<u8> = (0..samples)
        .flat_map(|_| {
            let bytes = random.next().to_le_bytes();
            let value = u16::from_le_bytes([bytes[0], bytes[1]]) & mask;
            value
                .to_le_bytes()
                .into_iter()
                .take(1 + usize::from(depth > 8))
        })
        .collect();
    let samples =
        J2kLosslessSamples::new(&pixels, size.0, size.1, components, depth, false).unwrap();
    let options = J2kLosslessEncodeOptions::default().with_max_decomposition_levels(Some(levels));
    encode_j2k_lossless(samples, &options).unwrap().codestream
}

/// The first position of `marker` in `data`.
fn find(data: &[u8], marker: [u8; 2]) -> usize {
    data.windows(2).position(|pair| pair == marker).unwrap()
}

/// Two tiles of 1024x256 whose image starts 64 columns before the second: the first is small.
fn small_tile_first() -> Vec<u8> {
    let tile = |width, index: u8| {
        let data = noise((width, 256), 3, 8, 1, 0x3F);
        let start = find(&data, [0xFF, 0x90]);
        let mut parts = data[start..data.len() - 2].to_vec();
        // SOT: marker, length, tile index
        parts[5] = index;
        (data[..start].to_vec(), parts)
    };
    let (_, first) = tile(64, 0);
    let (mut data, second) = tile(1024, 1);
    // SIZ: marker, length, capabilities, then Xsiz, Ysiz, XOsiz, YOsiz, XTsiz
    let size = find(&data, [0xFF, 0x51]) + 6;
    for (field, value) in [(0, 2048_u32), (2, 960), (4, 1024)] {
        data[size + 4 * field..][..4].copy_from_slice(&value.to_be_bytes());
    }
    data.extend(first);
    data.extend(second);
    data.extend([0xFF, 0xD9]);
    data
}

/// `data`, all of it at full size.
fn case(name: &'static str, data: Vec<u8>, wide: bool) -> Case {
    Case {
        name,
        data,
        wide,
        reduce: 0,
        region: None,
    }
}

/// Magnitudes that `f32` does not hold: the transforms run in integers.
fn sixteen_bit_rgb() -> Vec<u8> {
    noise((256, 192), 3, 16, 5, 0xFFFF)
}

/// The samples of `case` with `isa` under `max_memory`.
fn decode(
    decoder: &mut Decoder,
    isa: &str,
    case: &Case,
    max_memory: usize,
) -> Result<Vec<u16>, Error> {
    decoder.set_limits(Limits {
        max_memory: max_memory as u64,
        ..Limits::default()
    });
    with_isa(isa, || {
        let size = Decoder::new().output_size(&case.data, case.reduce, case.region)?;
        let stride = size.width as usize * usize::from(size.components);
        let len = stride * size.height as usize;
        if case.wide {
            let mut out = alloc::vec![0_u16; len];
            match case.region {
                None => decoder.decode_into_u16(&case.data, case.reduce, &mut out, stride),
                Some(region) => decoder.decode_region_into_u16(
                    &case.data,
                    case.reduce,
                    region,
                    &mut out,
                    stride,
                ),
            }?;
            return Ok(out);
        }
        let mut out = alloc::vec![0_u8; len];
        match case.region {
            None => decoder.decode_into(&case.data, case.reduce, &mut out, stride),
            Some(region) => {
                decoder.decode_region_into(&case.data, case.reduce, region, &mut out, stride)
            }
        }?;
        Ok(out.into_iter().map(u16::from).collect())
    })
}

/// The lanes refuse the case at no limit at which the scalar code decodes it. `case` runs only
/// where there are lanes: Miri has none, and rejects the threads of the encoder.
fn never_refused(case: impl FnOnce() -> Case) {
    if !available() {
        return;
    }
    let case = &case();
    const MOST: usize = 64 << 20;
    // limits tried for each multiple of the least one, near it and past it
    const FINE: usize = 50;
    const COARSE: usize = 4;
    BLOCKS.set(0);
    let expected = decode(&mut Decoder::new(), "scalar", case, MOST);
    assert!(expected.is_ok(), "{}: {:?}", case.name, expected.err());
    assert!(decode(&mut Decoder::new(), "avx512", case, MOST) == expected);
    assert!(BLOCKS.get() > 0, "{}: the lanes decoded nothing", case.name);
    // the least memory of the scalar code, to the byte
    let (mut refused, mut least) = (0, MOST);
    while least - refused > 1 {
        let middle = refused.midpoint(least);
        if decode(&mut Decoder::new(), "scalar", case, middle).is_ok() {
            least = middle;
        } else {
            refused = middle;
        }
    }
    // From just under it to where the lanes fit with room to spare. A decoder that has
    // decoded keeps memory, with that of the lanes, which must not count against it either;
    // the scalar code may itself refuse the image for what it kept.
    let again = |isa, limit| {
        let mut decoder = Decoder::new();
        decode(&mut decoder, isa, case, MOST).unwrap();
        decode(&mut decoder, isa, case, limit)
    };
    let (mut first, mut last, mut count) = (usize::MAX, 0, 0);
    let limits = (least - 2..least + 3)
        .chain((least..least + least / 4).step_by(least / FINE))
        .chain((least..5 * least).step_by(least / COARSE));
    for limit in limits {
        let scalar = if limit < least {
            Err(Error::LimitExceeded)
        } else {
            expected.clone()
        };
        let lanes = decode(&mut Decoder::new(), "avx512", case, limit);
        let refused_again = again("avx512", limit) != scalar && again("scalar", limit) == scalar;
        if lanes != scalar || refused_again {
            (first, last, count) = (first.min(limit), last.max(limit), count + 1);
        }
    }
    assert!(
        count == 0,
        "{}: scalar needs {least}, the lanes differ at {count} limits from {first} to {last}",
        case.name
    );
}

#[test]
fn rgb_tiles() {
    never_refused(|| case("RGB tiles", small_tile_first(), false));
}

#[test]
fn a_region_of_rgb_tiles() {
    never_refused(|| Case {
        region: Some(Region {
            x: 16,
            y: 16,
            width: 1000,
            height: 230,
        }),
        ..case("RGB tiles, region", small_tile_first(), false)
    });
}

#[test]
fn rgb_tiles_at_half_size() {
    never_refused(|| Case {
        reduce: 1,
        ..case("RGB tiles, half", small_tile_first(), false)
    });
}

#[test]
fn rgb_of_16_bits() {
    never_refused(|| case("16-bit RGB", sixteen_bit_rgb(), true));
}

#[test]
fn a_region_of_rgb_of_16_bits() {
    never_refused(|| Case {
        region: Some(Region {
            x: 16,
            y: 16,
            width: 230,
            height: 170,
        }),
        ..case("16-bit RGB, region", sixteen_bit_rgb(), true)
    });
}

#[test]
fn rgb_of_16_bits_at_half_size() {
    never_refused(|| Case {
        reduce: 1,
        ..case("16-bit RGB, half", sixteen_bit_rgb(), true)
    });
}

#[test]
fn gray_of_16_bits() {
    never_refused(|| {
        let data = noise((320, 256), 1, 16, 5, 0xFFFF);
        case("16-bit gray", data, true)
    });
}

/// `small_tile_first` whose second tile declares 32 resolutions, 32 layers and progression changes
/// over all of them, again and again: more than the budget of the packet structure.
fn too_much_structure_in_the_second_tile() -> Vec<u8> {
    const LEVELS: u8 = 32;
    let segment = |marker: u8, contents: &[u8]| {
        let length = u16::try_from(contents.len() + 2).unwrap();
        [&[0xFF, marker][..], &length.to_be_bytes(), contents].concat()
    };
    let mut added = segment(0x52, &[0, 0, 0, 32, 0, LEVELS, 4, 4, 0, 1]);
    let mut steps = alloc::vec![2 << 5];
    steps.resize(2 + 3 * usize::from(LEVELS), 9 << 3);
    added.extend(segment(0x5C, &steps));
    let changes = segment(0x5F, &[0, 0, 0, 32, LEVELS + 1, 3, 0].repeat(9000));
    added.extend(changes.repeat(20));

    let mut data = small_tile_first();
    // SOT: marker, length, tile index, length of the tile-part, its number and their count
    let first = find(&data, [0xFF, 0x90]);
    let length = |data: &[u8], sot: usize| {
        let bytes = data[sot + 6..sot + 10].try_into().unwrap();
        u32::from_be_bytes(bytes)
    };
    let second = first + length(&data, first) as usize;
    let longer = length(&data, second) + u32::try_from(added.len()).unwrap();
    data[second + 6..second + 10].copy_from_slice(&longer.to_be_bytes());
    data.splice(second + 12..second + 12, added);
    data
}

/// Without the lanes, the budget of the packet structure would refuse the image again.
#[test]
fn an_image_over_the_structure_budget_is_decoded_once() {
    if !available() {
        return;
    }
    let case = case(
        "too much structure",
        too_much_structure_in_the_second_tile(),
        false,
    );
    BLOCKS.set(0);
    DECODES.set(0);
    let result = decode(&mut Decoder::new(), "avx512", &case, 1 << 30);
    assert_eq!(result, Err(Error::LimitExceeded));
    assert!(BLOCKS.get() > 0, "the lanes decoded nothing");
    assert_eq!(DECODES.get(), 1);
}

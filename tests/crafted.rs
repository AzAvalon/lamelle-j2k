//! Headers that are valid but unusual, or made to cost time: images and reductions without a
//! sample, samples at the far end of the reference grid, thousands of tiles of tiny precincts,
//! marker segments in every order the standard allows.
#![allow(clippy::unwrap_used)]

mod common;

use common::{Empty, fixture, segment};
use lamelle_j2k::{Decoded, Decoder, Error, Region, icc_profile, read_header};

/// `run` with each instruction set of the processor, or once without the feature that names them.
fn on_every_instruction_set(run: impl Fn()) {
    #[cfg(feature = "fuzzing")]
    for set in lamelle_j2k::fuzzing::instruction_sets() {
        lamelle_j2k::fuzzing::with_instruction_set(set, &run);
    }
    #[cfg(not(feature = "fuzzing"))]
    run();
}

/// Every decode of `data` into a buffer of 64 x 64 pixels, whose size the caller made up instead
/// of asking `output_size`: whole and by region, 8 and 16 bits, with and without padding.
fn decodes(data: &[u8], reduce: u8, region: Region) -> Vec<Result<Decoded, Error>> {
    const ROW: usize = 64 * 4;
    let mut results = Vec::new();
    for pad in [0, 3] {
        let stride = ROW + pad;
        let mut decoder = Decoder::new();
        let mut bytes = vec![0_u8; stride * 64];
        let mut words = vec![0_u16; stride * 64];
        results.push(decoder.decode_into(data, reduce, &mut bytes, stride));
        results.push(decoder.decode_into_u16(data, reduce, &mut words, stride));
        results.push(decoder.decode_region_into(data, reduce, region, &mut bytes, stride));
        results.push(decoder.decode_region_into_u16(data, reduce, region, &mut words, stride));
    }
    results
}

const ONE: Region = Region {
    x: 0,
    y: 0,
    width: 1,
    height: 1,
};

/// The coding of each stream of these tests: 5/3 and 9/7, classic and HT blocks.
fn codings(stream: &Empty) -> [Empty; 4] {
    [(false, false), (true, false), (false, true), (true, true)].map(|(lossy, ht)| Empty {
        lossy,
        ht,
        ..stream.clone()
    })
}

#[test]
fn an_image_whose_components_have_no_sample() {
    on_every_instruction_set(|| {
        for (origin, extent) in [
            ((1, 0), (2, 2)),
            ((0, 1), (2, 2)),
            ((1, 1), (2, 2)),
            ((3, 3), (4, 4)),
        ] {
            for components in [1, 3, 4] {
                let stream = Empty {
                    origin,
                    extent,
                    sampling: vec![(4, 4); components],
                    ..Empty::default()
                };
                for stream in codings(&stream) {
                    let data = stream.bytes();
                    assert_eq!(read_header(&data).unwrap_err(), Error::CorruptData);
                    let size = Decoder::new().output_size(&data, 0, None);
                    assert_eq!(size.unwrap_err(), Error::CorruptData);
                    for reduce in [0, 1] {
                        for result in decodes(&data, reduce, ONE) {
                            assert_eq!(result.unwrap_err(), Error::CorruptData);
                        }
                    }
                }
            }
        }
    });
}

#[test]
fn a_reduction_that_leaves_no_sample() {
    on_every_instruction_set(|| {
        // a picture of 1 x 1, 1 x 4 and 4 x 1 whose samples are between those of the reduction
        for (origin, extent) in [((1, 1), (2, 2)), ((1, 0), (2, 4)), ((0, 1), (4, 2))] {
            for components in [1, 3, 4] {
                let stream = Empty {
                    origin,
                    extent,
                    sampling: vec![(1, 1); components],
                    levels: 2,
                    ..Empty::default()
                };
                for stream in codings(&stream) {
                    let data = stream.bytes();
                    let header = read_header(&data).unwrap();
                    let size = (extent.0 - origin.0, extent.1 - origin.1);
                    assert_eq!((header.width, header.height), size);
                    let whole = Region {
                        width: size.0,
                        height: size.1,
                        ..ONE
                    };
                    if components != 4 {
                        for result in decodes(&data, 0, whole) {
                            let decoded = result.unwrap();
                            assert_eq!((decoded.width, decoded.height), size);
                        }
                    }
                    for reduce in [1, 2] {
                        let asked = Decoder::new().output_size(&data, reduce, None);
                        assert_eq!(asked.unwrap_err(), Error::Unsupported);
                        for result in decodes(&data, reduce, whole) {
                            assert_eq!(result.unwrap_err(), Error::Unsupported);
                        }
                    }
                }
            }
        }
    });
}

/// Whole images of any depth decode, regions only up to 24 bits: `output_size` gives the size of
/// what any of them takes.
#[test]
fn the_size_of_an_image_deeper_than_24_bits() {
    let stream = Empty {
        depth: 26,
        ..Empty::default()
    };
    let data = stream.bytes();
    on_every_instruction_set(|| {
        for reduce in [0, 1] {
            let mut decoder = Decoder::new();
            let size = decoder.output_size(&data, reduce, None).unwrap();
            assert_eq!((size.width, size.height), (8 >> reduce, 8 >> reduce));
            let mut bytes = [0; 64];
            let mut words = [0; 64];
            assert_eq!(decoder.decode_into(&data, reduce, &mut bytes, 8), Ok(size));
            assert_eq!(
                decoder.decode_into_u16(&data, reduce, &mut words, 8),
                Ok(size)
            );
            let part = decoder.decode_region_into(&data, reduce, ONE, &mut bytes, 8);
            assert_eq!(part, Err(Error::Unsupported));
        }
    });
}

/// The standard lets one component have no sample when others do: the image decodes.
#[test]
fn a_component_without_samples_in_an_image_that_has_some() {
    on_every_instruction_set(|| {
        let stream = Empty {
            origin: (1, 1),
            extent: (2, 2),
            sampling: vec![(1, 1), (2, 2), (2, 2)],
            ..Empty::default()
        };
        for stream in codings(&stream) {
            for result in decodes(&stream.bytes(), 0, ONE) {
                let decoded = result.unwrap();
                assert_eq!(
                    (decoded.width, decoded.height, decoded.components),
                    (1, 1, 3)
                );
            }
        }
    });
}

/// The arithmetic of subsampled components holds up to the last point of the reference grid.
#[test]
fn subsampled_components_at_the_end_of_the_grid() {
    let origin = u32::MAX - 15;
    let stream = Empty {
        origin: (origin, origin),
        extent: (u32::MAX, u32::MAX),
        tile: (64, 64),
        tile_origin: (origin - 16, origin - 16),
        sampling: vec![(1, 1), (2, 2), (2, 2)],
        ..Empty::default()
    };
    on_every_instruction_set(|| {
        for stream in codings(&stream) {
            let data = stream.bytes();
            for region in [
                None,
                Some(Region {
                    x: 9,
                    y: 9,
                    width: 6,
                    height: 6,
                }),
            ] {
                for wide in [false, true] {
                    let (_, bytes) =
                        common::decode(&mut Decoder::new(), &data, 0, region, wide, 0).unwrap();
                    let step = if wide { 2 } else { 1 };
                    assert!(bytes.iter().step_by(step).all(|&it| it == 128), "{bytes:?}");
                }
            }
        }
    });
}

/// A few kilobytes that declare a billion records in thousands of tiles are refused; the same
/// tiles with ordinary precincts decode.
#[test]
fn thousands_of_tiles_of_tiny_precincts() {
    let tiny = Empty {
        extent: (2048 * 32, 1024 * 15),
        tile: (2048, 1024),
        levels: 12,
        precincts: [&[0][..], &[0x11; 12]].concat(),
        packets: 1,
        ..Empty::default()
    };
    let mut decoder = Decoder::new();
    let mut out = vec![0; 512 * 120];
    let refused = decoder.decode_into(&tiny.bytes(), 7, &mut out, 512);
    assert_eq!(refused.unwrap_err(), Error::LimitExceeded);
    let ordinary = Empty {
        precincts: Vec::new(),
        ..tiny
    };
    let decoded = decoder
        .decode_into(&ordinary.bytes(), 7, &mut out, 512)
        .unwrap();
    assert_eq!((decoded.width, decoded.height), (512, 120));
    assert!(out.iter().all(|&it| it == 128));
}

/// The precincts and code-blocks of a tile without packets change nothing: the samples are those of
/// zero coefficients, at every reduction.
#[test]
fn tiny_precincts_without_packets() {
    let blank = Empty {
        extent: (2048 * 4, 1024 * 15),
        tile: (2048, 1024),
        levels: 5,
        layers: 32,
        precincts: [&[0][..], &[0x11; 5]].concat(),
        packets: 0,
        ..Empty::default()
    };
    let data = blank.bytes();
    let mut decoder = Decoder::new();
    for reduce in [0, 3, 5] {
        let (_, pixels) = common::decode(&mut decoder, &data, reduce, None, false, 0).unwrap();
        assert!(pixels.iter().all(|&it| it == 128), "reduce {reduce}");
    }
}

/// One progression change: all of an image's packets, in the order of COD.
const EVERY_PACKET: [u8; 7] = [0, 0, 0, 255, 33, 255, 0];

/// Changes that give no new packet cost nothing: the image decodes as without them.
#[test]
fn a_hundred_thousand_progression_changes() {
    for order in 0..5 {
        let change = [&EVERY_PACKET[..6], &[order]].concat();
        let changed = Empty {
            levels: 32,
            layers: 32,
            packets: 33 * 32,
            after_qcd: segment(0x5F, &change.repeat(9000)).repeat(20),
            ..Empty::default()
        };
        let mut out = [0; 64];
        let decoded = Decoder::new().decode_into(&changed.bytes(), 0, &mut out, 8);
        assert!(decoded.is_ok(), "order {order}: {decoded:?}");
        assert!(out.iter().all(|&it| it == 128), "order {order}: {out:?}");
    }
}

/// The main header's segments after SIZ come in any order (A.3): POC before COD too.
#[test]
fn progression_changes_before_the_coding_style() {
    let plain = fixture("gray8");
    let mut decoder = Decoder::new();
    let expected = common::decode(&mut decoder, &plain.data, 0, None, false, 0).unwrap();
    let cod = plain
        .data
        .windows(2)
        .position(|it| it == [0xFF, 0x52])
        .unwrap();
    let sot = plain
        .data
        .windows(2)
        .position(|it| it == [0xFF, 0x90])
        .unwrap();
    for at in [cod, sot] {
        let (before, after) = plain.data.split_at(at);
        let data = [before, &segment(0x5F, &EVERY_PACKET), after].concat();
        assert_eq!(
            read_header(&data).unwrap(),
            read_header(&plain.data).unwrap()
        );
        assert_eq!(
            common::decode(&mut decoder, &data, 0, None, false, 0).unwrap(),
            expected
        );
    }
}

/// PLM gives the packet lengths of each tile-part after one byte that counts their bytes (A.7.2).
#[test]
fn packet_lengths_in_the_main_header() {
    let with = |lengths: &[u8]| {
        let count = u8::try_from(lengths.len()).unwrap();
        Empty {
            packets: 2,
            after_qcd: segment(0x57, &[&[0, count], lengths].concat()),
            ..Empty::default()
        }
        .bytes()
    };
    // 32 layers of 9 resolutions as j2k 0.15.0 wrote them: 288 lengths after a count of four bytes
    let as_j2k = Empty {
        levels: 8,
        layers: 32,
        packets: 288,
        after_qcd: segment(0x57, &[&[0, 0, 0, 1, 32][..], &[1; 288]].concat()),
        ..Empty::default()
    };
    let mut decoder = Decoder::new();
    for region in [None, Some(ONE)] {
        for data in [with(&[1, 1]), as_j2k.bytes()] {
            let (_, bytes) = common::decode(&mut decoder, &data, 0, region, false, 0).unwrap();
            assert!(bytes.iter().all(|&it| it == 128));
        }
        // a length above 32 bits, which would lose its high bits, and one that never ends
        for lengths in [&[0x90, 0x80, 0x80, 0x80, 0x01, 1][..], &[1, 0x81]] {
            let refused = decoder.decode_into(&with(lengths), 0, &mut [0; 64], 8);
            assert_eq!(refused.unwrap_err(), Error::CorruptData);
        }
    }
}

/// The fields of a tile-part's coding style and quantization end with their segment.
#[test]
fn fields_past_the_end_of_their_segment() {
    let plain = Empty::default();
    let mut decoder = Decoder::new();
    let mut decode = |in_tile_part: Vec<u8>| {
        let data = Empty {
            in_tile_part,
            ..plain.clone()
        }
        .bytes();
        decoder.decode_into(&data, 0, &mut [0; 64], 8)
    };
    let cod = plain.cod();
    let coc = [&[0, 0][..], &cod[5..]].concat();
    let qcd = [2 << 5, 9 << 3, 9 << 3, 9 << 3, 9 << 3];
    let qcc = [&[0][..], &qcd].concat();
    let derived = [2 << 5 | 1, 8 << 3, 0];
    for (code, contents) in [
        (0x52, &cod),
        (0x53, &coc),
        (0x5C, &qcd.to_vec()),
        (0x5D, &qcc),
    ] {
        decode(segment(code, contents)).unwrap();
    }
    // the length of the segment is too short for its fields; then too long
    for (code, contents, short) in [(0x52, &cod[..], 1), (0x53, &coc, 1), (0x5C, &derived, 2)] {
        let mut cut = segment(code, contents);
        cut[3] -= short;
        assert_eq!(decode(cut).unwrap_err(), Error::CorruptData, "{code:x}");
        let long = segment(code, &[contents, &[0]].concat());
        assert_eq!(decode(long).unwrap_err(), Error::CorruptData, "{code:x}");
    }
}

/// Fewer than eight bytes after the last box cannot be a box: zeros there are padding.
#[test]
fn a_jp2_file_padded_with_zeros() {
    let gray = fixture("gray8");
    let file = common::jp2(gray, &[common::colr(1, &[0, 0, 0, 17])]);
    let mut decoder = Decoder::new();
    let expected = common::decode(&mut decoder, &file, 0, None, false, 0).unwrap();
    for zeros in 1..8 {
        let padded = [&file[..], &vec![0; zeros]].concat();
        assert_eq!(read_header(&padded).unwrap(), read_header(&file).unwrap());
        assert_eq!(icc_profile(&padded).unwrap(), None);
        assert_eq!(
            common::decode(&mut decoder, &padded, 0, None, false, 0).unwrap(),
            expected
        );
    }
}

/// A 5/3 image with quantized coefficients, which are fractions: they are rounded before the
/// wavelet, so vector and scalar code, and the routes for all of an image and for a region, give
/// the same samples.
#[test]
fn quantized_coefficients_through_the_reversible_wavelet() {
    for name in ["gray8-lossy", "rgb8-lossy", "ht-rgb12-lossy", "rgb16-lossy"] {
        let fixture = fixture(name);
        let mut data = fixture.data.clone();
        let cod = data.windows(2).position(|it| it == [0xFF, 0x52]).unwrap();
        assert_eq!(data[cod + 13], 0, "9/7");
        data[cod + 13] = 1;
        on_every_instruction_set(|| {
            let mut decoder = Decoder::new();
            let (size, whole) = common::decode(&mut decoder, &data, 0, None, false, 0).unwrap();
            let samples = usize::from(size.components);
            for width in 1..=20 {
                let region = Region {
                    x: 21,
                    y: 5,
                    width,
                    height: 40,
                };
                let (_, part) =
                    common::decode(&mut decoder, &data, 0, Some(region), false, 0).unwrap();
                let row_len = width as usize * samples;
                for (row, line) in part.chunks(row_len).enumerate() {
                    let at = ((5 + row) * fixture.width as usize + 21) * samples;
                    assert_eq!(
                        line,
                        &whole[at..at + row_len],
                        "{name}, width {width}, row {row}"
                    );
                }
            }
        });
    }
}

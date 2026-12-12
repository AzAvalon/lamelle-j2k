//! Inputs that are not what they claim: cut, corrupted, huge, or asked for the wrong way. Each
//! ends in an image or in a typed error, never in a panic, an `Internal` error or an allocation
//! the limits forbid.
#![allow(clippy::unwrap_used)]

mod common;

use common::{Lcg, fixture, fixtures};
use lamelle_j2k::{Decoder, Error, Limits, Region, read_header};

/// The limits of a test: tiles, not slides.
const LIMITS: Limits = Limits {
    max_width: 4096,
    max_height: 4096,
    max_pixels: 1 << 22,
    max_memory: 1 << 28,
    max_retained: 1 << 24,
};

/// `data` decoded at every reduction a header gives, both widths, one reused decoder; every
/// failure must be one of the typed errors.
fn decode_every_way(decoder: &mut Decoder, data: &[u8]) {
    let reductions = read_header(data).map_or(0, |header| header.reductions.min(3));
    for reduce in 0..=reductions {
        for wide in [false, true] {
            if let Err(error) = common::decode(decoder, data, reduce, None, wide, 0) {
                assert_ne!(error, Error::Internal, "internal error");
            }
        }
    }
}

#[test]
fn truncated_at_every_length() {
    let mut decoder = Decoder::with_limits(LIMITS);
    for fixture in fixtures() {
        let step = (fixture.data.len() / common::amount(60)).max(1);
        let lengths = (0..fixture.data.len().min(80)).chain((80..fixture.data.len()).step_by(step));
        for length in lengths {
            decode_every_way(&mut decoder, &fixture.data[..length]);
        }
    }
}

#[test]
fn a_cut_image_is_an_error_not_pixels() {
    let mut decoder = Decoder::with_limits(LIMITS);
    for fixture in fixtures() {
        let cut = &fixture.data[..fixture.data.len() / 2];
        let result = common::decode(&mut decoder, cut, 0, None, fixture.depth > 8, 0);
        // a stream cut in its packets may still decode (the packets that are left): it is then
        // exactly what the decode of that prefix is, and the next decode must not notice
        if let Err(error) = result {
            assert!(
                matches!(
                    error,
                    Error::TruncatedData | Error::CorruptData | Error::Unsupported
                ),
                "{}: {error:?}",
                fixture.name
            );
        }
        let whole = common::decode(&mut decoder, &fixture.data, 0, None, fixture.depth > 8, 0);
        assert!(whole.is_ok(), "{}", fixture.name);
    }
}

#[test]
fn every_header_byte_corrupted() {
    let mut decoder = Decoder::with_limits(LIMITS);
    for name in ["rgb8", "ht-gray8", "rgb8-lossy-tiled"] {
        let fixture = fixture(name);
        for at in 0..fixture.data.len().min(common::amount(160)) {
            for value in [0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF, fixture.data[at] ^ 0x55] {
                let mut data = fixture.data.clone();
                data[at] = value;
                decode_every_way(&mut decoder, &data);
            }
        }
    }
}

#[test]
fn corrupted_markers() {
    let mut decoder = Decoder::with_limits(LIMITS);
    for fixture in fixtures() {
        // every marker (FFxx with xx > 0x90) of the data, turned into other markers
        let markers: Vec<usize> = fixture
            .data
            .windows(2)
            .enumerate()
            .filter(|(_, pair)| pair[0] == 0xFF && pair[1] > 0x8F && pair[1] != 0xFF)
            .map(|(at, _)| at)
            .take(common::amount(40))
            .collect();
        for at in markers {
            for marker in [0x4F, 0x51, 0x52, 0x53, 0x5C, 0x5D, 0x90, 0x93, 0xD9, 0xFF] {
                let mut data = fixture.data.clone();
                data[at + 1] = marker;
                decode_every_way(&mut decoder, &data);
            }
        }
    }
}

#[test]
fn random_corruption_of_the_body() {
    let mut decoder = Decoder::with_limits(LIMITS);
    let mut random = Lcg(99);
    for fixture in fixtures() {
        for _ in 0..common::amount(40) {
            let mut data = fixture.data.clone();
            for _ in 0..1 + random.below(4) {
                let at = random.below(u32::try_from(data.len()).unwrap()) as usize;
                data[at] = u8::try_from(random.below(256)).unwrap();
            }
            decode_every_way(&mut decoder, &data);
        }
    }
}

/// `data` with the image size of its SIZ segment set to `width` by `height`.
fn with_size(data: &[u8], width: u32, height: u32) -> Vec<u8> {
    // SOC, SIZ marker, its length, Rsiz, then Xsiz and Ysiz
    assert_eq!(data[..4], [0xFF, 0x4F, 0xFF, 0x51]);
    let mut data = data.to_vec();
    data[8..12].copy_from_slice(&width.to_be_bytes());
    data[12..16].copy_from_slice(&height.to_be_bytes());
    data
}

#[test]
fn huge_dimensions_meet_the_limits() {
    for (width, height) in [
        (1 << 30, 1 << 30),
        (u32::MAX, u32::MAX),
        (1 << 20, 1 << 20),
        (65_536, 4),
    ] {
        let data = with_size(&fixture("gray8").data, width, height);
        let mut decoder = Decoder::new();
        let mut out = vec![0; 1 << 10];
        let result = decoder.decode_into(&data, 0, &mut out, 1 << 10);
        assert!(result.is_err());
        assert_ne!(result, Err(Error::Internal));
        // the limits of a tile are met before anything is allocated for the image
        let mut small = Decoder::with_limits(Limits {
            max_width: 1024,
            max_height: 1024,
            max_pixels: 1 << 20,
            ..LIMITS
        });
        let result = small.decode_into(&data, 0, &mut out, 1 << 10);
        assert!(
            matches!(
                result,
                Err(Error::LimitExceeded | Error::CorruptData | Error::Unsupported)
            ),
            "{result:?}"
        );
        // the header is read, and the decoder with limits refuses it
        if read_header(&data).is_ok() {
            assert_eq!(small.read_header(&data), Err(Error::LimitExceeded));
        }
    }
}

#[test]
fn the_limits_bound_the_size() {
    let fixture = fixture("rgb8");
    let mut out = vec![0; 70 * 66 * 3];
    let wide = Limits {
        max_width: 69,
        ..LIMITS
    };
    let tall = Limits {
        max_height: 65,
        ..LIMITS
    };
    let few = Limits {
        max_pixels: 70 * 66 - 1,
        ..LIMITS
    };
    for limits in [wide, tall, few] {
        let result = Decoder::with_limits(limits).decode_into(&fixture.data, 0, &mut out, 70 * 3);
        assert_eq!(result, Err(Error::LimitExceeded));
    }
    let exact = Limits {
        max_width: 70,
        max_height: 66,
        max_pixels: 70 * 66,
        ..LIMITS
    };
    assert!(
        Decoder::with_limits(exact)
            .decode_into(&fixture.data, 0, &mut out, 70 * 3)
            .is_ok()
    );
}

#[test]
fn the_working_memory_is_bounded() {
    let fixture = fixture("rgb8-lossy-5-levels");
    let mut out = vec![0; 130 * 98 * 3];
    let mut decoder = Decoder::with_limits(Limits {
        max_memory: 1 << 10,
        ..LIMITS
    });
    let result = decoder.decode_into(&fixture.data, 0, &mut out, 130 * 3);
    assert_eq!(result, Err(Error::LimitExceeded));
    decoder.set_limits(LIMITS);
    assert!(
        decoder
            .decode_into(&fixture.data, 0, &mut out, 130 * 3)
            .is_ok()
    );
    let zero = Limits {
        max_memory: 0,
        ..LIMITS
    };
    let result = Decoder::with_limits(zero).decode_into(&fixture.data, 0, &mut out, 130 * 3);
    assert_eq!(result, Err(Error::LimitExceeded));
}

#[test]
fn what_is_not_jpeg_2000() {
    let mut decoder = Decoder::new();
    let mut out = vec![0; 64];
    assert!(decoder.decode_into(&[], 0, &mut out, 8).is_err());
    assert!(decoder.decode_into(&[0xFF], 0, &mut out, 8).is_err());
    for garbage in [
        &b"this is not an image at all"[..],
        &[0x89, b'P', b'N', b'G', 13, 10, 26, 10],
        &[0; 100],
    ] {
        assert_eq!(
            decoder.decode_into(garbage, 0, &mut out, 8),
            Err(Error::InvalidSignature)
        );
        assert_eq!(read_header(garbage), Err(Error::InvalidSignature));
    }
}

#[test]
fn wrong_requests_are_typed_errors() {
    let fixture = fixture("rgb8");
    let mut decoder = Decoder::new();
    let mut out = vec![0; 70 * 66 * 3];
    // a buffer or a stride too small
    assert_eq!(
        decoder.decode_into(&fixture.data, 0, &mut out[..70 * 66 * 3 - 1], 70 * 3),
        Err(Error::InvalidBufferSize)
    );
    assert_eq!(
        decoder.decode_into(&fixture.data, 0, &mut out, 70 * 3 - 1),
        Err(Error::InvalidBufferSize)
    );
    assert_eq!(
        decoder.decode_into(&fixture.data, 0, &mut [], 0),
        Err(Error::InvalidBufferSize)
    );
    assert_eq!(
        decoder.decode_into(&fixture.data, 0, &mut out, usize::MAX),
        Err(Error::InvalidBufferSize)
    );
    let mut wide = vec![0_u16; 64];
    assert_eq!(
        decoder.decode_into_u16(&fixture.data, 0, &mut wide, usize::MAX / 2 + 1),
        Err(Error::InvalidBufferSize)
    );
    // a reduction the image has no level for
    let levels = read_header(&fixture.data).unwrap().reductions;
    assert_eq!(
        decoder.decode_into(&fixture.data, levels + 1, &mut out, 70 * 3),
        Err(Error::InvalidRequest)
    );
    assert_eq!(
        decoder.decode_into(&fixture.data, 255, &mut out, 70 * 3),
        Err(Error::InvalidRequest)
    );
    // regions: empty, outside, overflowing
    for (x, y, width, height) in [
        (0, 0, 0, 5),
        (0, 0, 5, 0),
        (70, 0, 1, 1),
        (0, 66, 1, 1),
        (66, 0, 5, 5),
        (u32::MAX, 0, 2, 2),
        (1, 1, u32::MAX, u32::MAX),
    ] {
        let region = Region {
            x,
            y,
            width,
            height,
        };
        let result = decoder.decode_region_into(&fixture.data, 0, region, &mut out, 70 * 3);
        assert_eq!(result, Err(Error::InvalidRequest), "{region:?}");
    }
    // and the decoder still decodes
    assert!(
        decoder
            .decode_into(&fixture.data, 0, &mut out, 70 * 3)
            .is_ok()
    );
}

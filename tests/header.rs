//! `read_header`: what the main header says, without a decode.
#![allow(clippy::unwrap_used)]

mod common;

use common::{fixture, fixtures};
use lamelle_j2k::{Decoder, Error, Limits, read_header};

#[test]
fn the_header_says_what_the_fixture_is() {
    for fixture in fixtures() {
        let header = read_header(&fixture.data).unwrap();
        assert_eq!(
            (
                header.width,
                header.height,
                header.components,
                header.bit_depth
            ),
            (
                fixture.width,
                fixture.height,
                fixture.components,
                fixture.depth
            ),
            "{}",
            fixture.name
        );
        assert!(header.reductions <= 5);
    }
    let levels = |name: &str| read_header(&fixture(name).data).unwrap().reductions;
    assert_eq!(levels("gray8-5-levels"), 5);
    assert_eq!(levels("ht-rgb8-5-levels"), 5);
    assert_eq!(levels("rgb8"), 3);
    assert_eq!(levels("rgb8-tiled"), 2, "levels are those of a tile");
}

#[test]
fn the_decode_has_the_size_of_the_header_at_every_reduction() {
    let mut decoder = Decoder::new();
    for fixture in fixtures() {
        let header = read_header(&fixture.data).unwrap();
        for reduce in 0..=header.reductions.min(3) {
            let (decoded, _) =
                common::decode(&mut decoder, &fixture.data, reduce, None, false, 0).unwrap();
            let scaled = |size: u32| size.div_ceil(1 << reduce);
            assert_eq!(
                (decoded.width, decoded.height),
                (scaled(header.width), scaled(header.height)),
                "{} at {reduce}",
                fixture.name
            );
            assert_eq!(decoded.components, header.components);
        }
    }
}

#[test]
fn the_header_reads_no_packet() {
    // the headers only: an image cut in its packets still has its header, and does not decode
    let fixture = fixture("rgb8-tiled");
    let mut decoder = Decoder::new();
    let mut out = vec![0; 100 * 80 * 3];
    let first_tile = fixture
        .data
        .windows(2)
        .position(|pair| pair == [0xFF, 0x90])
        .unwrap();
    let cut = &fixture.data[..first_tile + 40];
    assert_eq!(read_header(cut), read_header(&fixture.data));
    assert!(decoder.decode_into(cut, 0, &mut out, 300).is_err());
    // cut in the main header, the header does not read
    assert!(read_header(&fixture.data[..first_tile - 1]).is_err());
    assert_eq!(read_header(&fixture.data[..2]), Err(Error::TruncatedData));
}

#[test]
fn the_decoder_checks_the_header_against_its_limits() {
    let fixture = fixture("rgb8");
    let header = read_header(&fixture.data).unwrap();
    assert_eq!(Decoder::new().read_header(&fixture.data), Ok(header));
    let narrow = Limits {
        max_width: header.width - 1,
        ..Limits::default()
    };
    assert_eq!(
        Decoder::with_limits(narrow).read_header(&fixture.data),
        Err(Error::LimitExceeded)
    );
    assert_eq!(Decoder::with_limits(narrow).limits(), &narrow);
}

#[test]
fn the_output_size_is_what_a_decode_writes() {
    let mut decoder = Decoder::new();
    let fixture = fixture("rgb8-lossy-tiled");
    for reduce in 0..=3 {
        let size = decoder.output_size(&fixture.data, reduce, None).unwrap();
        let (decoded, _) =
            common::decode(&mut decoder, &fixture.data, reduce, None, false, 0).unwrap();
        assert_eq!(size, decoded);
    }
    assert_eq!(
        decoder.output_size(&fixture.data, 4, None),
        Err(Error::InvalidRequest)
    );
}

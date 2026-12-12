//! The ICC profile of a JP2 file: borrowed from the data, looked up only on request, and checked
//! against the lengths of the boxes it sits in.
#![allow(clippy::unwrap_used)]

mod common;

use common::{colr, fixture, fixtures, jp2, jp2_box, signature as lamelle_j2k_signature};
use lamelle_j2k::{Decoder, Error, icc_profile, read_header};

/// A profile-like byte string.
fn profile() -> Vec<u8> {
    (0..=255).cycle().take(300).collect()
}

#[test]
fn the_profile_is_borrowed_from_the_data() {
    let fixture = fixture("rgb8");
    for method in [2, 3] {
        let data = jp2(fixture, &[colr(method, &profile())]);
        let found = icc_profile(&data).unwrap().unwrap();
        assert_eq!(found, profile());
        let at = found.as_ptr() as usize - data.as_ptr() as usize;
        assert!(
            at + found.len() <= data.len(),
            "inside the data, not a copy"
        );
    }
}

#[test]
fn no_profile_is_none() {
    let fixture = fixture("rgb8");
    // a bare codestream
    assert_eq!(icc_profile(&fixture.data), Ok(None));
    for fixture in fixtures() {
        assert_eq!(icc_profile(&fixture.data), Ok(None));
    }
    // an enumerated colour space (sRGB: 16), no colour box, a box without profile bytes
    assert_eq!(
        icc_profile(&jp2(fixture, &[colr(1, &[0, 0, 0, 16])])),
        Ok(None)
    );
    assert_eq!(icc_profile(&jp2(fixture, &[])), Ok(None));
    assert_eq!(icc_profile(&jp2(fixture, &[colr(2, &[])])), Ok(None));
}

#[test]
fn the_first_colour_box_with_a_profile() {
    let fixture = fixture("rgb8");
    let other: Vec<u8> = vec![7; 200];
    let data = jp2(
        fixture,
        &[
            colr(1, &[0, 0, 0, 16]),
            colr(3, &profile()),
            colr(2, &other),
        ],
    );
    assert_eq!(icc_profile(&data).unwrap().unwrap(), profile());
}

#[test]
fn opening_and_decoding_never_look_at_the_profile() {
    let fixture = fixture("rgb8");
    let bare = common::decode(&mut Decoder::new(), &fixture.data, 0, None, false, 0).unwrap();
    // the header and the pixels are those of the codestream, with an enumerated colour space, a profile, or a bad one
    for colours in [
        vec![colr(1, &[0, 0, 0, 16])],
        vec![colr(2, &profile())],
        vec![colr(3, &[1, 2, 3])],
    ] {
        let data = jp2(fixture, &colours);
        assert_eq!(read_header(&data), read_header(&fixture.data));
        let wrapped = common::decode(&mut Decoder::new(), &data, 0, None, false, 0).unwrap();
        assert!(wrapped == bare);
    }
}

#[test]
fn hostile_boxes() {
    let fixture = fixture("gray8");
    let signature = lamelle_j2k_signature();
    let with = |boxes: Vec<u8>| [signature.clone(), boxes].concat();

    // not JPEG 2000 at all
    assert_eq!(icc_profile(b"hello"), Err(Error::InvalidSignature));
    assert_eq!(icc_profile(&[]), Err(Error::InvalidSignature));
    assert_eq!(icc_profile(&[0xFF]), Err(Error::InvalidSignature));

    // a box that says it is longer than the data, at any level
    let mut jp2h = jp2_box(b"jp2h", &colr(2, &profile()));
    let box_length = jp2h.len();
    jp2h[3] = u8::try_from(box_length - 40).unwrap_or(255);
    jp2h[2] = 0;
    assert!(
        icc_profile(&with(
            jp2_box(b"jp2h", &colr(2, &profile()))
                .into_iter()
                .take(box_length - 40)
                .collect()
        ))
        .is_err()
    );
    let mut inner = colr(2, &profile());
    inner[3] = 255; // the colour box is longer than its header box
    assert_eq!(
        icc_profile(&with(jp2_box(b"jp2h", &inner))),
        Err(Error::TruncatedData)
    );
    let mut outer = jp2_box(b"jp2h", &colr(2, &profile()));
    outer[2] = 0xFF; // the header box is longer than the file
    assert_eq!(icc_profile(&with(outer)), Err(Error::TruncatedData));

    // lengths that cannot hold a header: 2 to 7
    for length in 2..8_u32 {
        let mut bad = jp2_box(b"free", &[0; 4]);
        bad[..4].copy_from_slice(&length.to_be_bytes());
        assert_eq!(
            icc_profile(&with(bad)),
            Err(Error::CorruptData),
            "length {length}"
        );
    }
    // a length that wraps: 1 (a 64-bit length follows) with nothing, or with a huge or tiny one
    assert_eq!(
        icc_profile(&with(vec![0, 0, 0, 1, b'f', b'r', b'e', b'e'])),
        Err(Error::TruncatedData)
    );
    let mut huge = vec![0, 0, 0, 1, b'f', b'r', b'e', b'e'];
    huge.extend_from_slice(&u64::MAX.to_be_bytes());
    assert!(icc_profile(&with(huge)).is_err());
    let mut tiny = vec![0, 0, 0, 1, b'f', b'r', b'e', b'e'];
    tiny.extend_from_slice(&4_u64.to_be_bytes());
    assert_eq!(icc_profile(&with(tiny)), Err(Error::CorruptData));
    // a header cut inside its length
    assert_eq!(icc_profile(&with(vec![0, 0, 0])), Err(Error::TruncatedData));
    // a colour box without its three bytes
    assert_eq!(
        icc_profile(&with(jp2_box(b"jp2h", &jp2_box(b"colr", &[2, 0])))),
        Err(Error::CorruptData)
    );
    // a length of zero: the box runs to the end of the file, the profile with it
    let mut open_ended = jp2_box(b"jp2h", &colr(2, &profile()));
    open_ended[..4].copy_from_slice(&[0; 4]);
    assert_eq!(icc_profile(&with(open_ended)).unwrap().unwrap(), profile());
    // boxes before the header box are skipped, not read; boxes after the codestream box are not seen
    let mut file = with(jp2_box(b"free", &[9; 1000]));
    file.extend(jp2_box(b"jp2c", &fixture.data));
    file.extend(jp2_box(b"jp2h", &colr(2, &profile())));
    assert_eq!(icc_profile(&file), Ok(None));
    // a skipped box that is longer than the file
    let mut long = jp2_box(b"free", &[0; 8]);
    long[3] = 200;
    assert_eq!(icc_profile(&with(long)), Err(Error::TruncatedData));
}

#[test]
fn every_cut_and_every_corruption_ends_cleanly() {
    let fixture = fixture("gray8");
    let data = jp2(fixture, &[colr(2, &profile())]);
    let header_end = data.len() - fixture.data.len() - 8;
    for length in 0..header_end + 8 {
        if let Ok(Some(found)) = icc_profile(&data[..length]) {
            assert_eq!(found, profile(), "cut at {length}")
        }
    }
    for at in 0..header_end {
        for value in [0, 1, 7, 0x80, 0xFF] {
            let mut bad = data.clone();
            bad[at] = value;
            if let Ok(Some(found)) = icc_profile(&bad) {
                let at = found.as_ptr() as usize - bad.as_ptr() as usize;
                assert!(at + found.len() <= bad.len());
            }
        }
    }
}

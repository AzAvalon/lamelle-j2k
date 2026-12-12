//! A decoder that decodes many images: what an earlier image leaves in its working memory must
//! not change a later decode, and what it keeps is bounded.
#![allow(clippy::unwrap_used)]

mod common;

use common::{Lcg, fixture, fixtures};
use lamelle_j2k::{Decoder, Limits, Region, read_header};

/// One decode and its picture, or its error.
type Outcome = Result<(lamelle_j2k::Decoded, Vec<u8>), lamelle_j2k::Error>;

fn decode(decoder: &mut Decoder, data: &[u8], reduce: u8, region: Option<Region>) -> Outcome {
    common::decode(decoder, data, reduce, region, false, 0)
}

fn fresh(data: &[u8], reduce: u8, region: Option<Region>) -> Outcome {
    decode(&mut Decoder::new(), data, reduce, region)
}

fn reductions(data: &[u8]) -> u8 {
    read_header(data).map_or(0, |header| header.reductions.min(3))
}

#[test]
fn tile_a_then_tile_b_is_tile_b() {
    let mut decoder = Decoder::new();
    for a in fixtures() {
        for b in fixtures() {
            for reduce in 0..=reductions(&b.data).min(reductions(&a.data)) {
                decode(&mut decoder, &a.data, reduce, None).unwrap();
                let after = decode(&mut decoder, &b.data, reduce, None);
                assert!(
                    after == fresh(&b.data, reduce, None),
                    "{} then {} at {reduce}",
                    a.name,
                    b.name
                );
            }
        }
    }
}

#[test]
fn another_scale_between_two_tiles() {
    let mut decoder = Decoder::new();
    for fixture in fixtures() {
        let top = reductions(&fixture.data);
        // from the deepest scale to the full one and back
        for reduce in (0..=top).chain((0..top).rev()) {
            let after = decode(&mut decoder, &fixture.data, reduce, None);
            assert!(
                after == fresh(&fixture.data, reduce, None),
                "{} at {reduce}",
                fixture.name
            );
        }
    }
}

#[test]
fn regions_between_whole_images() {
    let mut decoder = Decoder::new();
    let mut random = Lcg(3);
    for fixture in fixtures() {
        let region = Region {
            x: random.below(fixture.width / 2),
            y: random.below(fixture.height / 2),
            width: 1 + random.below(fixture.width / 2),
            height: 1 + random.below(fixture.height / 2),
        };
        for request in [None, Some(region), None, Some(region)] {
            let after = decode(&mut decoder, &fixture.data, 0, request);
            assert!(
                after == fresh(&fixture.data, 0, request),
                "{} {request:?}",
                fixture.name
            );
        }
    }
}

/// A decode of `a` that fails or is cut short leaves the working memory in any state: the decode
/// of `b` after it is still `b` exactly.
#[test]
fn a_hostile_tile_then_a_good_one() {
    let mut decoder = Decoder::new();
    let mut random = Lcg(11);
    let b = fixture("rgb8");
    let expected = fresh(&b.data, 0, None);
    for a in fixtures() {
        let step = (a.data.len() / common::amount(25)).max(1);
        for length in (0..a.data.len()).step_by(step) {
            let _ = decode(&mut decoder, &a.data[..length], 0, None);
            assert!(
                decode(&mut decoder, &b.data, 0, None) == expected,
                "{} cut at {length}",
                a.name
            );
        }
        for _ in 0..common::amount(15) {
            let mut data = a.data.clone();
            for _ in 0..1 + random.below(3) {
                let at = random.below(u32::try_from(data.len()).unwrap()) as usize;
                data[at] = u8::try_from(random.below(256)).unwrap();
            }
            let _ = decode(&mut decoder, &data, 0, None);
            let _ = decode(&mut decoder, &data, reductions(&data), None);
            assert!(
                decode(&mut decoder, &b.data, 0, None) == expected,
                "{} corrupted",
                a.name
            );
            let after = decode(&mut decoder, &a.data, 0, None);
            assert!(
                after == fresh(&a.data, 0, None),
                "{} after its own corruption",
                a.name
            );
        }
    }
}

/// The real tiles of the benchmark, when `LAMELLE_J2K_CORPUS` names their directories: a tile of
/// one corpus, a tile of another, at every scale, against fresh decoders.
#[test]
fn corpus_from_the_environment() {
    let Some(root) = std::env::var_os("LAMELLE_J2K_CORPUS") else {
        return;
    };
    let mut tiles = Vec::new();
    for dir in std::fs::read_dir(root).unwrap() {
        let mut files: Vec<_> = std::fs::read_dir(dir.unwrap().path())
            .unwrap()
            .map(|it| it.unwrap().path())
            .collect();
        files.sort();
        tiles.extend(
            files
                .iter()
                .take(3)
                .map(|path| std::fs::read(path).unwrap()),
        );
    }
    let mut decoder = Decoder::new();
    for (i, a) in tiles.iter().enumerate() {
        let b = &tiles[(i * 7 + 3) % tiles.len()];
        for reduce in 0..=reductions(a).min(reductions(b)) {
            let _ = decoder.decode_into(a, reduce, &mut vec![0; 1 << 22], 1 << 10);
            assert!(
                decode(&mut decoder, b, reduce, None) == fresh(b, reduce, None),
                "tile {i} at {reduce}"
            );
        }
    }
}

#[test]
fn what_a_decoder_keeps_is_bounded() {
    let big = fixture("rgb8-lossy-5-levels");
    let small = fixture("gray8");
    let mut out = vec![0; 130 * 98 * 3];

    // the default keeps what a tile needs
    let mut decoder = Decoder::new();
    assert_eq!(decoder.retained_bytes(), 0);
    decoder
        .decode_into(&small.data, 0, &mut out, 70 * 3)
        .unwrap();
    let kept = decoder.retained_bytes();
    assert!(
        kept > 0,
        "a decoder that kept nothing allocates for every tile"
    );

    // shrink frees it, and the decoder still decodes
    decoder.shrink();
    assert_eq!(decoder.retained_bytes(), 0);
    assert!(
        decoder
            .decode_into(&small.data, 0, &mut out, 70 * 3)
            .is_ok()
    );

    // a decode that needs more than the cap keeps nothing; one that fits keeps its memory
    let cap = u64::try_from(kept).unwrap() * 2;
    let mut decoder = Decoder::with_limits(Limits {
        max_retained: cap,
        ..Limits::default()
    });
    decoder
        .decode_into(&small.data, 0, &mut out, 70 * 3)
        .unwrap();
    assert!(
        decoder.retained_bytes() > 0 && decoder.retained_bytes() <= usize::try_from(cap).unwrap()
    );
    decoder
        .decode_into(&big.data, 0, &mut out, big.width as usize * 3)
        .unwrap();
    assert_eq!(
        decoder.retained_bytes(),
        0,
        "the working set of a big tile is not kept"
    );
    decoder
        .decode_into(&small.data, 0, &mut out, 70 * 3)
        .unwrap();
    assert!(
        decoder.retained_bytes() > 0,
        "a small tile after it keeps its memory again"
    );

    // a cap of zero keeps nothing, on every kind of decode
    let mut decoder = Decoder::with_limits(Limits {
        max_retained: 0,
        ..Limits::default()
    });
    decoder
        .decode_into(&small.data, 0, &mut out, 70 * 3)
        .unwrap();
    assert_eq!(decoder.retained_bytes(), 0);
    let region = Region {
        x: 3,
        y: 3,
        width: 20,
        height: 20,
    };
    decoder
        .decode_region_into(&small.data, 0, region, &mut out, 20 * 3)
        .unwrap();
    assert_eq!(decoder.retained_bytes(), 0);
    let _ = decoder.decode_into(&small.data[..small.data.len() / 2], 0, &mut out, 70 * 3);
    assert_eq!(decoder.retained_bytes(), 0);

    // an error frees what the failed decode held
    let mut decoder = Decoder::new();
    decoder
        .decode_into(&small.data, 0, &mut out, 70 * 3)
        .unwrap();
    let mut corrupt = small.data.clone();
    let len = corrupt.len();
    corrupt[len / 2..].fill(0xFF);
    let _ = decoder.decode_into(&corrupt, 0, &mut out, 70 * 3);
    assert!(
        decoder
            .decode_into(&small.data, 0, &mut out, 70 * 3)
            .is_ok()
    );
}

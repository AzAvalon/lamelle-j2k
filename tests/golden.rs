//! The pixels against j2k 0.15.1 (this crate derives from 0.15.0): every fixture, every reduction
//! the image has, 8-bit and 16-bit buffers, padded rows, regions.
#![cfg(not(target_family = "wasm"))]
#![allow(clippy::unwrap_used)]

mod common;

use common::{Lcg, decode, fixtures, reference};
use lamelle_j2k::{Decoder, Region, read_header};

#[test]
fn every_fixture_at_every_reduction() {
    let mut decoder = Decoder::new();
    for fixture in fixtures() {
        let header = read_header(&fixture.data).unwrap();
        for reduce in 0..=header.reductions.min(5) {
            for wide in [false, true] {
                let (_, ours) = decode(&mut decoder, &fixture.data, reduce, None, wide, 0).unwrap();
                let theirs = reference(&fixture.data, reduce, None, wide);
                assert!(
                    ours == theirs,
                    "{} reduce {reduce} wide {wide}",
                    fixture.name
                );
            }
        }
    }
}

#[test]
fn rows_with_padding() {
    let mut decoder = Decoder::new();
    for name in ["rgb8", "gray16", "ht-rgb8-lossy"] {
        let fixture = common::fixture(name);
        for reduce in 0..=read_header(&fixture.data).unwrap().reductions.min(2) {
            let (_, plain) = decode(
                &mut decoder,
                &fixture.data,
                reduce,
                None,
                fixture.depth > 8,
                0,
            )
            .unwrap();
            let (_, padded) = decode(
                &mut decoder,
                &fixture.data,
                reduce,
                None,
                fixture.depth > 8,
                5,
            )
            .unwrap();
            assert!(plain == padded, "{name} reduce {reduce}");
        }
    }
}

#[test]
fn regions_at_every_reduction() {
    let mut decoder = Decoder::new();
    let mut random = Lcg(7);
    for fixture in fixtures() {
        let header = read_header(&fixture.data).unwrap();
        for reduce in 0..=header.reductions.min(3) {
            for _ in 0..3 {
                let x = random.below(fixture.width);
                let y = random.below(fixture.height);
                let region = Region {
                    x,
                    y,
                    width: 1 + random.below(fixture.width - x),
                    height: 1 + random.below(fixture.height - y),
                };
                let wide = fixture.depth > 8;
                let ours = decode(&mut decoder, &fixture.data, reduce, Some(region), wide, 3);
                let Ok((_, ours)) = ours else {
                    // a region that holds no pixel of the reduced picture is refused
                    continue;
                };
                let theirs = reference(&fixture.data, reduce, Some(region), wide);
                assert!(
                    ours == theirs,
                    "{} {region:?} reduce {reduce}",
                    fixture.name
                );
            }
        }
    }
}

#[test]
fn the_whole_image_as_a_region_is_the_image() {
    let mut decoder = Decoder::new();
    for name in ["rgb8-tiled", "ht-gray16", "gray8-5-levels"] {
        let fixture = common::fixture(name);
        let whole = Region {
            x: 0,
            y: 0,
            width: fixture.width,
            height: fixture.height,
        };
        for reduce in 0..=read_header(&fixture.data).unwrap().reductions.min(3) {
            let wide = fixture.depth > 8;
            let (_, image) = decode(&mut decoder, &fixture.data, reduce, None, wide, 0).unwrap();
            let (_, region) =
                decode(&mut decoder, &fixture.data, reduce, Some(whole), wide, 0).unwrap();
            assert!(image == region, "{name} reduce {reduce}");
        }
    }
}

/// The corpus of the benchmark, when `LAMELLE_J2K_CORPUS` names a directory of directories of
/// `.j2k` files: the same pixels as j2k on every file, at the reductions 0 to 3.
#[test]
fn corpus_from_the_environment() {
    let Some(root) = std::env::var_os("LAMELLE_J2K_CORPUS") else {
        return;
    };
    let mut decoder = Decoder::new();
    for dir in std::fs::read_dir(root).unwrap() {
        for file in std::fs::read_dir(dir.unwrap().path()).unwrap() {
            let data = std::fs::read(file.unwrap().path()).unwrap();
            let header = read_header(&data).unwrap();
            for reduce in 0..=header.reductions.min(3) {
                let wide = header.bit_depth > 8;
                let (_, ours) = decode(&mut decoder, &data, reduce, None, wide, 0).unwrap();
                assert!(
                    ours == reference(&data, reduce, None, wide),
                    "reduce {reduce}"
                );
            }
        }
    }
}

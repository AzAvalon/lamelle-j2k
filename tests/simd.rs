//! The vector kernels give the pixels of the scalar code: every instruction set the processor
//! runs, on every fixture, at every reduction, whole and by region. `LAMELLE_J2K_SIMD` (the
//! environment) caps the set for a whole run (`make test-isa`); this test compares in one run.
#![cfg(feature = "fuzzing")]
#![allow(clippy::unwrap_used)]

mod common;

use common::{Lcg, fixtures};
use lamelle_j2k::fuzzing::{instruction_sets, with_instruction_set};
use lamelle_j2k::{Decoder, Region, read_header};

/// AVX-512 is there with its feature only, whatever the processor has.
#[test]
fn avx512_needs_its_feature() {
    if !cfg!(feature = "avx512") {
        assert!(!instruction_sets().contains(&"avx512"));
    }
}

#[test]
fn every_instruction_set_gives_the_scalar_pixels() {
    let sets = instruction_sets();
    assert_eq!(sets[0], "scalar");
    let mut random = Lcg(5);
    for fixture in fixtures() {
        let header = read_header(&fixture.data).unwrap();
        for reduce in 0..=header.reductions.min(3) {
            let region = Region {
                x: random.below(fixture.width / 3),
                y: random.below(fixture.height / 3),
                width: 1 + random.below(fixture.width / 2),
                height: 1 + random.below(fixture.height / 2),
            };
            for wide in [false, true] {
                for request in [None, Some(region)] {
                    let decode = |name: &str| {
                        with_instruction_set(name, || {
                            common::decode(
                                &mut Decoder::new(),
                                &fixture.data,
                                reduce,
                                request,
                                wide,
                                0,
                            )
                        })
                    };
                    let scalar = decode("scalar");
                    for set in &sets[1..] {
                        assert!(
                            decode(set) == scalar,
                            "{} at {reduce} on {set}",
                            fixture.name
                        );
                    }
                }
            }
        }
    }
}

/// A decoder reused across instruction sets: what one set leaves behind does not change another.
#[test]
fn a_reused_decoder_across_instruction_sets() {
    let sets = instruction_sets();
    let mut decoder = Decoder::new();
    for fixture in fixtures() {
        let expected = with_instruction_set("scalar", || {
            common::decode(&mut Decoder::new(), &fixture.data, 0, None, false, 0)
        });
        for set in &sets {
            let got = with_instruction_set(set, || {
                common::decode(&mut decoder, &fixture.data, 0, None, false, 0)
            });
            assert!(got == expected, "{} on {set}", fixture.name);
        }
    }
}

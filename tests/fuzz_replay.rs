//! The fuzz targets' seeds and past failures (fuzz/seeds, fuzz/regressions) through the entry
//! points, as the fuzzer runs them.
#![cfg(feature = "fuzzing")]
#![allow(clippy::unwrap_used)]

use std::path::PathBuf;

/// A fuzz target's entry point.
type Target = fn(&[u8]);

fn inputs(dir: &str) -> Vec<Vec<u8>> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(dir);
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .map(|entry| entry.unwrap().path())
        .filter(|path| path.is_file())
        .map(|path| std::fs::read(path).unwrap())
        .collect()
}

#[test]
fn seeds_and_regressions() {
    let targets: [(&str, Target); 4] = [
        ("decode", lamelle_j2k::fuzzing::decode),
        ("header", lamelle_j2k::fuzzing::header),
        ("icc", lamelle_j2k::fuzzing::icc),
        ("reuse", lamelle_j2k::fuzzing::reuse),
    ];
    for (name, target) in targets {
        for dir in [
            format!("fuzz/seeds/{name}"),
            format!("fuzz/regressions/{name}"),
        ] {
            for input in inputs(&dir) {
                target(&input);
            }
        }
    }
}

/// Every seed through every target: a seed of one is a good input of the others, and none of
/// them panics.
#[test]
fn every_seed_through_every_target() {
    for dir in ["decode", "header", "icc", "reuse"] {
        for input in inputs(&format!("fuzz/seeds/{dir}")) {
            lamelle_j2k::fuzzing::header(&input);
            lamelle_j2k::fuzzing::icc(&input);
            lamelle_j2k::fuzzing::decode(&input);
            lamelle_j2k::fuzzing::reuse(&input);
        }
    }
}

//! Makes the fixtures of `tests/data` with j2k 0.15's encoder, on request:
//! `cargo test --test generate -- --ignored`.
#![cfg(not(target_family = "wasm"))]
#![allow(clippy::unwrap_used)]

use j2k::{
    J2kBlockCodingMode, J2kLosslessEncodeOptions, J2kLosslessSamples, J2kLossyEncodeOptions,
    J2kLossySamples, J2kProgressionOrder, encode_j2k_lossless, encode_j2k_lossy,
};

/// How a fixture is coded.
#[derive(Clone, Copy)]
struct Spec {
    name: &'static str,
    width: u32,
    height: u32,
    components: u16,
    depth: u8,
    high_throughput: bool,
    lossy: bool,
    tile: Option<(u32, u32)>,
    levels: Option<u8>,
    progression: Option<&'static str>,
}

const fn spec(name: &'static str, width: u32, height: u32, components: u16, depth: u8) -> Spec {
    Spec {
        name,
        width,
        height,
        components,
        depth,
        high_throughput: false,
        lossy: false,
        tile: None,
        levels: Some(3),
        progression: None,
    }
}

const SPECS: &[Spec] = &[
    spec("gray8", 67, 65, 1, 8),
    spec("rgb8", 70, 66, 3, 8),
    spec("gray16", 66, 71, 1, 16),
    spec("gray12", 65, 68, 1, 12),
    spec("rgb16", 69, 67, 3, 16),
    Spec {
        lossy: true,
        ..spec("rgb8-lossy", 73, 70, 3, 8)
    },
    Spec {
        lossy: true,
        ..spec("gray8-lossy", 71, 73, 1, 8)
    },
    Spec {
        lossy: true,
        ..spec("rgb16-lossy", 68, 68, 3, 16)
    },
    Spec {
        levels: Some(5),
        ..spec("gray8-5-levels", 129, 97, 1, 8)
    },
    Spec {
        levels: Some(5),
        lossy: true,
        ..spec("rgb8-lossy-5-levels", 130, 98, 3, 8)
    },
    Spec {
        tile: Some((32, 32)),
        ..spec("rgb8-tiled", 100, 80, 3, 8)
    },
    Spec {
        tile: Some((40, 24)),
        lossy: true,
        ..spec("rgb8-lossy-tiled", 97, 71, 3, 8)
    },
    Spec {
        progression: Some("RLCP"),
        ..spec("gray8-rlcp", 64, 64, 1, 8)
    },
    Spec {
        progression: Some("RPCL"),
        ..spec("gray8-rpcl", 64, 64, 1, 8)
    },
    Spec {
        progression: Some("PCRL"),
        ..spec("gray8-pcrl", 64, 64, 1, 8)
    },
    Spec {
        progression: Some("CPRL"),
        ..spec("rgb8-cprl", 64, 64, 3, 8)
    },
    Spec {
        high_throughput: true,
        ..spec("ht-gray8", 67, 65, 1, 8)
    },
    Spec {
        high_throughput: true,
        ..spec("ht-rgb8", 70, 66, 3, 8)
    },
    Spec {
        high_throughput: true,
        lossy: true,
        ..spec("ht-rgb8-lossy", 73, 70, 3, 8)
    },
    Spec {
        high_throughput: true,
        ..spec("ht-gray16", 66, 71, 1, 16)
    },
    Spec {
        high_throughput: true,
        levels: Some(5),
        ..spec("ht-rgb8-5-levels", 130, 98, 3, 8)
    },
    Spec {
        high_throughput: true,
        tile: Some((32, 32)),
        ..spec("ht-rgb8-tiled", 100, 80, 3, 8)
    },
    spec("rgb12", 66, 69, 3, 12),
    Spec {
        high_throughput: true,
        lossy: true,
        ..spec("ht-rgb12-lossy", 71, 66, 3, 12)
    },
];

/// A picture of any size and depth: smooth gradients, edges and a little noise from a fixed
/// seed, as the bytes of the samples (16 bits little-endian above 8 bits).
fn picture(width: u32, height: u32, components: u16, depth: u8) -> Vec<u8> {
    let max = (1_u32 << depth) - 1;
    let mut state = 0x2545_f491_4f6c_dd1d_u64 ^ u64::from(width) << 20 ^ u64::from(height);
    let mut bytes = Vec::new();
    for y in 0..height {
        for x in 0..width {
            for c in 0..u32::from(components) {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                let noise = u32::try_from(state >> 60).unwrap();
                let smooth = (x * 3 + y * 5 + c * 40) % 256;
                let edge = if (x / 9 + y / 7) % 3 == 0 { 90 } else { 0 };
                let value = (smooth + edge + noise) % 256 * max / 255;
                if depth > 8 {
                    bytes.extend_from_slice(&u16::try_from(value).unwrap().to_le_bytes());
                } else {
                    bytes.push(u8::try_from(value).unwrap());
                }
            }
        }
    }
    bytes
}

fn encode(spec: &Spec) -> Vec<u8> {
    let pixels = picture(spec.width, spec.height, spec.components, spec.depth);
    let mode = if spec.high_throughput {
        J2kBlockCodingMode::HighThroughput
    } else {
        J2kBlockCodingMode::Classic
    };
    let progression = spec.progression.map(|name| match name {
        "RLCP" => J2kProgressionOrder::Rlcp,
        "RPCL" => J2kProgressionOrder::Rpcl,
        "PCRL" => J2kProgressionOrder::Pcrl,
        _ => J2kProgressionOrder::Cprl,
    });
    let (w, h, c, d) = (spec.width, spec.height, spec.components, spec.depth);
    if spec.lossy {
        let samples = J2kLossySamples::new(&pixels, w, h, c, d, false).unwrap();
        let mut options = J2kLossyEncodeOptions::default()
            .with_block_coding_mode(mode)
            .with_max_decomposition_levels(spec.levels)
            .with_tile_size(spec.tile);
        if let Some(progression) = progression {
            options = options.with_progression(progression);
        }
        encode_j2k_lossy(samples, &options).unwrap().codestream
    } else {
        let samples = J2kLosslessSamples::new(&pixels, w, h, c, d, false).unwrap();
        let mut options = J2kLosslessEncodeOptions::default()
            .with_block_coding_mode(mode)
            .with_max_decomposition_levels(spec.levels)
            .with_tile_size(spec.tile);
        if let Some(progression) = progression {
            options = options.with_progression(progression);
        }
        encode_j2k_lossless(samples, &options).unwrap().codestream
    }
}

#[test]
#[ignore = "writes files"]
fn generate() {
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    std::fs::create_dir_all(&dir).unwrap();
    for spec in SPECS {
        std::fs::write(dir.join(format!("{}.j2k", spec.name)), encode(spec)).unwrap();
    }
}

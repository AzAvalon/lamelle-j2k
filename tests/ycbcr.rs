//! `ColorConversion::YcbcrToRgb`: the pixels of the plain decode, each turned from YCbCr to RGB
//! with OpenSlide's tables (lamelle's code, copied as it is) at 8 bits, and with the same formula
//! at the image's depth in `f64` for 16-bit samples of deeper images, for every colour fixture
//! with and without its colour transform, at every reduction, with padded rows and in regions.
#![allow(clippy::unwrap_used)]

mod common;

use common::{Lcg, decode, fixtures};
use lamelle_j2k::{ColorConversion, Decoder, Error, Region, read_header};

/// lamelle's `YcbcrTables::openslide` (crates/lamelle/src/codecs/ycbcr.rs).
struct YcbcrTables {
    r: [i32; 256],
    g_cb: [i32; 256],
    g_cr: [i32; 256],
    b: [i32; 256],
}

impl YcbcrTables {
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn openslide() -> YcbcrTables {
        let mut t = YcbcrTables {
            r: [0; 256],
            g_cb: [0; 256],
            g_cr: [0; 256],
            b: [0; 256],
        };
        for v in 0..256 {
            let c = f64::from(v as i32 - 128);
            t.r[v] = (1.402 * c).round() as i32;
            t.g_cb[v] = (65536.0 * (0.5 - 0.34414 * c)).round() as i32;
            t.g_cr[v] = (65536.0 * (-0.71414 * c)).round() as i32;
            t.b[v] = (1.772 * c).round() as i32;
        }
        t
    }

    fn delta(&self, cb: u8, cr: u8) -> [i32; 3] {
        let (cb, cr) = (cb as usize, cr as usize);
        let g = (self.g_cb[cb] + self.g_cr[cr]) >> 16;
        [self.r[cr], g, self.b[cb]]
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn rgb(&self, y: i32, cb: u8, cr: u8) -> [u8; 3] {
        self.delta(cb, cr).map(|d| (y + d).clamp(0, 255) as u8)
    }
}

/// lamelle's conversion of a decoded YCbCr picture today: a pass over its pixels.
fn convert(tables: &YcbcrTables, pixels: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(pixels.len());
    for p in pixels.as_chunks::<3>().0 {
        out.extend_from_slice(&tables.rgb(i32::from(p[0]), p[1], p[2]));
    }
    out
}

/// OpenSlide's formula at `bits` bits (offset `2^(bits - 1)`), clamped, in `f64`.
#[allow(clippy::cast_possible_truncation)]
fn deep_f64([y, cb, cr]: [i32; 3], bits: u8) -> [i32; 3] {
    let c = f64::from(1_i32 << (bits - 1));
    let (cb, cr) = (f64::from(cb) - c, f64::from(cr) - c);
    let g = ((65536.0 * (0.5 - 0.34414 * cb)).round() as i64
        + (65536.0 * (-0.71414 * cr)).round() as i64)
        >> 16;
    let max = (1_i32 << bits) - 1;
    [
        y + (1.402 * cr).round() as i32,
        y + g as i32,
        y + (1.772 * cb).round() as i32,
    ]
    .map(|it| it.clamp(0, max))
}

/// Whether `ours`, 16-bit samples (little-endian bytes), is `plain` of an image of `depth` bits
/// turned to RGB: 8-bit samples (0..=255) with the tables, deeper ones with
/// [`deep_f64`], which may round a red product that is exactly halfway the other way.
fn matches_wide(tables: &YcbcrTables, ours: &[u8], plain: &[u8], depth: u8) -> bool {
    let pixels = |bytes: &[u8]| -> Vec<[i32; 3]> {
        bytes
            .as_chunks::<6>()
            .0
            .iter()
            .map(|p| [0, 1, 2].map(|c| i32::from(u16::from_le_bytes([p[2 * c], p[2 * c + 1]]))))
            .collect()
    };
    let (ours, plain) = (pixels(ours), pixels(plain));
    ours.len() == plain.len()
        && ours.iter().zip(&plain).all(|(ours, &[y, cb, cr])| {
            if depth <= 8 {
                let [cb, cr] = [cb, cr].map(|it| u8::try_from(it).unwrap());
                let expected = tables.rgb(y, cb, cr).map(i32::from);
                return *ours == expected;
            }
            let expected = deep_f64([y, cb, cr], depth);
            let red_tie = (701 * i64::from(cr - (1 << (depth - 1)))).rem_euclid(500) == 250;
            ours[1..] == expected[1..]
                && (ours[0] == expected[0] || (red_tie && (ours[0] - expected[0]).abs() == 1))
        })
}

/// `data` with the colour transform of its COD marker switched off: three plain components,
/// as Aperio's YCbCr tiles are coded.
fn without_mct(data: &[u8]) -> Vec<u8> {
    let mut data = data.to_vec();
    let cod = data.windows(2).position(|it| it == [0xFF, 0x52]).unwrap();
    data[cod + 8] = 0;
    data
}

/// The colour fixtures and their depth, as coded and without their colour transform.
fn colour_images() -> Vec<(String, Vec<u8>, u8)> {
    fixtures()
        .iter()
        .filter(|it| it.components == 3)
        .flat_map(|it| {
            [
                (it.name.to_string(), it.data.clone(), it.depth),
                (
                    format!("{} no MCT", it.name),
                    without_mct(&it.data),
                    it.depth,
                ),
            ]
        })
        .collect()
}

fn ycbcr_decoder() -> Decoder {
    let mut decoder = Decoder::new();
    decoder.set_color_conversion(ColorConversion::YcbcrToRgb);
    decoder
}

/// The plain decode then the conversion of its pixels, against the decode with the conversion:
/// into 8-bit samples, or into 16-bit ones (`wide`) of an image of `depth` bits.
#[allow(clippy::too_many_arguments)]
fn check(
    tables: &YcbcrTables,
    (plain, ycbcr): (&mut Decoder, &mut Decoder),
    data: &[u8],
    reduce: u8,
    region: Option<Region>,
    pad: usize,
    (wide, depth): (bool, u8),
) -> bool {
    let Ok((_, expected)) = decode(plain, data, reduce, region, wide, pad) else {
        return false;
    };
    let (_, ours) = decode(ycbcr, data, reduce, region, wide, pad).unwrap();
    if wide {
        matches_wide(tables, &ours, &expected, depth)
    } else {
        ours == convert(tables, &expected)
    }
}

#[test]
fn every_colour_fixture_at_every_reduction() {
    let tables = YcbcrTables::openslide();
    let (mut plain, mut ycbcr) = (Decoder::new(), ycbcr_decoder());
    for (name, data, depth) in colour_images() {
        for reduce in 0..=read_header(&data).unwrap().reductions.min(5) {
            for (pad, wide) in [(0, false), (7, false), (0, true), (5, true)] {
                let decoders = (&mut plain, &mut ycbcr);
                let ok = check(&tables, decoders, &data, reduce, None, pad, (wide, depth));
                assert!(ok, "{name} reduce {reduce} pad {pad} wide {wide}");
            }
        }
    }
}

#[test]
fn regions_at_every_reduction() {
    let tables = YcbcrTables::openslide();
    let (mut plain, mut ycbcr) = (Decoder::new(), ycbcr_decoder());
    let mut random = Lcg(11);
    for (name, data, depth) in colour_images() {
        let header = read_header(&data).unwrap();
        for reduce in 0..=header.reductions.min(3) {
            for _ in 0..4 {
                let x = random.below(header.width);
                let y = random.below(header.height);
                let region = Region {
                    x,
                    y,
                    width: 1 + random.below(header.width - x),
                    height: 1 + random.below(header.height - y),
                };
                // a region that holds no pixel of the reduced picture is refused: skipped
                if decode(&mut plain, &data, reduce, Some(region), false, 0).is_err() {
                    continue;
                }
                for wide in [false, true] {
                    let decoders = (&mut plain, &mut ycbcr);
                    let ok = check(
                        &tables,
                        decoders,
                        &data,
                        reduce,
                        Some(region),
                        3,
                        (wide, depth),
                    );
                    assert!(ok, "{name} {region:?} reduce {reduce} wide {wide}");
                }
            }
        }
    }
}

#[test]
fn refused_where_it_cannot_apply() {
    let mut decoder = ycbcr_decoder();
    let gray = common::fixture("gray8");
    let mut out = vec![0_u8; (gray.width * gray.height) as usize];
    assert_eq!(
        decoder.decode_into(&gray.data, 0, &mut out, gray.width as usize),
        Err(Error::Unsupported)
    );
    // the plain decode after a refused one, and after the conversion is switched off
    decoder.set_color_conversion(ColorConversion::None);
    assert!(
        decoder
            .decode_into(&gray.data, 0, &mut out, gray.width as usize)
            .is_ok()
    );
}

/// One decoder switching between the plain decode and the conversion keeps no state of the
/// other: each gives what a fresh decoder gives.
#[test]
fn switching_back_and_forth() {
    let fixture = common::fixture("rgb8-lossy");
    let (mut fresh_plain, mut fresh_ycbcr) = (Decoder::new(), ycbcr_decoder());
    let expected_plain = decode(&mut fresh_plain, &fixture.data, 1, None, false, 0).unwrap();
    let expected_ycbcr = decode(&mut fresh_ycbcr, &fixture.data, 1, None, false, 0).unwrap();
    let mut decoder = Decoder::new();
    for round in 0..3 {
        let conversion = if round % 2 == 0 {
            ColorConversion::YcbcrToRgb
        } else {
            ColorConversion::None
        };
        decoder.set_color_conversion(conversion);
        let got = decode(&mut decoder, &fixture.data, 1, None, false, 0).unwrap();
        let expected = if round % 2 == 0 {
            &expected_ycbcr
        } else {
            &expected_plain
        };
        assert!(&got == expected, "round {round}");
    }
}

/// The benchmark's corpus, when `LAMELLE_J2K_CORPUS` names a directory of directories of `.j2k`
/// files: every 8-bit colour file at the reductions 0 to 3, whole and in a region.
#[cfg(not(target_family = "wasm"))]
#[test]
fn corpus_from_the_environment() {
    let Some(root) = std::env::var_os("LAMELLE_J2K_CORPUS") else {
        return;
    };
    let tables = YcbcrTables::openslide();
    let (mut plain, mut ycbcr) = (Decoder::new(), ycbcr_decoder());
    for dir in std::fs::read_dir(root).unwrap() {
        for file in std::fs::read_dir(dir.unwrap().path()).unwrap() {
            let path = file.unwrap().path();
            let data = std::fs::read(&path).unwrap();
            let header = read_header(&data).unwrap();
            if header.components != 3 {
                continue;
            }
            let region = Region {
                x: header.width / 5,
                y: header.height / 3,
                width: header.width / 2,
                height: header.height / 2,
            };
            for reduce in 0..=header.reductions.min(3) {
                for region in [None, Some(region)] {
                    for wide in [false, true] {
                        let decoders = (&mut plain, &mut ycbcr);
                        let format = (wide, header.bit_depth);
                        let ok = check(&tables, decoders, &data, reduce, region, 0, format);
                        assert!(ok, "{} reduce {reduce} {region:?}", path.display());
                    }
                }
            }
        }
    }
}

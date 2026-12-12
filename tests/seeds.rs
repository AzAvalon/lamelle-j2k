//! Writes the seeds of the fuzz targets (`fuzz/seeds`) from the fixtures. Run on request:
//! `cargo test --test seeds -- --ignored`.
#![allow(clippy::unwrap_used)]

mod common;

use std::path::PathBuf;

fn write(target: &str, name: &str, bytes: &[u8]) {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("fuzz/seeds")
        .join(target);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join(name), bytes).unwrap();
}

#[test]
#[ignore = "writes files"]
fn seeds() {
    let small = ["gray8", "rgb8", "gray16", "ht-gray8", "rgb8-tiled"];
    for name in small {
        let fixture = common::fixture(name);
        // mode: reduce 0, and reduce 1, 16-bit samples with padding, a region
        write(
            "decode",
            &format!("{name}-o0"),
            &[&[0], &fixture.data[..]].concat(),
        );
        write(
            "decode",
            &format!("{name}-o1"),
            &[&[1], &fixture.data[..]].concat(),
        );
        write(
            "decode",
            &format!("{name}-wide-pad"),
            &[&[0x10 | 0x60], &fixture.data[..]].concat(),
        );
        let region = [0x08, 5, 0, 3, 0, 20, 0, 17, 0];
        write(
            "decode",
            &format!("{name}-region"),
            &[&region[..], &fixture.data[..]].concat(),
        );
        write("header", name, &fixture.data);
        let length = u16::try_from(fixture.data.len() + 1).unwrap().to_le_bytes();
        let first = [
            &length[..],
            &[0],
            &fixture.data[..],
            &[1],
            &fixture.data[..],
        ]
        .concat();
        write("reuse", name, &first);
    }
    // JP2 files: a profile of each method, an enumerated colour space, two profiles
    let profile: Vec<u8> = (0..=255).cycle().take(300).collect();
    let gray = common::fixture("gray8");
    for (name, colours) in [
        ("method-2", vec![common::colr(2, &profile)]),
        ("method-3", vec![common::colr(3, &profile)]),
        ("enumerated", vec![common::colr(1, &[0, 0, 0, 17])]),
        (
            "two",
            vec![common::colr(1, &[0, 0, 0, 16]), common::colr(3, &profile)],
        ),
    ] {
        let file = common::jp2(gray, &colours);
        write("icc", name, &file);
        write("header", &format!("jp2-{name}"), &file);
        write(
            "decode",
            &format!("jp2-{name}"),
            &[&[0], &file[..]].concat(),
        );
    }
    write("icc", "bare-codestream", &gray.data);
    let rgb = common::fixture("rgb8");
    let gray = common::fixture("gray8");
    let pair = [
        &u16::try_from(rgb.data.len() + 1).unwrap().to_le_bytes()[..],
        &[0],
        &rgb.data[..],
        &[0],
        &gray.data[..],
    ]
    .concat();
    write("reuse", "rgb8-then-gray8", &pair);
    let cut = [
        &u16::try_from(rgb.data.len() / 2 + 1).unwrap().to_le_bytes()[..],
        &[0],
        &rgb.data[..rgb.data.len() / 2],
        &[0],
        &gray.data[..],
    ]
    .concat();
    write("reuse", "cut-rgb8-then-gray8", &cut);
}

//! What the tests share: the fixtures, a decode into a buffer of its size, and j2k 0.15 as the
//! reference of the pixels.
#![allow(dead_code, clippy::unwrap_used, clippy::expect_used)]

use lamelle_j2k::{Decoded, Decoder, Error, Region};
use std::sync::OnceLock;

/// One image to decode: the JPEG 2000 file and what it was made of.
pub struct Fixture {
    pub name: &'static str,
    pub data: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub components: u16,
    pub depth: u8,
}

/// The fixtures of `tests/data`: name, width, height, components, bits. `cargo test --test
/// generate -- --ignored` makes them again, with j2k 0.15's encoder, but for `gray8-layers`, by
/// OpenJPEG 2.5.4: four quality layers without a termination between them, which j2k cannot make.
const FIXTURES: &[(&str, u32, u32, u16, u8)] = &[
    ("gray8", 67, 65, 1, 8),
    ("rgb8", 70, 66, 3, 8),
    ("gray16", 66, 71, 1, 16),
    ("gray12", 65, 68, 1, 12),
    ("rgb16", 69, 67, 3, 16),
    ("rgb8-lossy", 73, 70, 3, 8),
    ("gray8-lossy", 71, 73, 1, 8),
    ("rgb16-lossy", 68, 68, 3, 16),
    ("gray8-5-levels", 129, 97, 1, 8),
    ("rgb8-lossy-5-levels", 130, 98, 3, 8),
    ("rgb8-tiled", 100, 80, 3, 8),
    ("rgb8-lossy-tiled", 97, 71, 3, 8),
    ("gray8-rlcp", 64, 64, 1, 8),
    ("gray8-rpcl", 64, 64, 1, 8),
    ("gray8-pcrl", 64, 64, 1, 8),
    ("rgb8-cprl", 64, 64, 3, 8),
    ("ht-gray8", 67, 65, 1, 8),
    ("ht-rgb8", 70, 66, 3, 8),
    ("ht-rgb8-lossy", 73, 70, 3, 8),
    ("ht-gray16", 66, 71, 1, 16),
    ("ht-rgb8-5-levels", 130, 98, 3, 8),
    ("ht-rgb8-tiled", 100, 80, 3, 8),
    ("rgb12", 66, 69, 3, 12),
    ("ht-rgb12-lossy", 71, 66, 3, 12),
    ("gray8-layers", 160, 144, 1, 8),
];

/// The fixtures: classic and HT block coding, lossless (5/3, RCT) and lossy (9/7, ICT), 8 to 16
/// bits, 1 and 3 components, tiles, five wavelet levels, the progression orders.
pub fn fixtures() -> &'static [Fixture] {
    static LOADED: OnceLock<Vec<Fixture>> = OnceLock::new();
    LOADED.get_or_init(|| {
        FIXTURES
            .iter()
            .map(|&(name, width, height, components, depth)| Fixture {
                name,
                data: std::fs::read(data_dir().join(format!("{name}.j2k"))).unwrap(),
                width,
                height,
                components,
                depth,
            })
            .collect()
    })
}

fn data_dir() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data")
}

/// The fixture called `name`.
pub fn fixture(name: &str) -> &'static Fixture {
    fixtures().iter().find(|it| it.name == name).unwrap()
}

/// `data` decoded with `decoder` into a buffer with rows `pad` samples longer than the
/// picture's, as bytes (16-bit samples little-endian), the padding removed; checks the padding is
/// left as it was. `wide` picks the 16-bit buffer.
pub fn decode(
    decoder: &mut Decoder,
    data: &[u8],
    reduce: u8,
    region: Option<Region>,
    wide: bool,
    pad: usize,
) -> Result<(Decoded, Vec<u8>), Error> {
    let size = decoder.output_size(data, reduce, region)?;
    let row = size.width as usize * usize::from(size.components);
    let stride = row + pad;
    let rows = size.height as usize;
    let len = rows.saturating_sub(1) * stride + row;
    let mut bytes = Vec::new();
    let decoded = if wide {
        let mut out = vec![0xabcd_u16; len];
        let decoded = match region {
            None => decoder.decode_into_u16(data, reduce, &mut out, stride)?,
            Some(region) => {
                decoder.decode_region_into_u16(data, reduce, region, &mut out, stride)?
            }
        };
        for line in out.chunks(stride) {
            assert!(
                line[row..].iter().all(|&it| it == 0xabcd),
                "padding written"
            );
            bytes.extend(line[..row].iter().flat_map(|it| it.to_le_bytes()));
        }
        decoded
    } else {
        let mut out = vec![0xcd_u8; len];
        let decoded = match region {
            None => decoder.decode_into(data, reduce, &mut out, stride)?,
            Some(region) => decoder.decode_region_into(data, reduce, region, &mut out, stride)?,
        };
        for line in out.chunks(stride) {
            assert!(line[row..].iter().all(|&it| it == 0xcd), "padding written");
            bytes.extend_from_slice(&line[..row]);
        }
        decoded
    };
    assert_eq!(decoded, size, "output_size is what the decode writes");
    Ok((decoded, bytes))
}

/// j2k 0.15's pixels of the same decode: serial, the whole image or a region, as bytes. Its
/// 16-bit samples of an 8-bit image are widened (times 257): they are taken back to the native
/// range, which lamelle-j2k writes.
#[cfg(not(target_family = "wasm"))]
pub fn reference(data: &[u8], reduce: u8, region: Option<Region>, wide: bool) -> Vec<u8> {
    use j2k::{CpuDecodeParallelism, Downscale, J2kDecoder, J2kScratchPool, PixelFormat, Rect};
    let mut decoder = J2kDecoder::new(data).unwrap();
    decoder.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
    let info = decoder.info().clone();
    let format = match (info.components, wide) {
        (1, false) => PixelFormat::Gray8,
        (3, false) => PixelFormat::Rgb8,
        (4, false) => PixelFormat::Rgba8,
        (1, true) => PixelFormat::Gray16,
        (3, true) => PixelFormat::Rgb16,
        (_, _) => PixelFormat::Rgba16,
    };
    let mut pool = J2kScratchPool::new();
    let sample = if wide { 2 } else { 1 };
    let roi = region.map_or(Rect::full(info.dimensions), |it| Rect {
        x: it.x,
        y: it.y,
        w: it.width,
        h: it.height,
    });
    let plan = decoder
        .region_decode_plan_with_control(format, roi, reduce, &j2k::J2kDecodeControl::default())
        .unwrap();
    let stride = plan.output_region.w as usize * usize::from(info.components) * sample;
    let mut out = vec![0; stride * plan.output_region.h as usize];
    match (region, reduce) {
        (None, 0..=3) => {
            let scale = [
                Downscale::None,
                Downscale::Half,
                Downscale::Quarter,
                Downscale::Eighth,
            ][usize::from(reduce)];
            decoder
                .decode_scaled_into(&mut pool, &mut out, stride, format, scale)
                .unwrap();
        }
        _ => {
            decoder
                .decode_region_scaled_pow2_into(&mut pool, &mut out, stride, format, roi, reduce)
                .unwrap();
        }
    }
    if wide && info.bit_depth <= 8 {
        for sample in out.as_chunks_mut::<2>().0 {
            *sample = (u16::from_le_bytes(*sample) / 257).to_le_bytes();
        }
    }
    out
}

/// A box: its length, its type and its contents.
pub fn jp2_box(kind: &[u8; 4], contents: &[u8]) -> Vec<u8> {
    let mut bytes = u32::try_from(contents.len() + 8)
        .unwrap()
        .to_be_bytes()
        .to_vec();
    bytes.extend_from_slice(kind);
    bytes.extend_from_slice(contents);
    bytes
}

/// The colour box of a profile: method, precedence, approximation, then the profile.
pub fn colr(method: u8, profile: &[u8]) -> Vec<u8> {
    let mut contents = vec![method, 0, 0];
    contents.extend_from_slice(profile);
    jp2_box(b"colr", &contents)
}

/// A JP2 file around `codestream`, its header box holding `colours`.
pub fn jp2(fixture: &Fixture, colours: &[Vec<u8>]) -> Vec<u8> {
    let mut ihdr = fixture.height.to_be_bytes().to_vec();
    ihdr.extend_from_slice(&fixture.width.to_be_bytes());
    ihdr.extend_from_slice(&fixture.components.to_be_bytes());
    ihdr.extend_from_slice(&[fixture.depth - 1, 7, 0, 0]);
    let mut header = jp2_box(b"ihdr", &ihdr);
    for colour in colours {
        header.extend_from_slice(colour);
    }
    let mut bytes = signature();
    bytes.extend(jp2_box(b"ftyp", b"jp2 \0\0\0\0jp2 "));
    bytes.extend(jp2_box(b"jp2h", &header));
    bytes.extend(jp2_box(b"jp2c", &fixture.data));
    bytes
}

pub fn signature() -> Vec<u8> {
    vec![0, 0, 0, 12, b'j', b'P', b' ', b' ', 0x0D, 0x0A, 0x87, 0x0A]
}

/// `count`, or an eighth of it when `LAMELLE_TEST_REDUCED` is set (the sanitizer runs, which are
/// 10 to 50 times slower).
pub fn amount(count: usize) -> usize {
    if std::env::var_os("LAMELLE_TEST_REDUCED").is_some() {
        (count / 8).max(1)
    } else {
        count
    }
}

/// A small deterministic generator of numbers below `bound`.
pub struct Lcg(pub u64);

impl Lcg {
    pub fn below(&mut self, bound: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from((self.0 >> 33) % u64::from(bound)).unwrap()
    }
}

/// A marker segment: its code, its length and its contents.
pub fn segment(code: u8, contents: &[u8]) -> Vec<u8> {
    let length = u16::try_from(contents.len() + 2).unwrap();
    [&[0xFF, code][..], &length.to_be_bytes(), contents].concat()
}

/// A valid codestream without coefficients: its packets are bytes of zero, "empty packet" each.
/// The samples of its picture are all half of their range (of the components it has samples of).
#[derive(Clone)]
pub struct Empty {
    /// The far corner of the image on the reference grid, and its near one.
    pub extent: (u32, u32),
    pub origin: (u32, u32),
    pub tile: (u32, u32),
    pub tile_origin: (u32, u32),
    /// The step of each component's samples on the grid.
    pub sampling: Vec<(u8, u8)>,
    /// Bits of each sample.
    pub depth: u8,
    pub levels: u8,
    pub layers: u16,
    /// 9/7 instead of 5/3, HT blocks instead of classic ones.
    pub lossy: bool,
    pub ht: bool,
    /// One byte for each resolution; none for the largest precincts.
    pub precincts: Vec<u8>,
    /// Marker segments before COD, and after the main header's last.
    pub before_cod: Vec<u8>,
    pub after_qcd: Vec<u8>,
    /// Marker segments of each tile-part, and its bytes of packets.
    pub in_tile_part: Vec<u8>,
    pub packets: usize,
}

impl Default for Empty {
    fn default() -> Self {
        Self {
            extent: (8, 8),
            origin: (0, 0),
            tile: (8, 8),
            tile_origin: (0, 0),
            sampling: vec![(1, 1)],
            depth: 8,
            levels: 1,
            layers: 1,
            lossy: false,
            ht: false,
            precincts: Vec::new(),
            before_cod: Vec::new(),
            after_qcd: Vec::new(),
            in_tile_part: Vec::new(),
            packets: 64,
        }
    }
}

impl Empty {
    /// The contents of the COD segment.
    pub fn cod(&self) -> Vec<u8> {
        let mut cod = vec![u8::from(!self.precincts.is_empty()), 0];
        cod.extend(self.layers.to_be_bytes());
        let style = if self.ht { 0x40 } else { 0 };
        cod.extend([0, self.levels, 4, 4, style, u8::from(!self.lossy)]);
        cod.extend(&self.precincts);
        cod
    }

    pub fn bytes(&self) -> Vec<u8> {
        let mut siz = vec![if self.ht { 0x40 } else { 0 }, 0];
        for (x, y) in [self.extent, self.origin, self.tile, self.tile_origin] {
            siz.extend(x.to_be_bytes());
            siz.extend(y.to_be_bytes());
        }
        siz.extend(u16::try_from(self.sampling.len()).unwrap().to_be_bytes());
        for &(x, y) in &self.sampling {
            siz.extend([self.depth - 1, x, y]);
        }
        let mut out = vec![0xFF, 0x4F];
        out.extend(segment(0x51, &siz));
        if self.ht {
            out.extend(segment(0x50, &[0, 2, 0, 0, 0, 0]));
        }
        out.extend(&self.before_cod);
        out.extend(segment(0x52, &self.cod()));
        let qcd = if self.lossy {
            vec![2 << 5 | 1, 8 << 3, 0]
        } else {
            let bands = 1 + 3 * usize::from(self.levels);
            [&[2 << 5][..], &vec![9 << 3; bands]].concat()
        };
        out.extend(segment(0x5C, &qcd));
        out.extend(&self.after_qcd);
        let across = (self.extent.0 - self.tile_origin.0).div_ceil(self.tile.0);
        let down = (self.extent.1 - self.tile_origin.1).div_ceil(self.tile.1);
        let length = 14 + self.in_tile_part.len() + self.packets;
        for index in 0..across * down {
            out.extend([0xFF, 0x90, 0, 10]);
            out.extend(u16::try_from(index).unwrap().to_be_bytes());
            out.extend(u32::try_from(length).unwrap().to_be_bytes());
            out.extend([0, 1]);
            out.extend(&self.in_tile_part);
            out.extend([0xFF, 0x93]);
            out.extend(std::iter::repeat_n(0, self.packets));
        }
        out.extend([0xFF, 0xD9]);
        out
    }
}

//! Entry points of the fuzz targets (`fuzz/`), behind the feature `fuzzing`: not part of the API.
//! Each takes any bytes and ends in an image or an error. A panic, or the error `Internal`
//! (which the code rules out), is a bug: it panics here so that the fuzzer reports it.
#![allow(clippy::panic, reason = "a fuzz target reports a bug by panicking")]

use crate::{ColorConversion, Decoded, Decoder, Error, Limits, Region};

/// Every instruction set of this processor, by name (`scalar` first).
pub fn instruction_sets() -> Vec<&'static str> {
    #[cfg(feature = "simd")]
    return crate::simd::available_isas();
    #[cfg(not(feature = "simd"))]
    vec!["scalar"]
}

/// Runs `run` with the instruction set `name` on this thread.
pub fn with_instruction_set<T>(name: &str, run: impl FnOnce() -> T) -> T {
    #[cfg(feature = "simd")]
    return crate::simd::with_isa(name, run);
    #[cfg(not(feature = "simd"))]
    {
        let _ = name;
        run()
    }
}

/// The limits of the targets: images larger than a tile are refused, as a caller that knows the
/// size of its tiles would refuse them.
pub const LIMITS: Limits = Limits {
    max_width: 1 << 14,
    max_height: 1 << 14,
    max_pixels: 1 << 22,
    max_memory: 1 << 28,
    max_retained: 1 << 24,
};

/// What a mode byte asks of a decode: the reduction (bits 0 to 2, 0 to 7), a region (bit 3, the
/// next four bytes of the data, 16 bits each), samples of 16 bits (bit 4), and the padding of the
/// rows (bits 5 to 7, in samples).
struct Mode {
    reduce: u8,
    region: Option<Region>,
    wide: bool,
    pad: usize,
}

/// The mode of the first byte of `data` and what follows it.
fn mode(data: &[u8]) -> Option<(Mode, &[u8])> {
    let (&byte, rest) = data.split_first()?;
    let (region, rest) = if byte & 8 == 0 {
        (None, rest)
    } else {
        let (bytes, rest) = rest.split_at_checked(8)?;
        let field = |i: usize| u32::from(u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]));
        let region = Region {
            x: field(0),
            y: field(1),
            width: field(2),
            height: field(3),
        };
        (Some(region), rest)
    };
    Some((
        Mode {
            region,
            ..mode_of(byte)
        },
        rest,
    ))
}

/// `data` decoded with `decoder`, with what `mode` asks, as the bytes of the picture (samples of
/// 16 bits little-endian); panics if the padding between rows is written.
fn decode_with(
    decoder: &mut Decoder,
    data: &[u8],
    mode: &Mode,
) -> Result<(Decoded, Vec<u8>), Error> {
    const UNTOUCHED: u16 = 0xa55a;
    let size = match decoder.output_size(data, mode.reduce, mode.region) {
        Ok(size) => size,
        Err(error) => {
            refused_without_asking(decoder, data, mode);
            return Err(checked(error));
        }
    };
    let row = size.width as usize * usize::from(size.components);
    let stride = row + mode.pad;
    let len = (size.height as usize).saturating_sub(1) * stride + row;
    let mut bytes = Vec::with_capacity(row * size.height as usize * 2);
    let decoded = if mode.wide {
        let mut out = vec![UNTOUCHED; len];
        let decoded = match mode.region {
            None => decoder.decode_into_u16(data, mode.reduce, &mut out, stride),
            Some(region) => {
                decoder.decode_region_into_u16(data, mode.reduce, region, &mut out, stride)
            }
        }
        .map_err(checked)?;
        for line in out.chunks(stride) {
            let (pixels, padding) = line.split_at(row);
            if padding.iter().any(|&it| it != UNTOUCHED) {
                panic!("the padding between rows is written");
            }
            bytes.extend(pixels.iter().flat_map(|it| it.to_le_bytes()));
        }
        decoded
    } else {
        let [untouched, _] = UNTOUCHED.to_le_bytes();
        let mut out = vec![untouched; len];
        let decoded = match mode.region {
            None => decoder.decode_into(data, mode.reduce, &mut out, stride),
            Some(region) => decoder.decode_region_into(data, mode.reduce, region, &mut out, stride),
        }
        .map_err(checked)?;
        for line in out.chunks(stride) {
            let (pixels, padding) = line.split_at(row);
            if padding.iter().any(|&it| it != untouched) {
                panic!("the padding between rows is written");
            }
            bytes.extend_from_slice(pixels);
        }
        decoded
    };
    if decoded != size {
        panic!("the decode wrote another size than output_size gave");
    }
    Ok((decoded, bytes))
}

/// Decodes what `output_size` refuses, into a buffer whose size comes from the header, as a caller
/// that does not ask for the size would: it is an error too.
fn refused_without_asking(decoder: &mut Decoder, data: &[u8], mode: &Mode) {
    let Ok(header) = crate::read_header(data) else {
        return;
    };
    let (width, height) = mode
        .region
        .map_or((header.width, header.height), |it| (it.width, it.height));
    let scaled = |size: u32| u64::from(size.div_ceil(1 << mode.reduce)) + 1;
    let row = scaled(width) * u64::from(header.components);
    let Some(len) = row
        .checked_mul(scaled(height))
        .filter(|&len| len <= 4 * LIMITS.max_pixels)
        .and_then(|len| usize::try_from(len).ok())
    else {
        return;
    };
    // `len`, a multiple of `row`, fits in usize
    let stride = row as usize;
    let result = if mode.wide {
        let mut out = vec![0; len];
        match mode.region {
            None => decoder.decode_into_u16(data, mode.reduce, &mut out, stride),
            Some(region) => {
                decoder.decode_region_into_u16(data, mode.reduce, region, &mut out, stride)
            }
        }
    } else {
        let mut out = vec![0; len];
        match mode.region {
            None => decoder.decode_into(data, mode.reduce, &mut out, stride),
            Some(region) => decoder.decode_region_into(data, mode.reduce, region, &mut out, stride),
        }
    };
    if result.map_err(checked).is_ok() {
        panic!("decoded an image whose size output_size refuses");
    }
}

fn checked(error: Error) -> Error {
    if error == Error::Internal {
        panic!("Error::Internal: the code was meant to rule this out");
    }
    error
}

/// Decodes `data` with a fresh decoder, converting with `conversion`, at every instruction set
/// and panics unless they all give the same result.
fn decode_on_every_isa(
    data: &[u8],
    mode: &Mode,
    conversion: ColorConversion,
) -> Result<(Decoded, Vec<u8>), Error> {
    let mut first: Option<Result<(Decoded, Vec<u8>), Error>> = None;
    for isa in instruction_sets() {
        let result = with_instruction_set(isa, || {
            let mut decoder = Decoder::with_limits(LIMITS);
            decoder.set_color_conversion(conversion);
            decode_with(&mut decoder, data, mode)
        });
        match &first {
            None => first = Some(result),
            Some(expected) if *expected != result => panic!("{isa} gives other pixels than scalar"),
            Some(_) => {}
        }
    }
    first.unwrap_or(Err(Error::Internal))
}

/// A mode byte, then any bytes as a JPEG 2000 image: decodes to the same pixels on every
/// instruction set, and the header agrees with the decode. An 8-bit colour picture decodes with
/// [`ColorConversion::YcbcrToRgb`] to its plain pixels turned to RGB one by one; a 16-bit one
/// decodes with it to the same result on every instruction set.
pub fn decode(data: &[u8]) {
    let Some((mode, stream)) = mode(data) else {
        return;
    };
    let result = decode_on_every_isa(stream, &mode, ColorConversion::None);
    if result.is_ok() && mode.wide {
        let _ = decode_on_every_isa(stream, &mode, ColorConversion::YcbcrToRgb);
    }
    if let Ok((decoded, plain)) = &result
        && decoded.components == 3
        && !mode.wide
    {
        let converted = decode_on_every_isa(stream, &mode, ColorConversion::YcbcrToRgb);
        let mut expected = plain.clone();
        for pixel in expected.as_chunks_mut::<3>().0 {
            *pixel = crate::native::ycbcr::ycbcr_to_rgb(*pixel);
        }
        if converted != Ok((*decoded, expected)) {
            panic!("the YCbCr conversion differs from the plain decode turned to RGB");
        }
    }
    if let Ok((decoded, _)) = &result {
        let header = crate::read_header(stream).map_err(checked);
        let Ok(header) = header else {
            panic!("decoded an image whose header does not read");
        };
        if decoded.components != header.components {
            panic!("the decode and the header disagree on the components");
        }
    }
}

/// Any bytes: the header reads or is an error, the same way twice, and a decoder with limits
/// agrees or refuses the size.
pub fn header(data: &[u8]) {
    let first = crate::read_header(data).map_err(checked);
    if first != crate::read_header(data).map_err(checked) {
        panic!("read_header is not deterministic");
    }
    let limited = Decoder::with_limits(LIMITS)
        .read_header(data)
        .map_err(checked);
    match (&first, &limited) {
        (Ok(a), Ok(b)) if a == b => {}
        (Ok(_), Err(Error::LimitExceeded)) => {}
        (Err(a), Err(b)) if a == b => {}
        _ => panic!("the decoder reads another header than read_header"),
    }
}

/// Any bytes: the ICC profile is none, an error, or a slice of the data itself.
pub fn icc(data: &[u8]) {
    if let Ok(Some(profile)) = crate::icc_profile(data).map_err(checked) {
        let start = data.as_ptr() as usize;
        let at = profile.as_ptr() as usize;
        if at < start || at + profile.len() > start + data.len() {
            panic!("the profile is not borrowed from the data");
        }
    }
}

/// Two little-endian bytes of length, a first image of that many bytes, a mode byte and a second
/// image: one decoder decodes the first (whatever comes of it) then the second, and gives the
/// second exactly as a fresh decoder does, a result or an error.
pub fn reuse(data: &[u8]) {
    let Some((length, rest)) = data.split_at_checked(2) else {
        return;
    };
    let length = usize::from(u16::from_le_bytes([length[0], length[1]]));
    let (first, rest) = rest.split_at(length.min(rest.len()));
    let Some((mode, second)) = mode(rest) else {
        return;
    };
    let first_mode = Mode {
        region: None,
        ..mode_of(first.first().copied().unwrap_or(0))
    };
    for isa in instruction_sets() {
        with_instruction_set(isa, || {
            let mut reused = Decoder::with_limits(LIMITS);
            let _ = decode_with(&mut reused, first.get(1..).unwrap_or(&[]), &first_mode);
            let after = decode_with(&mut reused, second, &mode);
            let fresh = decode_with(&mut Decoder::with_limits(LIMITS), second, &mode);
            if after != fresh {
                panic!("a decoder that decoded another image gives other pixels ({isa})");
            }
        });
    }
}

/// The mode of one byte, without a region.
fn mode_of(byte: u8) -> Mode {
    Mode {
        reduce: byte & 7,
        region: None,
        wide: byte & 16 != 0,
        pad: usize::from(byte >> 5),
    }
}

//! Every decoder turns a codestream into interleaved samples at full size or at 1/2^`reduce`:
//! 8-bit for 8-bit images, 16-bit (native-endian bytes) for deeper ones. Subsampled components
//! are replicated on the image grid. The `ycbcr-*` decoders also turn the three components, Y,
//! Cb and Cr, to RGB with OpenSlide's arithmetic, as lamelle does for Aperio 33003 tiles.

use crate::Error;
#[cfg(not(target_family = "wasm"))]
use crate::ycbcr::{YcbcrTables, convert};

/// The library of a decoder id: `<lib>` or `<lib>@<variant>`.
#[must_use]
pub fn lib(id: &str) -> &str {
    id.split('@').next().unwrap_or(id)
}

/// Runs only where lamelle-j2k itself has its AVX-512 kernels.
#[cfg(not(target_family = "wasm"))]
pub const AVX512: &str = "lamelle-j2k-avx512";

/// The decoders: id and the `LAMELLE_J2K_SIMD` cap of the child that times it (`avx2`: none but
/// on x86). [`AVX512`] runs where the
/// processor has it, the `ycbcr-*` ones only when `--decoders` names them. On WebAssembly (where the bench binary is only an
/// external decoder) there is neither OpenJPEG, which is C, nor the `ycbcr-*` ones.
#[cfg(not(target_family = "wasm"))]
pub const DECODERS: [(&str, Option<&str>); 9] = [
    ("lamelle-j2k", Some("avx2")),
    (AVX512, None),
    ("lamelle-j2k-scalar", Some("scalar")),
    ("j2k", None),
    ("petunia-jpeg2000", None),
    ("openjpeg", None),
    // lamelle today: lamelle-j2k's 8-bit decode, then lamelle's pass with OpenSlide's tables
    ("ycbcr-lamelle-today", Some("avx2")),
    // lamelle-j2k's ColorConversion::YcbcrToRgb, fused into its RGB8 pack
    ("ycbcr-lamelle-fused", Some("avx2")),
    // j2k 0.15, then lamelle's pass
    ("ycbcr-j2k", None),
];

/// The decoders of the WebAssembly build.
#[cfg(target_family = "wasm")]
pub const DECODERS: [(&str, Option<&str>); 4] = [
    ("lamelle-j2k", None),
    ("lamelle-j2k-scalar", Some("scalar")),
    ("j2k", None),
    ("petunia-jpeg2000", None),
];

/// The most `reduce` levels a library decodes: petunia-jpeg2000 has no reduced decode, so it is
/// only timed (and compared) at full size.
#[must_use]
pub fn max_reduce(id: &str) -> u8 {
    if lib(id) == "petunia-jpeg2000" {
        0
    } else {
        u8::MAX
    }
}

/// One decoder, reused from file to file.
pub trait Decode {
    /// Decodes `data` at 1/2^`reduce` into `out` (resized).
    ///
    /// # Errors
    /// When the decoder refuses or fails.
    fn decode(&mut self, data: &[u8], reduce: u8, out: &mut Vec<u8>) -> Result<(), Error>;
}

/// The decoder `id`.
///
/// # Errors
/// An unknown id.
pub fn decoder(id: &str) -> Result<Box<dyn Decode>, Error> {
    Ok(match lib(id) {
        "lamelle-j2k" | "lamelle-j2k-avx512" | "lamelle-j2k-scalar" => {
            Box::new(Lamelle(lamelle_j2k::Decoder::new(), Vec::new()))
        }
        #[cfg(not(target_family = "wasm"))]
        "ycbcr-lamelle-fused" => {
            let mut decoder = lamelle_j2k::Decoder::new();
            decoder.set_color_conversion(lamelle_j2k::ColorConversion::YcbcrToRgb);
            Box::new(Lamelle(decoder, Vec::new()))
        }
        #[cfg(not(target_family = "wasm"))]
        "ycbcr-lamelle-today" => Box::new(Converted {
            decoder: Box::new(Lamelle(lamelle_j2k::Decoder::new(), Vec::new())),
            tables: YcbcrTables::openslide(),
            px: Vec::new(),
        }),
        #[cfg(not(target_family = "wasm"))]
        "ycbcr-j2k" => Box::new(Converted {
            decoder: Box::new(J2k(j2k::J2kScratchPool::new())),
            tables: YcbcrTables::openslide(),
            px: Vec::new(),
        }),
        "j2k" => Box::new(J2k(j2k::J2kScratchPool::new())),
        "petunia-jpeg2000" => Box::new(Petunia),
        #[cfg(not(target_family = "wasm"))]
        "openjpeg" => Box::new(OpenJpeg),
        _ => return Err(format!("unknown decoder {id}").into()),
    })
}

fn reduced(size: u32, reduce: u8) -> usize {
    size.div_ceil(1 << reduce) as usize
}

/// The decoder and its 16-bit samples, kept from image to image.
struct Lamelle(lamelle_j2k::Decoder, Vec<u16>);

impl Decode for Lamelle {
    fn decode(&mut self, data: &[u8], reduce: u8, out: &mut Vec<u8>) -> Result<(), Error> {
        let header = lamelle_j2k::read_header(data)?;
        let (w, h) = (
            reduced(header.width, reduce),
            reduced(header.height, reduce),
        );
        let row = w * usize::from(header.components);
        if header.bit_depth > 8 {
            let wide = &mut self.1;
            wide.resize(row * h, 0);
            self.0.decode_into_u16(data, reduce, wide, row)?;
            out.resize(2 * row * h, 0);
            for (bytes, sample) in out.as_chunks_mut::<2>().0.iter_mut().zip(wide.iter()) {
                *bytes = sample.to_ne_bytes();
            }
        } else {
            out.resize(row * h, 0);
            self.0.decode_into(data, reduce, out, row)?;
        }
        Ok(())
    }
}

#[cfg(not(target_family = "wasm"))]
/// A decoder's 8-bit picture, then lamelle's YCbCr pass over it (its decoded pixels kept from
/// image to image, which lamelle allocates for each tile).
struct Converted {
    decoder: Box<dyn Decode>,
    tables: YcbcrTables,
    px: Vec<u8>,
}

#[cfg(not(target_family = "wasm"))]
impl Decode for Converted {
    fn decode(&mut self, data: &[u8], reduce: u8, out: &mut Vec<u8>) -> Result<(), Error> {
        let channels = usize::from(lamelle_j2k::read_header(data)?.components);
        self.decoder.decode(data, reduce, &mut self.px)?;
        convert(&self.tables, &self.px, channels, true, out);
        Ok(())
    }
}

/// j2k 0.15 as lamelle would call it: serial, one `J2kDecoder` per image.
struct J2k(j2k::J2kScratchPool);

impl Decode for J2k {
    fn decode(&mut self, data: &[u8], reduce: u8, out: &mut Vec<u8>) -> Result<(), Error> {
        use j2k::{CpuDecodeParallelism, Downscale, J2kDecoder, PixelFormat};
        let mut decoder = J2kDecoder::new(data)?;
        decoder.set_cpu_decode_parallelism(CpuDecodeParallelism::Serial);
        let info = decoder.info().clone();
        let wide = info.bit_depth > 8;
        let format = match (info.components, wide) {
            (1, false) => PixelFormat::Gray8,
            (3, false) => PixelFormat::Rgb8,
            (4, false) => PixelFormat::Rgba8,
            (1, true) => PixelFormat::Gray16,
            (3, true) => PixelFormat::Rgb16,
            (4, true) => PixelFormat::Rgba16,
            (n, _) => return Err(format!("{n} components").into()),
        };
        let scale = match reduce {
            0 => Downscale::None,
            1 => Downscale::Half,
            2 => Downscale::Quarter,
            3 => Downscale::Eighth,
            _ => return Err("reduce".into()),
        };
        let (w, h) = (
            reduced(info.dimensions.0, reduce),
            reduced(info.dimensions.1, reduce),
        );
        let stride = w * usize::from(info.components) * if wide { 2 } else { 1 };
        out.resize(stride * h, 0);
        decoder.decode_scaled_into(&mut self.0, out, stride, format, scale)?;
        Ok(())
    }
}

/// petunia-jpeg2000 (pure Rust): `decode_tile_u8` for 8-bit images, `decode_tile_u16` for deeper
/// ones (its samples scaled to the full 16-bit range). Its tile is moved into `out`. It has no
/// reduced decode.
struct Petunia;

impl Decode for Petunia {
    fn decode(&mut self, data: &[u8], reduce: u8, out: &mut Vec<u8>) -> Result<(), Error> {
        if reduce != 0 {
            return Err("petunia-jpeg2000 has no reduced decode".into());
        }
        *out = if lamelle_j2k::read_header(data)?.bit_depth > 8 {
            petunia_jpeg2000::decode_tile_u16(data)
                .map_err(|e| e.to_string())?
                .data
        } else {
            petunia_jpeg2000::decode_tile_u8(data)
                .map_err(|e| e.to_string())?
                .data
        };
        Ok(())
    }
}

/// OpenJPEG (C) through openjpeg-sys: its decode, then its planes interleaved on the image grid.
#[cfg(not(target_family = "wasm"))]
struct OpenJpeg;

#[cfg(not(target_family = "wasm"))]
#[allow(
    unsafe_code,
    clippy::multiple_unsafe_ops_per_block,
    clippy::undocumented_unsafe_blocks
)]
mod opj {
    use openjpeg_sys as sys;
    use std::ffi::c_void;

    /// One decoded component: samples, width, height, horizontal and vertical subsampling,
    /// precision.
    type Plane<'a> = (&'a [i32], usize, usize, usize, usize, u32);

    struct Source<'a> {
        data: &'a [u8],
        at: usize,
    }

    unsafe extern "C" fn read(buffer: *mut c_void, n: usize, user: *mut c_void) -> usize {
        let source = unsafe { &mut *user.cast::<Source<'_>>() };
        let left = source.data.len() - source.at;
        if left == 0 {
            return usize::MAX;
        }
        let n = n.min(left);
        unsafe {
            std::ptr::copy_nonoverlapping(source.data.as_ptr().add(source.at), buffer.cast(), n);
        }
        source.at += n;
        n
    }

    unsafe extern "C" fn skip(n: i64, user: *mut c_void) -> i64 {
        let source = unsafe { &mut *user.cast::<Source<'_>>() };
        let to = (source.at as i64 + n).clamp(0, source.data.len() as i64);
        let moved = to - source.at as i64;
        source.at = to as usize;
        moved
    }

    unsafe extern "C" fn seek(n: i64, user: *mut c_void) -> i32 {
        let source = unsafe { &mut *user.cast::<Source<'_>>() };
        if n < 0 || n as usize > source.data.len() {
            return 0;
        }
        source.at = n as usize;
        1
    }

    pub(super) fn decode(data: &[u8], reduce: u8, out: &mut Vec<u8>) -> Result<(), String> {
        let mut source = Source { data, at: 0 };
        let codec_format = if data.starts_with(&[0, 0, 0, 0x0c, b'j', b'P']) {
            sys::CODEC_FORMAT::OPJ_CODEC_JP2
        } else {
            sys::CODEC_FORMAT::OPJ_CODEC_J2K
        };
        unsafe {
            let stream = sys::opj_stream_create(1 << 16, 1);
            sys::opj_stream_set_read_function(stream, Some(read));
            sys::opj_stream_set_skip_function(stream, Some(skip));
            sys::opj_stream_set_seek_function(stream, Some(seek));
            sys::opj_stream_set_user_data(stream, (&raw mut source).cast(), None);
            sys::opj_stream_set_user_data_length(stream, data.len() as u64);
            let codec = sys::opj_create_decompress(codec_format);
            let mut parameters: sys::opj_dparameters_t = std::mem::zeroed();
            sys::opj_set_default_decoder_parameters(&mut parameters);
            parameters.cp_reduce = u32::from(reduce);
            let mut image: *mut sys::opj_image_t = std::ptr::null_mut();
            let ok = sys::opj_setup_decoder(codec, &mut parameters) != 0
                && sys::opj_read_header(stream, codec, &mut image) != 0
                && sys::opj_decode(codec, stream, image) != 0
                && sys::opj_end_decompress(codec, stream) != 0;
            let result = if ok {
                let image = &*image;
                let comps = std::slice::from_raw_parts(image.comps, image.numcomps as usize);
                let planes: Vec<Plane<'_>> = comps
                    .iter()
                    .map(|c| {
                        (
                            std::slice::from_raw_parts(c.data, (c.w * c.h) as usize),
                            c.w as usize,
                            c.h as usize,
                            c.dx as usize,
                            c.dy as usize,
                            c.prec,
                        )
                    })
                    .collect();
                // the image grid at this scale: the full-resolution grid reduced
                let w = (image.x1 - image.x0).div_ceil(1 << reduce) as usize;
                let h = (image.y1 - image.y0).div_ceil(1 << reduce) as usize;
                interleave(&planes, w, h, out);
                Ok(())
            } else {
                Err("OpenJPEG failed".to_string())
            };
            if !image.is_null() {
                sys::opj_image_destroy(image);
            }
            sys::opj_destroy_codec(codec);
            sys::opj_stream_destroy(stream);
            result
        }
    }

    /// Planes to interleaved samples of the `w` x `h` grid:
    /// 8-bit (scaled down from deeper) when every plane has at most 8 bits, else 16-bit.
    fn interleave(planes: &[Plane<'_>], w: usize, h: usize, out: &mut Vec<u8>) {
        let wide = planes.iter().any(|p| p.5 > 8);
        let n = planes.len();
        out.clear();
        out.resize(w * h * n * if wide { 2 } else { 1 }, 0);
        for (c, &(samples, pw, ph, dx, dy, precision)) in planes.iter().enumerate() {
            let max = (1_i32 << precision) - 1;
            for y in 0..h {
                let row = &samples[(y / dy).min(ph - 1) * pw..][..pw];
                for x in 0..w {
                    let v = row[(x / dx).min(pw - 1)].clamp(0, max);
                    let at = (y * w + x) * n + c;
                    if wide {
                        out[at * 2..at * 2 + 2].copy_from_slice(&(v as u16).to_ne_bytes());
                    } else {
                        out[at] = v as u8;
                    }
                }
            }
        }
    }
}

#[cfg(not(target_family = "wasm"))]
impl Decode for OpenJpeg {
    fn decode(&mut self, data: &[u8], reduce: u8, out: &mut Vec<u8>) -> Result<(), Error> {
        opj::decode(data, reduce, out).map_err(Into::into)
    }
}

# lamelle-j2k

[![CI](https://github.com/AzAvalon/lamelle-j2k/actions/workflows/ci.yml/badge.svg?branch=develop)](https://github.com/AzAvalon/lamelle-j2k/actions/workflows/ci.yml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](#license)

lamelle-j2k is a JPEG 2000 (ITU-T T.800) and HTJ2K (T.814) decoder written in Rust. It is made for
the tiles of whole-slide images, such as the JPEG 2000 tiles of Aperio SVS and Olympus VSI files and
the frames of DICOM, as [lamelle](https://github.com/AzAvalon/lamelle) reads them. It derives from
the decode path of the [j2k](https://github.com/frames-sg/j2k) crates 0.15.0. Its tests compare its
pixels with those of j2k 0.15.1, and they are the same on the test files (j2k widens the 16-bit
samples of 8-bit images, which lamelle-j2k keeps at 0 to 255). j2k 0.15.1 changed the samples of
some rare codestreams (the 5/3 wavelet with scalar quantization, some damaged HTJ2K blocks), where
the two may differ.

```no_run
use lamelle_j2k::{Decoder, Region};

fn thumbnail(tile: &[u8]) -> lamelle_j2k::Result<Vec<u8>> {
    let mut decoder = Decoder::new();
    let size = decoder.output_size(tile, 2, None)?;
    let stride = size.width as usize * usize::from(size.components);
    let mut pixels = vec![0; stride * size.height as usize];
    decoder.decode_into(tile, 2, &mut pixels, stride)?;
    Ok(pixels)
}

fn crop(tile: &[u8]) -> lamelle_j2k::Result<Vec<u8>> {
    let mut decoder = Decoder::new();
    let region = Region { x: 64, y: 64, width: 128, height: 128 };
    let size = decoder.output_size(tile, 0, Some(region))?;
    let stride = size.width as usize * usize::from(size.components);
    let mut pixels = vec![0; stride * size.height as usize];
    decoder.decode_region_into(tile, 0, region, &mut pixels, stride)?;
    Ok(pixels)
}
```

## What it reads

JPEG 2000 codestreams (J2C) and JP2 files, with classic (EBCOT) or high-throughput (HTJ2K) block
coding, lossless (5/3, RCT) and lossy (9/7, ICT), of 8 to 16 bits a sample, with 1, 3 or 4
components, subsampled components, tiles, any progression order, and any number of wavelet levels.
It is a decoder only.

- `read_header` gives the size, components, bit depth and the number of reduced resolutions
  without decoding anything.
- `Decoder::decode_into` writes 8-bit samples (deeper samples scaled down to 8 bits) and
  `Decoder::decode_into_u16` 16-bit samples in the components' native range, nothing scaled (a
  12-bit image gives 0 to 4095, an 8-bit one 0 to 255), as OpenJPEG gives them. Gray, RGB or
  RGBA, into your buffer, with a stride.
- The `reduce` argument decodes at 1/2, 1/4, 1/8 and so on, up to the levels of the image
  (`Header::reductions`): the lower resolutions are decoded from the wavelet levels, not by
  shrinking the full picture. `decode_region_into` decodes a region only, which reads and decodes
  only the code-blocks it needs.
- `Decoder::set_color_conversion(ColorConversion::YcbcrToRgb)` turns three components of Y, Cb
  and Cr to RGB as the pixels are written, for the JPEG 2000 tiles of Aperio SVS files
  (compression 33003), which carry YCbCr with no colour transform in the codestream. At 8 bits it
  gives exactly OpenSlide's bytes, in the vector registers that round and interleave the samples:
  no pass over the picture after the decode. 16-bit decodes convert at the image's depth with the
  same formula scaled.
- `icc_profile` gives the ICC profile of a JP2 file, borrowed from the data and looked up only when
  you call it. It is never applied: the pixels are the samples of the image.
- A `Decoder` keeps its working memory between decodes, up to `Limits::max_retained`, and
  `Decoder::shrink` frees it. It never starts a thread: tiles are independent, so you decode them
  in parallel with one `Decoder` per thread.

## Untrusted input

`Limits` bound the width, the height and the pixels of the image, checked from the headers before
the decode allocates for it, and the working memory of a decode (up to 512 MiB, the decoder's own
ceiling). Reading the headers takes memory in proportion to the input, not to what they declare.
Arithmetic is checked, and no input may make the decoder panic; fuzz targets check it. Every failure
is an `Error`, which says whether the data is cut, corrupt, unsupported, or too large for the limits.

A decoder that decoded another image gives the same pixels as a new one: tests and a fuzz target
decode one image then another, the first hostile or cut short, and compare.

## Features

| Feature | What it adds |
|---|---|
| `simd` (default) | The vector kernels: AVX2 on x86-64 (chosen at run time), NEON on aarch64, `simd128` on WebAssembly. The environment variable `LAMELLE_J2K_SIMD` caps them: `scalar` runs none, and so does an x86 level below AVX2 (`sse2`, `sse4.1`, `avx`), which has no kernels; `avx2` leaves AVX-512 out; any other value is ignored. This is the only code with `unsafe`: without the feature, the crate forbids `unsafe` and gives the same pixels, more slowly. |
| `avx512` | AVX-512 kernels on x86, for the processors that have it (Ice Lake, Zen 4 and later), off by default: sixteen lanes in the wavelet, colour and pack kernels and, on x86-64 only, the classic code-blocks of a tile decoded sixteen at a time. The pixels are the same. It does not pay everywhere: on an Intel Xeon 8375C, classic tiles decode up to 1.7 times as fast as with AVX2, but those of a few code-blocks, gray ones above all, take up to 21 % longer. HTJ2K ones take from 19 % less time to 18 % longer: most gray ones take longer, and so do some lossy RGB ones, by up to 14 %. Measure it on your processor and tiles. The processor is still checked at run time: the others keep AVX2. The lanes hold every code-block that the tile, or the region of it, needs at once: about 4 bytes a sample and 4 a coded byte, within `Limits::max_memory` and `Limits::max_retained`. A decode refused at the limit may run once more without them, which takes about twice the time. |
| `wasm-unfused` | WebAssembly only: multiply-adds round the product and the sum apart instead of computing the fused result in `f64`. The 9/7 decode runs about twice as fast in the browser; samples may differ from j2k's in the last place before rounding, so pixels may differ by one. Other targets ignore it. |
| `fuzzing` | The entry points of the fuzz targets. They are not part of the API. |

## Speed

[BENCH.md](https://github.com/AzAvalon/lamelle-j2k/blob/develop/BENCH.md) gives the speed against
j2k 0.15.0 and OpenJPEG on AWS x86-64 (AMD EPYC) and Graviton3 machines, and how it was measured.

## Support

lamelle-j2k needs Rust 1.99 or later (edition 2024). CI tests it on Linux (x86-64 and aarch64)
and macOS (Apple silicon), on 32-bit x86, and on WebAssembly (`wasm32-wasip1`). Report a
vulnerability as [SECURITY.md](https://github.com/AzAvalon/lamelle-j2k/blob/develop/SECURITY.md)
explains, and read [CONTRIBUTING.md](https://github.com/AzAvalon/lamelle-j2k/blob/develop/CONTRIBUTING.md)
to build, test and send changes.

## License

lamelle-j2k is licensed under the MIT license or the Apache License, Version 2.0, at your option.
It derives from the j2k crates (MIT OR Apache-2.0), which derive from `dicom-toolkit-jpeg2000` and
`hayro-jpeg2000`.
[NOTICE.md](https://github.com/AzAvalon/lamelle-j2k/blob/develop/NOTICE.md) gives the origins and
the licences that come with them. Unless you state otherwise, a contribution you submit is
licensed the same way, without any other terms.

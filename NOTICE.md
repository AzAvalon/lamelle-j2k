# Notice

This file records where the code of lamelle-j2k comes from, and the licences that come with it.

## Origin

lamelle-j2k is derived from the j2k crates 0.15.0 (JPEG 2000 and HTJ2K in Rust):

- Origin: [frames-sg/j2k](https://github.com/frames-sg/j2k), the crates `j2k` 0.15.0 (`src/codec`),
  `j2k-native` 0.15.0 (`src/native`), `j2k-core` 0.15.0 (`src/base`), `j2k-types` 0.15.0
  (`src/types`) and `j2k-codec-math` 0.15.0 (`src/math`), as published on crates.io.
- Licence: MIT OR Apache-2.0. The texts are kept in [licenses/j2k-LICENSE-MIT](licenses/j2k-LICENSE-MIT)
  and [licenses/j2k-LICENSE-APACHE](licenses/j2k-LICENSE-APACHE). `j2k-native` started as a copy of
  `dicom-toolkit-jpeg2000` 0.5.0, itself a fork of `hayro-jpeg2000`: Hayro's licence texts are kept
  in [licenses/hayro-LICENSE-MIT](licenses/hayro-LICENSE-MIT) and
  [licenses/hayro-LICENSE-APACHE](licenses/hayro-LICENSE-APACHE).

From the same crates 0.15.1, under the same licence, come the budget of the packet structure of a
decode and its constants (`src/native/j2c/work.rs`), the walk over the packets of a tile
(`src/native/j2c/progression.rs` and the files below it), the larger code-blocks of a tile without
packets (`src/native/j2c/tile.rs`), the coding passes of a classic code-block on words of 16 columns
(`src/native/j2c/bitplane`), and the ideas of the 32-byte unstuffing and of the joint table of the HT
block decoder (`src/native/j2c/ht_block_decode`).

The j2k crates are also the dev-dependency that makes the test fixtures (its encoder) and gives
the reference pixels of the tests. It is not part of what this package distributes.

## Changes from j2k

- A decoder only: the encoder, the recoder, the GPU and accelerator back-ends, the profile
  module, the image inspection helpers, the JPEG-to-HTJ2K code, the thread pool (`rayon`), the ICC
  conversion (`moxcms`) and the batch APIs are removed.
- The vector kernels are our own (`src/simd`: `core::arch`, AVX2 and NEON and `simd128`, and
  AVX-512 with the feature `avx512`), instead of `fearless_simd`, with the same pixels as the scalar code on every instruction set.
- Working memory owned by one `Decoder` and reused from tile to tile, instead of allocated for
  each decode. What it keeps is bounded, and a decoder that decoded another image gives the same
  pixels as a new one.
- The HTJ2K block decoder, the wavelet transforms and the colour transforms are tuned for the
  tiles of whole-slide images.
- An API for lamelle: `Decoder`, `Limits`, `Region`, `Error`, `read_header`, `icc_profile`.

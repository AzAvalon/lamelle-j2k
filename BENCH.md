# Benchmarks

This page shows how fast lamelle-j2k decodes JPEG 2000 and HTJ2K tiles, compared with j2k 0.15.0
(the crates it derives from, on one thread), petunia-jpeg2000 0.1.2 (pure Rust) and OpenJPEG (the C
reference, through openjpeg-sys), natively and on WebAssembly. The numbers come from one run on
dedicated AWS EC2 machines. They are the reference that this
page keeps.

The full table, one line per measured cell (x86-64, arm64 and wasm32), is
[bench/results/aws/cells.tsv](bench/results/aws/cells.tsv). The benchmark also runs on GitHub's
runners on every push to `develop` (see [How to run it](#how-to-run-it)). Those machines are
shared and noisier, so their results are never compared with the numbers on this page.

## How we measured

- **Machines:** an AWS EC2 m6a.2xlarge (AMD EPYC 7R13, x86-64) and an AWS EC2 m7g.2xlarge
  (Graviton3, arm64), 8 vCPUs each, on Linux. Nothing else ran on a machine during a run, and the
  run was pinned to one core (on the x86-64 machine, its SMT sibling stays idle).
- **Build:** the release profile (thin LTO), Rust 1.99.0, with the repository's flags
  (`.cargo/config.toml`). OpenJPEG is built by openjpeg-sys 1.0.12 with `cc -O3 -march=x86-64-v3`
  (x86-64) or `cc -O3 -mcpu=neoverse-v1` (arm64).
- **Decoders:** lamelle-j2k, which picks its kernels at run time; j2k 0.15.0 on its serial path,
  one `J2kDecoder` per image; petunia-jpeg2000 0.1.2 (MPL-2.0), the latest release, with
  `decode_tile_u8` for 8-bit images and `decode_tile_u16` for deeper ones, on its default (single
  thread) path; OpenJPEG (C), at the latest release of openjpeg-sys. petunia-jpeg2000 has no
  reduced decode, so it is measured at full size only.
- **WebAssembly:** the same bench binary built for wasm32-wasip1 (with simd128, with simd128 and
  relaxed-simd, and without SIMD for lamelle-j2k; with simd128 for j2k and petunia-jpeg2000) and
  run under Node.js 24.23.0 on the x86-64 machine, pinned to the same core. OpenJPEG is C and is
  not built for wasm32.
- **Method:** every file of a corpus is in memory and is decoded into a buffer. Each measurement
  runs in its own process: two warm-up passes, then 5 timed passes, and the median pass counts. A
  run makes 9 rounds, with the decoders in turn, and the result is the median of the rounds. The
  scales are full size and 1/2, 1/4 and 1/8 (`reduce` 0 to 3), as far as a corpus has wavelet
  levels for.
- **Pixels:** before timing, each decoder's pixels are compared with j2k's (see [Pixels](#pixels)).

## Corpora

The tiles are not distributed with the repository. The number in brackets in the tables is the
number of tiles (files) of the corpus.

| Corpus | Tiles | What it is |
|---|---:|---|
| svs33003-l0, svs33003-l1 | 60 each | Aperio SVS, JPEG 2000 compression 33003 (YCbCr, 9/7 wavelet, no multiple component transform, chroma subsampled), tiles of level 0 and level 1 |
| svs33005-l0, svs33005-l1 | 60 each | Aperio SVS, JPEG 2000 compression 33005 (with the multiple component transform), tiles of level 0 and level 1 |
| vsi | 60 | Olympus VSI tiles |
| g16-lossless | 4 | classic JPEG 2000, 16-bit gray, lossless |
| rgb16-lossy | 4 | classic JPEG 2000, 16-bit RGB, lossy |
| ht-g16-lossless | 4 | HTJ2K, 16-bit gray, lossless, 1 wavelet level |
| ht-rgb8-lossless, ht-rgb8-lossy | 20 each | HTJ2K, 8-bit RGB, 1 wavelet level |
| ht5-g16-lossless | 4 | HTJ2K, 16-bit gray, lossless, 5 wavelet levels |
| ht5-rgb8-lossless, ht5-rgb8-lossy | 20 each | HTJ2K, 8-bit RGB, 5 wavelet levels |

The HTJ2K corpora are encoded with the encoder of j2k 0.15.0. The classic 16-bit corpora and
the HTJ2K corpora with one wavelet level are measured at full size and 1/2 only.

## Results

Milliseconds per tile (median of 9 rounds), lower is better. The last three columns are the
speed-up of lamelle-j2k: each decoder's time divided by lamelle-j2k's. A value under ×1.00 means
lamelle-j2k is slower. petunia-jpeg2000 has no reduced decode: a dash is a scale it does not do.

### x86-64 (AWS EC2 m6a.2xlarge, AMD EPYC 7R13)

| Corpus | Scale | lamelle-j2k | j2k 0.15.0 | petunia-jpeg2000 | OpenJPEG | ÷ j2k | ÷ petunia | ÷ OpenJPEG |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| svs33003-l0 (60) | full | 2.152 | 2.680 | 2.267 | 3.172 | ×1.24 | ×1.05 | ×1.47 |
| svs33003-l0 (60) | 1/2 | 0.807 | 0.819 | – | 1.070 | ×1.01 | – | ×1.32 |
| svs33003-l0 (60) | 1/4 | 0.302 | 0.304 | – | 0.387 | ×1.01 | – | ×1.28 |
| svs33003-l0 (60) | 1/8 | 0.125 | 0.127 | – | 0.165 | ×1.02 | – | ×1.33 |
| svs33003-l1 (60) | full | 1.923 | 2.434 | 2.076 | 2.991 | ×1.27 | ×1.08 | ×1.56 |
| svs33003-l1 (60) | 1/2 | 0.819 | 0.829 | – | 1.093 | ×1.01 | – | ×1.33 |
| svs33003-l1 (60) | 1/4 | 0.321 | 0.324 | – | 0.418 | ×1.01 | – | ×1.30 |
| svs33003-l1 (60) | 1/8 | 0.126 | 0.129 | – | 0.169 | ×1.02 | – | ×1.34 |
| svs33005-l0 (60) | full | 1.290 | 1.583 | 1.245 | 2.179 | ×1.23 | ×0.97 | ×1.69 |
| svs33005-l0 (60) | 1/2 | 0.825 | 0.835 | – | 1.055 | ×1.01 | – | ×1.28 |
| svs33005-l0 (60) | 1/4 | 0.426 | 0.432 | – | 0.530 | ×1.02 | – | ×1.24 |
| svs33005-l0 (60) | 1/8 | 0.171 | 0.173 | – | 0.229 | ×1.01 | – | ×1.34 |
| svs33005-l1 (60) | full | 1.300 | 1.297 | 1.258 | 2.200 | ×1.00 | ×0.97 | ×1.69 |
| svs33005-l1 (60) | 1/2 | 0.783 | 0.790 | – | 0.996 | ×1.01 | – | ×1.27 |
| svs33005-l1 (60) | 1/4 | 0.328 | 0.333 | – | 0.403 | ×1.02 | – | ×1.23 |
| svs33005-l1 (60) | 1/8 | 0.135 | 0.138 | – | 0.174 | ×1.02 | – | ×1.29 |
| vsi (60) | full | 4.181 | 5.561 | 5.015 | 8.790 | ×1.33 | ×1.20 | ×2.10 |
| vsi (60) | 1/2 | 2.764 | 3.293 | – | 3.867 | ×1.19 | – | ×1.40 |
| vsi (60) | 1/4 | 1.239 | 1.241 | – | 1.577 | ×1.00 | – | ×1.27 |
| vsi (60) | 1/8 | 0.515 | 0.514 | – | 0.640 | ×1.00 | – | ×1.24 |
| g16-lossless (4) | full | 8.431 | 8.614 | 8.342 | 9.524 | ×1.02 | ×0.99 | ×1.13 |
| g16-lossless (4) | 1/2 | 2.177 | 2.210 | – | 2.064 | ×1.02 | – | ×0.95 |
| rgb16-lossy (4) | full | 26.359 | 26.500 | 26.971 | 31.865 | ×1.01 | ×1.02 | ×1.21 |
| rgb16-lossy (4) | 1/2 | 7.109 | 7.200 | – | 7.582 | ×1.01 | – | ×1.07 |
| ht-g16-lossless (4) | full | 0.262 | 0.513 | 0.650 | 0.589 | ×1.95 | ×2.48 | ×2.25 |
| ht-g16-lossless (4) | 1/2 | 0.067 | 0.119 | – | 0.138 | ×1.78 | – | ×2.06 |
| ht-rgb8-lossless (20) | full | 0.611 | 1.050 | 1.211 | 1.528 | ×1.72 | ×1.98 | ×2.50 |
| ht-rgb8-lossless (20) | 1/2 | 0.143 | 0.149 | – | 0.325 | ×1.04 | – | ×2.28 |
| ht-rgb8-lossy (20) | full | 0.498 | 0.965 | 0.904 | 1.894 | ×1.94 | ×1.82 | ×3.80 |
| ht-rgb8-lossy (20) | 1/2 | 0.146 | 0.149 | – | 0.465 | ×1.02 | – | ×3.18 |
| ht5-g16-lossless (4) | full | 0.284 | 0.562 | 0.672 | 0.616 | ×1.98 | ×2.37 | ×2.17 |
| ht5-g16-lossless (4) | 1/2 | 0.087 | 0.090 | – | 0.173 | ×1.03 | – | ×1.98 |
| ht5-g16-lossless (4) | 1/4 | 0.034 | 0.037 | – | 0.058 | ×1.08 | – | ×1.69 |
| ht5-g16-lossless (4) | 1/8 | 0.018 | 0.020 | – | 0.030 | ×1.10 | – | ×1.68 |
| ht5-rgb8-lossless (20) | full | 0.710 | 0.742 | 1.273 | 1.636 | ×1.04 | ×1.79 | ×2.30 |
| ht5-rgb8-lossless (20) | 1/2 | 0.245 | 0.255 | – | 0.428 | ×1.04 | – | ×1.75 |
| ht5-rgb8-lossless (20) | 1/4 | 0.106 | 0.112 | – | 0.161 | ×1.05 | – | ×1.51 |
| ht5-rgb8-lossless (20) | 1/8 | 0.046 | 0.048 | – | 0.075 | ×1.05 | – | ×1.64 |
| ht5-rgb8-lossy (20) | full | 0.600 | 0.907 | 0.917 | 1.994 | ×1.51 | ×1.53 | ×3.33 |
| ht5-rgb8-lossy (20) | 1/2 | 0.248 | 0.263 | – | 0.557 | ×1.06 | – | ×2.24 |
| ht5-rgb8-lossy (20) | 1/4 | 0.108 | 0.116 | – | 0.207 | ×1.08 | – | ×1.92 |
| ht5-rgb8-lossy (20) | 1/8 | 0.049 | 0.048 | – | 0.087 | ×0.98 | – | ×1.77 |

lamelle-j2k is within 2 % of j2k or faster in every cell (×0.98 to ×1.98) and faster than OpenJPEG
in every cell but one (g16-lossless at 1/2, ×0.95). Against petunia-jpeg2000 (full size, 13
corpora) it is faster in 10 corpora (up to ×2.48, on HTJ2K) and slower in three: svs33005-l0 and
svs33005-l1 (×0.97) and, within noise, g16-lossless (×0.99).

### arm64 (AWS EC2 m7g.2xlarge, Graviton3)

| Corpus | Scale | lamelle-j2k | j2k 0.15.0 | petunia-jpeg2000 | OpenJPEG | ÷ j2k | ÷ petunia | ÷ OpenJPEG |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| svs33003-l0 (60) | full | 2.317 | 2.603 | 2.564 | 3.615 | ×1.12 | ×1.11 | ×1.56 |
| svs33003-l0 (60) | 1/2 | 0.858 | 0.856 | – | 1.224 | ×1.00 | – | ×1.43 |
| svs33003-l0 (60) | 1/4 | 0.317 | 0.317 | – | 0.430 | ×1.00 | – | ×1.36 |
| svs33003-l0 (60) | 1/8 | 0.132 | 0.132 | – | 0.181 | ×1.01 | – | ×1.37 |
| svs33003-l1 (60) | full | 2.064 | 2.351 | 2.360 | 3.369 | ×1.14 | ×1.14 | ×1.63 |
| svs33003-l1 (60) | 1/2 | 0.867 | 0.866 | – | 1.243 | ×1.00 | – | ×1.43 |
| svs33003-l1 (60) | 1/4 | 0.339 | 0.339 | – | 0.464 | ×1.00 | – | ×1.37 |
| svs33003-l1 (60) | 1/8 | 0.134 | 0.135 | – | 0.185 | ×1.01 | – | ×1.39 |
| svs33005-l0 (60) | full | 1.454 | 1.591 | 1.490 | 2.529 | ×1.09 | ×1.02 | ×1.74 |
| svs33005-l0 (60) | 1/2 | 0.880 | 0.879 | – | 1.192 | ×1.00 | – | ×1.35 |
| svs33005-l0 (60) | 1/4 | 0.450 | 0.449 | – | 0.592 | ×1.00 | – | ×1.32 |
| svs33005-l0 (60) | 1/8 | 0.179 | 0.179 | – | 0.250 | ×1.00 | – | ×1.39 |
| svs33005-l1 (60) | full | 1.466 | 1.436 | 1.502 | 2.544 | ×0.98 | ×1.02 | ×1.74 |
| svs33005-l1 (60) | 1/2 | 0.834 | 0.833 | – | 1.128 | ×1.00 | – | ×1.35 |
| svs33005-l1 (60) | 1/4 | 0.346 | 0.345 | – | 0.451 | ×1.00 | – | ×1.30 |
| svs33005-l1 (60) | 1/8 | 0.142 | 0.142 | – | 0.192 | ×1.00 | – | ×1.35 |
| vsi (60) | full | 4.804 | 5.478 | 5.678 | 10.278 | ×1.14 | ×1.18 | ×2.14 |
| vsi (60) | 1/2 | 2.986 | 3.281 | – | 4.482 | ×1.10 | – | ×1.50 |
| vsi (60) | 1/4 | 1.312 | 1.313 | – | 1.773 | ×1.00 | – | ×1.35 |
| vsi (60) | 1/8 | 0.537 | 0.540 | – | 0.705 | ×1.00 | – | ×1.31 |
| g16-lossless (4) | full | 8.930 | 9.074 | 9.303 | 11.689 | ×1.02 | ×1.04 | ×1.31 |
| g16-lossless (4) | 1/2 | 2.332 | 2.361 | – | 2.699 | ×1.01 | – | ×1.16 |
| rgb16-lossy (4) | full | 27.878 | 28.128 | 30.190 | 37.756 | ×1.01 | ×1.08 | ×1.35 |
| rgb16-lossy (4) | 1/2 | 7.543 | 7.608 | – | 9.384 | ×1.01 | – | ×1.24 |
| ht-g16-lossless (4) | full | 0.355 | 0.487 | 0.796 | 0.887 | ×1.37 | ×2.24 | ×2.50 |
| ht-g16-lossless (4) | 1/2 | 0.084 | 0.111 | – | 0.168 | ×1.32 | – | ×2.01 |
| ht-rgb8-lossless (20) | full | 0.785 | 1.011 | 1.399 | 1.785 | ×1.29 | ×1.78 | ×2.27 |
| ht-rgb8-lossless (20) | 1/2 | 0.180 | 0.173 | – | 0.379 | ×0.96 | – | ×2.11 |
| ht-rgb8-lossy (20) | full | 0.605 | 0.857 | 1.106 | 1.945 | ×1.42 | ×1.83 | ×3.21 |
| ht-rgb8-lossy (20) | 1/2 | 0.182 | 0.177 | – | 0.447 | ×0.97 | – | ×2.46 |
| ht5-g16-lossless (4) | full | 0.381 | 0.533 | 0.815 | 0.958 | ×1.40 | ×2.14 | ×2.51 |
| ht5-g16-lossless (4) | 1/2 | 0.109 | 0.107 | – | 0.218 | ×0.99 | – | ×2.01 |
| ht5-g16-lossless (4) | 1/4 | 0.039 | 0.040 | – | 0.072 | ×1.03 | – | ×1.86 |
| ht5-g16-lossless (4) | 1/8 | 0.020 | 0.021 | – | 0.035 | ×1.08 | – | ×1.79 |
| ht5-rgb8-lossless (20) | full | 0.930 | 0.895 | 1.494 | 1.922 | ×0.96 | ×1.61 | ×2.07 |
| ht5-rgb8-lossless (20) | 1/2 | 0.291 | 0.286 | – | 0.514 | ×0.98 | – | ×1.76 |
| ht5-rgb8-lossless (20) | 1/4 | 0.118 | 0.120 | – | 0.179 | ×1.01 | – | ×1.51 |
| ht5-rgb8-lossless (20) | 1/8 | 0.050 | 0.051 | – | 0.080 | ×1.02 | – | ×1.60 |
| ht5-rgb8-lossy (20) | full | 0.737 | 0.889 | 1.138 | 2.114 | ×1.21 | ×1.54 | ×2.87 |
| ht5-rgb8-lossy (20) | 1/2 | 0.285 | 0.284 | – | 0.614 | ×1.00 | – | ×2.16 |
| ht5-rgb8-lossy (20) | 1/4 | 0.122 | 0.122 | – | 0.224 | ×1.00 | – | ×1.83 |
| ht5-rgb8-lossy (20) | 1/8 | 0.053 | 0.053 | – | 0.094 | ×1.00 | – | ×1.78 |

On arm64 lamelle-j2k is slower than j2k in a few cells: HTJ2K RGB 8-bit (ht5-rgb8-lossless at full
size and at 1/2, ht-rgb8-lossless and ht-rgb8-lossy at 1/2: ×0.96 to ×0.98), ht5-g16-lossless at 1/2
(×0.99) and svs33005-l1 at full size (×0.98). Everywhere else it is level with or faster than j2k.
It is faster than petunia-jpeg2000 (×1.02 to ×2.24) and than OpenJPEG (×1.16 to ×3.21) in every
cell.

### WebAssembly (wasm32-wasip1, Node.js 24.23.0, on the AWS EC2 m6a.2xlarge)

lamelle-j2k with simd128, with simd128 and relaxed-simd, and with no SIMD; j2k 0.15.0 and
petunia-jpeg2000 with simd128. The two last columns are j2k's and petunia-jpeg2000's time divided
by that of lamelle-j2k with simd128. OpenJPEG is not built for wasm32.

| Corpus | Scale | lamelle-j2k, simd128 | lamelle-j2k, relaxed-simd | lamelle-j2k, no simd128 | j2k 0.15.0 | petunia-jpeg2000 | ÷ j2k | ÷ petunia |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| svs33003-l0 (60) | full | 4.231 | 4.231 | 6.122 | 5.489 | 3.199 | ×1.30 | ×0.76 |
| svs33003-l0 (60) | 1/2 | 1.452 | 1.447 | 1.898 | 1.768 | – | ×1.22 | – |
| svs33003-l0 (60) | 1/4 | 0.658 | 0.624 | 0.623 | 0.636 | – | ×0.97 | – |
| svs33003-l0 (60) | 1/8 | 0.386 | 0.354 | 0.346 | 0.305 | – | ×0.79 | – |
| svs33003-l1 (60) | full | 3.836 | 3.850 | 5.708 | 4.960 | 2.913 | ×1.29 | ×0.76 |
| svs33003-l1 (60) | 1/2 | 1.445 | 1.450 | 1.909 | 1.753 | – | ×1.21 | – |
| svs33003-l1 (60) | 1/4 | 0.665 | 0.677 | 0.645 | 0.677 | – | ×1.02 | – |
| svs33003-l1 (60) | 1/8 | 0.372 | 0.351 | 0.345 | 0.311 | – | ×0.84 | – |
| svs33005-l0 (60) | full | 3.496 | 3.512 | 5.714 | 4.620 | 1.905 | ×1.32 | ×0.54 |
| svs33005-l0 (60) | 1/2 | 1.607 | 1.618 | 2.120 | 1.891 | – | ×1.18 | – |
| svs33005-l0 (60) | 1/4 | 0.805 | 0.820 | 0.826 | 0.859 | – | ×1.07 | – |
| svs33005-l0 (60) | 1/8 | 0.425 | 0.436 | 0.412 | 0.382 | – | ×0.90 | – |
| svs33005-l1 (60) | full | 3.493 | 3.510 | 5.761 | 4.612 | 1.914 | ×1.32 | ×0.55 |
| svs33005-l1 (60) | 1/2 | 1.568 | 1.568 | 2.080 | 1.829 | – | ×1.17 | – |
| svs33005-l1 (60) | 1/4 | 0.783 | 0.750 | 0.697 | 0.702 | – | ×0.90 | – |
| svs33005-l1 (60) | 1/8 | 0.403 | 0.372 | 0.377 | 0.297 | – | ×0.74 | – |
| vsi (60) | full | 13.180 | 13.239 | 23.573 | 18.230 | 6.736 | ×1.38 | ×0.51 |
| vsi (60) | 1/2 | 5.821 | 5.806 | 8.360 | 7.076 | – | ×1.22 | – |
| vsi (60) | 1/4 | 2.292 | 2.295 | 2.875 | 2.661 | – | ×1.16 | – |
| vsi (60) | 1/8 | 0.951 | 0.922 | 1.091 | 1.034 | – | ×1.09 | – |
| g16-lossless (4) | full | 11.770 | 11.725 | 11.767 | 11.462 | 10.589 | ×0.97 | ×0.90 |
| g16-lossless (4) | 1/2 | 5.468 | 5.473 | 5.498 | 2.980 | – | ×0.54 | – |
| rgb16-lossy (4) | full | 37.386 | 37.447 | 38.845 | 37.880 | 34.758 | ×1.01 | ×0.93 |
| rgb16-lossy (4) | 1/2 | 9.753 | 9.799 | 9.847 | 9.745 | – | ×1.00 | – |
| ht-g16-lossless (4) | full | 0.902 | 0.819 | 1.019 | 0.908 | 1.013 | ×1.01 | ×1.12 |
| ht-g16-lossless (4) | 1/2 | 0.184 | 0.182 | 0.266 | 0.222 | – | ×1.21 | – |
| ht-rgb8-lossless (20) | full | 1.776 | 1.768 | 3.119 | 2.367 | 1.679 | ×1.33 | ×0.95 |
| ht-rgb8-lossless (20) | 1/2 | 0.527 | 0.636 | 1.459 | 1.077 | – | ×2.04 | – |
| ht-rgb8-lossy (20) | full | 2.701 | 2.768 | 5.075 | 3.475 | 1.354 | ×1.29 | ×0.50 |
| ht-rgb8-lossy (20) | 1/2 | 1.005 | 0.975 | 1.424 | 1.181 | – | ×1.18 | – |
| ht5-g16-lossless (4) | full | 1.089 | 2.292 | 1.125 | 2.458 | 1.079 | ×2.26 | ×0.99 |
| ht5-g16-lossless (4) | 1/2 | 0.284 | 0.295 | 0.405 | 0.326 | – | ×1.15 | – |
| ht5-g16-lossless (4) | 1/4 | 0.148 | 0.142 | 0.161 | 0.146 | – | ×0.99 | – |
| ht5-g16-lossless (4) | 1/8 | 0.075 | 0.074 | 0.081 | 0.076 | – | ×1.01 | – |
| ht5-rgb8-lossless (20) | full | 1.705 | 1.664 | 3.094 | 2.350 | 1.765 | ×1.38 | ×1.03 |
| ht5-rgb8-lossless (20) | 1/2 | 0.974 | 1.013 | 1.362 | 1.061 | – | ×1.09 | – |
| ht5-rgb8-lossless (20) | 1/4 | 0.887 | 1.247 | 0.882 | 1.050 | – | ×1.18 | – |
| ht5-rgb8-lossless (20) | 1/8 | 0.159 | 0.159 | 0.148 | 0.166 | – | ×1.05 | – |
| ht5-rgb8-lossy (20) | full | 2.948 | 2.957 | 5.546 | 3.695 | 1.400 | ×1.25 | ×0.48 |
| ht5-rgb8-lossy (20) | 1/2 | 1.313 | 1.265 | 2.115 | 1.429 | – | ×1.09 | – |
| ht5-rgb8-lossy (20) | 1/4 | 0.768 | 0.765 | 0.979 | 1.046 | – | ×1.36 | – |
| ht5-rgb8-lossy (20) | 1/8 | 0.197 | 0.189 | 0.175 | 0.175 | – | ×0.89 | – |

On WebAssembly lamelle-j2k is faster than j2k in 32 of the 42 cells (up to ×2.26) and slower in
10 (×0.54 to ×0.99): at 1/4 and 1/8 of svs33003 and svs33005, on g16-lossless, at 1/4 of
ht5-g16-lossless and at 1/8 of ht5-rgb8-lossy. Those decodes take a few milliseconds, and on one
core Node.js spends a good part of them compiling the hot functions (its optimising compiler
runs on the same core); g16-lossless at 1/2 decodes in the same time as j2k once compiled.
Against petunia-jpeg2000 at full size it is faster on ht-g16-lossless (×1.12) and
ht5-rgb8-lossless (×1.03), level on ht5-g16-lossless (×0.99) and slower on the others: ×0.90 to
×0.95 on g16-lossless, rgb16-lossy and ht-rgb8-lossless, ×0.76 on svs33003, and ×0.48 to ×0.55 on
the 9/7 corpora (svs33005, vsi, ht-rgb8-lossy, ht5-rgb8-lossy). lamelle-j2k gives j2k's pixels,
whose 9/7 wavelet and colour transforms round each multiply-add once (fused). simd128 has no
fused multiply-add: lamelle-j2k computes it in `f64` (exact but on rare ties of `f32`, which
take the library call), several instructions where petunia-jpeg2000, which does not give j2k's
pixels on lossy files, takes a multiply and an add. With relaxed-simd the numbers are about the same:
its multiply-add may or may not be fused, so it is not used. The native kernels are unchanged
by the WebAssembly work: the x86-64 and arm64 numbers above stand.

### Pixels

lamelle-j2k gives j2k's pixels on every file, at every scale, on both machines and on WebAssembly.
OpenJPEG gives them on x86-64 as well; on arm64 it differs by at most one level on a few lossy
samples (a file or two of svs33005, vsi, ht-rgb8-lossy; four of rgb16-lossy), at most 0.0153 % of
the samples of those files, the rounding of the floating-point transforms.

petunia-jpeg2000 differs from j2k's pixels on the lossy corpora, identically on x86-64, arm64 and
WebAssembly, and gives them on the lossless ones: svs33003, svs33005 and vsi (56 to 60 of the 60
tiles of a corpus differ, by one level, 0.0014 to 0.0036 % of their samples), rgb16-lossy (all
4 tiles, one level, 0.15 %), ht-rgb8-lossy and ht5-rgb8-lossy (all 20 tiles, up to two levels, 7.9 %
and 4.4 % of their samples). It gives j2k's pixels on g16-lossless, ht-g16-lossless,
ht-rgb8-lossless, ht5-g16-lossless and ht5-rgb8-lossless. These are the differences of its
arithmetic (rounding of the transforms), not errors of the benchmark; they are reported, not
corrected.

## YCbCr to RGB

Aperio 33003 tiles are YCbCr. lamelle-j2k can convert them while it packs the rows
(`ColorConversion::YcbcrToRgb`, with OpenSlide's exact integer arithmetic), instead of a decode
followed by a separate pass with a table. In the tables, "today" is a decode followed by that
table pass, as lamelle does without the option, and "fused" is the option. Milliseconds per tile,
same method and machines (5 rounds).

The fused option is ×1.01 to ×1.07 faster than decode plus a table pass, more at full size than at
1/8, and costs 0.2 to 2.3 % over a decode that does not convert at all.

### x86-64 (AWS EC2 m6a.2xlarge)

| Corpus | Scale | plain decode | decode + table pass (today) | fused option | j2k + table pass | fused ÷ today | fused vs plain |
|---|---|---:|---:|---:|---:|---:|---:|
| svs33003-l0 | full | 2.150 | 2.304 | 2.162 | 2.841 | ×1.07 | +0.6 % |
| svs33003-l0 | 1/2 | 0.802 | 0.845 | 0.810 | 0.854 | ×1.04 | +1.0 % |
| svs33003-l0 | 1/4 | 0.299 | 0.311 | 0.301 | 0.310 | ×1.03 | +0.7 % |
| svs33003-l0 | 1/8 | 0.123 | 0.126 | 0.124 | 0.129 | ×1.02 | +0.4 % |
| svs33003-l1 | full | 1.915 | 2.070 | 1.939 | 2.586 | ×1.07 | +1.2 % |
| svs33003-l1 | 1/2 | 0.815 | 0.855 | 0.821 | 0.863 | ×1.04 | +0.7 % |
| svs33003-l1 | 1/4 | 0.320 | 0.329 | 0.323 | 0.332 | ×1.02 | +1.0 % |
| svs33003-l1 | 1/8 | 0.125 | 0.128 | 0.126 | 0.130 | ×1.02 | +0.2 % |

### arm64 (AWS EC2 m7g.2xlarge)

| Corpus | Scale | plain decode | decode + table pass (today) | fused option | j2k + table pass | fused ÷ today | fused vs plain |
|---|---|---:|---:|---:|---:|---:|---:|
| svs33003-l0 | full | 2.314 | 2.451 | 2.359 | 2.737 | ×1.04 | +2.0 % |
| svs33003-l0 | 1/2 | 0.857 | 0.892 | 0.868 | 0.891 | ×1.03 | +1.3 % |
| svs33003-l0 | 1/4 | 0.317 | 0.326 | 0.319 | 0.326 | ×1.02 | +0.7 % |
| svs33003-l0 | 1/8 | 0.132 | 0.134 | 0.133 | 0.135 | ×1.01 | +0.5 % |
| svs33003-l1 | full | 2.060 | 2.201 | 2.107 | 2.487 | ×1.04 | +2.3 % |
| svs33003-l1 | 1/2 | 0.868 | 0.902 | 0.879 | 0.901 | ×1.03 | +1.3 % |
| svs33003-l1 | 1/4 | 0.339 | 0.348 | 0.341 | 0.348 | ×1.02 | +0.9 % |
| svs33003-l1 | 1/8 | 0.134 | 0.136 | 0.135 | 0.138 | ×1.01 | +0.4 % |

## How to run it

```sh
make pull-corpus R2_BUCKET=<the bucket of the corpora>
make bench
make bench-wasm
```

`make pull-corpus` downloads the corpora (one directory of `.j2k` files for each corpus; it needs
read access to the bucket and the `AWS_*` variables) into `CORPUS_DIR`; `make bench` runs the
benchmark on core `BENCH_CPU` (9 rounds of 5 passes, the settings of this page) and writes
`cells.tsv`, `results.md` and `summary.json` to `target/bench`. `make bench-wasm` runs lamelle-j2k
(with simd128, with relaxed-simd and without SIMD), j2k 0.15.0 and petunia-jpeg2000 built for
WebAssembly under Node.js 24 (it needs `node` 24 or newer); OpenJPEG is C and is not built for
wasm32.
To use directories of your own: `make bench CORPUS_DIR=<a directory of directories of .j2k files>`.
[bench/README.md](bench/README.md) describes the benchmark crate, its options and its output. On
GitHub, `.github/workflows/bench.yml` runs both on every push to `develop` and on every release,
and publishes the results on the [benchmark site](https://azavalon.github.io/lamelle-j2k/).

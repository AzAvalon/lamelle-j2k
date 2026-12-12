# Benchmarks

This page shows how fast lamelle-j2k decodes JPEG 2000 and HTJ2K tiles, compared with j2k 0.15.0
(the crates it derives from, on one thread) and OpenJPEG (the C reference, through openjpeg-sys).
The numbers come from one run on dedicated AWS EC2 machines. They are the reference that this
page keeps.

The full table, one line per measured cell, is
[bench/results/aws/cells.tsv](bench/results/aws/cells.tsv). The benchmark also runs on GitHub's
runners on every push to `develop` (see [How to run it](#how-to-run-it)). Those machines are
shared and noisier, so their results are never compared with the numbers on this page.

## How we measured

- **Machines:** an AWS EC2 m6a.2xlarge (AMD EPYC 7R13, x86-64) and an AWS EC2 m7g.2xlarge
  (Graviton3, arm64), 8 vCPUs each, on Linux. Nothing else ran on a machine during a run, and the
  run was pinned to one core (on the x86-64 machine, its SMT sibling stays idle).
- **Build:** the release profile (thin LTO), Rust 1.99.1, with the repository's flags
  (`.cargo/config.toml`). OpenJPEG is built by openjpeg-sys 1.0.12 with `cc -O3 -march=x86-64-v3`
  (x86-64) or `cc -O3 -mcpu=neoverse-v1` (arm64).
- **Decoders:** lamelle-j2k, which picks its kernels at run time; j2k 0.15.0 on its serial path,
  one `J2kDecoder` per image; OpenJPEG (C), at the latest release of openjpeg-sys.
- **Method:** every file of a corpus is in memory and is decoded into a buffer. Each measurement
  runs in its own process: two warm-up passes, then 5 timed passes, and the median pass counts. A
  run makes 9 rounds, with the decoders in turn, and the result is the median of the rounds. The
  scales are full size and 1/2, 1/4 and 1/8 (`reduce` 0 to 3), as far as a corpus has wavelet
  levels for.
- **Pixels:** before timing, each decoder's pixels are compared with j2k's.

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

Milliseconds per tile (median of 9 rounds), lower is better. The last two columns are the speed-up
of lamelle-j2k: j2k's time divided by lamelle-j2k's, and OpenJPEG's time divided by lamelle-j2k's.
A value under ×1.00 means lamelle-j2k is slower.

### x86-64 (AWS EC2 m6a.2xlarge, AMD EPYC 7R13)

| Corpus | Scale | lamelle-j2k | j2k 0.15 | OpenJPEG | ÷ j2k | ÷ OpenJPEG |
|---|---|---:|---:|---:|---:|---:|
| svs33003-l0 (60) | full | 2.142 | 2.674 | 3.192 | ×1.25 | ×1.49 |
| svs33003-l0 (60) | 1/2 | 0.802 | 0.814 | 1.077 | ×1.01 | ×1.34 |
| svs33003-l0 (60) | 1/4 | 0.299 | 0.302 | 0.386 | ×1.01 | ×1.29 |
| svs33003-l0 (60) | 1/8 | 0.123 | 0.126 | 0.165 | ×1.02 | ×1.34 |
| svs33003-l1 (60) | full | 1.913 | 2.429 | 3.009 | ×1.27 | ×1.57 |
| svs33003-l1 (60) | 1/2 | 0.815 | 0.826 | 1.099 | ×1.01 | ×1.35 |
| svs33003-l1 (60) | 1/4 | 0.319 | 0.323 | 0.417 | ×1.01 | ×1.31 |
| svs33003-l1 (60) | 1/8 | 0.125 | 0.128 | 0.170 | ×1.02 | ×1.36 |
| svs33005-l0 (60) | full | 1.289 | 1.580 | 2.201 | ×1.23 | ×1.71 |
| svs33005-l0 (60) | 1/2 | 0.819 | 0.837 | 1.063 | ×1.02 | ×1.30 |
| svs33005-l0 (60) | 1/4 | 0.422 | 0.431 | 0.531 | ×1.02 | ×1.26 |
| svs33005-l0 (60) | 1/8 | 0.169 | 0.171 | 0.229 | ×1.01 | ×1.35 |
| svs33005-l1 (60) | full | 1.297 | 1.296 | 2.213 | ×1.00 | ×1.71 |
| svs33005-l1 (60) | 1/2 | 0.781 | 0.794 | 1.002 | ×1.02 | ×1.28 |
| svs33005-l1 (60) | 1/4 | 0.323 | 0.332 | 0.403 | ×1.03 | ×1.25 |
| svs33005-l1 (60) | 1/8 | 0.134 | 0.135 | 0.174 | ×1.01 | ×1.30 |
| vsi (60) | full | 4.167 | 5.556 | 8.889 | ×1.33 | ×2.13 |
| vsi (60) | 1/2 | 2.750 | 3.289 | 3.896 | ×1.20 | ×1.42 |
| vsi (60) | 1/4 | 1.226 | 1.245 | 1.587 | ×1.01 | ×1.29 |
| vsi (60) | 1/8 | 0.506 | 0.514 | 0.639 | ×1.02 | ×1.26 |
| g16-lossless (4) | full | 8.296 | 8.585 | 9.517 | ×1.03 | ×1.15 |
| g16-lossless (4) | 1/2 | 2.134 | 2.215 | 2.072 | ×1.04 | ×0.97 |
| rgb16-lossy (4) | full | 26.001 | 26.576 | 31.881 | ×1.02 | ×1.23 |
| rgb16-lossy (4) | 1/2 | 6.961 | 7.147 | 7.611 | ×1.03 | ×1.09 |
| ht-g16-lossless (4) | full | 0.260 | 0.510 | 0.590 | ×1.96 | ×2.26 |
| ht-g16-lossless (4) | 1/2 | 0.065 | 0.118 | 0.137 | ×1.81 | ×2.10 |
| ht-rgb8-lossless (20) | full | 0.612 | 1.046 | 1.543 | ×1.71 | ×2.52 |
| ht-rgb8-lossless (20) | 1/2 | 0.141 | 0.147 | 0.328 | ×1.04 | ×2.32 |
| ht-rgb8-lossy (20) | full | 0.498 | 0.954 | 1.905 | ×1.92 | ×3.83 |
| ht-rgb8-lossy (20) | 1/2 | 0.144 | 0.149 | 0.469 | ×1.03 | ×3.25 |
| ht5-g16-lossless (4) | full | 0.287 | 0.556 | 0.616 | ×1.94 | ×2.14 |
| ht5-g16-lossless (4) | 1/2 | 0.087 | 0.090 | 0.173 | ×1.04 | ×2.00 |
| ht5-g16-lossless (4) | 1/4 | 0.033 | 0.036 | 0.058 | ×1.11 | ×1.77 |
| ht5-g16-lossless (4) | 1/8 | 0.017 | 0.020 | 0.030 | ×1.20 | ×1.80 |
| ht5-rgb8-lossless (20) | full | 0.720 | 0.743 | 1.654 | ×1.03 | ×2.30 |
| ht5-rgb8-lossless (20) | 1/2 | 0.245 | 0.255 | 0.432 | ×1.04 | ×1.76 |
| ht5-rgb8-lossless (20) | 1/4 | 0.105 | 0.113 | 0.162 | ×1.08 | ×1.55 |
| ht5-rgb8-lossless (20) | 1/8 | 0.044 | 0.049 | 0.076 | ×1.10 | ×1.70 |
| ht5-rgb8-lossy (20) | full | 0.594 | 0.912 | 2.005 | ×1.54 | ×3.38 |
| ht5-rgb8-lossy (20) | 1/2 | 0.244 | 0.261 | 0.559 | ×1.07 | ×2.29 |
| ht5-rgb8-lossy (20) | 1/4 | 0.105 | 0.114 | 0.207 | ×1.08 | ×1.97 |
| ht5-rgb8-lossy (20) | 1/8 | 0.047 | 0.048 | 0.087 | ×1.02 | ×1.85 |

lamelle-j2k is at least as fast as j2k in every cell (×1.00 to ×1.96) and faster than OpenJPEG in
every cell but one (g16-lossless at 1/2, ×0.97). The largest gains are on HTJ2K and on full-size
Aperio tiles; at 1/4 and 1/8 the three decoders are within a few per cent of each other.

### arm64 (AWS EC2 m7g.2xlarge, Graviton3)

| Corpus | Scale | lamelle-j2k | j2k 0.15 | OpenJPEG | ÷ j2k | ÷ OpenJPEG |
|---|---|---:|---:|---:|---:|---:|
| svs33003-l0 (60) | full | 2.314 | 2.595 | 3.632 | ×1.12 | ×1.57 |
| svs33003-l0 (60) | 1/2 | 0.858 | 0.855 | 1.231 | ×1.00 | ×1.43 |
| svs33003-l0 (60) | 1/4 | 0.317 | 0.317 | 0.431 | ×1.00 | ×1.36 |
| svs33003-l0 (60) | 1/8 | 0.132 | 0.133 | 0.181 | ×1.01 | ×1.37 |
| svs33003-l1 (60) | full | 2.059 | 2.346 | 3.391 | ×1.14 | ×1.65 |
| svs33003-l1 (60) | 1/2 | 0.868 | 0.867 | 1.251 | ×1.00 | ×1.44 |
| svs33003-l1 (60) | 1/4 | 0.339 | 0.339 | 0.465 | ×1.00 | ×1.37 |
| svs33003-l1 (60) | 1/8 | 0.134 | 0.135 | 0.186 | ×1.01 | ×1.39 |
| svs33005-l0 (60) | full | 1.448 | 1.595 | 2.550 | ×1.10 | ×1.76 |
| svs33005-l0 (60) | 1/2 | 0.879 | 0.882 | 1.196 | ×1.00 | ×1.36 |
| svs33005-l0 (60) | 1/4 | 0.450 | 0.450 | 0.588 | ×1.00 | ×1.31 |
| svs33005-l0 (60) | 1/8 | 0.179 | 0.180 | 0.247 | ×1.00 | ×1.38 |
| svs33005-l1 (60) | full | 1.461 | 1.437 | 2.565 | ×0.98 | ×1.76 |
| svs33005-l1 (60) | 1/2 | 0.833 | 0.836 | 1.131 | ×1.00 | ×1.36 |
| svs33005-l1 (60) | 1/4 | 0.346 | 0.346 | 0.447 | ×1.00 | ×1.29 |
| svs33005-l1 (60) | 1/8 | 0.142 | 0.142 | 0.190 | ×1.00 | ×1.34 |
| vsi (60) | full | 4.791 | 5.479 | 10.406 | ×1.14 | ×2.17 |
| vsi (60) | 1/2 | 2.983 | 3.283 | 4.555 | ×1.10 | ×1.53 |
| vsi (60) | 1/4 | 1.310 | 1.316 | 1.796 | ×1.00 | ×1.37 |
| vsi (60) | 1/8 | 0.537 | 0.541 | 0.709 | ×1.01 | ×1.32 |
| g16-lossless (4) | full | 8.914 | 9.091 | 11.741 | ×1.02 | ×1.32 |
| g16-lossless (4) | 1/2 | 2.322 | 2.374 | 2.720 | ×1.02 | ×1.17 |
| rgb16-lossy (4) | full | 27.876 | 28.188 | 37.822 | ×1.01 | ×1.36 |
| rgb16-lossy (4) | 1/2 | 7.533 | 7.636 | 9.427 | ×1.01 | ×1.25 |
| ht-g16-lossless (4) | full | 0.351 | 0.486 | 0.901 | ×1.38 | ×2.56 |
| ht-g16-lossless (4) | 1/2 | 0.083 | 0.111 | 0.171 | ×1.33 | ×2.06 |
| ht-rgb8-lossless (20) | full | 0.779 | 1.001 | 1.776 | ×1.28 | ×2.28 |
| ht-rgb8-lossless (20) | 1/2 | 0.179 | 0.173 | 0.378 | ×0.97 | ×2.11 |
| ht-rgb8-lossy (20) | full | 0.600 | 0.851 | 1.933 | ×1.42 | ×3.22 |
| ht-rgb8-lossy (20) | 1/2 | 0.180 | 0.177 | 0.445 | ×0.98 | ×2.46 |
| ht5-g16-lossless (4) | full | 0.378 | 0.532 | 0.974 | ×1.41 | ×2.58 |
| ht5-g16-lossless (4) | 1/2 | 0.107 | 0.108 | 0.222 | ×1.01 | ×2.07 |
| ht5-g16-lossless (4) | 1/4 | 0.039 | 0.040 | 0.073 | ×1.04 | ×1.89 |
| ht5-g16-lossless (4) | 1/8 | 0.019 | 0.021 | 0.035 | ×1.10 | ×1.83 |
| ht5-rgb8-lossless (20) | full | 0.924 | 0.886 | 1.915 | ×0.96 | ×2.07 |
| ht5-rgb8-lossless (20) | 1/2 | 0.290 | 0.285 | 0.513 | ×0.98 | ×1.77 |
| ht5-rgb8-lossless (20) | 1/4 | 0.118 | 0.120 | 0.178 | ×1.02 | ×1.51 |
| ht5-rgb8-lossless (20) | 1/8 | 0.050 | 0.052 | 0.080 | ×1.03 | ×1.59 |
| ht5-rgb8-lossy (20) | full | 0.732 | 0.882 | 2.103 | ×1.21 | ×2.87 |
| ht5-rgb8-lossy (20) | 1/2 | 0.283 | 0.283 | 0.613 | ×1.00 | ×2.16 |
| ht5-rgb8-lossy (20) | 1/4 | 0.122 | 0.123 | 0.224 | ×1.00 | ×1.83 |
| ht5-rgb8-lossy (20) | 1/8 | 0.053 | 0.053 | 0.094 | ×1.01 | ×1.78 |

On arm64 lamelle-j2k is slower than j2k in a few cells: HTJ2K RGB 8-bit (ht-rgb8-lossless and
ht5-rgb8-lossless at 1/2, ht-rgb8-lossy at 1/2, ht5-rgb8-lossless at full size: ×0.96 to ×0.98)
and svs33005-l1 at full size (×0.98). Everywhere else it is level with or faster than j2k.

### Pixels

lamelle-j2k gives j2k's pixels on every file, at every scale, on both machines. OpenJPEG gives
them on x86-64 as well; on arm64 it differs by at most one level on a few lossy samples:
svs33005 (at most 0.0023 % of the samples), vsi (0.0001 %), rgb16-lossy (up to 0.0153 %) and
ht-rgb8-lossy (0.0006 %), the rounding of the floating-point transforms.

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
(with simd128, with relaxed-simd and without SIMD) and j2k 0.15 built for WebAssembly under
Node.js 24; OpenJPEG is C and is not built for wasm32.
To use directories of your own: `make bench CORPUS_DIR=<a directory of directories of .j2k files>`.
[bench/README.md](bench/README.md) describes the benchmark crate, its options and its output. On
GitHub, `.github/workflows/bench.yml` runs both on every push to `develop` and on every release,
and publishes the results on the [benchmark site](https://azavalon.github.io/lamelle-j2k/).

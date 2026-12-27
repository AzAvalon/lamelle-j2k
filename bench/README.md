# lamelle-j2k-bench

Speed and parity of lamelle-j2k against j2k 0.15 (on one thread), petunia-jpeg2000 (pure Rust, full
size only: it has no reduced decode) and OpenJPEG (C, through openjpeg-sys), at full size and at 1/2
and 1/4.

```sh
cargo build --release -p lamelle-j2k-bench
target/release/lamelle-j2k-bench run --corpus aperio=<dir of .j2k files> --rounds 9 --reps 5 --out out
```

Each measurement is a child process pinned by the caller (`taskset`), one untimed decode of each file (to keep those the decoder reads), two warm-up passes then
`--reps` timed passes over every file of the corpus, the median kept; each round runs every
decoder once, in rotating order, and the median of the rounds is reported. Before timing, each
decoder's samples are compared with j2k's: lamelle-j2k must be identical.

The row `lamelle-j2k` runs AVX2 at best on x86-64 (`LAMELLE_J2K_SIMD=avx2`), as the crate does
without its feature `avx512`, and `lamelle-j2k-scalar` the scalar code. `lamelle-j2k-avx512`
times the AVX-512 kernels, in every run on a processor that lamelle-j2k uses them on; on another, a
run that names it says that it is skipped. Each row records its processor (`cpu`) and the
instruction set that lamelle-j2k says it used (`level`): GitHub's processors change from run to
run, so some runs have rows of AVX-512 and others do not. A pull request's report has a kernel
`avx512` too, where both builds have it.

`results/aws/` holds the cells of the runs on AWS EC2 m6a.2xlarge (AMD EPYC 7R13) and m7g.2xlarge
(Graviton3).

`--decoders ycbcr-lamelle-today,ycbcr-lamelle-fused,ycbcr-j2k` times the YCbCr to RGB conversion of
Aperio 33003 tiles: lamelle-j2k's 8-bit decode then a pass with OpenSlide's tables (what lamelle
does without the option), lamelle-j2k with `ColorConversion::YcbcrToRgb`, and j2k 0.15 then the
pass. Their parity is against j2k's pixels after the pass.

## External decoders and WebAssembly

Other builds join a run as external commands, with `--external <id>=<command>`. A command takes
`-reps <n> [-reduce <r>] <files>` and prints `median_ms=<ms>` (and `files=<n>` when it decodes
only some of the files). With `-fnv [-reduce <r>] <files>` it prints the FNV-1a 64 of each file's
samples (`failed` for a file it does not decode), which the run compares with j2k's. An external's
id is `<lib>` or `<lib>@<variant>`. `lamelle-j2k-bench external <decoder>` makes the bench binary
itself such a command.

`make bench-wasm` builds the bench binary for wasm32-wasip1 three times (with simd128, with
simd128 and relaxed-simd, and with neither) and runs it under Node.js 24 or newer
(`tools/wasi-run.mjs`). Each build is an external decoder of the native harness: `lamelle-j2k`
(variant `simd`, `relaxed` or `scalar`), `j2k` and `petunia-jpeg2000` (full size only), on the same
corpora and scales, with their samples checked against j2k's hashes. OpenJPEG and the `ycbcr-*`
decoders are not built for WebAssembly (OpenJPEG is C). Results go to `BENCH_WASM_OUT` (default `target/bench-wasm`).

## The site

`pages/` and `ci/` are the benchmark site and the script that builds it. A run writes
`summary.json` (the rows the site reads: `lib`, `slide` (the corpus), `scenario`, `variant`, and
the metrics `ms_per_tile`, `mb_per_s`, `x_vs_j2k` and `rss_peak_mib`); a row's scenario names the
scale and the processor family (`1/1 x86_64`, `1/4 aarch64`, `1/8 wasm32`). `make bench-site`
builds the site of `BENCH_OUT` alone in `target/site`, `make bench-preview` serves it, and
`make rules` runs the script's tests. The corpora come from the prefix `codecs/j2k/` of the corpus
bucket (`make pull-corpus`, with `R2_BUCKET` and the `AWS_*` variables).

## The site

The history page and the page of one commit (`pages/`) show the runs that `ci/pages.py` stores.
Each run keeps what its runners recorded (processor, compiler and flags, rounds and passes) and
the versions of the other decoders from `Cargo.lock`. The pages show these in their section
"Measurement setup", and "not recorded" for a run without them. Both open on x86-64; the address
of a page keeps its filters.

## Pull requests

A pull request carrying the label `bench` runs `make bench-self` (and `make bench-self-wasm`)
instead of the comparison: lamelle-j2k of the pull request against its base (`BASE`, the merge
commit's first parent), no other library, on a few corpora (`BENCH_SELF_CORPORA`). Both builds are
externals of one `run`; each round measures base, pr, pr, base (rows `base-<kernel>`,
`pr-<kernel>`, and `.2` for the second pass), on one runner. `bench/ci/ab.py` reports PR / base per
corpus and kernel and flags a cell only past a noise bound; the `report` job puts it in the job
summary and in one comment on the pull request, replaced on each run. A run by hand takes the
inputs `mode`, `base` and `reps`.

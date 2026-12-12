# Fuzz targets of lamelle-j2k

cargo-fuzz (libFuzzer, nightly), from the repository root:

```sh
cargo +nightly fuzz run decode fuzz/seeds/decode            # or: make fuzz FUZZ_TARGET=decode
cargo +nightly fuzz run header fuzz/seeds/header            # FUZZ_TARGET=header
cargo +nightly fuzz run icc_profile fuzz/seeds/icc          # FUZZ_TARGET=icc_profile
cargo +nightly fuzz run reuse fuzz/seeds/reuse              # FUZZ_TARGET=reuse
```

- `decode`: a mode byte, then any bytes as a JPEG 2000 file (codestream or JP2). The mode byte
  picks the reduction (bits 0 to 2), a region (bit 3: the next eight bytes place it), 16-bit
  samples (bit 4) and the padding of the rows (bits 5 to 7). The picture is the same at every
  instruction set of the processor, the padding is left as it was, `output_size` is what the
  decode writes, and the header agrees with the decode. A panic, or `Error::Internal`, is a bug.
- `header`: any bytes: `read_header` is deterministic, and a decoder with limits agrees with it
  or refuses the size.
- `icc_profile`: any bytes: the profile is none, an error, or a slice of the data itself.
- `reuse`: two bytes of length, a first image of that many bytes (its first byte is a mode),
  a mode byte and a second image. One decoder decodes the first, whatever comes of it, then the
  second; a fresh decoder decodes the second; the results, picture or error, must be equal, at
  every instruction set. This is the check that what an earlier image leaves in the working memory
  of a decoder does not change a later decode.

`seeds/<target>` holds small fixtures made by j2k 0.15's encoder (`cargo test --test seeds --
--ignored` writes them again). `regressions/<target>` holds the inputs of past failures. Both
replay in a normal test (`tests/fuzz_replay.rs`, feature `fuzzing`).

//! Any bytes as a JP2 file: its ICC profile (`lamelle_j2k::fuzzing::icc`).
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    lamelle_j2k::fuzzing::icc(data);
});

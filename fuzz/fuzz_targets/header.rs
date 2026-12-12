//! Any bytes as a JPEG 2000 image: its header (`lamelle_j2k::fuzzing::header`).
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    lamelle_j2k::fuzzing::header(data);
});

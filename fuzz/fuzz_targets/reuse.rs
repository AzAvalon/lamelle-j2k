//! A first image, then a second: one decoder gives the second as a fresh decoder does
//! (`lamelle_j2k::fuzzing::reuse`).
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    lamelle_j2k::fuzzing::reuse(data);
});

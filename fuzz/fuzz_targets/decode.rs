//! A mode byte, then any bytes as a JPEG 2000 image (`lamelle_j2k::fuzzing::decode`).
#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    lamelle_j2k::fuzzing::decode(data);
});

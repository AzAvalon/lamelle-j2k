// SPDX-License-Identifier: MIT OR Apache-2.0

pub(crate) type ProfileInstant = std::time::Instant;

pub(crate) fn profile_now(enabled: bool) -> Option<ProfileInstant> {
    enabled.then(std::time::Instant::now)
}

pub(crate) fn elapsed_us(start: Option<ProfileInstant>) -> u128 {
    start.map_or(0, |start| start.elapsed().as_micros())
}

pub(crate) fn profile_stages_enabled() -> bool {
    false
}

pub(crate) fn emit_profile_row(_op: &str, _path: &str, _fields: &[(&str, u128)]) {}

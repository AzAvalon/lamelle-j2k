// SPDX-License-Identifier: MIT OR Apache-2.0

/// Part of the `1D_EXTR` procedure, defined in F.3.7.
///
/// Applies the period symmetric extension on the left side.
#[allow(
    clippy::inline_always,
    reason = "the boundary extension primitive is intentionally inlined into horizontal and vertical lifting loops"
)]
#[inline(always)]
pub(super) fn periodic_symmetric_extension_left(idx: usize, offset: usize) -> usize {
    offset.abs_diff(idx)
}

/// Part of the `1D_EXTR` procedure, defined in F.3.7.
///
/// Applies the period symmetric extension on the right side.
#[allow(
    clippy::inline_always,
    reason = "the boundary extension primitive is intentionally inlined into horizontal and vertical lifting loops"
)]
#[inline(always)]
pub(super) fn periodic_symmetric_extension_right(
    idx: usize,
    offset: usize,
    length: usize,
) -> usize {
    let new_idx = idx + offset;
    if new_idx >= length {
        let overshoot = new_idx - length;
        length - 2 - overshoot
    } else {
        new_idx
    }
}

/// `term.floor()` without a floor instruction, which baseline x86-64 lacks: there it is a library
/// call.
#[allow(
    clippy::inline_always,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "inlined into the scalar 5-3 lifting loops; the cast is only used below 2^23, where the whole part converts exactly"
)]
#[inline(always)]
fn floor_term(term: f32) -> f32 {
    // From this magnitude on, every f32 is a whole number.
    const WHOLE: f32 = (1 << 23) as f32;
    let whole = term as i32 as f32;
    if term.abs() < WHOLE {
        whole - f32::from(u8::from(whole > term))
    } else {
        term
    }
}

/// Equation (F-5) of the reversible 5-3 synthesis, `s - floor((left + right + 2) / 4)`.
///
/// The neighbours are summed as `f32`, as the vector lanes do, so that a row's last samples get
/// the lanes' values also where a sum is rounded: large coefficients of a quantized component.
#[allow(
    clippy::inline_always,
    reason = "inlined into the scalar 5-3 lifting loops"
)]
#[inline(always)]
pub(super) fn reversible_53_predict(s: f32, left: f32, right: f32) -> f32 {
    s - floor_term((left + right + 2.0) * 0.25)
}

/// Equation (F-6) of the reversible 5-3 synthesis, `s + floor((left + right) / 2)`, computed as
/// [`reversible_53_predict`] is.
#[allow(
    clippy::inline_always,
    reason = "inlined into the scalar 5-3 lifting loops"
)]
#[inline(always)]
pub(super) fn reversible_53_update(s: f32, left: f32, right: f32) -> f32 {
    s + floor_term((left + right) * 0.5)
}

#[allow(
    clippy::inline_always,
    reason = "the reversible lifting division primitive is intentionally inlined into IDWT hot loops"
)]
#[inline(always)]
pub(super) fn floor_div_i64(numerator: i64, denominator: i64) -> i64 {
    debug_assert!(denominator > 0);
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    if remainder != 0 && remainder < 0 {
        quotient - 1
    } else {
        quotient
    }
}

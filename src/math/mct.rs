//! JPEG 2000 multi-component transform constants.

/// Inverse ICT coefficient for Cr into R.
pub const ICT_INV_R_CR: f32 = 1.402;
/// Inverse ICT coefficient for Cb into G.
pub const ICT_INV_G_CB: f32 = -0.34413;
/// Inverse ICT coefficient for Cr into G.
pub const ICT_INV_G_CR: f32 = -0.71414;
/// Inverse ICT coefficient for Cb into B.
pub const ICT_INV_B_CB: f32 = 1.772;

/// Reversible color transform quarter scale.
pub const RCT_QUARTER: f32 = 0.25;

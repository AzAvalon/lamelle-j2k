//! Constants and helper algorithms of the codec: tier-1 tables, wavelet and colour transform
//! constants, HT limits, the region-of-interest rule.

#![forbid(unsafe_code)]
/// JPEG 2000 classic Tier-1 probability and context tables.
pub mod classic;
/// JPEG 2000 DWT constants.
pub mod dwt;
/// HTJ2K decode limits shared by host launch code and device kernels.
pub mod htj2k;
/// JPEG 2000 multi-component transform constants.
pub mod mct;
/// JPEG 2000 region-of-interest maxshift rule shared by every decoder.
pub mod roi;

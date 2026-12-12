// SPDX-License-Identifier: MIT OR Apache-2.0

/// Integer sample width used by a pixel format or row sink.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SampleType {
    /// Unsigned 8-bit samples.
    U8,
    /// Unsigned 16-bit samples.
    U16,
    /// Signed 16-bit samples.
    I16,
}

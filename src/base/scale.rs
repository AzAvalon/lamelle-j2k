// SPDX-License-Identifier: MIT OR Apache-2.0

/// Power-of-two downscale requested during decode.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub(crate) enum Downscale {
    /// Full-resolution output.
    #[default]
    None,
    /// Half-resolution output.
    Half,
    /// Quarter-resolution output.
    Quarter,
    /// Eighth-resolution output.
    Eighth,
}

impl Downscale {
    /// Return the integer scale denominator.
    #[must_use]
    pub(crate) const fn denominator(self) -> u32 {
        match self {
            Self::None => 1,
            Self::Half => 2,
            Self::Quarter => 4,
            Self::Eighth => 8,
        }
    }
}

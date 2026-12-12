// SPDX-License-Identifier: MIT OR Apache-2.0

//! Facade-owned decode validation policy.

/// Validation policy used by prepared and one-shot J2K batch decoding.
///
/// Decode geometry belongs to [`crate::codec::DecodeRequest`], so this value does not
/// carry a second target-resolution setting that could conflict with the
/// request. Palette and component mappings are validated by batch preparation;
/// the native decoder always resolves them on non-batch facade paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeSettings {
    strict: bool,
    partial_codestream: bool,
}

impl DecodeSettings {
    /// Reject malformed codec and container metadata.
    #[must_use]
    pub const fn strict() -> Self {
        Self {
            strict: true,
            partial_codestream: false,
        }
    }

    /// Whether the input may be the beginning of a codestream; see
    /// [`Self::with_partial_codestream`].
    #[must_use]
    pub const fn is_partial_codestream(self) -> bool {
        self.partial_codestream
    }

    pub(crate) const fn to_native(
        self,
        target_resolution: Option<(u32, u32)>,
    ) -> crate::native::DecodeSettings {
        crate::native::DecodeSettings {
            resolve_palette_indices: true,
            strict: self.strict,
            target_resolution,
            partial_codestream: self.partial_codestream,
        }
    }
}

impl Default for DecodeSettings {
    fn default() -> Self {
        Self::strict()
    }
}

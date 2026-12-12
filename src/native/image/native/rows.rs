// SPDX-License-Identifier: MIT OR Apache-2.0

//! Native-bit-depth component planes packed from a region decode's
//! streamed rows instead of from region-sized `f32` planes.

use super::Image;

impl<'a> Image<'a> {
    /// The precision of every component when a region decode's rows (see
    /// [`Self::decode_region_rows_for_integer_output_with_context`]) carry
    /// the samples the native-bit-depth decodes pack: the image has no
    /// palette, channel definition, sYCC or `CIELab`, which only those
    /// decodes' planes resolve or convert, and its components are at full
    /// sampling with one precision of at most 24 bits. `None` otherwise.
    #[doc(hidden)]
    #[must_use]
    pub fn streamed_rows_native_precision(&self) -> Option<u8> {
        if !self.permits_line_region_idwt() {
            return None;
        }
        let precision = self.header.component_infos.first()?.size_info.precision;
        let uniform = self.header.component_infos.iter().all(|component| {
            component.size_info.precision == precision
                && component.size_info.horizontal_resolution == 1
                && component.size_info.vertical_resolution == 1
        });
        (uniform && (1..=24).contains(&precision)).then_some(precision)
    }
}

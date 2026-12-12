use crate::native::{J2kRect, J2kWaveletTransform, idwt_band_index};

/// Required region of one direct-plan coefficient band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct J2kRequiredBandRegion {
    /// Inclusive minimum x coordinate.
    pub x0: u32,
    /// Inclusive minimum y coordinate.
    pub y0: u32,
    /// Exclusive maximum x coordinate.
    pub x1: u32,
    /// Exclusive maximum y coordinate.
    pub y1: u32,
}

impl J2kRequiredBandRegion {
    /// Construct a region covering a band from origin.
    #[must_use]
    pub const fn full(width: u32, height: u32) -> Self {
        Self {
            x0: 0,
            y0: 0,
            x1: width,
            y1: height,
        }
    }

    /// Region width.
    #[must_use]
    pub fn width(self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }

    /// Region height.
    #[must_use]
    pub fn height(self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }

    /// Convert this region to the public adapter rectangle type.
    #[must_use]
    pub const fn to_rect(self) -> J2kRect {
        J2kRect {
            x0: self.x0,
            y0: self.y0,
            x1: self.x1,
            y1: self.y1,
        }
    }
}

impl From<J2kRequiredBandRegion> for J2kRect {
    fn from(region: J2kRequiredBandRegion) -> Self {
        region.to_rect()
    }
}

/// Return the conservative output margin used when back-propagating IDWT ROI windows.
#[must_use]
pub const fn idwt_required_output_margin(transform: J2kWaveletTransform) -> u32 {
    match transform {
        J2kWaveletTransform::Reversible53 => 16,
        J2kWaveletTransform::Irreversible97 => 40,
    }
}

/// Compute one absolute sub-band window for native ROI planning.
#[must_use]
pub fn idwt_required_input_window_for_rects(
    output_window: J2kRequiredBandRegion,
    output_rect: J2kRect,
    band_rect: J2kRect,
    low_x: bool,
    low_y: bool,
) -> J2kRequiredBandRegion {
    if output_window.width() == 0 || output_window.height() == 0 {
        return J2kRequiredBandRegion::full(0, 0);
    }

    let x0 = band_rect.x0.saturating_add(idwt_band_index(
        output_rect.x0,
        output_window.x0.saturating_sub(output_rect.x0),
        low_x,
    ));
    let x1 = band_rect.x0.saturating_add(
        idwt_band_index(
            output_rect.x0,
            output_window
                .x1
                .saturating_sub(1)
                .saturating_sub(output_rect.x0),
            low_x,
        )
        .saturating_add(1),
    );
    let y0 = band_rect.y0.saturating_add(idwt_band_index(
        output_rect.y0,
        output_window.y0.saturating_sub(output_rect.y0),
        low_y,
    ));
    let y1 = band_rect.y0.saturating_add(
        idwt_band_index(
            output_rect.y0,
            output_window
                .y1
                .saturating_sub(1)
                .saturating_sub(output_rect.y0),
            low_y,
        )
        .saturating_add(1),
    );

    J2kRequiredBandRegion {
        x0: x0.min(band_rect.x1),
        y0: y0.min(band_rect.y1),
        x1: x1.min(band_rect.x1),
        y1: y1.min(band_rect.y1),
    }
}

//! YCbCr to RGB as lamelle does it today after its JPEG 2000 decode of an Aperio 33003 tile: the
//! decoded 8-bit picture, then a pass over its pixels with OpenSlide's tables. The code is
//! lamelle's (`YcbcrTables` of crates/lamelle/src/codecs/ycbcr.rs and the loop of
//! crates/lamelle/src/codecs/j2k/rust.rs), as it is; the reference of the `ycbcr-*` decoders.

/// What Cb and Cr add to Y for R, G and B, clamped. G is `(g_cb[cb] + g_cr[cr]) >> 16`, `g_cb`
/// holding the rounding half.
pub struct YcbcrTables {
    r: [i32; 256],
    g_cb: [i32; 256],
    g_cr: [i32; 256],
    b: [i32; 256],
}

impl YcbcrTables {
    /// OpenSlide's JPEG 2000 conversion.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        reason = "lamelle's code as it is"
    )]
    pub fn openslide() -> YcbcrTables {
        let mut t = YcbcrTables {
            r: [0; 256],
            g_cb: [0; 256],
            g_cr: [0; 256],
            b: [0; 256],
        };
        for v in 0..256 {
            let c = f64::from(v as i32 - 128);
            t.r[v] = (1.402 * c).round() as i32;
            t.g_cb[v] = (65536.0 * (0.5 - 0.34414 * c)).round() as i32;
            t.g_cr[v] = (65536.0 * (-0.71414 * c)).round() as i32;
            t.b[v] = (1.772 * c).round() as i32;
        }
        t
    }

    /// What the conversion adds to Y for R, G and B.
    #[inline]
    #[must_use]
    pub fn delta(&self, cb: u8, cr: u8) -> [i32; 3] {
        let (cb, cr) = (cb as usize, cr as usize);
        // |g_cb + g_cr| < 2^24: no overflow
        let g = (self.g_cb[cb] + self.g_cr[cr]) >> 16;
        [self.r[cr], g, self.b[cb]]
    }

    #[inline]
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "lamelle's code as it is"
    )]
    pub fn rgb(&self, y: i32, cb: u8, cr: u8) -> [u8; 3] {
        self.delta(cb, cr).map(|d| (y + d).clamp(0, 255) as u8)
    }
}

/// lamelle's pass over the decoded pixels `px` of `channels` samples each (YCbCr when `ycbcr`),
/// into `out` as RGB.
pub fn convert(t: &YcbcrTables, px: &[u8], channels: usize, ycbcr: bool, out: &mut Vec<u8>) {
    out.clear();
    for p in px.chunks_exact(channels) {
        let v = if channels >= 3 {
            if ycbcr {
                t.rgb(i32::from(p[0]), p[1], p[2])
            } else {
                [p[0], p[1], p[2]]
            }
        } else {
            [p[0]; 3]
        };
        out.extend_from_slice(&v);
    }
}

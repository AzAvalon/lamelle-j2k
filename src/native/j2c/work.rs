// SPDX-License-Identifier: MIT OR Apache-2.0

//! A bound on the packet structure that one decode builds, over all its tiles.
//!
//! The memory limits hold for one tile at a time, because each tile gives its records back. A
//! header of a few hundred bytes can still declare thousands of tiles of tiny precincts and
//! code-blocks, or progression changes that name the same packets again and again, and each of
//! them costs time. This budget adds that work up. It grows with the packet data, the output and
//! the image, so that it does not stop an image whose data is there. The bound and its constants
//! come from j2k 0.15.1.

use core::sync::atomic::{AtomicUsize, Ordering};

use super::codestream::Header;
use super::tile::Tile;
use crate::native::error::{Result, ValidationError};

/// What every decode may build.
const BASE_KIB: u64 = 1 << 20;
/// Records for each byte of packets: a packet header needs much less than 1 KiB for a byte.
const KIB_PER_PACKET_BYTE: u64 = 1;
const OUTPUT_SAMPLES_PER_KIB: u64 = 64;
/// Records for the samples of the image at full resolution: a small picture of a blank image has
/// nearly no packet data and little output, and still needs the records of every code-block.
const IMAGE_SAMPLES_PER_KIB: u64 = 1024;
/// The header alone gives the size of the image, so its share has a ceiling.
const MAX_IMAGE_KIB: u64 = 8 << 20;

/// The packet structure built so far, and the most a decode may build. Unlimited by default.
#[derive(Debug)]
pub(crate) struct StructureWork {
    built_kib: AtomicUsize,
    limit_kib: usize,
}

impl Default for StructureWork {
    fn default() -> Self {
        Self {
            built_kib: AtomicUsize::new(0),
            limit_kib: usize::MAX,
        }
    }
}

impl StructureWork {
    /// The budget of a decode of `tiles`, whose packets are all still unread.
    pub(crate) fn for_decode(header: &Header<'_>, tiles: &[Tile<'_>]) -> Result<Self> {
        let packet_bytes = tiles
            .iter()
            .flat_map(|tile| &tile.tile_parts)
            .fold(0_u64, |sum, part| {
                sum.saturating_add(part.packet_bytes() as u64)
            });
        let size = &header.size_data;
        let samples = |width: u32, height: u32| {
            u64::from(width)
                .saturating_mul(u64::from(height))
                .saturating_mul(size.component_sizes.len() as u64)
        };
        let output = samples(size.checked_image_width()?, size.checked_image_height()?);
        let image = samples(size.reference_image_width(), size.reference_image_height())
            / u64::from(size.x_shrink_factor.max(1))
            / u64::from(size.y_shrink_factor.max(1));
        let limit = BASE_KIB
            .saturating_add(packet_bytes.saturating_mul(KIB_PER_PACKET_BYTE))
            .saturating_add(output / OUTPUT_SAMPLES_PER_KIB)
            .saturating_add((image / IMAGE_SAMPLES_PER_KIB).min(MAX_IMAGE_KIB));
        Ok(Self {
            built_kib: AtomicUsize::new(0),
            limit_kib: usize::try_from(limit).unwrap_or(usize::MAX),
        })
    }

    #[cfg(test)]
    pub(crate) fn built_kib(&self) -> usize {
        self.built_kib.load(Ordering::Relaxed)
    }

    /// Count `bytes` of records, or of work that takes as long, or refuse the image.
    pub(crate) fn charge(&self, bytes: usize) -> Result<()> {
        let kib = bytes.div_ceil(1024);
        let built = self
            .built_kib
            .fetch_add(kib, Ordering::Relaxed)
            .saturating_add(kib);
        if built > self.limit_kib {
            return Err(ValidationError::TooMuchStructure.into());
        }
        Ok(())
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0

//! Aggregate, fallible ownership accounting for JP2/JPH metadata.

use alloc::vec::Vec;
use core::mem::size_of;

use crate::native::{DEFAULT_MAX_DECODE_BYTES, DecodeError, Result};

#[derive(Clone, Copy, Debug)]
pub(super) struct Jp2AllocationBudget {
    live_bytes: usize,
    cap: usize,
}

impl Jp2AllocationBudget {
    pub(super) fn from_live_bytes(live_bytes: usize) -> Result<Self> {
        Self::with_cap(live_bytes, DEFAULT_MAX_DECODE_BYTES)
    }

    const fn with_cap(live_bytes: usize, cap: usize) -> Result<Self> {
        if live_bytes > cap {
            return Err(DecodeError::AllocationTooLarge {
                what: "JP2/JPH metadata",
                requested: live_bytes,
                cap,
            });
        }
        Ok(Self { live_bytes, cap })
    }

    pub(super) fn try_vec<T>(&mut self, count: usize, what: &'static str) -> Result<Vec<T>> {
        let requested_bytes = element_bytes::<T>(count, what, self.cap)?;
        self.ensure_additional(requested_bytes, what)?;

        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| DecodeError::HostAllocationFailed {
                what,
                bytes: requested_bytes,
            })?;
        let actual_bytes = element_bytes::<T>(values.capacity(), what, self.cap)?;
        self.ensure_additional(actual_bytes, what)?;
        self.live_bytes += actual_bytes;
        Ok(values)
    }

    pub(super) fn try_copy_bytes(&mut self, source: &[u8], what: &'static str) -> Result<Vec<u8>> {
        let mut copied = self.try_vec(source.len(), what)?;
        copied.extend_from_slice(source);
        Ok(copied)
    }

    pub(super) fn release_vec<T>(&mut self, values: &Vec<T>) -> Result<()> {
        self.release_capacity::<T>(values.capacity())
    }

    pub(super) fn release_capacity<T>(&mut self, capacity: usize) -> Result<()> {
        let bytes = element_bytes::<T>(capacity, "JP2/JPH released metadata", self.cap)?;
        self.live_bytes =
            self.live_bytes
                .checked_sub(bytes)
                .ok_or(DecodeError::AllocationTooLarge {
                    what: "JP2/JPH allocation accounting",
                    requested: usize::MAX,
                    cap: self.cap,
                })?;
        Ok(())
    }

    fn ensure_additional(&self, additional: usize, what: &'static str) -> Result<()> {
        let requested =
            self.live_bytes
                .checked_add(additional)
                .ok_or(DecodeError::AllocationTooLarge {
                    what,
                    requested: usize::MAX,
                    cap: self.cap,
                })?;
        if requested > self.cap {
            return Err(DecodeError::AllocationTooLarge {
                what,
                requested,
                cap: self.cap,
            });
        }
        Ok(())
    }
}

pub(super) fn checked_add_bytes(
    total: &mut usize,
    additional: usize,
    what: &'static str,
) -> Result<()> {
    *total = total
        .checked_add(additional)
        .ok_or(DecodeError::AllocationTooLarge {
            what,
            requested: usize::MAX,
            cap: DEFAULT_MAX_DECODE_BYTES,
        })?;
    if *total > DEFAULT_MAX_DECODE_BYTES {
        return Err(DecodeError::AllocationTooLarge {
            what,
            requested: *total,
            cap: DEFAULT_MAX_DECODE_BYTES,
        });
    }
    Ok(())
}

pub(super) fn capacity_bytes<T>(capacity: usize, what: &'static str) -> Result<usize> {
    element_bytes::<T>(capacity, what, DEFAULT_MAX_DECODE_BYTES)
}

fn element_bytes<T>(count: usize, what: &'static str, cap: usize) -> Result<usize> {
    count
        .checked_mul(size_of::<T>())
        .ok_or(DecodeError::AllocationTooLarge {
            what,
            requested: usize::MAX,
            cap,
        })
}

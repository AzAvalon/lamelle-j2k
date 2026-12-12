// SPDX-License-Identifier: MIT OR Apache-2.0

//! Retained allocation accounting for the parsed image owner.

use core::mem::size_of;

use crate::native::DEFAULT_MAX_DECODE_BYTES;
use crate::native::color::ColorSpace;
use crate::native::error::{DecodeError, Result};
use crate::native::j2c::codestream::allocation::retained_header_bytes;
use crate::native::j2c::{ComponentData, Header};
use crate::native::jp2::ImageBoxes;

/// Shared checked accounting for simultaneously live decode-side owners.
#[derive(Default)]
pub(crate) struct DecodeOwnerBudget {
    bytes: usize,
}

impl DecodeOwnerBudget {
    pub(crate) fn from_retained_bytes(retained_bytes: usize) -> Result<Self> {
        let mut budget = Self::default();
        budget.include_bytes(retained_bytes)?;
        Ok(budget)
    }

    pub(crate) fn include_elements<T>(&mut self, count: usize) -> Result<()> {
        let additional =
            count
                .checked_mul(size_of::<T>())
                .ok_or(DecodeError::AllocationTooLarge {
                    what: "native decode retained allocations",
                    requested: usize::MAX,
                    cap: DEFAULT_MAX_DECODE_BYTES,
                })?;
        self.include_bytes(additional)
    }

    pub(crate) fn for_components(
        retained_bytes: usize,
        components: &[ComponentData],
        component_owner_capacity: usize,
    ) -> Result<Self> {
        let mut budget = Self::from_retained_bytes(retained_bytes)?;
        budget.include_components(components, component_owner_capacity)?;
        Ok(budget)
    }

    pub(crate) fn include_components(
        &mut self,
        components: &[ComponentData],
        component_owner_capacity: usize,
    ) -> Result<()> {
        self.include_elements::<ComponentData>(component_owner_capacity)?;
        for component in components {
            self.include_elements::<f32>(component.container.capacity())?;
            if let Some(integers) = &component.integer_container {
                self.include_elements::<i64>(integers.capacity())?;
            }
        }
        Ok(())
    }

    pub(crate) fn include_capacity_overage<T>(
        &mut self,
        planned_count: usize,
        actual_capacity: usize,
    ) -> Result<()> {
        if actual_capacity > planned_count {
            self.include_elements::<T>(actual_capacity - planned_count)?;
        }
        Ok(())
    }

    pub(crate) const fn bytes(&self) -> usize {
        self.bytes
    }

    fn include_bytes(&mut self, additional: usize) -> Result<()> {
        let updated =
            self.bytes
                .checked_add(additional)
                .ok_or(DecodeError::AllocationTooLarge {
                    what: "native decode retained allocations",
                    requested: usize::MAX,
                    cap: DEFAULT_MAX_DECODE_BYTES,
                })?;
        if updated > DEFAULT_MAX_DECODE_BYTES {
            return Err(DecodeError::AllocationTooLarge {
                what: "native decode retained allocations",
                requested: updated,
                cap: DEFAULT_MAX_DECODE_BYTES,
            });
        }
        self.bytes = updated;
        Ok(())
    }
}

pub(super) fn retained_metadata_bytes(
    header: &Header<'_>,
    boxes: &ImageBoxes,
    color_space: &ColorSpace,
) -> Result<usize> {
    let mut bytes = retained_container_metadata_bytes(header, boxes)?;
    if let ColorSpace::Icc { profile, .. } = color_space {
        include_retained_bytes(&mut bytes, profile.capacity())?;
    }
    Ok(bytes)
}

pub(crate) fn retained_container_metadata_bytes(
    header: &Header<'_>,
    boxes: &ImageBoxes,
) -> Result<usize> {
    let mut bytes = retained_header_bytes(header)?;
    include_retained_bytes(&mut bytes, boxes.allocated_bytes()?)?;
    Ok(bytes)
}

fn include_retained_bytes(total: &mut usize, additional: usize) -> Result<()> {
    let mut budget = DecodeOwnerBudget::from_retained_bytes(*total)?;
    budget.include_bytes(additional)?;
    *total = budget.bytes();
    Ok(())
}

pub(super) fn combine_retained_bytes(left: usize, right: usize) -> Result<usize> {
    let mut total = left;
    include_retained_bytes(&mut total, right)?;
    Ok(total)
}

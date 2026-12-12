// SPDX-License-Identifier: MIT OR Apache-2.0

//! Aggregate accounting for allocations created while decoded tile storage is live.

use super::DecompositionStorage;
use crate::native::error::{Result, ValidationError};
use crate::native::{
    DEFAULT_MAX_DECODE_BYTES, try_reserve_decode_elements, try_resize_decode_elements,
};
use alloc::vec::Vec;
use core::mem::size_of;

#[derive(Clone, Copy, Debug)]
pub(crate) struct DecodeAllocationBudget {
    live_bytes: usize,
}

impl DecodeAllocationBudget {
    pub(crate) fn for_storage(storage: &DecompositionStorage<'_>) -> Result<Self> {
        // The structural plan carries parsed metadata, channels, coefficient
        // and graph capacities, ROI arrays, and IDWT workspace. Segment
        // ownership is intentionally separate so retained capacity and packet
        // growth can be charged exactly once here.
        let segment_bytes = storage
            .segments
            .capacity()
            .checked_mul(size_of::<super::Segment<'_>>())
            .ok_or(ValidationError::ImageTooLarge)?;
        let live_bytes = storage
            .structural_workspace_bytes
            .checked_add(segment_bytes)
            .ok_or(ValidationError::ImageTooLarge)?;
        Self::from_live_bytes(live_bytes)
    }

    pub(crate) fn from_live_bytes(live_bytes: usize) -> Result<Self> {
        if live_bytes > DEFAULT_MAX_DECODE_BYTES {
            return Err(ValidationError::ImageTooLarge.into());
        }
        Ok(Self { live_bytes })
    }

    pub(crate) const fn live_bytes(self) -> usize {
        self.live_bytes
    }

    pub(crate) fn include_elements<T>(&mut self, count: usize) -> Result<()> {
        let additional = count
            .checked_mul(size_of::<T>())
            .ok_or(ValidationError::ImageTooLarge)?;
        self.include_bytes(additional)
    }

    pub(crate) fn include_bytes(&mut self, additional: usize) -> Result<()> {
        self.live_bytes = self
            .live_bytes
            .checked_add(additional)
            .ok_or(ValidationError::ImageTooLarge)?;

        let cap = DEFAULT_MAX_DECODE_BYTES;
        if self.live_bytes > cap {
            return Err(ValidationError::ImageTooLarge.into());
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

    pub(crate) fn reserve_new<T>(&mut self, values: &mut Vec<T>, target_len: usize) -> Result<()> {
        *values = Vec::new();
        self.include_elements::<T>(target_len)?;
        try_reserve_decode_elements(values, target_len)?;
        if let Err(error) = self.include_capacity_overage::<T>(target_len, values.capacity()) {
            *values = Vec::new();
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn reserve_additional<T>(
        &mut self,
        values: &mut Vec<T>,
        additional: usize,
    ) -> Result<()> {
        let target_len = values
            .len()
            .checked_add(additional)
            .ok_or(ValidationError::ImageTooLarge)?;
        if target_len <= values.capacity() {
            return Ok(());
        }

        let old_capacity = values.capacity();
        let geometric_capacity = old_capacity.saturating_mul(2).max(target_len);
        // A growing Vec can keep its old allocation live until the replacement
        // succeeds. Prefer geometric growth when that replacement peak fits;
        // near the cap, fall back to the exact required replacement.
        let mut replacement_budget = *self;
        let replacement_capacity = if replacement_budget
            .include_elements::<T>(geometric_capacity)
            .is_ok()
        {
            geometric_capacity
        } else {
            replacement_budget = *self;
            replacement_budget.include_elements::<T>(target_len)?;
            target_len
        };
        try_reserve_decode_elements(values, replacement_capacity)?;
        replacement_budget
            .include_capacity_overage::<T>(replacement_capacity, values.capacity())?;
        replacement_budget.release_elements::<T>(old_capacity)?;
        *self = replacement_budget;
        Ok(())
    }

    pub(crate) fn resize_new<T: Clone>(
        &mut self,
        values: &mut Vec<T>,
        target_len: usize,
        value: T,
    ) -> Result<()> {
        *values = Vec::new();
        self.include_elements::<T>(target_len)?;
        try_resize_decode_elements(values, target_len, value)?;
        if let Err(error) = self.include_capacity_overage::<T>(target_len, values.capacity()) {
            *values = Vec::new();
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn release_elements<T>(&mut self, count: usize) -> Result<()> {
        let released = count
            .checked_mul(size_of::<T>())
            .ok_or(ValidationError::ImageTooLarge)?;
        self.live_bytes = self
            .live_bytes
            .checked_sub(released)
            .ok_or(ValidationError::ImageTooLarge)?;
        Ok(())
    }
}

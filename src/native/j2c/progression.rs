// SPDX-License-Identifier: MIT OR Apache-2.0

//! The order of the packets in a tile (B.12).
//!
//! A packet that several progression order changes name comes with the first of them (B.12.2).
//! All packets of a change come before the next change, so the layers already given for each
//! component and resolution say which ones those are: a change that names nothing new costs
//! nothing for its packets. The packets come one by one, and nothing is kept for a precinct. This
//! is how j2k 0.15.1 does it, and the code follows it.

mod by_position;
mod limits;
#[cfg(test)]
mod tests;

use alloc::vec::Vec;

use self::by_position::{Cursor, PositionWalk};
use self::limits::{Given, IndexWalk, Limits, tile_resolutions};
use super::codestream::ProgressionOrder;
use super::tile::Tile;
use crate::native::ValidationError;
use crate::native::error::{DecodingError, Result};
use crate::native::j2c::decode::DecodeAllocationBudget;
use crate::native::j2c::work::StructureWork;

#[derive(Default, Copy, Clone, Debug, PartialEq, Hash, Eq)]
pub(crate) struct ProgressionData {
    pub(crate) layer_num: u8,
    pub(crate) resolution: u8,
    pub(crate) component: u16,
    /// Index in raster order.
    pub(crate) precinct: u64,
}

use ProgressionData as Packet;

#[derive(Clone, Copy, Debug)]
enum Walk {
    Index(IndexWalk),
    Position(PositionWalk),
}

impl Walk {
    fn new(order: ProgressionOrder, limits: Limits) -> Self {
        match order {
            ProgressionOrder::LayerResolutionComponentPosition => {
                Self::Index(IndexWalk::new(true, limits))
            }
            ProgressionOrder::ResolutionLayerComponentPosition => {
                Self::Index(IndexWalk::new(false, limits))
            }
            _ => Self::Position(PositionWalk::new(order, limits)),
        }
    }
}

pub(crate) struct ProgressionIterator<'a> {
    tile: &'a Tile<'a>,
    /// The walk that gives packets now, and its bounds.
    present: Option<(Limits, Walk)>,
    /// Changes that have not been started.
    next_change: usize,
    /// See [`Given`]. Empty without changes.
    given: Vec<u8>,
    resolutions: u8,
    cursors: Vec<Cursor>,
    owned_bytes: usize,
}

impl ProgressionIterator<'_> {
    pub(crate) const fn owned_bytes(&self) -> usize {
        self.owned_bytes
    }

    /// Packets of the precinct the last packet belongs to that come right after it: its remaining
    /// layers in a progression by position, and none in the others.
    pub(crate) fn remaining_precinct_layers(&self) -> usize {
        match &self.present {
            Some((_, Walk::Position(walk))) => usize::from(walk.layers_left()),
            _ => 0,
        }
    }

    /// Pass over `count` packets, as `count` calls to `next` would.
    pub(crate) fn skip_precinct_layers(&mut self, count: usize) {
        if count <= self.remaining_precinct_layers()
            && let (Some((_, Walk::Position(walk))), Ok(count)) =
                (&mut self.present, u8::try_from(count))
        {
            walk.skip_layers(count);
            return;
        }
        for _ in 0..count {
            self.next();
        }
    }

    /// Record what a finished change has given.
    fn close(&mut self, limits: Limits) {
        for (component, resolution) in limits.pairs() {
            let place = Given::place(component, resolution, self.resolutions);
            if let Some(given) = self.given.get_mut(place) {
                *given = limits.layer_end.max(*given);
            }
        }
    }

    fn open_next(&mut self) -> Option<(Limits, Walk)> {
        let change = self.tile.progression_changes.get(self.next_change)?;
        self.next_change += 1;
        let limits = Limits::of_change(self.tile, change)?;
        Some((limits, Walk::new(change.progression_order, limits)))
    }
}

impl Iterator for ProgressionIterator<'_> {
    type Item = ProgressionData;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let (limits, walk) = self.present.as_mut()?;
            let given = if self.given.is_empty() {
                Given::NOTHING
            } else {
                Given {
                    layers: &self.given,
                    resolutions: self.resolutions,
                }
            };
            let packet = match walk {
                Walk::Index(walk) => walk.next(self.tile, given),
                Walk::Position(walk) => walk.next(self.tile, &mut self.cursors, given),
            };
            if packet.is_some() {
                return packet;
            }
            let finished = *limits;
            self.close(finished);
            self.present = self.open_next();
        }
    }
}

pub(crate) fn progression_iterator<'a>(
    tile: &'a Tile<'a>,
    retained_live_bytes: usize,
    work: &StructureWork,
) -> Result<ProgressionIterator<'a>> {
    /// A look at a component and resolution costs as much as building this many bytes of records.
    const BYTES_PER_STEP: usize = 4;

    let changes = &tile.progression_changes;
    let mut steps = 0_usize;
    let mut cursors_needed = 0;
    let mut add = |order: ProgressionOrder, limits: Option<Limits>| {
        let limits = limits.ok_or(DecodingError::InvalidProgressionIterator)?;
        steps = steps.saturating_add(limits.empty_steps(order));
        cursors_needed = limits.cursors_needed(order).max(cursors_needed);
        Result::Ok(())
    };
    if changes.is_empty() {
        add(tile.progression_order, Limits::of_tile(tile))?;
    }
    for change in changes {
        add(change.progression_order, Limits::of_change(tile, change))?;
    }
    work.charge(steps.saturating_mul(BYTES_PER_STEP))?;

    let resolutions = tile_resolutions(tile);
    let mut budget = DecodeAllocationBudget::from_live_bytes(retained_live_bytes)?;
    let mut cursors = Vec::new();
    budget.resize_new(&mut cursors, cursors_needed, Cursor::default())?;
    let mut given = Vec::new();
    if !changes.is_empty() {
        let places = tile.component_infos.len() * usize::from(resolutions);
        budget.resize_new(&mut given, places, 0_u8)?;
    }
    let mut iterator = ProgressionIterator {
        tile,
        present: None,
        next_change: 0,
        given,
        resolutions,
        cursors,
        owned_bytes: budget
            .live_bytes()
            .checked_sub(retained_live_bytes)
            .ok_or(ValidationError::ImageTooLarge)?,
    };
    iterator.present = if changes.is_empty() {
        Limits::of_tile(tile).map(|limits| (limits, Walk::new(tile.progression_order, limits)))
    } else {
        iterator.open_next()
    };
    Ok(iterator)
}

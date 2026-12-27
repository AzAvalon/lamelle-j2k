// SPDX-License-Identifier: MIT OR Apache-2.0

//! RPCL, PCRL and CPRL (B.12.1.3 to B.12.1.5). The precincts of one component and resolution come
//! in raster order, so a progression merges those streams, with one cursor for each. Nothing is
//! kept for a precinct. Neighbouring components with the same geometry share a cursor.

use super::Packet;
use super::limits::{Given, Limits, precincts_of};
use crate::native::j2c::codestream::{ComponentInfo, ProgressionOrder};
use crate::native::j2c::tile::Tile;

/// Distances on the reference grid between the samples and between the precincts of a resolution
/// along one axis, both less than 2^55.
#[derive(Clone, Copy, Debug)]
struct Steps {
    sample: u64,
    precinct: u64,
}

impl Steps {
    /// Those across and those down.
    fn of(info: &ComponentInfo, resolution: u8) -> Option<(Self, Self)> {
        let parameters = &info.coding_style.parameters;
        let &(ppx, ppy) = parameters.precinct_exponents.get(usize::from(resolution))?;
        let level = info.num_decomposition_levels().checked_sub(resolution)?;
        let steps = |sampling: u8, exponent: u8| {
            let sample = u64::from(sampling) << level;
            Self {
                sample,
                precinct: sample << exponent,
            }
        };
        Some((
            steps(info.size_info.horizontal_resolution, ppx),
            steps(info.size_info.vertical_resolution, ppy),
        ))
    }

    /// The position of the first precinct of a resolution that is not empty. If its first sample
    /// in the tile is where a precinct starts, that is the position. If not, the precinct started
    /// before the tile, and its position is the start of the tile (B.12.1.3).
    fn first(self, start: u32, end: u32) -> Option<u32> {
        let first_sample = u64::from(start).next_multiple_of(self.sample);
        if first_sample.is_multiple_of(self.precinct) {
            before(first_sample, end)
        } else {
            Some(start)
        }
    }

    /// Later precincts start at the multiples of `precinct` in the tile.
    fn next(self, position: u32, end: u32) -> Option<u32> {
        let position = u64::from(position);
        before(position - position % self.precinct + self.precinct, end)
    }
}

fn before(position: u64, end: u32) -> Option<u32> {
    u32::try_from(position).ok().filter(|&at| at < end)
}

/// The next precinct of a component and resolution, or of a run of components.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Cursor {
    precinct: u64,
    y: u32,
    x: u32,
    component: u16,
    run_start: u16,
    run_end: u16,
    resolution: u8,
}

impl Cursor {
    fn first(tile: &Tile<'_>, component: u16, resolution: u8) -> Option<Self> {
        if precincts_of(tile, component, resolution) == 0 {
            return None;
        }
        let info = tile.component_infos.get(usize::from(component))?;
        let (across, down) = Steps::of(info, resolution)?;
        Some(Self {
            precinct: 0,
            y: down.first(tile.rect.y0, tile.rect.y1)?,
            x: across.first(tile.rect.x0, tile.rect.x1)?,
            component,
            run_start: component,
            run_end: component + 1,
            resolution,
        })
    }

    /// Whether `component` could join the run.
    fn extend(&mut self, tile: &Tile<'_>, component: u16, resolution: u8) -> bool {
        let info = |component: u16| tile.component_infos.get(usize::from(component));
        let fits = (self.run_end, self.resolution) == (component, resolution)
            && info(self.run_start)
                .zip(info(component))
                .is_some_and(|(run, info)| same_geometry(run, info));
        self.run_end += u16::from(fits);
        fits
    }

    fn next(self, tile: &Tile<'_>) -> Option<Self> {
        if self.component + 1 < self.run_end {
            return Some(Self {
                component: self.component + 1,
                ..self
            });
        }
        let info = tile.component_infos.get(usize::from(self.component))?;
        let (across, down) = Steps::of(info, self.resolution)?;
        let (y, x) = match across.next(self.x, tile.rect.x1) {
            Some(x) => (self.y, x),
            None => (
                down.next(self.y, tile.rect.y1)?,
                across.first(tile.rect.x0, tile.rect.x1)?,
            ),
        };
        Some(Self {
            precinct: self.precinct + 1,
            y,
            x,
            component: self.run_start,
            ..self
        })
    }

    /// The place in PCRL. RPCL merges one resolution at a time and CPRL one component, so the
    /// same key is right for all three.
    fn key(&self) -> u128 {
        (u128::from(self.y) << 56)
            | (u128::from(self.x) << 24)
            | (u128::from(self.component) << 8)
            | u128::from(self.resolution)
    }
}

fn same_geometry(a: &ComponentInfo, b: &ComponentInfo) -> bool {
    let sampling = |info: &ComponentInfo| {
        (
            info.size_info.horizontal_resolution,
            info.size_info.vertical_resolution,
            info.num_decomposition_levels(),
        )
    };
    sampling(a) == sampling(b)
        && a.coding_style.parameters.precinct_exponents
            == b.coding_style.parameters.precinct_exponents
}

/// The first `live` cursors are a heap of the streams that still have precincts.
#[derive(Clone, Copy, Debug)]
pub(super) struct PositionWalk {
    order: ProgressionOrder,
    waiting: Limits,
    live: usize,
    at: Packet,
}

impl PositionWalk {
    pub(super) fn new(order: ProgressionOrder, limits: Limits) -> Self {
        Self {
            order,
            waiting: limits,
            live: 0,
            at: Packet {
                layer_num: limits.layer_end,
                ..Packet::default()
            },
        }
    }

    /// Layers of the last packet's precinct that come right after it.
    pub(super) fn layers_left(&self) -> u8 {
        self.waiting.layer_end - self.at.layer_num
    }

    pub(super) fn skip_layers(&mut self, count: u8) {
        self.at.layer_num += count.min(self.layers_left());
    }

    pub(super) fn next(
        &mut self,
        tile: &Tile<'_>,
        cursors: &mut [Cursor],
        given: Given<'_>,
    ) -> Option<Packet> {
        if self.layers_left() == 0 {
            self.at = self.next_precinct(tile, cursors, given)?;
        }
        let packet = self.at;
        self.at.layer_num += 1;
        Some(packet)
    }

    fn next_precinct(
        &mut self,
        tile: &Tile<'_>,
        cursors: &mut [Cursor],
        given: Given<'_>,
    ) -> Option<Packet> {
        while self.live == 0 {
            let group = self.next_group()?;
            self.live = fill(cursors, group, tile, given);
        }
        let heap = cursors.get_mut(..self.live)?;
        let first = *heap.first()?;
        if let Some(next) = first.next(tile) {
            heap[0] = next;
        } else {
            self.live -= 1;
            heap.swap(0, self.live);
        }
        sift_down(&mut heap[..self.live], 0);
        Some(Packet {
            layer_num: given.layers_of(first.component, first.resolution),
            resolution: first.resolution,
            component: first.component,
            precinct: first.precinct,
        })
    }

    /// What has to be merged before anything else.
    fn next_group(&mut self) -> Option<Limits> {
        let waiting = &mut self.waiting;
        if waiting.are_empty() {
            return None;
        }
        let mut group = *waiting;
        match self.order {
            ProgressionOrder::ResolutionPositionComponentLayer => {
                waiting.resolution_start += 1;
                group.resolution_end = waiting.resolution_start;
            }
            ProgressionOrder::ComponentPositionResolutionLayer => {
                waiting.component_start += 1;
                group.component_end = waiting.component_start;
            }
            _ => waiting.component_start = waiting.component_end,
        }
        Some(group)
    }
}

fn fill(cursors: &mut [Cursor], group: Limits, tile: &Tile<'_>, given: Given<'_>) -> usize {
    let mut live = 0;
    for (component, resolution) in group.pairs() {
        if given.layers_of(component, resolution) >= group.layer_end {
            continue;
        }
        if let Some(last) = cursors[..live].last_mut()
            && last.extend(tile, component, resolution)
        {
            continue;
        }
        if let Some(cursor) = Cursor::first(tile, component, resolution) {
            cursors[live] = cursor;
            live += 1;
        }
    }
    for parent in (0..live / 2).rev() {
        sift_down(&mut cursors[..live], parent);
    }
    live
}

fn sift_down(heap: &mut [Cursor], mut at: usize) {
    let Some(&moving) = heap.get(at) else {
        return;
    };
    loop {
        let left = 2 * at + 1;
        let children = heap.iter().enumerate().skip(left).take(2);
        let Some((child, &least)) = children.min_by_key(|(_, cursor)| cursor.key()) else {
            break;
        };
        if moving.key() <= least.key() {
            break;
        }
        heap[at] = least;
        at = child;
    }
    heap[at] = moving;
}

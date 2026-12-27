// SPDX-License-Identifier: MIT OR Apache-2.0

//! The loop bounds of a progression (B.12.1 and Equation (B-21)), clamped to the tile.

use super::Packet;
use crate::native::j2c::codestream::{ProgressionChange, ProgressionOrder};
use crate::native::j2c::tile::{ComponentTile, ResolutionTile, Tile};

#[derive(Clone, Copy, Debug)]
pub(super) struct Limits {
    pub(super) layer_end: u8,
    pub(super) resolution_start: u8,
    pub(super) resolution_end: u8,
    pub(super) component_start: u16,
    pub(super) component_end: u16,
}

impl Limits {
    pub(super) fn of_tile(tile: &Tile<'_>) -> Option<Self> {
        Self::clamped(tile, u8::MAX, (0, u8::MAX), (0, u16::MAX))
    }

    pub(super) fn of_change(tile: &Tile<'_>, change: &ProgressionChange) -> Option<Self> {
        Self::clamped(
            tile,
            change.layer_end,
            (change.resolution_start, change.resolution_end),
            (change.component_start, change.component_end),
        )
    }

    /// `None` if nothing of the tile is in the bounds.
    fn clamped(
        tile: &Tile<'_>,
        layer_end: u8,
        resolutions: (u8, u8),
        components: (u16, u16),
    ) -> Option<Self> {
        let limits = Self {
            layer_end: layer_end.min(tile.num_layers),
            resolution_start: resolutions.0,
            resolution_end: resolutions.1.min(tile_resolutions(tile)),
            component_start: components.0,
            component_end: components
                .1
                .min(u16::try_from(tile.component_infos.len()).ok()?),
        };
        (!limits.are_empty()).then_some(limits)
    }

    pub(super) fn are_empty(&self) -> bool {
        self.layer_end == 0
            || self.resolution_start >= self.resolution_end
            || self.component_start >= self.component_end
    }

    pub(super) fn pairs(self) -> impl Iterator<Item = (u16, u8)> {
        (self.resolution_start..self.resolution_end).flat_map(move |resolution| {
            (self.component_start..self.component_end).map(move |component| (component, resolution))
        })
    }

    /// At most how often a walk looks at a component and resolution without giving a packet: LRCP
    /// and RLCP once for each layer, the others once. One more time records what has been given.
    pub(super) fn empty_steps(&self, order: ProgressionOrder) -> usize {
        let resolutions = usize::from(self.resolution_end - self.resolution_start);
        let components = usize::from(self.component_end - self.component_start);
        let turns = match order {
            ProgressionOrder::LayerResolutionComponentPosition
            | ProgressionOrder::ResolutionLayerComponentPosition => usize::from(self.layer_end) + 1,
            _ => 2,
        };
        (resolutions * components).saturating_mul(turns)
    }

    /// RPCL finishes one resolution before the next, CPRL one component before the next.
    pub(super) fn cursors_needed(&self, order: ProgressionOrder) -> usize {
        let resolutions = usize::from(self.resolution_end - self.resolution_start);
        let components = usize::from(self.component_end - self.component_start);
        match order {
            ProgressionOrder::LayerResolutionComponentPosition
            | ProgressionOrder::ResolutionLayerComponentPosition => 0,
            ProgressionOrder::ResolutionPositionComponentLayer => components,
            ProgressionOrder::PositionComponentResolutionLayer => components * resolutions,
            ProgressionOrder::ComponentPositionResolutionLayer => resolutions,
        }
    }
}

/// The most resolutions a component of the tile has.
pub(super) fn tile_resolutions(tile: &Tile<'_>) -> u8 {
    let of_components = tile.component_infos.iter();
    of_components
        .map(|info| info.num_resolution_levels())
        .max()
        .unwrap_or(0)
}

/// 0 for a resolution that the component does not have (B.12.1.1).
pub(super) fn precincts_of(tile: &Tile<'_>, component: u16, resolution: u8) -> u64 {
    let info = tile.component_infos.get(usize::from(component));
    info.filter(|info| resolution < info.num_resolution_levels())
        .map_or(0, |info| {
            ResolutionTile::new(ComponentTile::new(tile, info), resolution).num_precincts()
        })
}

/// How many layers the changes before the present one gave, for each component and resolution.
/// Each change starts with layer 0 and gives all precincts of what it names, so one number stands
/// for all of them.
#[derive(Clone, Copy, Debug)]
pub(super) struct Given<'a> {
    pub(super) layers: &'a [u8],
    pub(super) resolutions: u8,
}

impl Given<'_> {
    pub(super) const NOTHING: Self = Self {
        layers: &[],
        resolutions: 0,
    };

    pub(super) fn place(component: u16, resolution: u8, resolutions: u8) -> usize {
        usize::from(component) * usize::from(resolutions) + usize::from(resolution)
    }

    pub(super) fn layers_of(&self, component: u16, resolution: u8) -> u8 {
        let place = Self::place(component, resolution, self.resolutions);
        self.layers.get(place).copied().unwrap_or(0)
    }
}

/// LRCP and RLCP (B.12.1.1 and B.12.1.2).
#[derive(Clone, Copy, Debug)]
pub(super) struct IndexWalk {
    limits: Limits,
    layer_first: bool,
    at: Packet,
    precincts: Option<u64>,
}

impl IndexWalk {
    pub(super) fn new(layer_first: bool, limits: Limits) -> Self {
        Self {
            limits,
            layer_first,
            at: Packet {
                layer_num: 0,
                resolution: limits.resolution_start,
                component: limits.component_start,
                precinct: 0,
            },
            precincts: None,
        }
    }

    pub(super) fn next(&mut self, tile: &Tile<'_>, given: Given<'_>) -> Option<Packet> {
        loop {
            let precincts = match self.precincts {
                Some(count) => count,
                None => *self.precincts.insert(self.count(tile, given)),
            };
            if self.at.precinct < precincts {
                let packet = self.at;
                self.at.precinct += 1;
                return Some(packet);
            }
            self.at = self.next_loop()?;
            self.precincts = None;
        }
    }

    fn count(&self, tile: &Tile<'_>, given: Given<'_>) -> u64 {
        let Packet {
            layer_num,
            resolution,
            component,
            ..
        } = self.at;
        if layer_num < given.layers_of(component, resolution) {
            0
        } else {
            precincts_of(tile, component, resolution)
        }
    }

    fn next_loop(&self) -> Option<Packet> {
        let limits = &self.limits;
        let mut next = Packet {
            precinct: 0,
            component: self.at.component + 1,
            ..self.at
        };
        if next.component < limits.component_end {
            return Some(next);
        }
        next.component = limits.component_start;
        let more_layers = next.layer_num + 1 < limits.layer_end;
        let more_resolutions = next.resolution + 1 < limits.resolution_end;
        match (self.layer_first, more_layers, more_resolutions) {
            (true, _, true) => next.resolution += 1,
            (true, true, false) => {
                next.resolution = limits.resolution_start;
                next.layer_num += 1;
            }
            (false, true, _) => next.layer_num += 1,
            (false, false, true) => {
                next.layer_num = 0;
                next.resolution += 1;
            }
            (_, false, false) => return None,
        }
        Some(next)
    }
}

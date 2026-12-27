// SPDX-License-Identifier: MIT OR Apache-2.0

use alloc::vec;

use super::*;
use crate::native::j2c::codestream::{
    CodeBlockStyle, CodingStyleComponent, CodingStyleFlags, CodingStyleParameters, ComponentInfo,
    ComponentSizeInfo, ProgressionChange, QuantizationInfo, QuantizationStyle, WaveletTransform,
};
use crate::native::j2c::rect::IntRect;

const ORDERS: [ProgressionOrder; 5] = [
    ProgressionOrder::LayerResolutionComponentPosition,
    ProgressionOrder::ResolutionLayerComponentPosition,
    ProgressionOrder::ResolutionPositionComponentLayer,
    ProgressionOrder::PositionComponentResolutionLayer,
    ProgressionOrder::ComponentPositionResolutionLayer,
];

/// The random tiles of a test. Miri, a few hundred times slower, takes few of them.
const TILES: usize = if cfg!(miri) { 20 } else { 2000 };

struct Random(u64);

impl Random {
    fn below(&mut self, bound: u32) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        u32::try_from((self.0 >> 33) % u64::from(bound)).unwrap()
    }

    fn byte(&mut self, bound: u32) -> u8 {
        u8::try_from(self.below(bound)).unwrap()
    }

    fn component(&mut self) -> ComponentInfo {
        let levels = self.byte(4);
        ComponentInfo {
            size_info: ComponentSizeInfo {
                precision: 8,
                signed: false,
                horizontal_resolution: 1 + self.byte(4),
                vertical_resolution: 1 + self.byte(4),
            },
            coding_style: CodingStyleComponent {
                flags: CodingStyleFlags::default(),
                parameters: CodingStyleParameters {
                    num_decomposition_levels: levels,
                    num_resolution_levels: levels + 1,
                    code_block_width: 2,
                    code_block_height: 2,
                    code_block_style: CodeBlockStyle::default(),
                    transformation: WaveletTransform::Reversible53,
                    precinct_exponents: (0..=levels)
                        .map(|resolution| {
                            let least = u8::from(resolution > 0);
                            (least + self.byte(4), least + self.byte(4))
                        })
                        .collect(),
                },
            },
            quantization_info: QuantizationInfo {
                quantization_style: QuantizationStyle::NoQuantization,
                guard_bits: 2,
                step_sizes: Vec::new(),
            },
            roi_shift: 0,
        }
    }

    fn tile(&mut self) -> Tile<'static> {
        let (x, y) = (self.below(40), self.below(40));
        let (width, height) = (1 + self.below(60), 1 + self.below(60));
        let mut component_infos = Vec::new();
        let mut last = self.0;
        for _ in 0..1 + self.below(4) {
            // Often the same geometry as the component before.
            if self.below(2) == 0 {
                last = self.0;
            }
            component_infos.push(Self(last).component());
        }
        Tile {
            packet_directory: None,
            idx: 0,
            tile_parts: Vec::new(),
            component_infos,
            rect: IntRect::from_xywh(x, y, width, height),
            progression_order: ORDERS[self.below(5) as usize],
            progression_changes: Vec::new(),
            num_layers: 1 + self.byte(4),
            mct: false,
            stream_truncated: false,
            truncated_last_part: false,
        }
    }

    fn change(&mut self, tile: &Tile<'_>) -> ProgressionChange {
        let components = u16::try_from(tile.component_infos.len()).unwrap();
        let resolutions = tile_resolutions(tile);
        let resolution_start = self.byte(resolutions.into());
        let component_start = u16::from(self.byte(components.into()));
        ProgressionChange {
            resolution_start,
            component_start,
            layer_end: 1 + self.byte(5),
            resolution_end: resolution_start + 1 + self.byte(4),
            component_end: component_start + 1 + u16::from(self.byte(4)),
            progression_order: ORDERS[self.below(5) as usize],
        }
    }
}

fn packets(tile: &Tile<'_>) -> Vec<Packet> {
    let packets = progression_iterator(tile, 0, &StructureWork::default());
    packets.unwrap().collect()
}

/// The packets in `limits`, sorted by the loops of B.12.1.1 to B.12.1.5.
fn by_definition(tile: &Tile<'_>, order: ProgressionOrder, limits: Limits) -> Vec<Packet> {
    let mut found = Vec::new();
    for (component, resolution) in limits.pairs() {
        let info = &tile.component_infos[usize::from(component)];
        if resolution >= info.num_resolution_levels() {
            continue;
        }
        let level = info.num_decomposition_levels() - resolution;
        let (ppx, ppy) = info.coding_style.parameters.precinct_exponents[usize::from(resolution)];
        // Where a precinct starts on the reference grid, and its number.
        let axis = |start: u32, end: u32, sampling: u8, exponent: u8| {
            let sample = u32::from(sampling) << level;
            let first = start.div_ceil(sample);
            let size = 1 << exponent;
            let starts = (start..end).filter(|&at| {
                at.is_multiple_of(sample * size) || (at == start && !first.is_multiple_of(size))
            });
            let starts: Vec<_> = starts
                .map(|at| (at, at.div_ceil(sample) / size - first / size))
                .collect();
            let count = end.div_ceil(sample).div_ceil(size) - first / size;
            (
                starts,
                if first == end.div_ceil(sample) {
                    0
                } else {
                    count
                },
            )
        };
        let size = &info.size_info;
        let rect = &tile.rect;
        let (columns, wide) = axis(rect.x0, rect.x1, size.horizontal_resolution, ppx);
        let (rows, high) = axis(rect.y0, rect.y1, size.vertical_resolution, ppy);
        for &(y, row) in rows.iter().filter(|_| wide > 0 && high > 0) {
            for &(x, column) in &columns {
                for layer_num in 0..limits.layer_end {
                    let precinct = u64::from(row) * u64::from(wide) + u64::from(column);
                    let (l, r, c) = (
                        u64::from(layer_num),
                        u64::from(resolution),
                        u64::from(component),
                    );
                    let (y, x) = (u64::from(y), u64::from(x));
                    let key = match order {
                        ProgressionOrder::LayerResolutionComponentPosition => {
                            [l, r, c, precinct, 0]
                        }
                        ProgressionOrder::ResolutionLayerComponentPosition => {
                            [r, l, c, precinct, 0]
                        }
                        ProgressionOrder::ResolutionPositionComponentLayer => [r, y, x, c, l],
                        ProgressionOrder::PositionComponentResolutionLayer => [y, x, c, r, l],
                        ProgressionOrder::ComponentPositionResolutionLayer => [c, y, x, r, l],
                    };
                    let packet = Packet {
                        layer_num,
                        resolution,
                        component,
                        precinct,
                    };
                    found.push((key, packet));
                }
            }
        }
    }
    found.sort_by_key(|&(key, _)| key);
    found.into_iter().map(|(_, packet)| packet).collect()
}

#[test]
fn progressions_match_their_definition() {
    let mut random = Random(1);
    let mut count = 0;
    for round in 0..TILES {
        let mut tile = random.tile();
        tile.progression_order = ORDERS[round % ORDERS.len()];
        let limits = Limits::of_tile(&tile).unwrap();
        let expected = by_definition(&tile, tile.progression_order, limits);
        count += expected.len();
        assert_eq!(packets(&tile), expected, "{tile:?}");
    }
    assert!(count > 50 * TILES);
}

/// B.12.2: a packet comes with the first change that names it.
#[test]
fn changes_give_each_packet_once() {
    let mut random = Random(2);
    for round in 0..TILES {
        let mut tile = random.tile();
        for _ in 0..1 + random.below(6) {
            let change = random.change(&tile);
            tile.progression_changes.push(change);
        }
        tile.progression_changes[0].progression_order = ORDERS[round % ORDERS.len()];
        let mut expected: Vec<Packet> = Vec::new();
        for change in &tile.progression_changes {
            let limits = Limits::of_change(&tile, change).unwrap();
            for packet in by_definition(&tile, change.progression_order, limits) {
                if !expected.contains(&packet) {
                    expected.push(packet);
                }
            }
        }
        assert_eq!(packets(&tile), expected, "{tile:?}");
    }
}

/// A change that names the packets of the changes before it costs no more for many precincts than
/// for one.
#[test]
fn work_of_a_change_does_not_grow_with_its_precincts() {
    const CHANGES: usize = if cfg!(miri) { 1_000 } else { 10_000 };
    let mut random = Random(4);
    let mut tile = random.tile();
    let mut component = random.component();
    component.size_info.horizontal_resolution = 1;
    component.size_info.vertical_resolution = 1;
    component.coding_style.parameters.num_decomposition_levels = 0;
    component.coding_style.parameters.num_resolution_levels = 1;
    component.coding_style.parameters.precinct_exponents = vec![(0, 0)];
    tile.component_infos = vec![component];
    tile.rect = IntRect::from_xywh(0, 0, 60, 50);
    tile.num_layers = 4;
    for order in ORDERS {
        let change = ProgressionChange {
            resolution_start: 0,
            component_start: 0,
            layer_end: 4,
            resolution_end: 1,
            component_end: 1,
            progression_order: order,
        };
        tile.progression_changes = vec![change; CHANGES];
        let work = StructureWork::default();
        let packets = progression_iterator(&tile, 0, &work).unwrap();
        assert_eq!(packets.count(), 60 * 50 * 4);
        // at most five looks of four bytes for each change
        assert!(work.built_kib() <= CHANGES * 20 / 1024 + 1, "{order:?}");
    }
}

#[test]
fn layers_of_a_precinct_can_be_passed_over() {
    let mut random = Random(3);
    for _ in 0..TILES / 4 {
        let mut tile = random.tile();
        for _ in 0..random.below(3) {
            let change = random.change(&tile);
            tile.progression_changes.push(change);
        }
        let all = packets(&tile);
        let mut packets = progression_iterator(&tile, 0, &StructureWork::default()).unwrap();
        let mut at = 0;
        while let Some(packet) = packets.next() {
            assert_eq!(packet, all[at]);
            let left = packets.remaining_precinct_layers();
            for next in &all[at + 1..=at + left] {
                assert_eq!(
                    (next.component, next.precinct),
                    (packet.component, packet.precinct)
                );
            }
            let skip = usize::from(random.byte(6));
            packets.skip_precinct_layers(skip);
            at += 1 + skip;
        }
        assert!(at >= all.len());
    }
}
